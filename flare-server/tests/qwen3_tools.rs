//! End-to-end tool-calling eval on the official Qwen3-0.6B Q8_0 GGUF.
//!
//!   QWEN3_GGUF=Qwen3-0.6B-Q8_0.gguf QWEN3_TOKENIZER=tokenizer.json \
//!     cargo test -p flarellm-server --release --test qwen3_tools -- --ignored --nocapture
//!
//! Runs `evaluations/tools/cases.json` greedily in three modes: `auto` with
//! the tool constraint (Flare's default), `auto` without any constraint
//! (same prompt, free generation, parsed afterwards), and `required`. Set
//! `TOOL_EVAL_OUT` to write per-case results as JSON. See TOOLS.md.

use std::fs::File;
use std::io::BufReader;
use std::sync::Arc;
use std::time::Instant;

use flare_core::chat::ChatTemplate;
use flare_core::generate::Generator;
use flare_core::json_constraint::{JsonConstraint, JsonSchema, TokenBytes};
use flare_core::model::Model;
use flare_core::sampling::SamplingParams;
use flare_core::tokenizer::{BpeTokenizer, Tokenizer};
use flare_core::tools::{
    self, OrderedJson, RenderOptions, Tool, ToolCall, ToolChoice, ToolMessage, ToolRole,
};
use flare_loader::gguf::GgufFile;
use flare_loader::weights::{attach_quantized_output_weight, load_model_weights_with_raw};

const CASES: &str = include_str!("../../evaluations/tools/cases.json");
const MAX_TOKENS: usize = 96;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    AutoConstrained,
    AutoFree,
    Required,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Mode::AutoConstrained => "auto (constrained)",
            Mode::AutoFree => "auto (unconstrained)",
            Mode::Required => "required (constrained)",
        }
    }
}

fn normalize(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_lowercase()
}

/// Whether `value` satisfies an expected-argument matcher.
fn arg_matches(expected: &OrderedJson, value: Option<&OrderedJson>) -> bool {
    let Some(value) = value else { return false };
    if let Some(needle) = expected.get("contains").and_then(OrderedJson::as_str) {
        return value
            .as_str()
            .is_some_and(|v| v.to_lowercase().contains(&needle.to_lowercase()));
    }
    match (expected, value) {
        (OrderedJson::String(e), OrderedJson::String(v)) => normalize(e) == normalize(v),
        (OrderedJson::Number(e), OrderedJson::Number(v)) => e.as_f64() == v.as_f64(),
        (e, v) => e == v,
    }
}

/// Arguments satisfy the tool's schema (checked byte by byte with a fresh
/// JSON constraint, independent of the one used for generation).
fn schema_valid(tools: &[Tool], call: &ToolCall) -> bool {
    let Some(tool) = tools.iter().find(|t| t.name == call.name) else {
        return false;
    };
    let Ok(schema) = JsonSchema::from_value(&tool.parameters.to_value()) else {
        return false;
    };
    let bytes = Arc::new(TokenBytes::new(
        (0..=255u8).map(|b| Some(vec![b])).collect(),
    ));
    let Ok(mut probe) = JsonConstraint::new(Arc::new(schema), bytes, vec![1_000]) else {
        return false;
    };
    call.arguments_json()
        .bytes()
        .all(|b| probe.advance(u32::from(b)).is_ok())
        && probe.is_complete()
}

#[derive(Default)]
struct Tally {
    tool_cases: usize,
    called: usize,
    valid: usize,
    correct_tool: usize,
    correct_args: usize,
    no_tool_cases: usize,
    answered_in_text: usize,
    tokens: usize,
    seconds: f64,
}

#[test]
#[ignore = "requires the pinned public 639 MB Q8_0 model; set QWEN3_GGUF and QWEN3_TOKENIZER"]
fn qwen3_tool_use_eval() {
    let model_path = std::env::var("QWEN3_GGUF").expect("QWEN3_GGUF");
    let tokenizer_path = std::env::var("QWEN3_TOKENIZER").expect("QWEN3_TOKENIZER");
    let mut reader = BufReader::new(File::open(&model_path).expect("model"));
    let gguf = GgufFile::parse_header(&mut reader).expect("gguf");
    let mut config = gguf.to_model_config().expect("config");
    config.max_seq_len = 1024;
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).expect("weights");
    let mut model = Model::new(config.clone(), weights);
    if let Some(raw) = raw {
        model.set_raw_weights(raw);
    }
    attach_quantized_output_weight(&gguf, &mut reader, &mut model).expect("output head");
    model.build_fused_f32_weights();
    let tokenizer = BpeTokenizer::from_file(&tokenizer_path).expect("tokenizer");
    let vocab = Arc::new(TokenBytes::new(
        tokenizer.token_bytes_table(config.vocab_size),
    ));
    let mut eos: Vec<u32> = tokenizer.eos_token_id().into_iter().collect();
    eos.push(151643);
    let markers = tools::marker_tokens(tools::style_for(ChatTemplate::Qwen3), |m| {
        tokenizer
            .encode(m)
            .ok()
            .filter(|ids| ids.len() == 1)
            .map(|ids| ids[0])
    });
    assert_eq!(
        markers.len(),
        2,
        "Qwen3 encodes <tool_call> and </tool_call> as single tokens"
    );

    let spec = OrderedJson::parse(CASES).expect("cases");
    let tool_list = tools::parse_tools(spec.get("tools").expect("tools")).expect("tools");
    let system = spec
        .get("system")
        .and_then(OrderedJson::as_str)
        .expect("system");
    let Some(OrderedJson::Array(cases)) = spec.get("cases") else {
        panic!("cases");
    };

    let mut rows = Vec::new();
    let mut tallies: Vec<(Mode, Tally)> = Vec::new();
    for mode in [Mode::AutoConstrained, Mode::AutoFree, Mode::Required] {
        let mut tally = Tally::default();
        for case in cases {
            let id = case.get("id").and_then(OrderedJson::as_str).expect("id");
            let user = case
                .get("user")
                .and_then(OrderedJson::as_str)
                .expect("user");
            let Some(OrderedJson::Array(expected_tools)) = case.get("tool") else {
                panic!("{id}: tool");
            };
            let expected_tools: Vec<&str> = expected_tools
                .iter()
                .filter_map(OrderedJson::as_str)
                .collect();
            if mode == Mode::Required && expected_tools.is_empty() {
                continue;
            }
            let messages = vec![
                ToolMessage::text(ToolRole::System, system),
                ToolMessage::text(ToolRole::User, user),
            ];
            let choice = if mode == Mode::Required {
                ToolChoice::Required
            } else {
                ToolChoice::Auto
            };
            let prepared = tools::prepare(
                ChatTemplate::Qwen3,
                &messages,
                &tool_list,
                &choice,
                true,
                &RenderOptions::default(),
            )
            .expect("prepare");
            let prompt = tokenizer.encode(&prepared.prompt).expect("encode");
            let constraint = (mode != Mode::AutoFree).then(|| {
                JsonConstraint::for_tools(
                    Arc::new(prepared.grammar.clone().expect("grammar")),
                    vocab.clone(),
                    markers.clone(),
                    eos.clone(),
                )
                .expect("constraint")
            });
            model.reset();
            let params = SamplingParams {
                temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                repeat_penalty: 1.0,
                min_p: 0.0,
                ..Default::default()
            };
            let started = Instant::now();
            let mut gen = Generator::new(&mut model, params);
            gen.set_json_constraint(constraint);
            let generated = gen.generate(&prompt, MAX_TOKENS, Some(eos[0]), || 0.5, |_, _| true);
            assert!(
                gen.constraint_error().is_none(),
                "{id}: {:?}",
                gen.constraint_error()
            );
            let text = match gen.json_constraint() {
                Some(c) => String::from_utf8_lossy(c.output()).into_owned(),
                None => {
                    let ids: Vec<u32> = generated
                        .iter()
                        .copied()
                        .filter(|t| !eos.contains(t))
                        .collect();
                    String::from_utf8_lossy(&tokenizer.decode_bytes(&ids).expect("decode"))
                        .into_owned()
                }
            };
            let finished = gen.json_constraint().is_none_or(|c| c.must_end());
            drop(gen);
            tally.seconds += started.elapsed().as_secs_f64();
            tally.tokens += generated.len();

            let reply = tools::parse_reply(prepared.style, &text);
            let calls = &reply.tool_calls;
            let valid = !calls.is_empty() && calls.iter().all(|c| schema_valid(&tool_list, c));
            let first = calls.first();
            let correct_tool = first.is_some_and(|c| expected_tools.contains(&c.name.as_str()));
            let correct_args = correct_tool
                && match case.get("args") {
                    Some(OrderedJson::Object(expected)) => expected.iter().all(|(key, want)| {
                        arg_matches(want, first.and_then(|c| c.arguments.get(key)))
                    }),
                    _ => true,
                };
            if constraint_mode(mode) {
                // The guarantee under test: every constrained call is
                // schema-valid, and `required` always yields a call.
                for call in calls {
                    assert!(schema_valid(&tool_list, call), "{id}: invalid {call:?}");
                }
                if mode == Mode::Required && finished {
                    assert!(
                        !calls.is_empty(),
                        "{id}: required produced no call: {text:?}"
                    );
                }
            }
            if expected_tools.is_empty() {
                tally.no_tool_cases += 1;
                tally.answered_in_text += usize::from(calls.is_empty());
            } else {
                tally.tool_cases += 1;
                tally.called += usize::from(!calls.is_empty());
                tally.valid += usize::from(valid);
                tally.correct_tool += usize::from(correct_tool);
                tally.correct_args += usize::from(correct_args);
            }
            eprintln!(
                "{:<24} {:<24} calls={} valid={} tool={} args={} {:?}",
                mode.name(),
                id,
                calls.len(),
                valid,
                correct_tool,
                correct_args,
                text.chars().take(160).collect::<String>()
            );
            rows.push(serde_json::json!({
                "mode": mode.name(), "id": id, "text": text, "finished": finished,
                "toolCalls": calls.iter().map(|c| serde_json::json!({"name": c.name, "arguments": c.arguments_json()})).collect::<Vec<_>>(),
                "valid": valid, "correctTool": correct_tool, "correctArgs": correct_args,
                "tokens": generated.len(),
            }));
        }
        tallies.push((mode, tally));
    }

    eprintln!("\n| Mode | Tool cases with a call | Schema-valid calls | Correct tool | Correct arguments | No-tool cases answered in text | Output tok/s incl. prefill |");
    eprintln!("|---|---|---|---|---|---|---|");
    for (mode, t) in &tallies {
        let no_tool = if t.no_tool_cases == 0 {
            "n/a".to_string()
        } else {
            format!("{}/{}", t.answered_in_text, t.no_tool_cases)
        };
        eprintln!(
            "| {} | {}/{} | {}/{} | {}/{} | {}/{} | {} | {:.1} |",
            mode.name(),
            t.called,
            t.tool_cases,
            t.valid,
            t.tool_cases,
            t.correct_tool,
            t.tool_cases,
            t.correct_args,
            t.tool_cases,
            no_tool,
            t.tokens as f64 / t.seconds.max(1e-9)
        );
    }
    if let Ok(path) = std::env::var("TOOL_EVAL_OUT") {
        std::fs::write(&path, serde_json::to_string_pretty(&rows).expect("json")).expect("write");
    }
    // Constrained replies never contain an invalid call.
    for (mode, t) in &tallies {
        if constraint_mode(*mode) {
            assert_eq!(t.called, t.valid, "{}", mode.name());
        }
    }
}

fn constraint_mode(mode: Mode) -> bool {
    mode != Mode::AutoFree
}
