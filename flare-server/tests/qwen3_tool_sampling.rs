//! Does the tool constraint help when tokens are sampled and schemas are
//! nested? Runs `evaluations/tools/hard-cases.json` on Qwen3-0.6B Q8_0 with and
//! without the constraint, on the same prompts and random numbers.
//!
//!   QWEN3_GGUF=Qwen3-0.6B-Q8_0.gguf QWEN3_TOKENIZER=tokenizer.json \
//!   TOOL_EVAL_OUT=results.json [TOOL_EVAL_SEEDS=8] \
//!     cargo test -p flarellm-server --release --test qwen3_tool_sampling -- --ignored --nocapture
//!
//! `benchmarks/experiment_stats.py` summarises the result.

mod tool_eval;

use std::sync::Arc;

use flare_core::chat::ChatTemplate;
use flare_core::generate::Generator;
use flare_core::json_constraint::JsonConstraint;
use flare_core::sampling::SamplingParams;
use flare_core::tokenizer::Tokenizer;
use flare_core::tools::{self, OrderedJson, RenderOptions, ToolChoice, ToolMessage, ToolRole};
use tool_eval::{arg_matches, load, schema_valid, Loaded};

const CASES: &str = include_str!("../../evaluations/tools/hard-cases.json");
const MAX_TOKENS: usize = 256;

/// (name, temperature, top-p, top-k)
const SETTINGS: [(&str, f32, f32, usize); 2] = [
    // Qwen's recommendation without thinking.
    ("recommended", 0.7, 0.8, 20),
    // The model's own distribution.
    ("plain", 1.0, 1.0, 0),
];

/// SplitMix64 in `[0, 1)`, seeded per sample.
fn random(mut state: u64) -> impl FnMut() -> f32 {
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[test]
#[ignore = "requires the pinned public 639 MB Q8_0 model; set QWEN3_GGUF and QWEN3_TOKENIZER"]
fn qwen3_tool_sampling_eval() {
    let Loaded {
        mut model,
        tokenizer,
        vocab,
        eos,
        markers,
    } = load();
    let seeds: u64 = std::env::var("TOOL_EVAL_SEEDS").map_or(8, |s| s.parse().expect("seeds"));
    let spec = OrderedJson::parse(CASES).expect("cases");
    let tool_list = tools::parse_tools(spec.get("tools").expect("tools")).expect("tools");
    let text = |v: &OrderedJson, key: &str| -> String {
        v.get(key).and_then(OrderedJson::as_str).expect(key).into()
    };
    let system = text(&spec, "system");
    let Some(OrderedJson::Array(cases)) = spec.get("cases") else {
        panic!("cases");
    };

    let mut rows = Vec::new();
    for (index, case) in cases.iter().enumerate() {
        let id = text(case, "id");
        let Some(OrderedJson::Array(expected_tools)) = case.get("tool") else {
            panic!("{id}: tool");
        };
        let Some(OrderedJson::Object(expected_args)) = case.get("args") else {
            panic!("{id}: args");
        };
        let messages = [
            ToolMessage::text(ToolRole::System, &system),
            ToolMessage::text(ToolRole::User, text(case, "user")),
        ];
        let prepared = tools::prepare(
            ChatTemplate::Qwen3,
            &messages,
            &tool_list,
            &ToolChoice::Auto,
            true,
            &RenderOptions::default(),
        )
        .expect("prepare");
        let prompt = tokenizer.encode(&prepared.prompt).expect("encode");
        let grammar = Arc::new(prepared.grammar.clone().expect("grammar"));

        for (setting, temperature, top_p, top_k) in SETTINGS {
            for seed in 0..seeds {
                for constrained in [true, false] {
                    let params = SamplingParams {
                        temperature,
                        top_p,
                        top_k,
                        repeat_penalty: 1.0,
                        min_p: 0.0,
                        ..Default::default()
                    };
                    let mut gen = Generator::new(&mut model, params);
                    if constrained {
                        gen.set_json_constraint(Some(
                            JsonConstraint::for_tools(
                                grammar.clone(),
                                vocab.clone(),
                                markers.clone(),
                                eos.clone(),
                            )
                            .expect("constraint"),
                        ));
                    }
                    gen.prefill_reusing(&prompt, 256, || true).expect("prefill");
                    let rng = random((index as u64) << 32 | seed);
                    let generated = gen.generate(&[], MAX_TOKENS, Some(eos[0]), rng, |_, _| true);
                    let error = gen.constraint_error().map(ToString::to_string);
                    drop(gen);
                    let ended = generated.last().is_some_and(|t| eos.contains(t));
                    let ids: Vec<u32> = generated
                        .iter()
                        .copied()
                        .filter(|t| !eos.contains(t))
                        .collect();
                    let bytes = tokenizer.decode_bytes(&ids).expect("decode");
                    let output = String::from_utf8_lossy(&bytes).into_owned();

                    let calls = tools::parse_reply(prepared.style, &output).tool_calls;
                    let valid =
                        !calls.is_empty() && calls.iter().all(|c| schema_valid(&tool_list, c));
                    let correct_tool = calls.first().is_some_and(|c| {
                        expected_tools
                            .iter()
                            .any(|t| t.as_str() == Some(c.name.as_str()))
                    });
                    // An app can only act on a valid call.
                    let correct = valid
                        && correct_tool
                        && calls.len() == 1
                        && expected_args
                            .iter()
                            .all(|(key, want)| arg_matches(want, calls[0].arguments.get(key)));
                    eprintln!(
                        "{setting:<12} {id:<16} seed {seed} constrained={constrained:<5} \
                         valid={valid:<5} correct={correct:<5} {output:?}"
                    );
                    rows.push(serde_json::json!({
                        "setting": setting, "id": id, "seed": seed, "constrained": constrained,
                        "called": !calls.is_empty(), "valid": valid, "correctTool": correct_tool,
                        "correct": correct, "ended": ended, "tokens": generated.len(),
                        "error": error, "text": output,
                    }));
                }
            }
        }
    }
    if let Ok(path) = std::env::var("TOOL_EVAL_OUT") {
        std::fs::write(&path, serde_json::to_string_pretty(&rows).expect("json")).expect("write");
    }
    // The guarantee: a finished constrained call is always schema-valid.
    for row in &rows {
        if row["constrained"] == true && row["called"] == true {
            assert_eq!(row["valid"], true, "{row}");
        }
    }
}
