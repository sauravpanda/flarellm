//! Schema-constrained extraction and classification, plus a constraint
//! overhead benchmark.
//!
//!   cargo run -p flarellm-server --example json_extract --release -- \
//!     --model Qwen3-0.6B-Q8_0.gguf --tokenizer tokenizer.json [--max-seq 1024]
//!
//! For each request it prints the JSON output, whether it is complete, and
//! the time per decoded token with and without the constraint. It also
//! times the full-vocabulary mask in a structural position and inside a
//! string. Model files are not part of the repository; see QWEN3.md.

use std::fs::File;
use std::io::BufReader;
use std::sync::Arc;
use std::time::Instant;

use flare_core::chat::{ChatMessage, ChatTemplate, Role};
use flare_core::generate::Generator;
use flare_core::json_constraint::{JsonConstraint, JsonSchema, TokenBytes};
use flare_core::model::Model;
use flare_core::sampling::SamplingParams;
use flare_core::tokenizer::{BpeTokenizer, Tokenizer};
use flare_loader::gguf::{GgufFile, MetadataValue};
use flare_loader::weights::load_model_weights;

const ACTIONS: &str = r#"{"type":"object","properties":{"items":{"type":"array","maxItems":12,"items":{"type":"object","properties":{"task":{"type":"string","minLength":1,"maxLength":200},"owner":{"type":["string","null"],"maxLength":80},"due":{"type":["string","null"],"maxLength":80}},"required":["task","owner","due"],"additionalProperties":false}}},"required":["items"],"additionalProperties":false}"#;
const LABEL: &str = r#"{"type":"object","properties":{"category":{"enum":["billing","technical","account","other"]},"urgent":{"type":"boolean"}},"required":["category","urgent"]}"#;

fn arg(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_path = arg("--model").ok_or("--model <gguf> is required")?;
    let tokenizer_path = arg("--tokenizer").ok_or("--tokenizer <tokenizer.json> is required")?;
    let max_seq: usize = arg("--max-seq").map_or(Ok(1024), |v| v.parse())?;

    let mut reader = BufReader::new(File::open(&model_path)?);
    let gguf = GgufFile::parse_header(&mut reader)?;
    let mut config = gguf.to_model_config()?;
    config.max_seq_len = config.max_seq_len.min(max_seq);
    let arch = gguf.architecture().unwrap_or("llama").to_string();
    let template = match gguf.metadata.get("tokenizer.chat_template") {
        Some(MetadataValue::String(t)) => ChatTemplate::from_gguf_template(t, &arch),
        _ => ChatTemplate::from_architecture(&arch),
    };
    let weights = load_model_weights(&gguf, &mut reader)?;
    let mut model = Model::new(config.clone(), weights);
    let tokenizer = BpeTokenizer::from_file(&tokenizer_path)?;

    let t0 = Instant::now();
    let vocab = Arc::new(TokenBytes::new(
        tokenizer.token_bytes_table(config.vocab_size),
    ));
    println!(
        "token table: {} ids in {:.1} ms",
        vocab.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let mut eos: Vec<u32> = tokenizer.eos_token_id().into_iter().collect();
    if config.is_eos_token(151643, None) {
        eos.push(151643);
    }

    // Mask cost in a structural position and inside a free string.
    let schema = Arc::new(JsonSchema::parse(ACTIONS)?);
    let mut probe = JsonConstraint::new(schema.clone(), vocab.clone(), eos.clone())?;
    for (label, prefix) in [("start", ""), ("in string", "{\"items\":[{\"task\":\"Send")] {
        for b in prefix.bytes() {
            let id = tokenizer.encode(&(b as char).to_string())?[0];
            probe.advance(id)?;
        }
        let runs = 5;
        let t = Instant::now();
        let mut allowed = 0;
        for _ in 0..runs {
            allowed = probe
                .mask(config.vocab_size)
                .iter()
                .filter(|&&ok| ok)
                .count();
        }
        println!(
            "full mask ({label}): {:.2} ms, {allowed} of {} tokens allowed",
            t.elapsed().as_secs_f64() * 1e3 / runs as f64,
            config.vocab_size
        );
    }

    let requests = [
        (
            ACTIONS,
            "Extract the action items as JSON. Use null when the text does not state an owner or a due date.",
            "Planning call: Ana will send the venue contract by Friday. Someone needs to book the caterer. Raj is going to update the budget sheet before March 3.",
        ),
        (
            LABEL,
            "Classify this support ticket as JSON.",
            "I was charged twice for my subscription this month and need a refund today.",
        ),
    ];
    for (schema_text, instruction, text) in requests {
        let messages = [
            ChatMessage {
                role: Role::System,
                content: instruction.into(),
            },
            ChatMessage {
                role: Role::User,
                content: format!("<text>\n{text}\n</text>"),
            },
        ];
        let prompt = tokenizer.encode(&template.apply(&messages))?;
        let schema = Arc::new(JsonSchema::parse(schema_text)?);
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.0,
            speculative: false,
            ..Default::default()
        };
        for constrained in [false, true] {
            model.reset();
            let mut gen = Generator::new(&mut model, params.clone());
            if constrained {
                gen.set_json_constraint(Some(JsonConstraint::new(
                    schema.clone(),
                    vocab.clone(),
                    eos.clone(),
                )?));
            }
            gen.prefill(&prompt);
            let t = Instant::now();
            let mut out = Vec::new();
            for _ in 0..160 {
                let step = gen.try_step(0.5)?;
                if eos.contains(&step.token_id) {
                    break;
                }
                out.push(step.token_id);
                if gen.json_constraint().is_some_and(|c| c.must_end()) {
                    break;
                }
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / out.len().max(1) as f64;
            let text = tokenizer.decode(&out)?;
            let complete = gen.json_constraint().map(|c| c.is_complete());
            println!(
                "\n[{}] {} tokens, {ms:.1} ms/token, complete: {complete:?}\n{text}",
                if constrained { "constrained" } else { "free" },
                out.len()
            );
        }
    }
    Ok(())
}
