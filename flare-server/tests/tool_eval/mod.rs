//! Shared by the tool-calling evals: the model from `QWEN3_GGUF` and
//! `QWEN3_TOKENIZER`, and scoring of calls.

use std::fs::File;
use std::io::BufReader;
use std::sync::Arc;

use flare_core::chat::ChatTemplate;
use flare_core::json_constraint::{JsonConstraint, JsonSchema, TokenBytes};
use flare_core::model::Model;
use flare_core::tokenizer::{BpeTokenizer, Tokenizer};
use flare_core::tools::{self, OrderedJson, Tool, ToolCall};
use flare_loader::gguf::GgufFile;
use flare_loader::weights::{attach_quantized_output_weight, load_model_weights_with_raw};

fn normalize(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_lowercase()
}

/// Whether `value` satisfies an expected-argument matcher.
pub fn arg_matches(expected: &OrderedJson, value: Option<&OrderedJson>) -> bool {
    let Some(value) = value else { return false };
    if let Some(needle) = expected.get("contains").and_then(OrderedJson::as_str) {
        return value
            .as_str()
            .is_some_and(|v| v.to_lowercase().contains(&needle.to_lowercase()));
    }
    match (expected, value) {
        (OrderedJson::String(e), OrderedJson::String(v)) => normalize(e) == normalize(v),
        (OrderedJson::Number(e), OrderedJson::Number(v)) => e.as_f64() == v.as_f64(),
        // Every expected key; extra keys are the schema's business.
        (OrderedJson::Object(e), OrderedJson::Object(_)) => e
            .iter()
            .all(|(key, want)| arg_matches(want, value.get(key))),
        (OrderedJson::Array(e), OrderedJson::Array(v)) => {
            e.len() == v.len() && e.iter().zip(v).all(|(e, v)| arg_matches(e, Some(v)))
        }
        (e, v) => e == v,
    }
}

/// Arguments satisfy the tool's schema (checked byte by byte with a fresh
/// JSON constraint, independent of the one used for generation).
pub fn schema_valid(tools: &[Tool], call: &ToolCall) -> bool {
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

pub struct Loaded {
    pub model: Model,
    pub tokenizer: BpeTokenizer,
    pub vocab: Arc<TokenBytes>,
    pub eos: Vec<u32>,
    pub markers: Vec<(u32, Vec<u8>)>,
}

pub fn load() -> Loaded {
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
    Loaded {
        model,
        tokenizer,
        vocab,
        eos,
        markers,
    }
}
