//! Byte-level BPE built from GGUF-embedded vocabularies (`tokenizer.ggml.model
//! == "gpt2"`), checked against the same independent Hugging Face reference IDs
//! used for the `tokenizer.json` path.
//!
//! The reduced fixtures are re-shaped into what a GGUF file carries: a dense
//! token array indexed by ID, `"left right"` merge strings, and llama.cpp token
//! types (3 = control, 4 = user-defined, 5 = unused).

use flare_core::tokenizer::{BpeTokenizer, GgufBpeVocab, Tokenizer};
use serde_json::Value;

const SMOLLM2_JSON: &str = include_str!("fixtures/tokenizer/smollm2-reduced.json");
const SMOLLM2_REF: &str = include_str!("fixtures/tokenizer/reference.json");
const LLAMA3_JSON: &str = include_str!("fixtures/llama3/tokenizer.json");
const LLAMA3_REF: &str = include_str!("fixtures/llama3/reference.json");
const QWEN3_JSON: &str = include_str!("fixtures/qwen3/qwen3-reduced.json");
const QWEN3_REF: &str = include_str!("fixtures/qwen3/reference.json");

struct GgufParts {
    tokens: Vec<String>,
    token_types: Vec<u32>,
    merges: Vec<String>,
}

/// Convert a HF `tokenizer.json` into GGUF-style arrays. IDs absent from the
/// reduced fixture become unused placeholders so original IDs are preserved.
fn gguf_parts(json: &str) -> GgufParts {
    let doc: Value = serde_json::from_str(json).unwrap();
    let mut entries: Vec<(u32, String, u32)> = doc["model"]["vocab"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(tok, id)| (id.as_u64().unwrap() as u32, tok.clone(), 1))
        .collect();
    for added in doc["added_tokens"].as_array().unwrap() {
        let id = added["id"].as_u64().unwrap() as u32;
        let ty = if added["special"] == true { 3 } else { 4 };
        entries.retain(|(existing, _, _)| *existing != id);
        entries.push((id, added["content"].as_str().unwrap().to_owned(), ty));
    }
    let len = entries.iter().map(|(id, _, _)| *id).max().unwrap() as usize + 1;
    let mut tokens: Vec<String> = (0..len).map(|i| format!("[UNUSED_{i}]")).collect();
    let mut token_types = vec![5u32; len];
    for (id, tok, ty) in entries {
        tokens[id as usize] = tok;
        token_types[id as usize] = ty;
    }
    let merges = doc["model"]["merges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| match m {
            Value::String(s) => s.clone(),
            Value::Array(pair) => format!(
                "{} {}",
                pair[0].as_str().unwrap(),
                pair[1].as_str().unwrap()
            ),
            other => panic!("unexpected merge {other}"),
        })
        .collect();
    GgufParts {
        tokens,
        token_types,
        merges,
    }
}

fn build(parts: &GgufParts, pre: &str, bos: Option<u32>, eos: Option<u32>) -> BpeTokenizer {
    BpeTokenizer::from_gguf_vocab(GgufBpeVocab {
        tokens: &parts.tokens,
        token_types: &parts.token_types,
        merges: &parts.merges,
        pre,
        bos_id: bos,
        eos_id: eos,
    })
    .unwrap()
}

fn assert_reference(tokenizer: &BpeTokenizer, reference: &str) {
    let reference: Value = serde_json::from_str(reference).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert_eq!(tokenizer.encode(text).unwrap(), expected, "input: {text:?}");
    }
}

fn assert_round_trips(tokenizer: &BpeTokenizer, texts: &[&str]) {
    for text in texts {
        let ids = tokenizer.encode(text).unwrap();
        let decoded = tokenizer.decode(&ids).unwrap();
        assert_eq!(&decoded, text, "ids: {ids:?}");
        assert!(!decoded.contains('Ġ') && !decoded.contains('Ċ'));
    }
}

#[test]
fn smollm_gguf_vocab_matches_hf_reference_ids() {
    let parts = gguf_parts(SMOLLM2_JSON);
    let tokenizer = build(&parts, "smollm", Some(1), Some(2));
    assert_reference(&tokenizer, SMOLLM2_REF);
    assert_eq!(tokenizer.bos_token_id(), Some(1));
    assert_eq!(tokenizer.eos_token_id(), Some(2));
}

#[test]
fn qwen2_gguf_vocab_matches_hf_qwen3_reference_ids() {
    let parts = gguf_parts(QWEN3_JSON);
    let tokenizer = build(&parts, "qwen2", Some(151643), Some(151645));
    assert_reference(&tokenizer, QWEN3_REF);
    let reference: Value = serde_json::from_str(QWEN3_REF).unwrap();
    for chat in reference["chats"].as_array().unwrap() {
        let expected: Vec<u32> = serde_json::from_value(chat["ids"].clone()).unwrap();
        let text = chat["text"].as_str().unwrap();
        assert_eq!(tokenizer.encode(text).unwrap(), expected, "chat: {text:?}");
    }
    // Template control tokens stay whole.
    assert_eq!(tokenizer.encode("<|im_start|>").unwrap(), [151644]);
    assert_eq!(tokenizer.encode("<think>").unwrap(), [151667]);
    assert_eq!(tokenizer.eos_token_id(), Some(151645));
}

#[test]
fn llama_bpe_gguf_vocab_matches_hf_llama3_reference_ids() {
    let parts = gguf_parts(LLAMA3_JSON);
    assert_reference(&build(&parts, "llama-bpe", None, None), LLAMA3_REF);
}

#[test]
fn decode_round_trips_spaces_newlines_unicode_and_emoji() {
    // Only texts fully covered by the reduced vocabularies (every reference
    // case is covered by construction).
    for (json, reference, pre) in [
        (SMOLLM2_JSON, SMOLLM2_REF, "smollm"),
        (QWEN3_JSON, QWEN3_REF, "qwen2"),
    ] {
        let parts = gguf_parts(json);
        let tokenizer = build(&parts, pre, None, None);
        let reference: Value = serde_json::from_str(reference).unwrap();
        let texts: Vec<&str> = reference["cases"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c["text"].as_str().unwrap())
            .collect();
        assert!(texts.iter().any(|t| t.contains('\n')));
        assert!(texts.iter().any(|t| t.contains("  ")));
        assert!(texts.iter().any(|t| !t.is_ascii()));
        assert!(texts.iter().any(|t| t.chars().any(|c| c as u32 >= 0x1F300)));
        // NFC normalization may legitimately change non-NFC inputs for Qwen.
        use unicode_normalization::UnicodeNormalization;
        let texts: Vec<&str> = texts
            .into_iter()
            .filter(|t| pre != "qwen2" || t.nfc().collect::<String>() == *t)
            .collect();
        assert_round_trips(&tokenizer, &texts);
    }
}

#[test]
fn special_tokens_are_not_split_and_decode_verbatim() {
    let parts = gguf_parts(SMOLLM2_JSON);
    let tokenizer = build(&parts, "smollm", Some(1), Some(2));
    let ids = tokenizer.encode("<|im_start|>user\n").unwrap();
    assert_eq!(ids[0], 1);
    assert_eq!(tokenizer.decode(&ids).unwrap(), "<|im_start|>user\n");
}

#[test]
fn unsupported_pre_tokenizers_and_malformed_merges_fail_at_load() {
    let parts = gguf_parts(SMOLLM2_JSON);
    for pre in ["", "default", "llama3", "gpt-4o", "unknown"] {
        let err = BpeTokenizer::from_gguf_vocab(GgufBpeVocab {
            tokens: &parts.tokens,
            token_types: &parts.token_types,
            merges: &parts.merges,
            pre,
            bos_id: None,
            eos_id: None,
        });
        assert!(err.is_err(), "pre {pre:?} should be rejected");
    }
    let bad_merges = vec!["Ġt".to_string()];
    assert!(BpeTokenizer::from_gguf_vocab(GgufBpeVocab {
        tokens: &parts.tokens,
        token_types: &parts.token_types,
        merges: &bad_merges,
        pre: "smollm",
        bos_id: None,
        eos_id: None,
    })
    .is_err());
    // Token types must line up with tokens.
    assert!(BpeTokenizer::from_gguf_vocab(GgufBpeVocab {
        tokens: &parts.tokens,
        token_types: &parts.token_types[1..],
        merges: &parts.merges,
        pre: "smollm",
        bos_id: None,
        eos_id: None,
    })
    .is_err());
}
