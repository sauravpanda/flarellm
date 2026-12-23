//! Llama 3.x tokenizer pipeline against independent Hugging Face token IDs.
//! See `fixtures/llama3/README.md`.

use flare_core::{
    chat::{ChatMessage, ChatTemplate, Role},
    tokenizer::{BpeTokenizer, Tokenizer},
};
use serde_json::Value;

const TOKENIZER: &str = include_str!("fixtures/llama3/tokenizer.json");
const REFERENCE: &str = include_str!("fixtures/llama3/reference.json");
const REAL_IDS: &str = include_str!("fixtures/llama3/real-ids.json");

fn mismatches(tokenizer: &BpeTokenizer, reference: &str) -> Vec<String> {
    let reference: Value = serde_json::from_str(reference).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    assert!(cases.len() > 50);
    cases
        .iter()
        .filter_map(|case| {
            let text = case["text"].as_str().unwrap();
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            let ids = tokenizer.encode(text).unwrap();
            assert_eq!(tokenizer.decode(&ids).unwrap(), text);
            (ids != expected).then(|| text.to_owned())
        })
        .collect()
}

#[test]
fn independent_llama3_token_ids() {
    let tokenizer = BpeTokenizer::from_json(TOKENIZER).unwrap();
    assert_eq!(mismatches(&tokenizer, REFERENCE), Vec::<String>::new());
    let id = |text: &str| tokenizer.encode(text).unwrap()[0];
    assert_eq!(tokenizer.bos_token_id(), Some(id("<|begin_of_text|>")));
    assert_eq!(tokenizer.eos_token_id(), Some(id("<|eot_id|>")));
}

/// The fixture must notice single-digit splitting and skipped `ignore_merges`.
#[test]
fn qwen_pipeline_fails_the_llama3_reference() {
    let mut doc: Value = serde_json::from_str(TOKENIZER).unwrap();
    let pattern = &mut doc["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"];
    *pattern = pattern
        .as_str()
        .unwrap()
        .replace(r"\p{N}{1,3}", r"\p{N}")
        .into();
    let qwen = BpeTokenizer::from_json(&doc.to_string()).unwrap();
    let failed = mismatches(&qwen, REFERENCE);
    assert!(failed.iter().any(|t| t == "123"), "{failed:?}");
    assert!(failed.iter().any(|t| t == "a zebra zebras"), "{failed:?}");
}

#[test]
fn modified_llama3_pipelines_are_rejected() {
    let original: Value = serde_json::from_str(TOKENIZER).unwrap();
    for (pointer, value) in [
        ("/pre_tokenizer/pretokenizers/0/invert", Value::from(true)),
        ("/pre_tokenizer/pretokenizers/0/behavior", "Removed".into()),
        ("/pre_tokenizer/pretokenizers/1/use_regex", true.into()),
        (
            "/pre_tokenizer/pretokenizers/0/pattern/Regex",
            r"\p{N}{1,4}".into(),
        ),
    ] {
        let mut doc = original.clone();
        *doc.pointer_mut(pointer).unwrap() = value;
        assert!(
            BpeTokenizer::from_json(&doc.to_string()).is_err(),
            "{pointer}"
        );
    }
}

/// `LLAMA32_TOKENIZER_JSON=... cargo test --release -p flarellm-core --test llama3_tokenizer -- --ignored`
#[test]
#[ignore = "requires a local Llama 3.2 tokenizer.json"]
fn real_llama32_token_ids() {
    let Ok(path) = std::env::var("LLAMA32_TOKENIZER_JSON") else {
        eprintln!("skipping: set LLAMA32_TOKENIZER_JSON");
        return;
    };
    let tokenizer = BpeTokenizer::from_file(&path).unwrap();
    assert_eq!(mismatches(&tokenizer, REAL_IDS), Vec::<String>::new());
    let prompt = ChatTemplate::Llama3.apply(&[ChatMessage {
        role: Role::User,
        content: "Hi".into(),
    }]);
    assert_eq!(tokenizer.encode(&prompt).unwrap()[0], 128000);
    assert_eq!(tokenizer.bos_token_id(), Some(128000));
    assert_eq!(tokenizer.eos_token_id(), Some(128009));
}
