//! Gemma 4 tokenizer and chat template against the official implementations.
//! See `fixtures/gemma4/README.md`.
use flare_core::{
    arch::gemma4::{Gemma4Tokenizer, GEMMA4_END_TOKENS},
    chat::{ChatMessage, ChatTemplate},
    tokenizer::Tokenizer,
};
use flare_loader::tokenizer::{GgufTokenizer, GgufVocab};

fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!("fixtures/gemma4/tokenizer-ids.json")).unwrap()
}

#[test]
fn chat_template_matches_the_official_render() {
    for case in reference()["prompts"].as_array().unwrap() {
        let messages: Vec<ChatMessage> = serde_json::from_value(case["messages"].clone()).unwrap();
        assert_eq!(
            ChatTemplate::Gemma4.apply(&messages),
            case["prompt"].as_str().unwrap()
        );
    }
    for template in ["{{ '<|turn>' }}", "<|im_start|>", ""] {
        assert_eq!(
            ChatTemplate::from_gguf_template(template, "gemma4"),
            ChatTemplate::Gemma4
        );
    }
}

fn check(tokenizer: &Gemma4Tokenizer) {
    for sample in reference()["samples"].as_array().unwrap() {
        let text = sample["text"].as_str().unwrap();
        let expected: Vec<u32> = serde_json::from_value(sample["ids"].clone()).unwrap();
        assert_eq!(tokenizer.encode(text).unwrap(), expected, "{text:?}");
        assert_eq!(
            tokenizer.decode(&expected).unwrap(),
            text.replace('\u{2581}', " ")
        );
    }
    assert_eq!(tokenizer.bos_token_id(), Some(2));
    assert_eq!(tokenizer.vocab_size(), 262144);
    let ends = tokenizer.encode("<eos><turn|><|tool_response>").unwrap();
    assert_eq!(ends, GEMMA4_END_TOKENS);
}

#[test]
#[ignore = "requires the official 32 MB tokenizer.json; set GEMMA4_TOKENIZER"]
fn official_tokenizer_json_matches_hf_ids() {
    let path = std::env::var("GEMMA4_TOKENIZER").expect("GEMMA4_TOKENIZER");
    check(&Gemma4Tokenizer::from_json(&std::fs::read_to_string(path).unwrap()).unwrap());
}

/// Needs only the first 24 MiB of the file, which hold the GGUF header.
#[test]
#[ignore = "requires an E2B GGUF or its first 24 MiB; set GEMMA4_GGUF"]
fn embedded_vocabulary_matches_hf_ids_and_header_is_accepted() {
    let path = std::env::var("GEMMA4_GGUF").expect("GEMMA4_GGUF");
    let mut reader = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let gguf = flare_loader::gguf::GgufFile::parse_header(&mut reader).unwrap();
    match GgufTokenizer::from_gguf(&gguf).unwrap() {
        GgufTokenizer::Gemma4(tokenizer) => check(&tokenizer),
        _ => panic!("not a Gemma 4 vocabulary"),
    }
    // The browser engine's vocabulary uses the same tokenizer.
    check(
        GgufVocab::from_gguf(&gguf)
            .unwrap()
            .gemma4
            .as_ref()
            .unwrap(),
    );
    let config = gguf.to_model_config().unwrap();
    assert_eq!((config.num_layers, config.hidden_dim), (35, 1536));
    assert_eq!(config.max_seq_len, 4096);
}
