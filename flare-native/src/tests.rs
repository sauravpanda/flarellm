use super::*;
use serde_json::{json, Value};
use std::{ffi::CStr, path::PathBuf, ptr};

fn engine() -> NativeEngine {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../apple/Tests/FlareKitTests/Fixtures");
    NativeEngine::load(
        root.join("tiny.gguf"),
        root.join("tokenizer.json"),
        LoadOptions::with_context(64),
    )
    .unwrap()
}

#[test]
fn greedy_tokens_match_independent_oracle_and_reset() {
    let expected: Value = serde_json::from_str(include_str!(
        "../../apple/Tests/FlareKitTests/Fixtures/expected.json"
    ))
    .unwrap();
    let mut engine = engine();
    for _ in 0..2 {
        engine.begin(GenerationRequest::prompt("ace", 16)).unwrap();
        assert!(engine.prefill().unwrap().ready);
        let mut actual = Vec::new();
        for _ in 0..16 {
            actual.push(json!(engine.next().unwrap().token_id()));
        }
        assert_eq!(actual, expected["ids"].as_array().unwrap()[..16]);
        assert!(engine.next().is_err());
        engine.reset().unwrap();
    }
}

#[test]
fn rejects_invalid_state_and_overflow_without_silent_truncation() {
    let mut engine = engine();
    assert!(engine.next().is_err());
    for (prompt, count) in [("", 1), ("ace", 0), ("ace", 64)] {
        assert!(engine
            .begin(GenerationRequest::prompt(prompt, count))
            .is_err());
    }
    engine
        .begin(GenerationRequest::prompt("ace".repeat(10), 2))
        .unwrap();
    assert!(engine.next().is_err());
    assert_eq!(engine.prefill().unwrap().processed_tokens, 30);
    assert!(engine.prefill().unwrap().ready);
    assert!(engine.begin(GenerationRequest::prompt("ace", 2)).is_err());
    engine.reset().unwrap();
    engine.begin(GenerationRequest::prompt("ace", 1)).unwrap();
    engine.prefill().unwrap();
    assert_eq!(
        engine.next().unwrap().finish_reason(),
        Some(FinishReason::Length)
    );
}

#[test]
fn utf8_fragments_and_invalid_sequences_are_lossless_until_final() {
    let mut bytes = vec![0xf0, 0x9f];
    assert_eq!(take_utf8(&mut bytes, false), "");
    bytes.extend([0x98, 0x80]);
    assert_eq!(take_utf8(&mut bytes, false), "😀");
    assert!(bytes.is_empty());
    bytes.extend([b'a', 0xff, 0xc3]);
    assert_eq!(take_utf8(&mut bytes, false), "a�");
    assert_eq!(take_utf8(&mut bytes, true), "�");
}

#[test]
fn ffi_null_arguments_return_owned_error_json() {
    // SAFETY: null arguments are explicitly accepted as errors by the ABI.
    unsafe {
        let text = flare_native_next(ptr::null_mut());
        assert!(CStr::from_ptr(text)
            .to_str()
            .unwrap()
            .contains("null engine"));
        flare_native_string_free(text);
        let mut status = ptr::null_mut();
        assert!(flare_native_open(ptr::null(), ptr::null(), 64, &mut status).is_null());
        assert!(CStr::from_ptr(status)
            .to_str()
            .unwrap()
            .contains("null string"));
        flare_native_string_free(status);
        flare_native_close(ptr::null_mut());
    }
}

#[test]
fn eos_is_consumed_and_not_streamed() {
    let mut engine = engine();
    let mut tokenizer: Value = serde_json::from_str(include_str!(
        "../../apple/Tests/FlareKitTests/Fixtures/tokenizer.json"
    ))
    .unwrap();
    tokenizer["added_tokens"] = json!([{"content":"<eos>","id":7,"special":true}]);
    engine.core.tokenizer = BpeTokenizer::from_json(&tokenizer.to_string()).unwrap();
    engine.begin(GenerationRequest::prompt("ace", 3)).unwrap();
    engine.prefill().unwrap();
    let step = engine.next().unwrap();
    assert_eq!(step.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(step.text(), "");
    assert_eq!(step.usage().generated_tokens, 0);
    assert!(step.token_id().is_none());
}

#[test]
fn long_prefill_matches_full_context_reference() {
    let mut chunked = engine();
    let mut full = engine();
    let prompt = "ace".repeat(10);
    let ids = full.core.tokenizer.encode(&prompt).unwrap();
    let expected = sample_greedy(full.core.model.forward_prefill(&ids).data());
    chunked.begin(GenerationRequest::prompt(prompt, 1)).unwrap();
    while !chunked.prefill().unwrap().ready {}
    assert_eq!(chunked.next().unwrap().token_id(), Some(expected));
}

#[test]
fn apple_fixture_and_expected_tokens_retain_loader_oracle() {
    assert_eq!(
        include_bytes!("../../apple/Tests/FlareKitTests/Fixtures/tiny.gguf").as_slice(),
        include_bytes!("../../flare-loader/tests/fixtures/qwen3/gqa.gguf").as_slice()
    );
    let expected: Value = serde_json::from_str(include_str!(
        "../../apple/Tests/FlareKitTests/Fixtures/expected.json"
    ))
    .unwrap();
    let oracle: Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/qwen3/reference.json"
    ))
    .unwrap();
    let tokens: Vec<_> = oracle["steps"]
        .as_array()
        .unwrap()
        .iter()
        .map(|step| step["token"].clone())
        .collect();
    assert_eq!(expected["ids"], json!(tokens));
    let real: Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/qwen3/real-0.json"
    ))
    .unwrap();
    let real_expected: Value = serde_json::from_str(include_str!(
        "../../apple/Tests/FlareKitTests/Fixtures/real-expected.json"
    ))
    .unwrap();
    let tokens: Vec<_> = real["steps"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|step| step["token"] != real["eosTokenId"])
        .map(|step| step["token"].clone())
        .collect();
    assert_eq!(real_expected["tokens"], json!(tokens));
}

#[test]
fn ffi_round_trip_keeps_json_shapes() {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../apple/Tests/FlareKitTests/Fixtures");
    let model = std::ffi::CString::new(root.join("tiny.gguf").to_str().unwrap()).unwrap();
    let tokenizer = std::ffi::CString::new(root.join("tokenizer.json").to_str().unwrap()).unwrap();
    // SAFETY: valid strings, serial calls, each response freed once, closed once.
    unsafe {
        let take = |text: *mut std::ffi::c_char| -> Value {
            let value = serde_json::from_str(CStr::from_ptr(text).to_str().unwrap()).unwrap();
            flare_native_string_free(text);
            value
        };
        let mut status = ptr::null_mut();
        let engine = flare_native_open(model.as_ptr(), tokenizer.as_ptr(), 64, &mut status);
        assert!(!engine.is_null());
        assert!(take(status)["value"]["loadMs"].is_number());

        let both = c"{\"prompt\":\"ace\",\"messages\":[],\"maxTokens\":1}";
        assert_eq!(
            take(flare_native_begin(engine, both.as_ptr()))["error"],
            "provide exactly one nonempty prompt or messages array"
        );
        let request = c"{\"prompt\":\"ace\",\"maxTokens\":2}";
        assert_eq!(
            take(flare_native_begin(engine, request.as_ptr()))["value"],
            json!({"promptTokens":3})
        );
        // Busy is reported ahead of a malformed body, as before.
        assert_eq!(
            take(flare_native_begin(engine, both.as_ptr()))["error"],
            "generation is already active; reset it before starting another"
        );
        assert_eq!(
            take(flare_native_count_tokens(
                engine,
                c"{\"prompt\":\"ace\"}".as_ptr()
            ))["value"],
            json!({"promptTokens":3})
        );
        assert_eq!(
            take(flare_native_prefill_step(engine))["value"],
            json!({"ready":true,"processedTokens":3})
        );
        assert_eq!(
            take(flare_native_prefill(engine))["value"],
            json!({"ready":true,"processedTokens":3})
        );
        let first = take(flare_native_next(engine))["value"].clone();
        let mut keys: Vec<_> = first.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "elapsedMs",
                "finishReason",
                "firstTokenMs",
                "generatedTokens",
                "promptTokens",
                "text",
                "tokenId"
            ]
        );
        assert!(first["finishReason"].is_null());
        assert!(first["tokenId"].is_u64());
        let last = take(flare_native_next(engine))["value"].clone();
        assert_eq!(last["finishReason"], "length");
        assert_eq!(last["generatedTokens"], 2);
        assert_eq!(take(flare_native_reset(engine))["value"], json!({}));
        flare_native_close(engine);
    }
}

#[test]
fn panics_poison_the_engine() {
    let mut engine = engine();
    let result: Result<()> = engine.guarded(|_| panic!("boom"));
    assert!(matches!(result, Err(EngineError::Panicked)));
    assert!(matches!(engine.reset(), Err(EngineError::Poisoned)));
}

fn engine_with_context(context: usize) -> NativeEngine {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../apple/Tests/FlareKitTests/Fixtures");
    NativeEngine::load(
        root.join("tiny.gguf"),
        root.join("tokenizer.json"),
        LoadOptions::with_context(context),
    )
    .unwrap()
}

#[test]
fn prefill_steps_match_one_batch_beyond_512_tokens() {
    let prompt = "ace".repeat(300);
    let mut engine = engine_with_context(1024);
    let ids = engine.core.tokenizer.encode(&prompt).unwrap();
    let whole = engine.core.model.forward_prefill(&ids);

    engine
        .begin(GenerationRequest::prompt(prompt.clone(), 8))
        .unwrap();
    let mut processed = Vec::new();
    loop {
        let progress = engine.prefill_step().unwrap();
        processed.push(progress.processed_tokens);
        if progress.ready {
            break;
        }
        assert!(matches!(engine.next(), Err(EngineError::NotReady)));
    }
    assert_eq!(processed, [256, 512, 768, 900]);
    let stepped = engine.core.run.as_ref().unwrap().pending.clone().unwrap();
    for (a, b) in stepped.iter().zip(whole.data()) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
    let mut stepped_ids = Vec::new();
    for _ in 0..8 {
        stepped_ids.push(engine.next().unwrap().token_id());
    }
    engine.reset().unwrap();

    engine.begin(GenerationRequest::prompt(prompt, 8)).unwrap();
    assert_eq!(engine.prefill().unwrap().processed_tokens, 900);
    let one_call: Vec<_> = (0..8).map(|_| engine.next().unwrap().token_id()).collect();
    assert_eq!(stepped_ids, one_call);
}

#[test]
fn context_bounds_are_enforced_and_the_full_context_is_usable() {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../apple/Tests/FlareKitTests/Fixtures");
    for context in [MIN_CONTEXT - 1, MAX_CONTEXT + 1] {
        assert!(matches!(
            NativeEngine::load(
                root.join("tiny.gguf"),
                root.join("tokenizer.json"),
                LoadOptions::with_context(context),
            ),
            Err(EngineError::InvalidContext)
        ));
    }
    assert_eq!(
        EngineError::InvalidContext.to_string(),
        format!("context must be between {MIN_CONTEXT} and {MAX_CONTEXT} tokens")
    );
    assert_eq!(LoadOptions::default().context, 512);

    let mut engine = engine_with_context(MAX_CONTEXT);
    let prompt = "a".repeat(MAX_CONTEXT - 4);
    assert!(matches!(
        engine.begin(GenerationRequest::prompt(prompt.clone(), 5)),
        Err(EngineError::ContextOverflow)
    ));
    engine.begin(GenerationRequest::prompt(prompt, 4)).unwrap();
    engine.prefill().unwrap();
    for generated in 1..=4 {
        assert_eq!(engine.next().unwrap().usage().generated_tokens, generated);
    }
}

#[test]
fn count_tokens_matches_begin_and_leaves_a_request_alone() {
    let mut engine = engine_with_context(256);
    let chat = Input::Messages(vec![ChatMessage {
        role: Role::User,
        content: "ace".into(),
    }]);
    for input in [Input::Prompt("ace".into()), chat] {
        let counted = engine.count_tokens(&input).unwrap();
        let info = engine
            .begin(GenerationRequest {
                input: input.clone(),
                max_tokens: 2,
            })
            .unwrap();
        assert_eq!(info.prompt_tokens, counted);
        engine.prefill().unwrap();
        assert_eq!(engine.count_tokens(&input).unwrap(), counted);
        assert_eq!(engine.next().unwrap().usage().generated_tokens, 1);
        engine.reset().unwrap();
    }
    // Longer than the context: counted, not rejected.
    let long = Input::Prompt("a".repeat(300));
    assert_eq!(engine.count_tokens(&long).unwrap(), 300);
    assert!(matches!(
        engine.count_tokens(&Input::Messages(Vec::new())),
        Err(EngineError::EmptyInput)
    ));
}

#[test]
fn an_abandoned_prefill_does_not_leak_into_the_next_request() {
    let mut engine = engine_with_context(1024);
    engine
        .begin(GenerationRequest::prompt("ace".repeat(300), 8))
        .unwrap();
    assert!(!engine.prefill_step().unwrap().ready);
    engine.reset().unwrap();
    // The abandoned prefix must not leak into the next request.
    engine.begin(GenerationRequest::prompt("ace", 4)).unwrap();
    engine.prefill().unwrap();
    let after: Vec<_> = (0..4).map(|_| engine.next().unwrap().token_id()).collect();
    let mut fresh = engine_with_context(1024);
    fresh.begin(GenerationRequest::prompt("ace", 4)).unwrap();
    fresh.prefill().unwrap();
    let expected: Vec<_> = (0..4).map(|_| fresh.next().unwrap().token_id()).collect();
    assert_eq!(after, expected);
}
