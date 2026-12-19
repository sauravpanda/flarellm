//! Drives the public Rust API the way an in-process host (e.g. a Tauri
//! runtime adapter) would, against the tiny Qwen3 fixture shared with FlareKit.
use flare_native::{
    ChatMessage, EngineError, FinishReason, GenerationRequest, LoadOptions, NativeEngine, Role,
    Step,
};
use std::{
    num::NonZeroUsize,
    ops::ControlFlow,
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc, Mutex},
    thread,
};

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../apple/Tests/FlareKitTests/Fixtures")
}

fn expected_ids() -> Vec<u32> {
    let expected: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(fixtures().join("expected.json")).unwrap())
            .unwrap();
    expected["ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|id| id.as_u64().unwrap() as u32)
        .collect()
}

fn load(threads: Option<usize>) -> NativeEngine {
    let options = LoadOptions {
        context: 64,
        threads: threads.and_then(NonZeroUsize::new),
    };
    NativeEngine::load(
        fixtures().join("tiny.gguf"),
        fixtures().join("tokenizer.json"),
        options,
    )
    .unwrap()
}

/// begin → prefill → next… → reset, twice, with identical greedy output.
fn run(engine: &mut NativeEngine, max_tokens: usize) -> (Vec<u32>, String) {
    let begin = engine
        .begin(GenerationRequest::prompt("ace", max_tokens))
        .unwrap();
    assert_eq!(begin.prompt_tokens, 3);
    assert!(engine.is_generating());
    let progress = engine.prefill().unwrap();
    assert!(progress.ready);
    assert_eq!(progress.processed_tokens, 3);
    let (mut ids, mut text) = (Vec::new(), String::new());
    loop {
        let step = engine.next().unwrap();
        text.push_str(step.text());
        ids.extend(step.token_id());
        assert_eq!(step.usage().generated_tokens, ids.len());
        if let Step::Done { reason, usage, .. } = step {
            assert_eq!(reason, FinishReason::Length);
            assert_eq!(usage.prompt_tokens, 3);
            assert!(usage.first_token_ms.is_some());
            break;
        }
    }
    assert!(!engine.is_generating());
    assert!(matches!(engine.next(), Err(EngineError::NotReady)));
    engine.reset().unwrap();
    (ids, text)
}

#[test]
fn load_begin_prefill_next_reset_matches_oracle() {
    let mut engine = load(None);
    assert_eq!(engine.context(), 64);
    let first = run(&mut engine, 16);
    assert_eq!(first.0, expected_ids()[..16]);
    assert!(!first.1.is_empty());
    assert_eq!(
        run(&mut engine, 16),
        first,
        "reset must keep weights and clear state"
    );
}

#[test]
fn explicit_thread_count_gives_identical_output() {
    let mut single = load(Some(1));
    let mut double = load(Some(2));
    assert_eq!(run(&mut single, 8), run(&mut double, 8));
}

#[test]
fn shared_engine_runs_on_another_thread() {
    let engine = Arc::new(Mutex::new(load(None)));
    let worker = Arc::clone(&engine);
    let ids = thread::spawn(move || run(&mut worker.lock().unwrap(), 4).0)
        .join()
        .unwrap();
    assert_eq!(ids, expected_ids()[..4]);
    // Still usable from the original thread.
    run(&mut engine.lock().unwrap(), 2);
}

#[test]
fn generate_streams_and_cancels_between_tokens() {
    let mut engine = load(None);
    let never = AtomicBool::new(false);
    let mut streamed = String::new();
    let done = engine
        .generate(GenerationRequest::prompt("ace", 6), &never, |text| {
            streamed.push_str(text);
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(done.reason, FinishReason::Length);
    assert_eq!(done.usage.generated_tokens, 6);
    assert_eq!(streamed, run(&mut engine, 6).1);

    // Pre-set flag: nothing is decoded and the engine is left idle.
    let cancelled = AtomicBool::new(true);
    let done = engine
        .generate(GenerationRequest::prompt("ace", 6), &cancelled, |_| {
            panic!("no text after cancellation")
        })
        .unwrap();
    assert_eq!(done.reason, FinishReason::Cancelled);
    assert_eq!(done.usage.generated_tokens, 0);
    assert!(!engine.is_generating());

    // Callback break after the first chunk stops early and resets.
    let mut chunks = 0;
    let done = engine
        .generate(GenerationRequest::prompt("ace", 16), &never, |_| {
            chunks += 1;
            ControlFlow::Break(())
        })
        .unwrap();
    assert_eq!(done.reason, FinishReason::Cancelled);
    assert_eq!(chunks, 1);
    assert!(done.usage.generated_tokens < 16);
    assert!(!engine.is_generating());
    run(&mut engine, 2);
}

#[test]
fn typed_errors() {
    let tiny = fixtures().join("tiny.gguf");
    let tokenizer = fixtures().join("tokenizer.json");
    assert!(matches!(
        NativeEngine::load(&tiny, &tokenizer, LoadOptions::with_context(8)),
        Err(EngineError::InvalidContext)
    ));
    assert!(matches!(
        NativeEngine::load(
            fixtures().join("missing.gguf"),
            &tokenizer,
            LoadOptions::with_context(64)
        ),
        Err(EngineError::Io(_))
    ));
    let mut engine = load(None);
    assert!(matches!(engine.prefill(), Err(EngineError::NotStarted)));
    assert!(matches!(
        engine.begin(GenerationRequest::messages(Vec::new(), 4)),
        Err(EngineError::EmptyInput)
    ));
    assert!(matches!(
        engine.begin(GenerationRequest::prompt("ace", 64)),
        Err(EngineError::ContextOverflow)
    ));
    engine
        .begin(GenerationRequest::messages(
            vec![ChatMessage {
                role: Role::User,
                content: "ace".into(),
            }],
            1,
        ))
        .map(|_| ())
        .or_else(|e| match e {
            // The tiny fixture vocabulary may not cover chat-template markup.
            EngineError::TokenOutOfVocabulary | EngineError::ContextOverflow => Ok(()),
            other => Err(other),
        })
        .unwrap();
    engine.reset().unwrap();
    engine.begin(GenerationRequest::prompt("ace", 2)).unwrap();
    assert!(matches!(
        engine.begin(GenerationRequest::prompt("ace", 2)),
        Err(EngineError::Busy)
    ));
}
