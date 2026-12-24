//! The native engine on 4-bit / 6-bit Qwen3 files.
//!
//! Always runs: a synthetic Q4_K / Q6_K / Q4_0 model loads through the public
//! API (memory-mapped) and generates deterministically.
//!
//! Ignored (real models; see `real_model_greedy_text_matches_llama_cpp`):
//!
//! ```text
//! QWEN3_Q4_GGUF=/path/Qwen3-1.7B-Q4_K_M.gguf QWEN3_TOKENIZER=/path/tokenizer.json \
//!     cargo test --release -p flarellm-native --test q4 -- --ignored --nocapture
//! ```
use flare_native::{GenerationRequest, Input, LoadOptions, NativeEngine, Step, MAX_CONTEXT};
use std::{num::NonZeroUsize, path::PathBuf};

#[path = "../../flare-loader/tests/support/q4_qwen3.rs"]
mod q4_qwen3;

fn tokenizer() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../apple/Tests/FlareKitTests/Fixtures/tokenizer.json")
}

fn write_model() -> PathBuf {
    let path = std::env::temp_dir().join(format!("flare-q4-{}.gguf", std::process::id()));
    std::fs::write(&path, q4_qwen3::model()).unwrap();
    path
}

fn generate(engine: &mut NativeEngine, prompt: &str, max_tokens: usize) -> (Vec<u32>, String) {
    engine
        .begin(GenerationRequest::prompt(prompt, max_tokens))
        .unwrap();
    while !engine.prefill().unwrap().ready {}
    let (mut ids, mut text) = (Vec::new(), String::new());
    loop {
        let step = engine.next().unwrap();
        ids.extend(step.token_id());
        text.push_str(step.text());
        if let Step::Done { .. } = step {
            break;
        }
    }
    engine.reset().unwrap();
    (ids, text)
}

#[test]
fn synthetic_q4_k_q6_k_q4_0_model_loads_and_generates_deterministically() {
    let path = write_model();
    let load = |threads| {
        NativeEngine::load(
            &path,
            tokenizer(),
            LoadOptions {
                context: 64,
                threads: NonZeroUsize::new(threads),
            },
        )
        .unwrap()
    };
    let mut engine = load(1);
    let (ids, _) = generate(&mut engine, "a b c", 12);
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|&id| (id as usize) < q4_qwen3::VOCAB));
    // Same output after reset and with another thread count.
    assert_eq!(generate(&mut engine, "a b c", 12).0, ids);
    assert_eq!(generate(&mut load(3), "a b c", 12).0, ids);
    drop(engine);
    let _ = std::fs::remove_file(path);
}

/// Greedy continuations from llama.cpp (Homebrew ggml 0.9.11, `llama-simple
/// -ngl 0 -n 32`, CPU) of `PROMPT`, keyed by the pinned file's byte size:
/// unsloth/Qwen3-0.6B-GGUF@50968a44 Q4_0 and Q4_K_M,
/// unsloth/Qwen3-1.7B-GGUF@d7f544ee Q4_K_M, and the official
/// Qwen/Qwen3-0.6B-GGUF@23749fef Q8_0 for comparison.
const LLAMA_CPP_GREEDY: &[(u64, &str)] = &[
    (
        382_156_480,
        " Berlin. The capital of Italy is Rome. The capital of Japan is Tokyo. The capital of India is New Delhi. The capital of China is Beijing. The",
    ),
    (
        396_705_472,
        " Berlin. The capital of Italy is Rome. The capital of Japan is Tokyo. The capital of Spain is Madrid. The capital of China is Shanghai. The capital",
    ),
    (
        1_107_409_472,
        " Berlin. The capital of Italy is Rome. The capital of Japan is Tokyo. The capital of Korea is Seoul. The capital of Mexico is Mexico City. The",
    ),
    (
        639_446_688,
        " Berlin. The capital of Italy is Rome. The capital of Japan is Tokyo. The capital of China is Beijing. The capital of India is New Delhi. The",
    ),
];

const PROMPT: &str = "The capital of France is Paris. The capital of Germany is";

/// Different int8 kernels and KV precision (f32 here, f16 in llama.cpp) may
/// flip a later near-tie, so require the first `MIN_WORDS` words to agree.
/// On the pinned files Flare matched all 32 tokens for Q4_0, Q8_0 and
/// 1.7B Q4_K_M, and 21 words for 0.6B Q4_K_M.
const MIN_WORDS: usize = 16;

#[test]
#[ignore = "requires a real Qwen3 GGUF; set QWEN3_Q4_GGUF and QWEN3_TOKENIZER"]
fn real_model_greedy_text_matches_llama_cpp() {
    let model = std::env::var("QWEN3_Q4_GGUF").expect("QWEN3_Q4_GGUF");
    let tokenizer = std::env::var("QWEN3_TOKENIZER").expect("QWEN3_TOKENIZER");
    let size = std::fs::metadata(&model).unwrap().len();
    let expected = LLAMA_CPP_GREEDY
        .iter()
        .find(|(bytes, _)| *bytes == size)
        .unwrap_or_else(|| panic!("no llama.cpp reference for a {size}-byte file"))
        .1;
    let mut engine =
        NativeEngine::load(&model, &tokenizer, LoadOptions::with_context(256)).unwrap();
    let started = std::time::Instant::now();
    let (ids, text) = generate(&mut engine, PROMPT, 32);
    let secs = started.elapsed().as_secs_f64();
    eprintln!(
        "{} tokens in {secs:.2}s ({:.1} tok/s incl. prefill): {text:?}",
        ids.len(),
        ids.len() as f64 / secs
    );
    let agreed = text
        .split_whitespace()
        .zip(expected.split_whitespace())
        .take_while(|(a, b)| a == b)
        .count();
    assert!(
        agreed >= MIN_WORDS,
        "only {agreed} words match llama.cpp:\n  flare: {text:?}\n  llama: {expected:?}"
    );
}

/// A prompt of 3,736 tokens whose answer is only stated at the start, so
/// a wrong position or a lost KV entry changes the continuation.
fn long_prompt() -> String {
    let mut text = String::from("The access word is marigold. Remember it.\n");
    for i in 1..=215 {
        text.push_str(&format!("Entry {i}: room {i} holds {} apples.\n", i * 7));
    }
    text + "End of the list. The access word given at the start is"
}

/// llama.cpp continuations of [`long_prompt`], same build and command as
/// [`LLAMA_CPP_GREEDY`], keyed by file size.
const LLAMA_CPP_GREEDY_LONG: &[(u64, &str)] = &[
    (639_446_688, " marigold. The access word is marigold. Remember it.\nNow, the problem is to find the number"),
    (1_107_409_472, " marigold. Now, I need to find the room number where the number of apples is divisible by 7."),
];

#[test]
#[ignore = "requires a real Qwen3 GGUF; set QWEN3_Q4_GGUF and QWEN3_TOKENIZER"]
fn real_model_matches_llama_cpp_near_the_4096_token_limit() {
    let model = std::env::var("QWEN3_Q4_GGUF").expect("QWEN3_Q4_GGUF");
    let tokenizer = std::env::var("QWEN3_TOKENIZER").expect("QWEN3_TOKENIZER");
    let size = std::fs::metadata(&model).unwrap().len();
    let mut engine =
        NativeEngine::load(&model, &tokenizer, LoadOptions::with_context(MAX_CONTEXT)).unwrap();
    let tokens = engine.count_tokens(&Input::Prompt(long_prompt())).unwrap();
    let started = std::time::Instant::now();
    let (_, text) = generate(&mut engine, &long_prompt(), 24);
    eprintln!("{tokens} prompt tokens, {:?}: {text:?}", started.elapsed());
    let expected = LLAMA_CPP_GREEDY_LONG
        .iter()
        .find(|(bytes, _)| *bytes == size)
        .unwrap_or_else(|| panic!("no llama.cpp reference for a {size}-byte file"))
        .1;
    assert_eq!(tokens, 3_736);
    assert_eq!(text, expected);
}
