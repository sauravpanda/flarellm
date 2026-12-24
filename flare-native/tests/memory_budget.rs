//! Peak-memory budget for a real model. Its own test binary, so the process
//! high-water mark belongs to this test alone.
//!
//! ```text
//! QWEN3_GGUF=/path/Qwen3-0.6B-Q8_0.gguf QWEN3_TOKENIZER=/path/tokenizer.json \
//!     cargo test --release -p flarellm-native --test memory_budget -- --ignored
//! ```
use flare_native::{GenerationRequest, LoadOptions, NativeEngine, DEFAULT_CONTEXT};

/// Greedy ids from the implementation before memory mapping (copied f32
/// embedding and output), for the prompt below. The zero-copy engine must
/// reproduce them exactly.
const BASELINE_IDS: [u32; 32] = [
    19846, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 6323, 374, 26194, 13, 576,
    6722, 315, 5616, 374, 26549, 13, 576, 6722, 315, 6747, 374, 1532, 21996, 13, 576,
];

#[test]
#[ignore = "requires the pinned public 639 MB Qwen3-0.6B Q8_0 model; set QWEN3_GGUF and QWEN3_TOKENIZER"]
fn qwen3_0_6b_peak_rss_stays_within_1_3x_file_size() {
    let model = std::env::var("QWEN3_GGUF").expect("QWEN3_GGUF");
    let tokenizer = std::env::var("QWEN3_TOKENIZER").expect("QWEN3_TOKENIZER");
    let file = std::fs::metadata(&model).unwrap().len() as f64;

    let mut engine = NativeEngine::load(
        &model,
        &tokenizer,
        LoadOptions::with_context(DEFAULT_CONTEXT),
    )
    .unwrap();
    let after_load = peak_rss_bytes();
    engine
        .begin(GenerationRequest::prompt(
            "The capital of France is Paris. The capital of Germany is",
            BASELINE_IDS.len(),
        ))
        .unwrap();
    while !engine.prefill().unwrap().ready {}
    let mut ids = Vec::new();
    loop {
        let step = engine.next().unwrap();
        ids.extend(step.token_id());
        if step.is_done() {
            break;
        }
    }
    let after_generation = peak_rss_bytes();
    eprintln!(
        "file {:.1} MB, peak RSS after load {:.1} MB, after generation {:.1} MB ({:.2}x)",
        file / 1048576.0,
        after_load / 1048576.0,
        after_generation / 1048576.0,
        after_generation / file
    );
    assert_eq!(ids, BASELINE_IDS);
    assert!(
        after_generation <= 1.3 * file,
        "peak RSS {after_generation} exceeds 1.3x the {file}-byte model"
    );
}

fn peak_rss_bytes() -> f64 {
    // SAFETY: getrusage only writes the provided, fully sized struct.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
        usage
    };
    // ru_maxrss is bytes on Apple platforms and KiB on Linux.
    if cfg!(target_vendor = "apple") {
        usage.ru_maxrss as f64
    } else {
        usage.ru_maxrss as f64 * 1024.0
    }
}
