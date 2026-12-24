//! Prefill and decode tokens/s of the native engine at one thread count.
//!
//! ```text
//! cargo run --release -p flarellm-native --example decode_bench -- \
//!     model.gguf tokenizer.json [threads] [max_tokens] [repeats]
//! ```
//!
//! `cores` is CPU time over wall time while decoding, so about 1.0 means the
//! work ran on a single core whatever the thread count. `hash` covers the
//! generated token ids: it must not change between builds or thread counts.
//! To measure on a Mac what a generic ARM64 iOS build runs, build with
//! `RUSTFLAGS="-C target-cpu=apple-a7"`.
use flare_native::{GenerationRequest, LoadOptions, NativeEngine};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    num::NonZeroUsize,
    time::Instant,
};

const PROMPT: &str = "The capital of France is Paris. The capital of Germany is Berlin. \
    The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is \
    Lisbon. The capital of Austria is Vienna. The capital of Greece is Athens. Write a long \
    story about a traveller who visits each of these cities by train, one after another:";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: decode_bench <model.gguf> <tokenizer.json> [threads] [max_tokens] [repeats]"
        );
        std::process::exit(2);
    }
    let number = |i: usize, default: usize| args.get(i).map_or(Ok(default), |s| s.parse());
    let threads = NonZeroUsize::new(number(3, 0)?);
    let max_tokens = number(4, 48)?.max(2);
    let repeats = number(5, 3)?.max(1);
    let options = LoadOptions {
        context: flare_native::DEFAULT_CONTEXT,
        threads,
    };
    let mut engine = NativeEngine::load(&args[1], &args[2], options)?;
    let mut runs = Vec::new();
    let mut hash = 0;
    for _ in 0..repeats {
        engine.reset()?;
        let prompt_tokens = engine
            .begin(GenerationRequest::prompt(PROMPT, max_tokens))?
            .prompt_tokens;
        let start = Instant::now();
        engine.prefill()?;
        let prefill = prompt_tokens as f64 / start.elapsed().as_secs_f64();
        let mut ids: Vec<u32> = engine.next()?.token_id().into_iter().collect();
        let (start, cpu) = (Instant::now(), cpu_seconds());
        let mut steps = 0;
        loop {
            let step = engine.next()?;
            steps += 1;
            ids.extend(step.token_id());
            if step.is_done() {
                break;
            }
        }
        let wall = start.elapsed().as_secs_f64();
        let cores = (cpu_seconds() - cpu) / wall;
        runs.push((steps as f64 / wall, prefill, cores));
        let mut hasher = DefaultHasher::new();
        ids.hash(&mut hasher);
        hash = hasher.finish();
    }
    // The fastest run is the one least disturbed by other processes.
    runs.sort_by(|a, b| b.0.total_cmp(&a.0));
    let (decode, _, cores) = runs[0];
    let prefill = runs.iter().map(|r| r.1).fold(0.0, f64::max);
    let median = runs[runs.len() / 2].0;
    println!(
        "threads {:>7}  prefill {prefill:7.1} tok/s  decode {decode:6.1} tok/s (median {median:.1})  cores {cores:4.2}  hash {hash:016x}",
        threads.map_or("default".into(), |n| n.to_string())
    );
    Ok(())
}

fn cpu_seconds() -> f64 {
    // SAFETY: getrusage only writes the provided, fully sized struct.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        usage
    };
    let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    seconds(usage.ru_utime) + seconds(usage.ru_stime)
}
