//! Repeatable peak-memory measurement for the native engine.
//!
//! Loads a GGUF through [`NativeEngine`], runs a short greedy generation and
//! prints peak RSS after load and after generation, plus decode tokens/sec.
//!
//! ```text
//! cargo run --release -p flarellm-native --example peak_rss -- \
//!     model.gguf tokenizer.json [max_tokens] [threads] [context]
//! ```
//!
//! With an explicit `context` the prompt is padded to fill it, which shows the
//! memory cost of a conversation of that length.
//!
//! Peak RSS comes from `getrusage(RUSAGE_SELF).ru_maxrss` (a high-water mark,
//! so "after generation" includes load). On Apple platforms it also prints the
//! current physical footprint, the figure iOS uses for its memory limit; clean
//! memory-mapped file pages do not count toward it.
use flare_native::{GenerationRequest, Input, LoadOptions, NativeEngine};
use std::{num::NonZeroUsize, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: peak_rss <model.gguf> <tokenizer.json> [max_tokens] [threads] [context]");
        std::process::exit(2);
    }
    let max_tokens: usize = args.get(3).map_or(Ok(32), |s| s.parse())?;
    let threads = args
        .get(4)
        .map(|s| s.parse::<usize>())
        .transpose()?
        .and_then(NonZeroUsize::new);
    let context: Option<usize> = args.get(5).map(|s| s.parse()).transpose()?;
    let file_mb = std::fs::metadata(&args[1])?.len() as f64 / MB;
    println!("model file:        {file_mb:8.1} MB");
    println!("baseline peak RSS: {:8.1} MB", peak_rss_mb());

    let start = Instant::now();
    let mut engine = NativeEngine::load(
        &args[1],
        &args[2],
        LoadOptions {
            context: context.unwrap_or(flare_native::DEFAULT_CONTEXT),
            threads,
        },
    )?;
    let load_s = start.elapsed().as_secs_f64();
    let load_peak = peak_rss_mb();
    println!(
        "after load:        {load_peak:8.1} MB peak RSS ({:.2}x file), {} footprint, {load_s:.2} s",
        load_peak / file_mb,
        footprint()
    );

    const PROMPT: &str = "The capital of France is Paris. The capital of Germany is";
    let mut prompt = PROMPT.to_string();
    if let Some(context) = context {
        // Each " a" is one token; the count below reports the real length.
        let used = engine.count_tokens(&Input::Prompt(prompt.clone()))? + max_tokens;
        prompt.insert_str(0, &"a ".repeat(context.saturating_sub(used + 1)));
    }
    let info = engine.begin(GenerationRequest::prompt(prompt, max_tokens))?;
    println!("prompt tokens:     {:8}", info.prompt_tokens);
    let prefill_start = Instant::now();
    engine.prefill()?;
    println!(
        "prefill:           {:8.1} tok/s",
        info.prompt_tokens as f64 / prefill_start.elapsed().as_secs_f64()
    );
    println!(
        "after prefill:     {:8.1} MB peak RSS, {} footprint",
        peak_rss_mb(),
        footprint()
    );
    let (mut ids, mut text) = (Vec::new(), String::new());
    let mut first = None;
    let decode_start = loop {
        let step = engine.next()?;
        text.push_str(step.text());
        ids.extend(step.token_id());
        if first.is_none() {
            first = Some(Instant::now());
        }
        if step.is_done() {
            break first.unwrap_or_else(Instant::now);
        }
    };
    let decoded = ids.len().saturating_sub(1);
    let decode_s = decode_start.elapsed().as_secs_f64();
    let gen_peak = peak_rss_mb();
    println!(
        "after generation:  {gen_peak:8.1} MB peak RSS ({:.2}x file), {} footprint",
        gen_peak / file_mb,
        footprint()
    );
    println!(
        "decode:            {:8.1} tok/s ({decoded} tokens after the first)",
        decoded as f64 / decode_s.max(1e-9)
    );
    println!("token ids:         {ids:?}");
    println!("text:              {text:?}");
    Ok(())
}

const MB: f64 = 1024.0 * 1024.0;

fn peak_rss_mb() -> f64 {
    // SAFETY: getrusage only writes the provided, fully sized struct.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        usage
    };
    // ru_maxrss is bytes on Apple platforms and KiB on Linux.
    let bytes = if cfg!(target_vendor = "apple") {
        usage.ru_maxrss as f64
    } else {
        usage.ru_maxrss as f64 * 1024.0
    };
    bytes / MB
}

#[cfg(target_vendor = "apple")]
fn footprint() -> String {
    // SAFETY: proc_pid_rusage writes one rusage_info_v2 into the buffer.
    let info = unsafe {
        let mut info: libc::rusage_info_v2 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V2,
            (&mut info as *mut libc::rusage_info_v2).cast(),
        );
        if rc != 0 {
            return "n/a".into();
        }
        info
    };
    format!("{:.1} MB", info.ri_phys_footprint as f64 / MB)
}

#[cfg(not(target_vendor = "apple"))]
fn footprint() -> String {
    "n/a".into()
}
