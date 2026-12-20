//! `flare-bench`: a `llama-bench`-style throughput harness for Flare.
//!
//! Measures prompt processing (`ppN`: N prompt tokens prefilled into an empty
//! KV cache) and token generation (`tgN`: N tokens decoded one at a time from
//! an empty KV cache, full logits per token) on a GGUF file, the same two
//! tests `llama-bench` reports, so the numbers line up column for column.
//!
//! ```text
//! cargo run -p flarellm-server --example flare_bench --release -- \
//!     -m models/smollm2-135m-instruct-q8_0.gguf -p 512 -n 128 -t 8 -r 5
//! ```
//!
//! Flags (defaults in brackets):
//!   -m, --model PATH      GGUF file; repeat or comma-separate for several
//!                         [models/smollm2-135m-instruct-q8_0.gguf]
//!   -p, --n-prompt LIST   prompt sizes, comma-separated; 0 skips pp [512]
//!   -n, --n-gen LIST      generation lengths, comma-separated; 0 skips tg [128]
//!   -t, --threads N       worker threads (rayon + Accelerate) [physical perf cores]
//!   -r, --repetitions N   measured runs per test [5]
//!   -w, --warmup N        unmeasured runs per test before measuring [1]
//!       --gpu             use the wgpu backend (Metal/Vulkan/DX12)
//!       --greedy          decode with the fused-argmax path instead of full logits
//!       --profile         after measuring, run one profiled pp and tg and print
//!                         per-op time per token (matvec/attention/logits/GPU)
//!       --chunked         also measure every ppN as `ppN-chunked`: the browser
//!                         SDK's cooperative prefill (adaptive chunks sized to
//!                         ~100 ms, see flare-web/js/worker.ts), so the TTFT
//!                         cost of cancellable prefill is measured
//!   -o, --output PATH     JSON output [benchmarks/native/<date>-<host>.json]
//!       --host NAME       label used in the default output name [CPU model slug]
//!       --no-write        print JSON to stdout instead of writing a file
//!       --note TEXT       free-form note stored with the result
//!
//! The JSON's `conditions` block records the 1/5/15-minute load averages and
//! CPU idle share at start and end. When the machine was busy (1-minute load
//! above a quarter of the logical CPUs, or under 80% idle) the result is
//! marked `"provisional": true` with a caveat: such numbers are fine for
//! interleaved A/B ratios but must not become a baseline.
//!
//! Reported per test: median and p90 wall time over the measured runs, and the
//! matching tok/s (`p90_tok_s` is the throughput of the p90-slowest run, i.e.
//! the slow tail). `tg` tests also report inter-token latency percentiles.
//!
//! Tokens are a fixed pseudo-random sequence (seeded), so every run and every
//! commit processes identical inputs.
//!
//! Memory: each model's results carry `peak_rss_bytes`, the process's resident
//! high-water mark (`getrusage` `ru_maxrss`) after that model's tests, and on
//! Apple platforms `phys_footprint_bytes` at the same point. The mark never
//! goes down, so it is per model only for the first model of a run: measure
//! memory with one `-m` per invocation.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use std::time::Instant;

use flare_core::model::{DecodeProfile, Model, PrefillProfile};
use flare_gpu::WebGpuBackend;
use flare_loader::gguf::GgufFile;
use flare_loader::weights::load_model_weights_with_raw;
use serde_json::{json, Value};

const DEFAULT_MODEL: &str = "models/smollm2-135m-instruct-q8_0.gguf";
const TOKEN_SEED: u64 = 0x5eed_f1a2e;

struct Args {
    models: Vec<String>,
    n_prompt: Vec<usize>,
    n_gen: Vec<usize>,
    threads: usize,
    reps: usize,
    warmup: usize,
    gpu: bool,
    greedy: bool,
    profile: bool,
    chunked: bool,
    output: Option<String>,
    host: Option<String>,
    no_write: bool,
    note: Option<String>,
}

fn usage_exit(msg: &str) -> ! {
    eprintln!("flare-bench: {msg}");
    eprintln!("see the header of flare-server/examples/flare_bench.rs for flags");
    std::process::exit(2);
}

fn parse_list(v: &str) -> Vec<usize> {
    v.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| usage_exit(&format!("not a number: {s}")))
        })
        .collect()
}

fn parse_args() -> Args {
    let mut a = Args {
        models: Vec::new(),
        n_prompt: vec![512],
        n_gen: vec![128],
        threads: default_threads(),
        reps: 5,
        warmup: 1,
        gpu: false,
        greedy: false,
        profile: false,
        chunked: false,
        output: None,
        host: None,
        no_write: false,
        note: None,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let mut val = || {
            i += 1;
            argv.get(i)
                .cloned()
                .unwrap_or_else(|| usage_exit(&format!("{flag} needs a value")))
        };
        match flag {
            "-m" | "--model" => a
                .models
                .extend(val().split(',').filter(|s| !s.is_empty()).map(String::from)),
            "-p" | "--n-prompt" => a.n_prompt = parse_list(&val()),
            "-n" | "--n-gen" => a.n_gen = parse_list(&val()),
            "-t" | "--threads" => a.threads = parse_list(&val())[0].max(1),
            "-r" | "--repetitions" => a.reps = parse_list(&val())[0].max(1),
            "-w" | "--warmup" => a.warmup = parse_list(&val())[0],
            "-o" | "--output" => a.output = Some(val()),
            "--host" => a.host = Some(val()),
            "--gpu" => a.gpu = true,
            "--greedy" => a.greedy = true,
            "--profile" => a.profile = true,
            "--chunked" => a.chunked = true,
            "--no-write" => a.no_write = true,
            "--note" => a.note = Some(val()),
            "-h" | "--help" => usage_exit("help"),
            other => usage_exit(&format!("unknown flag {other}")),
        }
        i += 1;
    }
    if a.models.is_empty() {
        a.models
            .push(std::env::var("MODEL_PATH").unwrap_or_else(|_| DEFAULT_MODEL.to_string()));
    }
    a.n_prompt.retain(|&n| n > 0);
    a.n_gen.retain(|&n| n > 0);
    a
}

fn main() {
    let args = parse_args();

    // Pin the worker count before anything touches rayon: `Model::new`
    // installs its own global pool only when RAYON_NUM_THREADS is unset.
    // VECLIB_MAXIMUM_THREADS caps Apple Accelerate's internal threads so the
    // f32 matvec path obeys the same budget.
    std::env::set_var("RAYON_NUM_THREADS", args.threads.to_string());
    std::env::set_var("VECLIB_MAXIMUM_THREADS", args.threads.to_string());
    std::env::set_var("OMP_NUM_THREADS", args.threads.to_string());

    let hw = hardware();
    let load_start = load_avg();
    let idle_start = cpu_idle_pct();
    let (commit, dirty) = git_commit();
    let date = run_cmd("date", &["+%Y-%m-%d"]).unwrap_or_else(|| "unknown-date".into());
    let backend = if args.gpu { "wgpu" } else { "cpu" };

    eprintln!(
        "flare-bench | {} | {} threads | backend {} | commit {}{}",
        hw["cpu"].as_str().unwrap_or("?"),
        args.threads,
        backend,
        commit,
        if dirty { " (dirty)" } else { "" }
    );

    let mut results: Vec<Value> = Vec::new();
    let mut profiles: Vec<Value> = Vec::new();
    let mut memory: Vec<Value> = Vec::new();
    for path in &args.models {
        let max_ctx = args
            .n_prompt
            .iter()
            .chain(args.n_gen.iter())
            .copied()
            .max()
            .unwrap_or(1)
            + 8;
        let (mut model, info) = load(path, max_ctx, args.gpu);
        eprintln!(
            "model {} | {} | output head {} | loaded in {:.2}s",
            info["file"].as_str().unwrap_or("?"),
            info["weight_type"].as_str().unwrap_or("?"),
            info["output_head"].as_str().unwrap_or("?"),
            info["load_s"].as_f64().unwrap_or(0.0)
        );
        let vocab = model.config().vocab_size;

        for &n in &args.n_prompt {
            let toks = tokens(n, vocab);
            let r = measure(args.warmup, args.reps, n, || {
                model.reset();
                let t = Instant::now();
                let _ = model.forward_prefill(&toks);
                (t.elapsed().as_secs_f64() * 1e3, Vec::new())
            });
            print_row(&info, &format!("pp{n}"), &r);
            results.push(result_json(&info, &format!("pp{n}"), n, 0, &r));
            if args.chunked {
                let mut chunks = Vec::new();
                let r = measure(args.warmup, args.reps, n, || {
                    model.reset();
                    let t = Instant::now();
                    chunks.push(chunked_prefill(&mut model, &toks));
                    (t.elapsed().as_secs_f64() * 1e3, Vec::new())
                });
                let test = format!("pp{n}-chunked");
                print_row(&info, &test, &r);
                let mut row = result_json(&info, &test, n, 0, &r);
                row["chunks"] = json!(chunks.split_off(args.warmup));
                results.push(row);
            }
        }
        for &n in &args.n_gen {
            let toks = tokens(n, vocab);
            let greedy = args.greedy;
            let r = measure(args.warmup, args.reps, n, || {
                model.reset();
                decode_run(&mut model, &toks, greedy)
            });
            print_row(&info, &format!("tg{n}"), &r);
            results.push(result_json(&info, &format!("tg{n}"), 0, n, &r));
        }

        if args.profile {
            profiles.push(profile(&mut model, &info, &args));
        }
        let (rss, footprint) = (peak_rss_bytes(), phys_footprint_bytes());
        for row in results.iter_mut().filter(|r| r["model"] == info["file"]) {
            row["peak_rss_bytes"] = json!(rss);
            row["phys_footprint_bytes"] = json!(footprint);
        }
        memory.push(json!({
            "model": info["file"],
            "load_s": info["load_s"],
            "peak_rss_bytes": rss,
            "phys_footprint_bytes": footprint,
        }));
    }

    let doc = json!({
        "schema": 1,
        "tool": "flare-bench",
        "date": date,
        "commit": commit,
        "dirty": dirty,
        "hardware": hw,
        "threads": args.threads,
        "backend": backend,
        "decode_logits": if args.greedy { "greedy-argmax" } else { "full" },
        "warmup": args.warmup,
        "repetitions": args.reps,
        "token_seed": TOKEN_SEED,
        "conditions": conditions(load_start, idle_start, args.note.as_deref()),
        "results": results,
        "memory": memory,
        "memory_note": "peak_rss_bytes is the process high-water mark after each model; it is per model only for the first model of a run",
        "profiles": profiles,
    });
    let text = serde_json::to_string_pretty(&doc).unwrap_or_default();
    if args.no_write {
        println!("{text}");
        return;
    }
    let out = args.output.clone().unwrap_or_else(|| {
        let host = args
            .host
            .clone()
            .unwrap_or_else(|| slug(hw["cpu"].as_str().unwrap_or("host")));
        format!("benchmarks/native/{date}-{host}.json")
    });
    if let Some(dir) = Path::new(&out).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    match std::fs::write(&out, text + "\n") {
        Ok(()) => eprintln!("wrote {out}"),
        Err(e) => {
            eprintln!("could not write {out}: {e}");
            std::process::exit(1);
        }
    }
}

// ---------------------------------------------------------------------------
// Model loading
// ---------------------------------------------------------------------------

/// Load the model the way the production paths do: f32 weights plus raw
/// quantized layer weights, plus a raw quantized output head.  When the GGUF
/// has no `output.weight` (tied embeddings, e.g. SmolLM2), the output head is
/// `token_embd.weight`, which is loaded raw as well so logits use the
/// quantized matvec instead of the 4x larger f32 copy.
fn load(path: &str, ctx: usize, gpu: bool) -> (Model, Value) {
    if !Path::new(path).exists() {
        eprintln!("model not found: {path} (see scripts/download_baseline_model.sh)");
        std::process::exit(1);
    }
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let t = Instant::now();
    let mut reader = BufReader::new(File::open(path).expect("open model"));
    let gguf = GgufFile::parse_header(&mut reader).expect("parse GGUF header");
    let mut config = gguf.to_model_config().expect("model config");
    // The KV cache is sized from max_seq_len; GGUF context lengths (32K+)
    // would allocate gigabytes the bench never touches.
    config.max_seq_len = config.max_seq_len.min(ctx.max(16));
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).expect("load weights");
    let params = config.estimate_param_count();
    let arch = format!("{:?}", config.architecture);
    let mut model = Model::new(config, weights);

    let raw_layers = raw.is_some();
    if let Some(raw) = raw {
        model.set_raw_weights(raw);
    }
    let mut output_head = "f32".to_string();
    if raw_layers {
        let tied = gguf
            .tensors
            .iter()
            .all(|t| t.name != "output.weight" && t.name != "lm_head.weight");
        let candidates: &[&str] = if tied {
            &["token_embd.weight"]
        } else {
            &["output.weight", "lm_head.weight"]
        };
        for name in candidates {
            if let Ok(Some(rw)) = gguf.read_raw_weight(&mut reader, name) {
                let fmt = format!("{:?}", rw.format);
                model.set_raw_output_weight(rw);
                if model.has_raw_output_weight() {
                    output_head = if tied {
                        format!("{fmt} (tied token_embd)")
                    } else {
                        fmt
                    };
                } else {
                    output_head = format!("f32 (raw {fmt} refused by model)");
                }
                break;
            }
        }
    }
    model.build_fused_f32_weights();

    let mut gpu_label = Value::Null;
    if gpu {
        match pollster::block_on(WebGpuBackend::new()) {
            Ok(b) => {
                model.set_backend(Box::new(b));
                model.upload_weights_to_gpu();
                gpu_label = json!({
                    "resident_weights": model.backend().has_gpu_weights(),
                });
            }
            Err(e) => {
                eprintln!("GPU init failed ({e}); refusing to report CPU numbers as GPU");
                std::process::exit(1);
            }
        }
    }
    model.warmup();
    let load_s = t.elapsed().as_secs_f64();

    let weight_type = gguf
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_q.weight")
        .map(|t| format!("{:?}", t.dtype))
        .unwrap_or_else(|| "?".into());
    let file = Path::new(path)
        .file_name()
        .map(|f| f.to_string_lossy().into_owned())
        .unwrap_or_default();
    let info = json!({
        "file": file,
        "size_bytes": size,
        "params": params,
        "architecture": arch,
        "weight_type": weight_type,
        "raw_layer_weights": raw_layers,
        "output_head": output_head,
        "context": model.config().max_seq_len,
        "gpu": gpu_label,
        "load_s": load_s,
    });
    (model, info)
}

// ---------------------------------------------------------------------------
// Measurement
// ---------------------------------------------------------------------------

/// One decode run: `toks.len()` single-token forwards from an empty cache.
/// Returns total ms and per-token ms.
fn decode_run(model: &mut Model, toks: &[u32], greedy: bool) -> (f64, Vec<f64>) {
    let mut per_tok = Vec::with_capacity(toks.len());
    let start = Instant::now();
    for (pos, &tok) in toks.iter().enumerate() {
        let t = Instant::now();
        if greedy {
            std::hint::black_box(model.forward_greedy(tok, pos));
        } else {
            std::hint::black_box(model.forward(tok, pos));
        }
        per_tok.push(t.elapsed().as_secs_f64() * 1e3);
    }
    (start.elapsed().as_secs_f64() * 1e3, per_tok)
}

/// The browser SDK's cooperative prefill: the first chunk prefills into an
/// empty cache, later ones extend it, and each chunk is resized so it takes
/// about `SLICE_MS` (worker.ts PREFILL_SLICE_MS), clamped to 4..=512 tokens.
/// Returns the number of chunks.
fn chunked_prefill(model: &mut Model, toks: &[u32]) -> usize {
    const SLICE_MS: f64 = 100.0;
    let (mut chunk, mut cursor, mut chunks) = (16usize, 0usize, 0usize);
    while cursor < toks.len() {
        let end = (cursor + chunk).min(toks.len());
        let t = Instant::now();
        if cursor == 0 {
            std::hint::black_box(model.forward_prefill(&toks[..end]));
        } else if let Err(e) = model.forward_prefill_chunk(&toks[cursor..end]) {
            eprintln!("chunked prefill failed: {e}");
            std::process::exit(1);
        }
        let elapsed = (t.elapsed().as_secs_f64() * 1e3).max(1.0);
        chunks += 1;
        cursor = end;
        chunk = ((chunk as f64 * SLICE_MS / elapsed).round() as usize).clamp(4, 512);
    }
    chunks
}

/// Resident-set high-water mark of this process, in bytes.
#[cfg(unix)]
fn peak_rss_bytes() -> Option<u64> {
    // SAFETY: getrusage only writes the provided, fully sized struct.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return None;
        }
        usage
    };
    let max = u64::try_from(usage.ru_maxrss).ok()?;
    // ru_maxrss is bytes on Apple platforms and KiB elsewhere.
    Some(if cfg!(target_vendor = "apple") {
        max
    } else {
        max * 1024
    })
}

#[cfg(not(unix))]
fn peak_rss_bytes() -> Option<u64> {
    None
}

/// Apple's physical footprint (what Activity Monitor and jetsam count).
#[cfg(target_vendor = "apple")]
fn phys_footprint_bytes() -> Option<u64> {
    // SAFETY: proc_pid_rusage writes one rusage_info_v2 into the buffer.
    let info = unsafe {
        let mut info: libc::rusage_info_v2 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V2,
            (&mut info as *mut libc::rusage_info_v2).cast(),
        );
        if rc != 0 {
            return None;
        }
        info
    };
    Some(info.ri_phys_footprint)
}

#[cfg(not(target_vendor = "apple"))]
fn phys_footprint_bytes() -> Option<u64> {
    None
}

struct Measured {
    n_tokens: usize,
    run_ms: Vec<f64>,
    token_ms: Vec<f64>,
}

fn measure(
    warmup: usize,
    reps: usize,
    n_tokens: usize,
    mut run: impl FnMut() -> (f64, Vec<f64>),
) -> Measured {
    for _ in 0..warmup {
        run();
    }
    let mut run_ms = Vec::with_capacity(reps);
    let mut token_ms = Vec::new();
    for _ in 0..reps {
        let (ms, toks) = run();
        run_ms.push(ms);
        token_ms.extend(toks);
    }
    Measured {
        n_tokens,
        run_ms,
        token_ms,
    }
}

/// Nearest-rank percentile of an unsorted sample.
fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let rank = ((p / 100.0) * s.len() as f64).ceil() as usize;
    s[rank.clamp(1, s.len()) - 1]
}

fn mean_std(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    (mean, var.sqrt())
}

fn result_json(info: &Value, test: &str, n_prompt: usize, n_gen: usize, m: &Measured) -> Value {
    let n = m.n_tokens as f64;
    let tok_s: Vec<f64> = m.run_ms.iter().map(|ms| n / (ms / 1e3)).collect();
    let (mean, std) = mean_std(&tok_s);
    let median_ms = percentile(&m.run_ms, 50.0);
    let p90_ms = percentile(&m.run_ms, 90.0);
    let mut r = json!({
        "model": info["file"],
        "weight_type": info["weight_type"],
        "output_head": info["output_head"],
        "test": test,
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "runs_ms": m.run_ms,
        "median_ms": median_ms,
        "p90_ms": p90_ms,
        "median_tok_s": n / (median_ms / 1e3),
        "p90_tok_s": n / (p90_ms / 1e3),
        "mean_tok_s": mean,
        "stddev_tok_s": std,
    });
    if !m.token_ms.is_empty() {
        r["itl_ms"] = json!({
            "p50": percentile(&m.token_ms, 50.0),
            "p90": percentile(&m.token_ms, 90.0),
            "p99": percentile(&m.token_ms, 99.0),
        });
    }
    r
}

fn print_row(info: &Value, test: &str, m: &Measured) {
    let n = m.n_tokens as f64;
    let med = percentile(&m.run_ms, 50.0);
    let p90 = percentile(&m.run_ms, 90.0);
    eprintln!(
        "| {:<36} | {:>7} | {:>9.1} tok/s median | {:>9.1} tok/s p90 |",
        info["file"].as_str().unwrap_or("?"),
        test,
        n / (med / 1e3),
        n / (p90 / 1e3),
    );
}

// ---------------------------------------------------------------------------
// Per-op profile
// ---------------------------------------------------------------------------

fn now_ms() -> f64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
}

fn profile(model: &mut Model, info: &Value, args: &Args) -> Value {
    let vocab = model.config().vocab_size;
    let mut out = json!({ "model": info["file"] });

    if let Some(&n) = args.n_prompt.first() {
        model.reset();
        model.enable_prefill_profiling(now_ms);
        let _ = model.forward_prefill(&tokens(n, vocab));
        if let Some(p) = model.take_prefill_profile() {
            print_prefill_profile(&p);
            out["prefill"] = prefill_json(&p);
        }
        model.disable_prefill_profiling();
    }
    if let Some(&n) = args.n_gen.first() {
        model.reset();
        model.enable_decode_profiling(now_ms);
        let _ = decode_run(model, &tokens(n, vocab), args.greedy);
        if let Some(p) = model.take_decode_profile() {
            print_decode_profile(&p);
            out["decode"] = decode_json(&p);
        }
        model.disable_decode_profiling();
    }
    out
}

fn decode_json(p: &DecodeProfile) -> Value {
    let per = |ms: f64| ms / p.tokens.max(1) as f64;
    json!({
        "tokens": p.tokens,
        "unit": "ms per token",
        "total": per(p.total_ms),
        "matvec": per(p.matvec_ms()),
        "matvec_qkv": per(p.qkv_ms),
        "matvec_attn_out": per(p.attn_out_ms),
        "matvec_gate_up": per(p.gate_up_ms),
        "matvec_down": per(p.down_ms),
        "attention": per(p.attention_ms),
        "logits": per(p.logits_ms),
        "gpu_dispatch_sync": per(p.gpu_forward_ms),
        "other": per(p.other_ms()),
    })
}

fn print_decode_profile(p: &DecodeProfile) {
    let d = decode_json(p);
    let total = d["total"].as_f64().unwrap_or(1.0);
    eprintln!("decode profile ({} tokens, ms/token):", p.tokens);
    for k in [
        "matvec_qkv",
        "matvec_attn_out",
        "matvec_gate_up",
        "matvec_down",
        "attention",
        "logits",
        "gpu_dispatch_sync",
        "other",
        "total",
    ] {
        let v = d[k].as_f64().unwrap_or(0.0);
        eprintln!("  {k:<18} {v:>8.3}  {:>5.1}%", 100.0 * v / total);
    }
}

fn prefill_json(p: &PrefillProfile) -> Value {
    json!({
        "tokens": p.seq_len,
        "unit": "ms per prefill call",
        "embed": p.embed_ms,
        "attn_norm": p.attn_norm_ms,
        "qkv_proj": p.qkv_proj_ms,
        "rope": p.rope_ms,
        "attention": p.attention_ms,
        "attn_out_proj": p.attn_out_proj_ms,
        "ffn_norm": p.ffn_norm_ms,
        "gate_up": p.gate_up_ms,
        "silu_mul": p.silu_mul_ms,
        "down": p.down_ms,
        "residual": p.residual_ms,
        "kv_write": p.kv_write_ms,
        "final_norm": p.final_norm_ms,
        "lm_head": p.lm_head_ms,
        "total": p.total_ms,
    })
}

fn print_prefill_profile(p: &PrefillProfile) {
    let d = prefill_json(p);
    eprintln!("prefill profile ({} tokens, ms):", p.seq_len);
    if let Some(obj) = d.as_object() {
        for (k, v) in obj {
            if let Some(ms) = v.as_f64() {
                if k != "tokens" {
                    eprintln!("  {k:<14} {ms:>9.2}");
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

/// Deterministic pseudo-random tokens (splitmix64), avoiding id 0.
fn tokens(n: usize, vocab: usize) -> Vec<u32> {
    let mut s = TOKEN_SEED;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            1 + (z % (vocab as u64 - 1)) as u32
        })
        .collect()
}

fn run_cmd(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Physical performance cores where the OS reports them (Apple Silicon),
/// else all logical CPUs.
fn default_threads() -> usize {
    run_cmd("sysctl", &["-n", "hw.perflevel0.physicalcpu"])
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
}

fn hardware() -> Value {
    let cpu = run_cmd("sysctl", &["-n", "machdep.cpu.brand_string"])
        .or_else(|| {
            std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|c| {
                c.lines()
                    .find(|l| l.starts_with("model name") || l.starts_with("Model"))
                    .and_then(|l| l.split(':').nth(1))
                    .map(|s| s.trim().to_string())
            })
        })
        .unwrap_or_else(|| "unknown".into());
    let mem = run_cmd("sysctl", &["-n", "hw.memsize"])
        .and_then(|s| s.parse::<u64>().ok())
        .map(|b| b / (1 << 30));
    json!({
        "cpu": cpu,
        "logical_cpus": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "perf_cores": run_cmd("sysctl", &["-n", "hw.perflevel0.physicalcpu"]).and_then(|s| s.parse::<u64>().ok()),
        "memory_gib": mem,
        "os": std::env::consts::OS,
        "os_version": run_cmd("uname", &["-r"]),
        "arch": std::env::consts::ARCH,
    })
}

/// CPU idle share (%) over a short window, from `top` on macOS or
/// `/proc/stat` on Linux; `None` when unavailable.
fn cpu_idle_pct() -> Option<f64> {
    if let Some(out) = run_cmd("top", &["-l", "2", "-s", "1", "-n", "0"]) {
        let line = out.lines().rev().find(|l| l.starts_with("CPU usage"))?;
        let idle = line.split(',').find(|p| p.contains("idle"))?;
        return idle.trim().split('%').next()?.trim().parse().ok();
    }
    let read = || -> Option<(u64, u64)> {
        let stat = std::fs::read_to_string("/proc/stat").ok()?;
        let v: Vec<u64> = stat
            .lines()
            .next()?
            .split_whitespace()
            .skip(1)
            .filter_map(|x| x.parse().ok())
            .collect();
        Some((v.iter().sum(), v.get(3)? + v.get(4).unwrap_or(&0)))
    };
    let (t0, i0) = read()?;
    std::thread::sleep(std::time::Duration::from_secs(1));
    let (t1, i1) = read()?;
    Some(100.0 * (i1 - i0) as f64 / (t1 - t0).max(1) as f64)
}

/// Machine state around the run, and whether it is clean enough to serve as
/// a baseline.
fn conditions(load_start: Value, idle_start: Option<f64>, note: Option<&str>) -> Value {
    let load_end = load_avg();
    let idle_end = cpu_idle_pct();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1) as f64;
    let busy_load = [&load_start, &load_end]
        .iter()
        .any(|l| l[0].as_f64().is_some_and(|one| one > cores * 0.25));
    let busy_idle = [idle_start, idle_end]
        .iter()
        .any(|i| i.is_some_and(|pct| pct < 80.0));
    let provisional = busy_load || busy_idle;
    json!({
        "load_avg_start": load_start,
        "load_avg_end": load_end,
        "cpu_idle_pct_start": idle_start,
        "cpu_idle_pct_end": idle_end,
        "provisional": provisional,
        "caveat": if provisional {
            Value::from("Recorded on a busy machine: absolute tok/s are depressed and noisy. \
                Use only for interleaved A/B ratios; do not use as a baseline.")
        } else {
            Value::Null
        },
        "note": note,
    })
}

/// 1/5/15-minute load averages. A busy machine invalidates the numbers, so
/// they are recorded with every result (and warned about here).
fn load_avg() -> Value {
    let raw = run_cmd("sysctl", &["-n", "vm.loadavg"])
        .or_else(|| std::fs::read_to_string("/proc/loadavg").ok());
    let vals: Vec<f64> = raw
        .unwrap_or_default()
        .split_whitespace()
        .filter_map(|t| t.trim_matches(|c| c == '{' || c == '}').parse().ok())
        .take(3)
        .collect();
    if let Some(&one) = vals.first() {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1) as f64;
        if one > cores * 0.25 {
            eprintln!("warning: 1-minute load average is {one:.1}; results will be noisy");
        }
    }
    json!(vals)
}

fn git_commit() -> (String, bool) {
    let commit =
        run_cmd("git", &["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = run_cmd("git", &["status", "--porcelain", "--untracked-files=no"]).is_some();
    (commit, dirty)
}

fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}
