//! Release benchmark for the native CPU path: load time, time to first token,
//! prefill and decode throughput, and the cost of chunked prefill on a long
//! prompt. Prints one JSON object. Driven by `benchmarks/run.mjs`, which runs
//! it several times and records peak RSS with `/usr/bin/time -l`.
//!
//!   cargo run --release -p flarellm-server --example release_bench -- \
//!     --model models/smollm2-135m-instruct-q8_0.gguf [--context 2048] \
//!     [--prompt 64] [--decode 64] [--long 1536]
//!
//! Prompts are synthetic token IDs spread over the vocabulary, so no tokenizer
//! is needed and every model sees the same prompt length. Generation is greedy.
//! TTFT is prefill plus the first generated token. Load time includes parsing,
//! dequantized weights, raw quantized weights and fused matrices, and reads
//! the GGUF from the OS file cache after the first run.

use std::fs::File;
use std::io::BufReader;
use std::time::Instant;

use flare_core::generate::Generator;
use flare_core::model::Model;
use flare_core::sampling::SamplingParams;
use flare_loader::gguf::GgufFile;
use flare_loader::weights::{load_model_weights, load_raw_layer_weights};

/// Target wall time of one prefill chunk, as in the browser worker
/// (`PREFILL_SLICE_MS` in `flare-web/js/worker.ts`).
const SLICE_MS: f64 = 100.0;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn number(args: &[String], name: &str, default: usize) -> usize {
    arg(args, name).map_or(default, |v| {
        v.parse()
            .unwrap_or_else(|_| fail(&format!("{name} expects a number, got {v}")))
    })
}

fn fail(message: &str) -> ! {
    eprintln!("release_bench: {message}");
    std::process::exit(2)
}

fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn load(path: &str, context: usize) -> Model {
    let open =
        || BufReader::new(File::open(path).unwrap_or_else(|e| fail(&format!("{path}: {e}"))));
    let mut reader = open();
    let gguf = GgufFile::parse_header(&mut reader).unwrap_or_else(|e| fail(&e.to_string()));
    let mut config = gguf
        .to_model_config()
        .unwrap_or_else(|e| fail(&e.to_string()));
    config.max_seq_len = config.max_seq_len.min(context);
    let weights = load_model_weights(&gguf, &mut reader).unwrap_or_else(|e| fail(&e.to_string()));
    let layers = config.num_layers;
    let mut model = Model::new(config, weights);
    let raw: Vec<_> = (0..layers)
        .map_while(|i| load_raw_layer_weights(&gguf, &mut reader, i).ok().flatten())
        .collect();
    if raw.len() == layers {
        model.set_raw_weights(raw);
        if let Ok(Some(output)) = gguf
            .read_raw_weight(&mut reader, "output.weight")
            .or_else(|_| gguf.read_raw_weight(&mut reader, "lm_head.weight"))
        {
            model.set_raw_output_weight(output);
        }
    }
    model.build_fused_f32_weights();
    model
}

fn prompt(len: usize, vocab: usize) -> Vec<u32> {
    // Deterministic IDs away from the special tokens at the start of most vocabularies.
    (0..len)
        .map(|i| (1000 + (i * 7919) % (vocab - 1000)) as u32)
        .collect()
}

fn greedy() -> SamplingParams {
    SamplingParams {
        temperature: 0.0,
        ..Default::default()
    }
}

struct Run {
    prefill_ms: f64,
    ttft_ms: f64,
    decode_ms: f64,
    decode_tokens: usize,
}

/// Prefill `tokens` in one pass, take the first token (sampled from the
/// prefill logits), then decode `decode` more.
fn run(model: &mut Model, tokens: &[u32], decode: usize) -> Run {
    model.reset();
    let start = Instant::now();
    let mut generator = Generator::new(model, greedy());
    generator.prefill(tokens);
    let prefill_ms = ms(start);
    generator.step(0.5);
    let ttft_ms = ms(start);
    let decode_start = Instant::now();
    for _ in 0..decode {
        generator.step(0.5);
    }
    Run {
        prefill_ms,
        ttft_ms,
        decode_ms: ms(decode_start),
        decode_tokens: decode,
    }
}

/// Prefill time in one batch vs in adaptive chunks sized like the browser
/// worker (start at 16 tokens, scale each chunk toward `SLICE_MS`, 4–512).
/// Both end with last-token logits, from which the first token is sampled,
/// so the prefill time is the TTFT difference.
fn prefill_compare(model: &mut Model, tokens: &[u32]) -> (f64, f64, usize) {
    model.reset();
    let start = Instant::now();
    model.forward_prefill(tokens);
    let single = ms(start);

    model.reset();
    let start = Instant::now();
    let (mut chunk, mut cursor, mut chunks) = (16usize, 0usize, 0usize);
    while cursor < tokens.len() {
        let end = (cursor + chunk).min(tokens.len());
        let step = Instant::now();
        if cursor == 0 {
            model.forward_prefill(&tokens[..end]);
        } else {
            model
                .forward_prefill_chunk(&tokens[cursor..end])
                .unwrap_or_else(|e| fail(&e.to_string()));
        }
        let elapsed = ms(step).max(1.0);
        chunks += 1;
        cursor = end;
        chunk = ((chunk as f64 * SLICE_MS / elapsed).round() as usize).clamp(4, 512);
    }
    (single, ms(start), chunks)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_path =
        arg(&args, "--model").unwrap_or_else(|| fail("--model <path.gguf> is required"));
    let context = number(&args, "--context", 2048);
    let prompt_len = number(&args, "--prompt", 64);
    let decode = number(&args, "--decode", 64);
    let long = number(&args, "--long", 0);

    let load_start = Instant::now();
    let mut model = load(&model_path, context);
    let load_ms = ms(load_start);
    let config = model.config().clone();
    if prompt_len + decode + 1 > config.max_seq_len || long + 2 > config.max_seq_len {
        fail("prompt plus decode exceeds --context");
    }

    // One untimed warm-up so page faults and lazy allocations are not timed.
    let warm = prompt(prompt_len, config.vocab_size);
    run(&mut model, &warm, 4);

    let short = run(&mut model, &warm, decode);
    let mut out = format!(
        "{{\"model\":{:?},\"architecture\":{:?},\"layers\":{},\"hidden\":{},\"vocab\":{},\"context\":{},\
         \"load_ms\":{:.2},\"prompt_tokens\":{},\"prefill_ms\":{:.2},\"prefill_tok_s\":{:.2},\
         \"ttft_ms\":{:.2},\"decode_tokens\":{},\"decode_ms\":{:.2},\"decode_tok_s\":{:.2}",
        model_path.rsplit('/').next().unwrap_or(&model_path),
        format!("{:?}", config.architecture),
        config.num_layers,
        config.hidden_dim,
        config.vocab_size,
        config.max_seq_len,
        load_ms,
        prompt_len,
        short.prefill_ms,
        prompt_len as f64 / (short.prefill_ms / 1000.0),
        short.ttft_ms,
        short.decode_tokens,
        short.decode_ms,
        short.decode_tokens as f64 / (short.decode_ms / 1000.0),
    );
    if long > 0 {
        let tokens = prompt(long, config.vocab_size);
        let (single, chunked, chunks) = prefill_compare(&mut model, &tokens);
        out.push_str(&format!(
            ",\"long\":{{\"prompt_tokens\":{long},\"single_prefill_ms\":{single:.2},\
             \"chunked_prefill_ms\":{chunked:.2},\"chunks\":{chunks},\"chunked_overhead_pct\":{:.2}}}",
            (chunked / single - 1.0) * 100.0,
        ));
    }
    out.push('}');
    println!("{out}");
}
