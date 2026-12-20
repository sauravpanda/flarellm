# Flare Benchmarks

> **Start here:** the reproducible harness below (`flare-bench`, the llama.cpp
> comparison and the browser bench) is the source of truth for performance
> numbers. The historical tables further down were captured with older ad-hoc
> tools on other hardware and are kept for context only.

## Reproducible benchmarks

Every number is recorded together with the commit, the hardware, the thread
count, the load average and every raw sample, so a result can be checked and
re-run. Run on an otherwise idle machine: the harness warns when the 1-minute
load average exceeds a quarter of the core count, and records it in the JSON.

### Native: `flare-bench` (llama-bench equivalent)

```bash
./scripts/download_baseline_model.sh
cargo run -p flarellm-server --example flare-bench --release -- \
  -m models/smollm2-135m-instruct-q8_0.gguf -p 512 -n 128 -t 8 -r 5
```

- `ppN`: N prompt tokens prefilled into an empty KV cache in one batch.
- `tgN`: N tokens decoded one at a time from an empty cache, full logits per
  token (`--greedy` switches to the fused-argmax path).
- Same definitions as `llama-bench`, so the columns line up. Tokens are a fixed
  seeded pseudo-random sequence.
- `-t` pins the worker count (rayon and Accelerate); default is the number of
  performance cores. `-w` warmup runs (default 1) precede `-r` measured runs
  (default 5). Reported: median and p90 run time and the matching tok/s
  (`p90_tok_s` is the slow tail), mean ± sd, inter-token latency percentiles for
  `tg`, and all raw runs.
- Models load exactly like the production paths: f32 weights, raw quantized
  layer weights, and a raw quantized output head. For tied-embedding GGUFs
  (no `output.weight`, e.g. SmolLM2) the head is `token_embd.weight`, so logits
  use the Q8_0 kernel; the result records which head was used.
- `--gpu` runs the wgpu backend (Metal/Vulkan/DX12) instead.
- Output: `benchmarks/native/<date>-<cpu-slug>.json` (`-o` to override,
  `--no-write` for stdout).

**Per-op decode profile.** `--profile` adds one profiled prefill and one
profiled decode after the measured runs and prints time per token for the QKV,
attention-output, gate/up and down matvecs, attention (RoPE, KV write,
attention kernel), logits, GPU dispatch + sync (whole GPU-resident forward) and
everything else. The profile is stored under `profiles` in the JSON. Library
users get the same data from `Model::enable_decode_profiling(clock)` /
`take_decode_profile()`, the decode counterpart of the prefill profile used by
`prefill_profile.rs`.

### Flare vs llama.cpp

```bash
THREADS=8 REPS=5 ./scripts/bench_vs_llamacpp.sh \
  models/smollm2-135m-instruct-q8_0.gguf models/Qwen3-0.6B-Q8_0.gguf
```

Runs `flare-bench` and, if `llama-bench` is on `PATH` (or `$LLAMA_BENCH`), the
same files with the same pp/tg sizes, threads and repetitions. llama.cpp runs
with `-ngl 0` (CPU; its Accelerate/BLAS path stays on, as Flare's does); use
`LLAMA_NGL=99 FLARE_ARGS=--gpu` for a GPU comparison. Writes the Flare JSON, the
raw llama-bench JSON and a Markdown table to `benchmarks/native/`.

### Browser

```bash
node .github/scripts/check_wasm_package.mjs /tmp/flare-consumer
node flare-web/tests/browser/run.mjs /tmp/flare-consumer --bench
```

Playwright Chromium with the system WebGPU adapter; SmolLM2-135M Q8_0 and
Qwen3-0.6B Q8_0; prompts of 128/512/2048 tokens; 64 generated tokens; CPU (WASM)
and WebGPU backends; the model is cached in OPFS, reloaded from the cache and
warmed before measuring. Reports TTFT, prefill tok/s, decode tok/s and
inter-token latency (median and p90), plus the adapter's vendor, architecture,
features and limits. Output: `benchmarks/browser/<date>-<host>.json`. Details and
overrides: `flare-web/tests/browser/README.md`.

### Regression checks

```bash
./scripts/check_perf_regression.sh                    # e2e_bench sustained-decode floor (CI default)
./scripts/check_perf_regression.sh --native           # flare-bench vs benchmarks/baseline.json
./scripts/check_perf_regression.sh --browser [file]   # browser result vs benchmarks/baseline.json
```

`benchmarks/baseline.json` holds the recorded numbers below. A drop of more
than 10% (`BENCH_TOLERANCE=0.90`) fails only on the hardware the baseline was
recorded on; elsewhere the comparison is informational.

RECORDED_RUN_PLACEHOLDER

## Historical measurements

**Date:** 2026-04-10
**Hardware:** Apple M5 Pro (ARM64)
**Rust:** stable, `--release`

### CPU MatVec (ARM NEON SIMD)

The core inference bottleneck. Uses ARM NEON `vfmaq_f32` with 4-way accumulator unrolling (16 f32 elements/iteration).

| Matrix Size | Model Context | Time | Throughput |
|---|---|---|---|
| 576×576 | SmolLM-135M Q proj | 15µs | 44.2 GFLOP/s |
| 1536×576 | SmolLM-135M FFN gate | 42µs | 42.2 GFLOP/s |
| 576×1536 | SmolLM-135M FFN down | 45µs | 39.4 GFLOP/s |
| 49152×576 | SmolLM-135M logits | 1547µs | 36.6 GFLOP/s |
| 896×896 | Qwen2.5-0.5B Q proj | 45µs | 35.7 GFLOP/s |
| 4864×896 | Qwen2.5-0.5B FFN gate | 239µs | 36.4 GFLOP/s |
| 896×4864 | Qwen2.5-0.5B FFN down | 256µs | 34.0 GFLOP/s |
| 2048×2048 | Llama-1B Q proj | 220µs | 38.1 GFLOP/s |
| 8192×2048 | Llama-1B FFN gate | 948µs | 35.4 GFLOP/s |

### SIMD vs Scalar Comparison

| Matrix Size | Scalar (4-wide unroll) | NEON SIMD | Speedup |
|---|---|---|---|
| 576×576 | 66µs (10 GFLOP/s) | 15µs (44 GFLOP/s) | **4.4x** |
| 1536×576 | 173µs (10 GFLOP/s) | 42µs (42 GFLOP/s) | **4.1x** |
| 49152×576 | 5552µs (10 GFLOP/s) | 1547µs (37 GFLOP/s) | **3.6x** |
| 8192×2048 | 3171µs (11 GFLOP/s) | 948µs (35 GFLOP/s) | **3.3x** |

## GPU (Metal via wgpu) vs CPU

GPU backend currently allocates buffers per-call, so dispatch overhead dominates. Listed for reference; persistent buffer pool will close this gap.

| Matrix Size | CPU (NEON) | GPU (Metal) | GPU/CPU |
|---|---|---|---|
| 576×576 | 15µs | 1765µs | 0.01x |
| 1536×576 | 44µs | 2099µs | 0.02x |
| 49152×576 | 1799µs | 26672µs | 0.07x |
| 4864×896 | 234µs | 6224µs | 0.04x |
| 8192×2048 | 959µs | 16745µs | 0.06x |

> **Note:** GPU is slower due to ~2ms fixed overhead per dispatch (buffer create + upload + readback). With persistent buffers and batched dispatch, GPU should be 5-10x faster than CPU for large matrices.

## Full MatMul (flare-simd tiled)

Batch matrix multiply using tiled loop with TILE=32 for cache locality.

| Dimensions | Time | Throughput |
|---|---|---|
| [1×2048] × [2048×2048] | 1.4ms | 5.97 GFLOP/s |
| [1×4096] × [4096×4096] | 8.2ms | 4.10 GFLOP/s |
| [1×2048] × [2048×8192] | 9.5ms | 3.53 GFLOP/s |
| [32×2048] × [2048×2048] | 34.4ms | 7.79 GFLOP/s |

## Sampling

| Operation | Vocab Size | Time |
|---|---|---|
| Greedy (argmax) | 128,256 | 61µs |
| Top-p (nucleus) | 128,256 | 1,739µs |
| Top-k | 128,256 | 1,587µs |

## End-to-End Inference — SmolLM2-135M Q8_0 (baseline)

Real measurements using `e2e_bench` with SmolLM2-135M-Instruct Q8_0 (138MB, 30 layers, dim=576).

| Metric | Value |
|---|---|
| Model load time | 0.13s |
| Prefill (6 tokens) | 130 tok/s |
| Decode (16 tokens) | 126 tok/s |
| Decode (64 tokens) | 123 tok/s |
| Decode (256 tokens) | 102 tok/s |
| Sustained decode (512 tokens) | **93.7 tok/s** |

### Performance history

| Version | tok/s (decode) | Change |
|---|---|---|
| Naive scalar | 19 | baseline |
| 4-wide unrolled scalar | 29 | +53% |
| ARM NEON SIMD (current) | 126 | **+6.6x** |

### Phase 1 targets vs actual

| Target | Goal | Actual | Status |
|---|---|---|---|
| CPU 135M | 60 tok/s | 126 tok/s | exceeded |
| GPU 135M | 150 tok/s | not yet wired | pending |

## How to Run

### Single-model benchmark

```bash
# Download the baseline model (~138 MB)
./scripts/download_baseline_model.sh

# Run e2e benchmark (human-readable)
cargo run -p flarellm-server --example e2e_bench --release

# Append result to BENCHMARK_HISTORY.md
cargo run -p flarellm-server --example e2e_bench --release -- --log

# Machine-readable JSON output
cargo run -p flarellm-server --example e2e_bench --release -- --json
```

### Multi-model benchmark

Place one or more `.gguf` files under `models/`, then:

```bash
# Benchmark all models (human-readable summary table)
./scripts/bench_multi.sh

# JSON output — one object per model per line
./scripts/bench_multi.sh --json

# JSON output + append each result to BENCHMARK_HISTORY.md
./scripts/bench_multi.sh --json --log
```

### Performance regression check

```bash
# Pass/fail check against a 60 tok/s floor (uses baseline model)
./scripts/check_perf_regression.sh

# Custom threshold
THRESHOLD_TOK_S=40 ./scripts/check_perf_regression.sh

# Custom model
MODEL_PATH=models/my-model.gguf THRESHOLD_TOK_S=20 ./scripts/check_perf_regression.sh
```

### Automated benchmarks (CI)

The `benchmark` GitHub Actions workflow runs nightly and on `workflow_dispatch`.
It downloads the baseline model, runs the regression check, and uploads the JSON
result as a build artefact. To trigger manually:

```
GitHub → Actions → Benchmark → Run workflow
```

### CPU / GPU microbenchmarks (no model needed)

```bash
# CPU matvec benchmark
cargo run -p flarellm-core --example matvec_bench --release

# GPU vs CPU comparison
cargo run -p flarellm-gpu --example gpu_bench --release

# Full matmul + sampling benchmarks
cargo bench -p flarellm-simd
```
