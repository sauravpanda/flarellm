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
- `--chunked` adds a `ppN-chunked` row after each `ppN`: the same prompt
  prefilled the way the browser SDK does it, in adaptive chunks sized to about
  100 ms (`worker.ts`), which is what makes generation cancellable. The ratio of
  the two rows is the TTFT cost of cancellable prefill.
- Load time (`load_s`, from the OS file cache after the first run) and memory:
  `peak_rss_bytes` (resident high-water mark) and, on Apple platforms,
  `phys_footprint_bytes` after each model's tests. The mark never decreases, so
  it is per model only for the first `-m`: run one model per invocation to
  measure memory.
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
warmed before measuring. Reports cold (empty storage) and cached load, TTFT,
prefill tok/s, decode tok/s and inter-token latency (median and p90), memory
(below), plus the adapter's vendor, architecture, features and limits.
`BENCH_CHUNKED=N` adds engine-level `ppN` vs `ppN-chunked` rows on the CPU (the
SDK's cancellable prefill against one pass). Output:
`benchmarks/browser/<date>-<host>.json`. Details and overrides:
`flare-web/tests/browser/README.md`.

TTFT in the SDK rows includes tokenization, the chat template and the SDK's
chunked prefill; engine and native rows start from token IDs. With
`backend: 'webgpu'` the SDK prefills on the CPU and decodes on the GPU.

### Peak memory: method and limits

No single number captures peak memory, so several are recorded:

- **Native** (`flare-bench`): `peak_rss_bytes` from `getrusage` (`ru_maxrss`)
  and, on macOS, `phys_footprint_bytes` (what Activity Monitor and jetsam
  count). Both include the model weights, mapped or copied, and the KV cache.
- **Browser process-tree RSS** (`memory.treeRss`): the driver samples `ps`
  every 100 ms over all of the browser's processes (browser, renderer, GPU,
  network and utility; the static server is excluded) and records the idle
  value before the load, the peak during the model's tests, and the difference.
  It includes everything the user pays for: the WASM heap, the JS copy of the
  download (the SDK buffers the whole GGUF before parsing), OPFS write buffers
  and GPU buffers in the GPU process. Limits: RSS counts shared pages once per
  process, leaves out compressed or swapped pages, and a 100 ms sample can miss
  a short spike.
- **WASM heap high-water mark** (`memory.wasmHeapBytes`): the SDK worker's
  `WebAssembly.Memory` size after the tests. WASM memory never shrinks, so this
  is the heap's peak. It excludes JS objects and GPU memory.
- **`performance.measureUserAgentSpecificMemory()`** (`memory.uaMemoryBytes`):
  Chromium only, and only in a cross-origin isolated page (the bench server
  sends COOP/COEP). It covers JS and WASM memory of the page and its workers,
  not GPU buffers or browser-process memory; when the browser refuses,
  `uaMemoryError` says why. Firefox and Safari do not implement it.
- **GPU allocations** are not measured separately. With WebGPU they show up as a
  larger process-tree peak: the GPU process holds the uploaded weights while
  the WASM heap keeps the CPU copy used for prefill.

### CI regression check (synthetic fixture)

`benchmarks/make_bench_fixture.py` writes a deterministic 8.7 MB Llama-shaped
Q8_0 model (4 layers, 256 hidden, 4096 vocabulary): no download, no trained
weights. The `perf` job in `ci.yml` runs `flare-bench` (`-p 64,1024 -n 128 -r 5
--chunked`) and the browser bench's engine rows (`BENCH_CHUNKED=1024`) on it,
uploads both JSON files, and `benchmarks/check.mjs` compares them with
`benchmarks/baseline.json` → `ci.metrics`. Each metric's baseline and tolerance
come from several CI runs on the hosted runner
(`node benchmarks/check.mjs derive --fixture F --native a.json,b.json,... --browser a.json,b.json,...`):
baseline = median across runs, tolerance = max(15%, 4 × the relative standard
deviation between runs). A value worse than its baseline by more than the
tolerance fails the job; faster never fails. Re-derive the section after a real
speed-up or a runner image change, and say why in the PR. Until a `ci` section
exists the job only reports; `PERF_CHECK_MODE=report` also turns failures into
a report.

### Regression checks

```bash
./scripts/check_perf_regression.sh                    # e2e_bench sustained-decode floor (CI default)
./scripts/check_perf_regression.sh --native           # flare-bench vs benchmarks/baseline.json
./scripts/check_perf_regression.sh --browser [file]   # browser result vs benchmarks/baseline.json
```

A drop of more than 10% (`BENCH_TOLERANCE=0.90`) against
`benchmarks/baseline.json` fails only when the baseline is clean, the current
result is not provisional, and both come from the same hardware; otherwise the
comparison is informational. The default mode (no flags) is the original
`e2e_bench` floor that the nightly workflow uses.

### Recording a clean baseline

`benchmarks/baseline.json` is still a **placeholder**: no run has been recorded
on an idle machine yet. On a quiet machine (close browsers, simulators and other
builds), with both models and tokenizers under `models/`:

```bash
node .github/scripts/check_wasm_package.mjs /tmp/flare-consumer
./scripts/record_baseline.sh /tmp/flare-consumer      # SKIP_BROWSER=1 for native only
```

It waits until the CPU has been at least 90% idle for three consecutive checks
(`MIN_IDLE`, `MAX_WAIT_MIN`), runs the llama.cpp comparison and the browser
bench, and writes their medians plus `_hardware`, `_recorded` and
`"_baseline_status": "clean"` into `benchmarks/baseline.json`. If either run is
marked provisional because the machine got busy, it leaves the file unchanged.
Commit the result together with the JSON files it names.

Results whose `conditions.provisional` is true were recorded on a busy machine.
Their absolute numbers are depressed and noisy; they are only usable for
interleaved A/B ratios, and the comparison script never gates on them.

### Comparing commits on a noisy machine

Absolute tok/s from different machines (or one busy machine) do not compare.
To decide whether a change regressed performance, build both commits and run
them interleaved on the same machine, comparing per-round ratios rather than
absolute numbers; single-threaded runs under `/usr/bin/time -l`
(`RAYON_NUM_THREADS=1`) add instruction and cycle counts, which barely move with
background load. `benchmarks/regression/2026-12-19-smollm2-apr-vs-oct.json`
is a worked example: it shows that the SmolLM2 drop from ~175 to 54 tok/s in
`BENCHMARK_HISTORY.md` was a hardware change, not a code regression.

### First recorded run (provisional)

**Apple M1 Max** (8 performance + 2 efficiency cores, 64 GiB), macOS, 8 threads,
2026-12-19, commit `deac923`. **Provisional:** the machine was saturated by
other work (1-minute load average between 13 and 590 across the runs, CPU only 24–61% idle), so these numbers
are depressed and noisy. They are not in the baseline and gate nothing; they
show the harness end to end and some relative effects. Re-record with
`./scripts/record_baseline.sh` on an idle machine.

Native `flare-bench` (3 runs, median tok/s;
`benchmarks/native/2026-12-19-apple-m1-max.json`):

| model | output head | pp512 | tg128 | tg128 ITL p50 / p90 |
|---|---|---:|---:|---:|
| SmolLM2-135M Q8_0 | Q8_0 (tied `token_embd`) | 41.6 | 14.2 | 63 / 114 ms |
| Qwen3-0.6B Q8_0 | f32 (raw head refused for Qwen3) | 2.0 | 2.4 | 357 / 646 ms |

llama.cpp (build 8680, `-ngl 0`) completed only SmolLM2 pp512 (7.1 tok/s)
before being stopped after 30 minutes: its spin-waiting threads collapse on an
oversubscribed CPU, so no Flare/llama.cpp ratio from this run is meaningful
(`benchmarks/native/2026-12-19-apple-m1-max.md`).

Browser (Chromium 145, Metal adapter `apple / metal-3` with `shader-f16` and
`subgroups`; model reloaded from OPFS in 0.86–1.8 s; median of 2 runs, 1 for
Qwen3; `benchmarks/browser/2026-12-19-apple-m1-max*.json`):

| model | backend | prompt | TTFT | prefill tok/s | decode tok/s | ITL p50 |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-135M | CPU (WASM) | 128 | 4.5 s | 28.4 | 11.2 | 86 ms |
| SmolLM2-135M | CPU (WASM) | 512 | 26.6 s | 19.2 | 8.4 | 117 ms |
| SmolLM2-135M | CPU (WASM) | 2048 | 183 s | 9.2 | 4.3 | 216 ms |
| SmolLM2-135M | WebGPU | 128 | 3.7 s | 33.1 | 15.5 | 64 ms |
| SmolLM2-135M | WebGPU | 512 | 20.1 s | 24.5 | 7.3 | 138 ms |
| SmolLM2-135M | WebGPU | 2048 | 139 s | 13.2 | 2.7 | 368 ms |
| Qwen3-0.6B | CPU (WASM) | 128 | 86.8 s | 1.5 | 1.2 | 877 ms |
| Qwen3-0.6B | CPU (WASM) | 512 | skipped: the SDK caps Qwen3 at 512 tokens of browser context | | | |
| Qwen3-0.6B | WebGPU | — | unsupported (SDK refuses Qwen3 on WebGPU) | | | |

Observations that hold despite the load, because they compare runs taken
minutes apart in the same process:

- **Qwen3 CPU prefill is single-threaded.** A `sample` of the native pp512 run
  shows `Qwen3CpuBackend::batched_dequant_matmul` calling `matvec_q8_0_f32` per
  token on the main thread while every rayon worker sleeps.
- **WebGPU prefill is no faster than CPU prefill** (24.5 vs 19.2 tok/s at 512
  tokens), consistent with prefill not running on the GPU in the browser.
- **Decode slows sharply with context**, worse on WebGPU (15.5 → 2.7 tok/s from
  a 128- to a 2048-token prompt) than on CPU (11.2 → 4.3).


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
