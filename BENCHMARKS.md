# Flare Benchmarks

For a plain-language summary with confidence intervals, see
[docs/experiments.md](docs/experiments.md).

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
`backend: 'webgpu'` the SDK prefills and decodes on the GPU.

### Qwen3 on WebGPU, provisional

2026-12-25, Apple M1 Max, Chromium 145, Metal WebGPU, SDK, 128-token prompt and 32
generated tokens. Medians of ten interleaved rounds on a busy machine; ratios are
geometric means with 95% intervals ([experiment 11](docs/experiments.md#11-qwen3-on-the-gpu)).

| Model | Measure | Reference | GPU after #597 | Speed ratio |
|---|---|---:|---:|---:|
| Qwen3-0.6B Q8_0 | Time to first token | 3,696 ms (WASM CPU) | 193 ms | 19.3× (19.1–19.6) |
| Qwen3-0.6B Q8_0 | Decode | 22.9 tok/s (WASM CPU) | 47.0 tok/s | 2.07× (2.04–2.10) |
| SmolLM2-135M Q8_0 | Time to first token | 59 ms (GPU before) | 84 ms | 0.69× (0.63–0.76) |
| SmolLM2-135M Q8_0 | Decode | 30.2 tok/s (GPU before) | 55.3 tok/s | 1.85× (1.75–1.96) |

### One-token GPU kernels, provisional

Same setup, with three replies per round ([experiment 16](docs/experiments.md#16-why-very-small-models-wrote-slowly-on-the-gpu)).

| Model | Decode before | Decode after | Speed ratio | First-token speed ratio |
|---|---:|---:|---:|---:|
| SmolLM2-135M Q8_0 | 58.4 tok/s | 86.0 tok/s | 1.43× (1.33–1.54) | 0.88× (0.85–0.91) |
| Qwen3-0.6B Q8_0 | 48.2 tok/s | 64.9 tok/s | 1.34× (1.32–1.35) | 0.89× (0.85–0.92) |
| Qwen3-0.6B Q4_K_M | 41.7 tok/s | 64.9 tok/s | 1.56× (1.55–1.57) | 0.86× (0.82–0.90) |

The first token is slower when a prompt directly follows a longer reply, not after a pause.

Reusing bind groups between tokens then gave 1.21× (1.17–1.26) for SmolLM2 and 1.13× for
Qwen3 in both formats. SmolLM2 now decodes 1.31× (1.29–1.32) faster on the GPU than on the
WASM CPU ([experiment 17](docs/experiments.md#17-skipping-repeated-setup-on-the-gpu)).

### GPU prefill (#510), provisional

Measured on 2026-12-24 on an M1 Max that was busy with other work (load average
above 200), so read these as rough ratios. A clean run is still to come.

Chromium 145, Metal WebGPU, SmolLM2-135M Q8_0, engine API with the SDK's chunk
sizing, before and after interleaved. Each value is the median of three runs;
ranges span two rounds:

| Prompt | Time to first token, CPU prefill (before) | GPU prefill (after) |
|---|---|---|
| 32 tokens | 174–176 ms | 35 ms |
| 128 tokens | 774–840 ms | 57 ms |
| 512 tokens | 3.6–3.7 s | 218–223 ms |

The generated tokens were the same, and decode time per token did not change
beyond noise.

Native `flare-bench` prefill, tok/s, GPU (wgpu) against the CPU path (8 threads):

| Model | Prompt | CPU | GPU |
|---|---|---|---|
| Llama-3.2-1B Q8_0 | 32 / 128 / 512 | 259 / 294 / 353 | 330 / 361 / 302 |
| Llama-3.2-1B Q4_K_M | 32 / 128 / 512 | 226 / 322 / 133 | 439 / 484 / 452 |

The CPU numbers suffer most from the other work on the machine: an earlier run
recorded 509 (Q8_0) and 456 (Q4_K_M) tok/s at 512 tokens. On an idle M1 Max the
native CPU may therefore match or beat the GPU on long prompts.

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

### Q4_K_M prefill: k-quant GEMM (2026-12-24, provisional)

Prefill of Q4_K and Q6_K weights now unpacks each ~32 KiB panel of weight rows
once per task, into int8 blocks shaped like Q8_0, and reuses it for up to 128
tokens (`flare-core/src/gemm/kquant.rs`). Q4_K then runs on the Q8_0
microkernels plus a small correction for the block mins; Q6_K has its own SDOT
2×4 kernel on ARM and a portable one elsewhere. Before, Q4_K was unpacked again
for every four tokens and Q6_K ran one token at a time.

Same files and machine as the next section, 8 threads,
`flare-bench -p 8,128,512 -n 32 -t 8 -r 2`, three rounds with the binaries
before (`5ab7b48`) and after interleaved. **Provisional:** the machine was
shared (1-minute load average 7–9; all samples in
`benchmarks/native/2026-12-24-apple-m1-max-q4km-prefill.json`), so read the
ratios rather than the absolute numbers. Median tok/s of the three round
medians, with their range:

| test | Q4_K_M before | Q4_K_M after | ratio | Q8_0 before | Q8_0 after |
|---|---:|---:|---:|---:|---:|
| prefill 8 tokens | 94 (78–102) | 175 (171–184) | 1.9× | 224 (202–229) | 226 (166–230) |
| prefill 128 tokens | 116 (109–119) | 427 (402–431) | 3.7× | 494 (431–505) | 540 (510–557) |
| prefill 512 tokens | 124 (118–126) | 456 (422–465) | 3.7× | 502 (493–563) | 509 (483–536) |
| decode 32 tokens | 53.8 (53.3–54.0) | 55.2 (52.0–55.3) | 1.0× | 57.7 (56.6–58.6) | 55.0 (47.6–56.8) |

The decode kernels and the Q8_0 arithmetic did not change; differences in those
rows are noise. In one profiled 128-token prefill per build, Q4_K_M before →
after: gate/up 479 → 124 ms, down 339 → 70 ms, Q/K/V 155 → 40 ms, attention
output 73 → 19 ms. What remains against Q8_0 is unpacking, the min correction,
Q6_K's two scales per 32 weights, and Q/K/V and gate/up not being fused into
one product. Not measured here: CPUs with i8mm (M2 and later), x86 and WASM.
The opt-in llama.cpp comparison still matches every greedy token; the worst
logit error is 0.59 (Q4_K_M) and 0.44 (Q8_0).

### Llama-3.2-1B-Instruct: Q4_K_M vs Q8_0 (2026-12-23, provisional)

Pinned files from `./scripts/download_q4k_model.sh` (`q4_k_m`: 808 MB,
`q8_0`: 1.32 GB). Apple M1 Max, 64 GiB, macOS, rustc 1.92.0, 8 threads,
`flare-bench -p 128,512 -n 64 -r 3`, five interleaved rounds. **Provisional:**
the machine was shared (1-minute load average 12–55, all samples in
`benchmarks/native/2026-12-23-apple-m1-max-llama32-q4km.json`). Median of the
five round medians, with their range:

| test | Q8_0 | Q4_K_M | Q4_K_M / Q8_0 |
|---|---:|---:|---:|
| prefill 128 tokens (tok/s) | 501 (382–508) | 113 (23–117) | 0.23× |
| prefill 512 tokens (tok/s) | 496 (433–523) | 120 (108–125) | 0.24× |
| decode 64 tokens (tok/s) | 52.2 (51.3–55.8) | 52.6 (47.7–53.7) | 1.01× |
| load, file cache warm (s) | 1.24 | 1.17 | |
| peak RSS, `flare-bench` (keeps f32 copies) | 9.05 GiB | 7.93 GiB | |
| peak RSS, memory-mapped loader, 2048-token context | 2.03 GiB | 0.83 GiB | |

The first Q4_K_M round coincided with a load spike (55), which explains its
23 tok/s. `flare-bench`, `flare-cli` and `flare-server` use the copying loader;
the memory-mapped figure is for `load_model_weights_zero_copy`, 64 decoded
tokens.

**Q4_K_M decodes as fast as Q8_0 but prefilled about four times slower** (since
fixed, see the section above). Matrix
products take 1.08 s of a 1.12 s profiled 128-token prefill. Per operation,
Q8_0 → Q4_K_M: gate/up (all Q4_K) 102 → 507 ms, down (half Q6_K) 71 → 345 ms,
Q/K/V 26 → 155 ms, attention output 20 → 73 ms. Q4_K already goes through the
blocked GEMM, but its row kernel unpacks nibbles and scales again for every
group of four tokens. Q6_K has no batched kernel and runs one token at a time.
In decode each matrix product is within 20% of the other format, and both total
18.5 ms per token.

Quality, `compare_quants` (six short texts written for this: English and
German prose, code, a word problem and a dialogue; 723 predicted tokens; a
sanity check, not an evaluation):

| | Q8_0 | Q4_K_M |
|---|---:|---:|
| mean negative log-likelihood (nats/token) | 2.070 | 2.093 (+0.023) |
| perplexity | 7.93 | 8.11 (+2.3%) |
| same top token as Q8_0 | | 91.6% |
| mean KL divergence from Q8_0 (nats) | | 0.035 |

```bash
cargo run --release -p flarellm-loader --example compare_quants -- \
  models/llama-3.2-1b-instruct-q8_0.gguf models/llama-3.2-1b-instruct-q4_k_m.gguf \
  /path/to/tokenizer.json
```

Every greedy token over four prompts matches llama.cpp for both files
([fixture README](flare-loader/tests/fixtures/q4km/README.md)).

### CPU prefill: blocked GEMM and tiled attention (2026-12-22)

Prefill used to run each projection as a sequence of 2- or 4-token matvec
tiles, so every tile streamed the whole weight matrix again (on Apple M1,
which has no i8mm, only the 2-token tile ran: weights were read `seq_len / 2`
times), and attention ran per token, per head, with an online-softmax rescale
for every key. Now:

- **Blocked GEMM** (`flare-core/src/gemm.rs`) for Q8_0 and Q4_K batches of
  four or more tokens: activations are quantized to Q8_0 once, the output is
  split into (row panel × token block) tasks on rayon, and each task keeps a
  ~32 KiB weight panel hot while it walks up to 128 tokens, four at a time.
  Microkernels: NEON SDOT 2×4, i8mm SMMLA 2×4, AVX2 1×4, WASM SIMD128 1×4 and
  scalar; Q4_K reused its existing row kernels on the same grid (replaced on
  2026-12-24, see the k-quant GEMM section above). Qwen3 and the
  fused `[gate; up]` weight go through the same path.
- **Tiled attention** (`flare-core/src/attention.rs`) for prefill, chunked
  prefill and decode: tasks of (KV head × 16 queries) share K/V across the
  heads of a GQA group, keys are processed in 64-key blocks (one max/rescale
  per block, fully masked blocks skipped) with a vectorizable exp, and decode
  over a long cache splits the keys across workers and merges the partial
  softmaxes.
- RMSNorm, RoPE, Qwen3 Q/K norms and SiLU over the batch run on the workers.

Native `flare-bench`, Apple M1 Max, 8 threads, `-r 3`, three rounds with the
old (`3a0c448`) and new binaries interleaved; 1-minute load average 38–172, so
read the ratios, not the absolute values:

| model | test | before (median tok/s) | after | per-round ratios | ratio |
|---|---|---:|---:|---|---:|
| SmolLM2-135M Q8_0 | pp128 | 763 | 1818 | 2.6, 2.6, 2.0 | **2.6×** |
| SmolLM2-135M Q8_0 | pp512 | 426 | 2128 | 6.7, 5.8, 4.9 | **5.8×** |
| SmolLM2-135M Q8_0 | pp2048 | 126 | 1461 | 9.1, 11.4, 12.8 | **11.4×** |
| Qwen3-0.6B Q8_0 | pp128 | 210 | 716 | 3.7, 3.3, 3.6 | **3.6×** |
| Qwen3-0.6B Q8_0 | pp512 | 137 | 609 | 4.5, 4.4, 4.3 | **4.4×** |
| Qwen3-0.6B Q8_0 | pp2048 | 25 | 413 | 13.9, 16.3, 18.0 | **16.3×** |

Decode is unchanged or faster against current main (which already splits
decode attention heads across threads): three interleaved rounds, `-n
128,512`, load 14–26, Qwen3-0.6B tg128 75.7 → 76.7 and tg512 64.2 → 68.4
tok/s, SmolLM2-135M tg128 154.9 → 157.3 and tg512 134.2 → 136.0 tok/s. Decode
tasks with fewer than four query rows score keys with direct dot products;
transposing a key block only pays off when many rows share it.

Against llama.cpp (build 8680, `-ngl 0`, its Accelerate BLAS path on, 8
threads), alternating with Flare in the same window (load 57–100, two rounds):

| model | test | llama.cpp tok/s | Flare tok/s |
|---|---|---:|---:|
| SmolLM2-135M Q8_0 | pp128 | 967–968 | 1237–1867 |
| SmolLM2-135M Q8_0 | pp512 | 655–778 | 1660–1922 |
| SmolLM2-135M Q8_0 | pp2048 | 230–341 | 1612–1660 |
| Qwen3-0.6B Q8_0 | pp128 | 110–145 | 440–456 |
| Qwen3-0.6B Q8_0 | pp512 | 171–199 | 540–578 |
| Qwen3-0.6B Q8_0 | pp2048 | 88–93 | 340–365 |

llama.cpp's spin-waiting worker threads suffer more than rayon's on an
oversubscribed CPU, so this comparison favours Flare by an unknown margin;
re-run `./scripts/bench_vs_llamacpp.sh` on an idle machine before quoting it.

Browser, Chromium 145 (arm64), CPU/WASM (single-threaded SIMD128 build),
`run.mjs --bench` with `BENCH_BACKENDS=cpu BENCH_REPS=2 BENCH_GEN=32`, two
rounds with the old (`3a0c448`) and new packages interleaved (load 16–25;
per-round numbers within 3%):

| model | prompt | TTFT before → after | prefill tok/s | decode tok/s |
|---|---:|---:|---:|---:|
| SmolLM2-135M Q8_0 | 128 | 957 → 685 ms (**1.40×**) | 131 → 186 | 74.5 → 91.7 |
| SmolLM2-135M Q8_0 | 512 | 6.08 → 3.21 s (**1.89×**) | 84 → 159 | 44.5 → 72.7 |
| SmolLM2-135M Q8_0 | 2048 | 59.7 → 21.2 s (**2.82×**) | 34 → 96 | 16.9 → 37.6 |

Decode after a long prompt was slowed by CPU decode attention (one
online-softmax rescale per key, and the score loop not vectorized); it is
2.2× faster after a 2048-token prompt, and the drop from a 128-token prompt
narrows from 4.4× to 2.4×. Qwen3 rows are missing from the bench: headless
Chromium refused to store the 640 MB model in its ephemeral profile ("storage
quota exceeded") after the first round. The Qwen3 browser reference runner
(which loads the model directly) shows prefill of its ~19-token prompts at
430 → 360 ms (1.19×, two rounds × three prompts, bulk and chunked alike).

The WASM gain is smaller than the native one because the browser build is
single-threaded (no `wasm_threads`): all of it comes from the kernels. The
SIMD128 GEMM tile is 2 rows × 2 tokens, run twice per 4-token group: with
eight accumulators V8 spills registers, and the 2 × 4 tile was ~7% slower than
the old matvec tiles; the 2 × 2 pairs are 1.30–1.37× faster
(`prefill_gemm_bench` under Node's WASI, `wasm32-wasip1` with `+simd128`).

In-process microbenchmarks (`cargo run -p flarellm-core --release --example
prefill_gemm_bench` and `--example attention_bench`) isolate the two pieces:
the GEMM is 2.1–2.9× faster than the old tiles on every SmolLM2 and Qwen3
projection shape (about 500 GMAC/s on 8 threads), before any attention change.

Correctness: all workspace tests; Qwen3 real-model logits vs llama.cpp
(`flare-loader/tests/qwen3.rs`, max selected-logit error 0.598 → 0.544);
Chromium real-model references real-0/1/2 (max error 0.41/0.47/0.40, before
0.68/0.48/0.42; bulk and chunked prefill); decisions eval (max logit error 0.68, bound ≥ 0.8; winners
31/32, the same near-tie as before). The new kernels have unit tests against
f64 references, also run on wasm32 SIMD128 (`wasm32-wasip1` under Node's WASI).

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
| Qwen3-0.6B | WebGPU | — | unsupported at the time; see [Qwen3 on WebGPU](#qwen3-on-webgpu-provisional) | | | |

Observations that hold despite the load, because they compare runs taken
minutes apart in the same process:

- **Qwen3 CPU prefill is single-threaded.** A `sample` of the native pp512 run
  shows `Qwen3CpuBackend::batched_dequant_matmul` calling `matvec_q8_0_f32` per
  token on the main thread while every rayon worker sleeps.
  (Fixed: Qwen3 moved to the Q8_0 kernels in #558, and its prefill now runs on
  the blocked GEMM above.)
- **WebGPU prefill is no faster than CPU prefill** (24.5 vs 19.2 tok/s at 512
  tokens), consistent with prefill not running on the GPU in the browser.
  (Fixed: browser prompts now run on the GPU, #510.)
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
