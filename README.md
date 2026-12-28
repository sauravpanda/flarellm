# Flare LLM

[![CI](https://github.com/sauravpanda/flarellm/actions/workflows/ci.yml/badge.svg)](https://github.com/sauravpanda/flarellm/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-stable-orange.svg)](https://www.rust-lang.org)
[![npm](https://img.shields.io/npm/v/@sauravpanda/flare.svg)](https://www.npmjs.com/package/@sauravpanda/flare)

A WASM-first LLM inference engine with WebGPU acceleration, built in pure Rust.

One codebase compiles to native binaries and to WebAssembly for the browser.
Both targets share the WGSL shaders, quantization kernels and inference pipeline.

**[→ Try the live browser demo](https://sauravpanda.github.io/flarellm/)** · **[npm: @sauravpanda/flare](https://www.npmjs.com/package/@sauravpanda/flare)**

> **Status.** The worker-based browser SDK described below needs
> **`@sauravpanda/flare` 0.4.0 or later**. Versions up to 0.2.21 export only the
> low-level WASM bindings.
> See the [support matrix](#support-matrix) for what is tested, and
> [`docs/release-status.md`](docs/release-status.md) for release tracking.

## Support matrix

Every cell is based on tests or CI in this repository. Cell meanings:

- **Tested**: an automated test compares output with an independent reference
  (pinned llama.cpp logits or Hugging Face tokenizer IDs) or with the CPU
  path on this backend, and runs in CI. Footnotes name the test and its limits.
- **Experimental**: code exists and parts are covered (kernels, loading or
  manual runs), but no end-to-end reference test runs in CI. It may work. It is
  not certified.
- **Unsupported**: rejected with an error, falls back to CPU, or is known to fail.

"WASM CPU" is the browser build without WebGPU. "WebGPU" means browser WebGPU
via wgpu. Native GPU uses wgpu over Vulkan, Metal or DX12.

### Architectures (best-covered quantization)

| Architecture | Native CPU | Native GPU | WASM CPU | WebGPU |
|---|---|---|---|---|
| Llama family incl. SmolLM2 (Q8_0/F32) | Tested ¹ | Experimental: kernels tested ² | Tested ³ | Tested, decode only ⁴ |
| Qwen3 dense ≤0.6B (Q8_0/F32) | Tested ⁵ | Experimental: Q8_0 ⁶ | Tested ⁵ | Experimental: Q8_0 ⁶ |
| Qwen3 dense ≤1.7B (Q4_K_M, Q4_0) | Experimental ¹⁷ | Untested ⁶ | Q4_0 0.6B run in Chromium ²²; Q4_K_M ¹⁷ | Q4_0 0.6B run in Chromium ²²; Q4_K_M ¹⁷ |
| Granite 4.2 dense (Q8_0/F32; Q4_K_M in browsers) | Tested ¹⁵ | Experimental: fixture only ¹⁵ | Tested ¹⁵ | Experimental ¹⁵ |
| Qwen2.5 dense (Q8_0/F32) | Tested ¹⁶ | Unsupported: CPU fallback ¹⁶ | Tested, fixture only ¹⁶ | Unsupported: rejected ¹⁶ |
| Liquid LFM3 text (Q8_0/F32; browser also Q4_K_M) | Tested, fixture only ¹⁸ | Tested, fixture only ¹⁸ | Tested; official 1.7B run in Chromium ¹⁸ | Tested; official 1.7B run in Chromium ¹⁸ |
| Nanbeige 4.3 3B (Q8_0, Q4_K_M mix) | Tested, fixture only ¹⁹ | Tested, fixture only ¹⁹ | Tested; official 3B run in Chromium, slow ¹⁹ | Tested; official 3B run in Chromium ¹⁹ |
| Qwen3.5 text, 0.8B and 2B layout (Q8_0/F32) | Tested, fixture only ²⁰ | Tested, fixture only ²⁰ | Tested (Q8_0); released 0.8B run in Chromium ²⁰ | Tested (Q8_0); released 0.8B run in Chromium ²⁰ |
| Mistral, Phi-3 | Experimental ⁷ | Experimental ⁷ | Experimental ⁷ | Experimental ⁷ |
| Gemma 2 | Experimental ⁷ | Experimental: soft-cap on CPU ⁸ | Experimental ⁷ | Experimental: soft-cap on CPU ⁸ |
| Gemma 4 E2B, text only (Q4_0/F32) | Experimental: fixture tested ²¹ | Experimental: fixture tested ²¹ | Experimental: official Q4_0 run in Chromium, needs OPFS ²¹ | Experimental: official Q4_0 run in Chromium, needs OPFS ²¹ |
| MoE (Mixtral-style GGUF) | Experimental ⁹ | Experimental ⁹ | Experimental ⁹ | Experimental ⁹ |
| BitNet b1.58 ternary | Experimental ¹⁰ | Experimental ¹⁰ | Experimental ¹⁰ | Experimental ¹⁰ |

### Quantization (Llama family)

| Weight format | Native CPU | Native GPU | WASM CPU | WebGPU |
|---|---|---|---|---|
| Q8_0 | Tested ¹ | Experimental: kernel ² | Tested ³ | Tested, decode only ⁴ |
| F32 | Tested ¹ | Experimental: kernel ² | Tested ³ | Tested ⁴ |
| Q4_0 | Experimental ¹¹ | Experimental: kernel ¹² | Tested; four real models run in Chromium ²² | Tested; four real models run in Chromium ²² |
| Q4_K_M (Q4_K + Q6_K) | Tested ¹³ | Tested, fixture only ¹³ | Tested, fixture only ¹³ | Tested, fixture only, decode only ¹³ |
| F16 | Experimental ¹¹ | Experimental: kernel ¹² | Tested, fixture only ¹⁴ | Experimental: untested ¹⁴ |
| Q5_0 | Experimental ¹¹ | Experimental: kernel ¹² | Tested, fixture only ¹⁴ | Experimental: untested ¹⁴ |
| BF16 | Experimental ¹¹ | Experimental: kernel ¹² | Experimental: untested ¹⁴ | Experimental: untested ¹⁴ |
| Q4_1, Q8_1, Q2_K, Q3_K, Q5_K, IQ4_NL | Experimental ¹¹ | Experimental: kernel ¹² | Experimental: untested ¹⁴ | Experimental: untested ¹⁴ |
| Q5_1, IQ1_S–IQ3_S, IQ4_XS | **Unsupported**: no CPU decoder | Experimental: kernel ¹² | **Unsupported**: refused at preflight | **Unsupported**: refused at preflight |

Qwen3 accepts F32, Q8_0, Q4_0, Q4_1, Q4_K and Q6_K layer tensors. Other formats are rejected ([QWEN3.md](QWEN3.md)).
Granite follows the Llama kernels above, but only Q8_0 (native) and Q4_K_M (browser) are reference-tested ([GRANITE.md](GRANITE.md)).
The same holds for Qwen2.5 (`qwen2` GGUF): only Q8_0 is reference-tested.
Recent small models and what each would need are surveyed in [docs/model-survey.md](docs/model-survey.md).

1. `flare-loader/tests/gguf_rope.rs` checks a checksum-pinned GQA fixture
   (F32 embeddings/norms/output, Q8_0 projections) against 16 steps of pinned
   llama.cpp logits, across every load path. Runs in `CI / Test`.
2. `flare-gpu` ignored tests run every week in `GPU correctness (software Vulkan)`
   on Mesa llvmpipe. They compare individual kernels (dequant-matvec,
   attention, norms) with CPU, and check that GPU decode failures fall back to
   CPU (`decode_errors.rs`). `resident_decode.rs` compares five steps of
   native single-submit GPU decode (F16 weights, GQA, two layers) with CPU on
   a synthetic model. Only the Q4_K_M fixture ¹³ is compared with llama.cpp on
   a native GPU, and no real model is. `e2e_bench --gpu` is a manual run. No physical GPU runs in CI. A
   local Metal (M1 Max) run passes every ignored test with shader-f16 and
   subgroups enabled and with each forced off (`FLARE_GPU_DISABLE_FEATURES`)
   ([VALIDATION.md](flare-web/tests/browser/VALIDATION.md)).
3. `CI / WASM build` installs the packed npm tarball into a consumer, then runs
   real worker inference in Chromium 145 with GPU disabled. It checks the same
   llama.cpp reference fixture and a lifecycle fixture. A real SmolLM2-360M
   Q8_0 run (ten decisions match llama.cpp) is a manual, opt-in check
   ([tests/browser/README.md](flare-web/tests/browser/README.md)).
4. The SwiftShader job (weekly, and on pull requests that change the GPU path)
   compares WebGPU prefill and decode logits with CPU (f16 and forced-f32 KV)
   and runs fault regressions. Physical GPUs in CI and WebGPU in
   Firefox and Safari are not covered.
5. Native and WASM CPU match a pinned llama.cpp reference on a small
   redistributable fixture in CI (`flare-loader/tests/qwen3.rs`, browser runner).
   The full Qwen3-0.6B Q8_0 model is an opt-in test (`QWEN3_GGUF`). The browser
   caps context at 512 tokens unless `contextLength` asks for more. See [QWEN3.md](QWEN3.md).
6. Qwen3 on GPU matches the pinned llama.cpp fixture on software adapters in CI
   and on an Apple M1 Max. Other physical GPUs are untested.
7. Forward pass, config and chat-template code exist. The only test is
   `other_gguf_architectures_keep_source_order`, which checks GGUF loading.
   No reference-output test exists.
8. Gemma 2 logit soft-capping has no WGSL implementation, so that step falls back to CPU.
9. GGUF expert metadata and an MoE forward pass exist. No real MoE model is tested.
   On-demand expert loading ([#387](../../issues/387)) is **not** implemented.
10. Ternary CPU and WGSL kernels exist. No end-to-end BitNet model is tested in CI.
11. CPU dequantization/matvec unit tests in `flare-loader`/`flare-core`. No
    end-to-end comparison with llama.cpp for the Llama family. F16 and Q5_0 layers
    are compared with the f32 model on a small fixture ¹⁴.
12. Each format has a WGSL dequant-matvec kernel compared with CPU in the weekly
    software-Vulkan job. Full models have run on an Apple GPU as Q8_0 and Q4_K_M.
13. A small Q4_K_M fixture (Q4_K and Q6_K, GQA, tied output, Llama 3 RoPE
    factors) is checked against 16 steps of pinned llama.cpp logits: natively on
    every load path in `CI / Test` (`flare-loader/tests/q4km.rs`), in the packaged
    browser runner, and in the software GPU job (native `q4km_fixture.rs` and
    browser WebGPU decode). Llama-3.2-1B-Instruct Q4_K_M and Q8_0 are opt-in
    native CPU tests (`LLAMA32_Q4KM_GGUF`, `LLAMA32_Q8_GGUF`): every greedy token
    over four prompts matches llama.cpp. No real Q4_K_M model has been run on a
    GPU or in a browser. See
    [the fixture README](flare-loader/tests/fixtures/q4km/README.md).
14. The browser loader keeps layer weights packed when the CPU has a kernel for
    them, converts other quantized formats to Q8_0, and runs F16/BF16 layers as
    f32 (4 bytes per weight). `flare-loader/tests/layer_formats.rs` checks Q5_0
    and F16 on every load path against f32, natively. Browser CI runs F32, Q8_0
    and Q4_K_M, and in `layer-formats.mjs` F16 (against llama.cpp logits), Q4_0 and Q5_0
    (against the same values as f32) and mixes of each with Q8_0. SDK preflight
    accepts these as supported, and marks other decodable formats experimental.
    This matrix counts only tested paths, so preflight acceptance alone is not "Tested".
15. `flare-loader/tests/granite.rs` checks a Granite-convention fixture
    (attention scale 1/head_dim) against 16 steps of pinned llama.cpp logits
    on every load path in CI. The same fixture runs in the packaged browser
    runner on WASM CPU and WebGPU, and in `flare-gpu/tests/granite_fixture.rs` on a
    real adapter (opt-in, run on Metal). The official
    Granite 4.2 3B Q8_0 is an opt-in native test (`GRANITE_GGUF`): 19 greedy
    decisions match llama.cpp. The official Q4_K_M was run once in Chromium on an
    M1 Max: 147 of 147 greedy tokens match llama.cpp on WASM CPU, and on WebGPU
    every token up to one near-tie. It needs 2.6 to 2.8 GB of WASM memory. See [GRANITE.md](GRANITE.md).
16. `flare-loader/tests/qwen2.rs` checks a Qwen2-convention fixture (Q/K/V
    biases, tied output, split-half RoPE) against 16 steps of pinned llama.cpp
    logits on every load path, natively and in the packaged browser runner on
    WASM CPU. Dropping the biases fails the reference. The official
    Qwen2.5-0.5B-Instruct Q8_0 is an opt-in native test (`QWEN25_GGUF`, with
    `QWEN25_TOKENIZER` for Hugging Face token IDs): 27 greedy decisions over
    three prompts match llama.cpp, using the copying loader with f32
    projections kept. The GPU paths do not add the biases (the fixture's first
    greedy token was wrong on Metal), so `set_backend` keeps a CPU backend for
    models with attention biases, browser `init_gpu()` returns false, and the
    SDK rejects `backend: 'webgpu'`. See
    [the fixture README](flare-loader/tests/fixtures/qwen2/README.md).
17. A synthetic model mixing Q4_K, Q6_K and Q4_0 runs in `CI / Test`: its logits
    must stay within error bounds of the f32 model (`flare-loader/tests/qwen3_q4.rs`)
    and it must generate deterministically in `NativeEngine` (`flare-native/tests/q4.rs`).
    It is not compared with llama.cpp. Real Qwen3-0.6B Q4_0 and Q4_K_M and Qwen3-1.7B
    Q4_K_M are opt-in native tests (`QWEN3_Q4_GGUF`) that compare greedy text with
    llama.cpp. 1.7B is the limit of `NativeEngine`. In Chromium, 0.6B has
    been run as Q4_0 ²² and timed as Q4_K_M ([experiment 13](docs/experiments.md)).
18. `flare-loader/tests/lfm3.rs` checks random LFM3-convention fixtures in F32
    and Q8_0 (short convolutions, full and sliding attention, partial RoPE)
    against 16 steps of pinned llama.cpp logits, with prompts beyond the sliding
    window and split in several ways. The packaged browser runner repeats this on
    WASM CPU. `flare-gpu/tests/lfm3_fixture.rs` and the same browser runner check
    prompts and decoding on WebGPU, on an Apple GPU and software adapters. The
    official 1.7B Q4_K_M was compared with llama.cpp in Chromium on one Mac only, so
    preflight says experimental. The weights have a
    revenue-limited license. See [LFM3.md](LFM3.md).
19. `flare-loader/tests/nanbeige.rs` checks two untrained Nanbeige-convention
    fixtures, one with Q8_0 layers and one with the official Q4_K_M type mix,
    against pinned llama.cpp logits and greedy tokens on native CPU in CI. The
    packaged browser runner repeats this on WASM CPU.
    `flare-gpu/tests/nanbeige_fixture.rs` and the same browser runner check one,
    two and three loops on WebGPU. Token IDs are checked against Hugging Face,
    including non-ASCII text. The official 3B
    Q4_K_M was compared with llama.cpp in Chromium on one Mac only, so preflight says
    experimental; the native opt-in test (`NANBEIGE_GGUF`) has not been run. The file
    used 3.7 GB of WASM memory with WebGPU and 1,024 tokens, under the 4 GiB limit; the
    SDK refuses contexts above 2048. On WebGPU the weights take about 2.45 GB of GPU
    memory as well. See [the fixture README](flare-loader/tests/fixtures/nanbeige/README.md).
20. `flare-loader/tests/qwen35.rs` checks a fixture with Gated DeltaNet and
    gated full-attention layers, partial rotary positions, a tied output and an
    unused MTP block against 16 steps of pinned llama.cpp logits, with Q8_0 and
    with F32 weights. The packaged browser runner repeats the Q8_0 run on WASM
    CPU on each load path, but not with F32 weights.
    `flare-gpu/tests/qwen35_fixture.rs` and the same browser runner check prompts
    and decoding on WebGPU, on an Apple GPU and software adapters; the native
    test also compares 500 decoded tokens with the CPU. Tokenizer IDs and the
    non-thinking template match Hugging Face on 99 texts. The released
    0.8B Q8_0 was compared with llama.cpp in Chromium on one Mac only, so preflight says
    experimental; the native opt-in test (`QWEN35_GGUF`) has not been run. Images, MTP and
    thinking mode are not supported.
    The recurrent state cannot be shortened, so only a prompt that extends the
    whole previous context reuses it. The browser caps context at 512 tokens
    unless `contextLength` asks for more. FlareKit (`flare-native`) still accepts
    only Qwen3. See
    [the fixture README](flare-loader/tests/fixtures/qwen35/README.md).
21. `flare-loader/tests/gemma4.rs` compares two small untrained fixtures with
    pinned llama.cpp logits in `CI / Test`: F32 (every logit within 0.05, exact
    greedy tokens) and the tensor formats of the official Q4_0 file (within 1.0,
    a coarse check). It covers prompts longer than the sliding window, chunked
    prompts and context reuse. The official E2B Q4_0 was compared with
    llama.cpp in Chromium on one Mac only; the native opt-in test (`GEMMA4_GGUF`,
    `GEMMA4_REFERENCE`) has not been run. Works in
    `flare-cli` and `flare-server`, not in `NativeEngine`. MoE variants are
    refused; images and audio are not implemented. In the browser only the
    tensor formats of the official E2B Q4_0 file are accepted. The 1.3 GB
    per-layer table stays in the stored file and is read one row per token, so
    the SDK needs `cache: true` and OPFS, and refuses before the download
    without them. Browser CI compares the Q4_0 fixture with the same llama.cpp
    logits, on the CPU and on WebGPU. `flare-gpu/tests/gemma4_fixture.rs` compares
    WebGPU with both fixtures in software-GPU CI. The default browser context is 512 tokens. See the [survey](docs/model-survey.md#gemma-4-e2b-in-the-browser) and
    [the fixture README](flare-loader/tests/fixtures/gemma4/README.md).
22. Browser CI re-encodes the Llama fixture as Q4_0 and compares every logit with the
    same values as f32, on WASM CPU (within 0.08) and WebGPU (within 0.005). In Chromium
    on one Mac, Q4_0 files converted from Q8_0 match llama.cpp on WebGPU for all 913
    tokens compared (SmolLM2-360M, Qwen3-0.6B, Llama-3.2-1B, Qwen3.5-0.8B); on the CPU
    some near-ties differ, as they do for Q8_0. The CPU reads Q4_0 prompts about
    half as fast as Q8_0 or Q4_K_M ([experiment 21](docs/experiments.md#21-q4_0-files-of-other-models-in-the-browser)).

### Browsers and platforms

| Environment | Status |
|---|---|
| Chromium 145 (Playwright), WASM CPU | Tested in CI (Linux) and locally (macOS) |
| Chromium + SwiftShader WebGPU | Tested weekly in CI. Software adapter only |
| Chromium 145 + Apple Metal WebGPU (M1 Max) | Packaged checks pass locally (`run.mjs --gpu-system`), including CPU/GPU logit parity and GPU fault recovery. Not in CI (no physical-GPU runner) |
| Firefox 146 (Playwright), WASM CPU | Tested in CI (Linux). Does not start on the macOS 27 beta host (Playwright's Firefox build). WebGPU not tested |
| WebKit 26 (Playwright), WASM CPU | Tested in CI (Linux) and locally (macOS). The offline service-worker step is skipped because Playwright's WebKit drops Cache Storage writes. The SDK's OPFS model cache passes on macOS; on Linux CI worker OPFS is unusable, so model-cache reuse is a reported skip. WebGPU and Safari itself not tested |
| Mobile browsers | Not tested |
| iOS / macOS native (FlareKit, Qwen3 Q8_0 CPU) | Tested on macOS and the iOS simulator in CI. Physical iPhone not qualified ([apple/README.md](apple/README.md)) |

## Performance

### Measured

| Target | Model | Hardware / runtime | Result | Source |
|---|---|---|---|---|
| Native CPU | SmolLM2-135M Q8_0 | Apple M5 Pro, NEON, commit `1c2dd6c` (2026-04-14) | 224 tok/s decode (64 tok) | [BENCHMARK_HISTORY.md](BENCHMARK_HISTORY.md) |
| Native CPU | Llama 3.2 1B Q8_0 | Apple M5 Pro, NEON (2026-04-14) | 38 tok/s decode (16–64 tok) | [BENCHMARK_HISTORY.md](BENCHMARK_HISTORY.md) |
| Native CPU | SmolLM2-135M Q8_0 | ARM64 dev machine, Qwen3 branch (2026-10-02) | 57 tok/s decode (64 tok) | [BENCHMARK_HISTORY.md](BENCHMARK_HISTORY.md) |
| WASM CPU (SDK) | SmolLM2-135M Q8_0 | Apple M1 Max, Chromium 145.0.7632.6, localhost | cached load 0.31 s, prefill ~270 tok/s (TTFT 0.72 s for 101 prompt tokens), 32–38 tok/s decode (before the Q8_0 output head below) | [examples/text-assistant](examples/text-assistant/README.md#results) |
| WASM CPU (SDK) | Qwen3-0.6B Q8_0 | Chromium 145.0.7632.6, macOS, localhost | load 1.3–1.4 s, TTFT 4.5–4.8 s, 3.1–3.2 tok/s decode (f32-activation kernels, before the change below) | [QWEN3.md](QWEN3.md) / [VALIDATION.md](flare-web/tests/browser/VALIDATION.md) |
| Native CPU | SmolLM2-135M Q8_0 | Apple M1 Max, NEON, shared host (2026-12-19) | before → after Q8_0 output head + Q8 kernels at every size: 29–36 → 50–52 tok/s sustained (512 tok), 32–34 → 60–63 tok/s decode (256 tok) | `e2e_bench`, interleaved runs |
| Native CPU | Qwen3-0.6B Q8_0 | Apple M1 Max, NEON, shared host (2026-12-19) | before → after Q8×Q8 kernels + Q8_0 output head: 6.8–7.6 → 16.5 tok/s sustained (512 tok), 7.3–7.8 → 22.8–23.7 tok/s decode (64 tok) | `e2e_bench`, interleaved runs |
| WASM CPU (SDK) | SmolLM2-135M Q8_0 | Chromium 145.0.7632.6 (arm64), M1 Max, shared host (2026-12-19) | before → after Q8_0 output head: decode median 13.8 → 22.3 tok/s over 4 interleaved rounds | [text assistant](examples/text-assistant/) `scripts/measure.mjs` |
| Native CPU | Llama-3.2-1B-Instruct Q4_K_M (Q8_0) | Apple M1 Max, NEON, shared host, provisional (2026-12-24) | 55 (55) tok/s decode, 456 (509) tok/s prefill of 512 tokens | [BENCHMARKS.md](BENCHMARKS.md) |
| WASM CPU | Qwen3-0.6B Q8_0 | Chromium 145.0.7632.6 (arm64), M1 Max, shared host (2026-12-19) | before → after: 0.7–1.1 → 4.5–7.9 decode steps/s; 19-token prefill 14–23 s → 1.5–4.6 s; typed decision warm median 32.5 s → 6.5 s | browser reference runner, [QWEN3.md](QWEN3.md) |
| Native CPU | SmolLM2-135M Q8_0 | Apple M1 Max, NEON, 8 threads, shared host (2026-12-22) | prefill before → after blocked GEMM + tiled attention: pp128 763 → 1818, pp512 426 → 2128, pp2048 126 → 1461 tok/s (2.6× / 5.8× / 11.4×) | `flare-bench`, 3 interleaved rounds, [BENCHMARKS.md](BENCHMARKS.md#cpu-prefill-blocked-gemm-and-tiled-attention-2026-12-22) |
| Native CPU | Qwen3-0.6B Q8_0 | Apple M1 Max, NEON, 8 threads, shared host (2026-12-22) | prefill before → after: pp128 210 → 716, pp512 137 → 609, pp2048 25 → 413 tok/s (3.6× / 4.4× / 16.3×) | `flare-bench`, 3 interleaved rounds |
| WASM CPU (SDK) | SmolLM2-135M Q8_0 | Chromium 145 (arm64), M1 Max, single-threaded WASM (2026-12-22) | TTFT before → after: 128 tok 957 → 685 ms, 512 tok 6.1 → 3.2 s, 2048 tok 59.7 → 21.2 s; decode after a 2048-token prompt 16.9 → 37.6 tok/s | `run.mjs --bench`, 2 interleaved rounds |

These are single-host observations, not regression gates. The April native
numbers predate the correctness fixes in #533 and #539. Hardware and load
differ between the April and October rows, so they are not directly comparable.
The December rows were measured on a host shared with other heavy workloads
(load average 10–30 during the native runs, far higher during browser runs);
only the before/after pairs, run back to back, are comparable. The removed
Apple Silicon f32/Accelerate heuristic was tuned on an M5 Pro in April and has
not been re-measured there.
`benchmarks/baseline.json` still holds placeholder values, and the PR benchmark
job is informational only. Browser WebGPU throughput on physical hardware has
not been measured. Reproduce native numbers with
`cargo run --release -p flarellm-server --example e2e_bench`.

### Estimates

No browser throughput estimates are published. Earlier versions of this README
listed estimates such as "~80 tok/s" and a llama.cpp comparison. Neither had a
recorded run in this repository, so both were removed.

## Why Flare?

|  | Flare | llama.cpp | WebLLM | Transformers.js |
|---|---|---|---|---|
| Browser inference | **Yes** | No | Yes | Yes |
| Native inference | **Yes** | Yes | No | Via Node |
| Single codebase | **Yes** | No | No | No |
| Standard GGUF files | **Yes** | Yes | No (TVM) | No (ONNX) |
| Pure Rust/WASM | **Yes** | C/C++ | C++ (emscripten) | C++ (ONNX RT) |

- **Privacy**: prompts and outputs stay on the user's device.
- **Cost**: no inference servers to run.
- **Offline**: with `cache: true` the SDK keeps the WASM, tokenizer and model in OPFS (verified), and `offline: true` starts with no network once the app's own service worker serves the page and SDK modules. Browser CI checks a fully offline start ([flare-web/README.md](flare-web/README.md#offline-start)).

## Features

Each item states its level of verification. See the [support matrix](#support-matrix) for details.

### Inference engine
- Formats: GGUF (primary) and SafeTensors. Qwen3 SafeTensors auto-inference is rejected.
- 22+ weight formats have CPU dequantization and WGSL kernels. End-to-end
  coverage is listed in the matrix.
- Fused QKV and gate/up projections, online-softmax attention, a zero-allocation
  forward pass, and greedy fused argmax.
- N-gram speculative decoding (`e2e_bench --speculative`).
- Ring-buffer KV cache with Q8 and KIVI-style 2-bit options.
- Progressive inference with a partially loaded model (native core API).
- Byte-level BPE tokenizer ([supported Hugging Face tokenizer.json configurations](flare-core/tests/fixtures/tokenizer/README.md);
  Granite 4.2's lone GPT-2 ByteLevel pipeline is checked against Hugging Face IDs in `flare-loader/tests/granite.rs`,
  and Llama 3's pipeline [here](flare-core/tests/fixtures/llama3/README.md)).
  Native hosts can also build it from GGUF metadata when the model declares
  `tokenizer.ggml.model = "gpt2"` (SmolLM2, Qwen, Llama 3). Unsupported tokenizer types fail at load.
  The browser SDK still needs `tokenizerUrl` for these models.
- Chat templates: Llama3, ChatML, Qwen2.5 (default system prompt), Qwen3 non-thinking, Qwen3.5 non-thinking, Granite 4.2 non-thinking, LFM3 non-thinking, Nanbeige 4.3 non-thinking, Phi3, Gemma, Gemma 4 non-thinking, Alpaca, Raw. No arbitrary Jinja.
- [Constrained JSON generation](JSON.md): schema-subset logit masking in core, the browser SDK (`jsonSchema`) and the server (`response_format`).
- [Tool calling](TOOLS.md): OpenAI-shaped `tools` / `tool_choice` / `tool_calls` in core, the browser SDK and the server.
  Tool names and arguments are constrained to the declared tools' schemas. Qwen3 and Llama 3.x use their official
  templates (byte-for-byte fixture tests); other templates use a generic Hermes-style format. Measured on a 20-case
  Qwen3-0.6B eval, not a quality guarantee.
- [Experimental bounded decisions](DECISIONS.md): scores 2–8 choices with one Qwen3 CPU prefill.

### Compute backends
- **Apple Accelerate** (macOS), **ARM NEON** (incl. `sdot` Q8_0 and Qwen3 f32-activation paths), **x86 AVX2/FMA**: native CPU.
- **WebGPU / wgpu**: GPU-resident decode. Prefill runs on CPU in every validated path.
- **shader-f16 and subgroups** (wgpu 31): requested whenever the adapter reports
  them, natively (Metal, Vulkan, DX12) and in the browser; `backend_info()`
  reports which are active under `gpu_features`. f16 selects the f16 KV cache
  and attention; subgroups select the subgroup attention and batched-matvec
  shaders. Verified against CPU in the weekly GPU workflow: Mesa llvmpipe has
  f16 and subgroups with subgroup size 8, and Chromium SwiftShader WebGPU has
  subgroups but no f16. Also verified locally on Apple M1 Max: native Metal, and
  Chromium 145 WebGPU decode with subgroup size 32. Not verified on other
  physical GPUs or in Firefox/Safari WebGPU ([#386](../../issues/386)).
- **WASM SIMD128**: browser CPU path. Multi-worker matmul via SharedArrayBuffer is opt-in (`wasm_threads`) and not tested in CI.

### Browser / WASM
- Worker SDK (`Flare.init`, `loadModel`, `generate`, `chat`, `cancel`, `reset`, `dispose`) that keeps inference off the UI thread.
- Download progress. The whole GGUF is buffered before parsing; weights are not streamed into the engine.
- Model caching:
  - **SDK cache**: `cache: true` stores model bytes in OPFS through
    `ModelManager` (resumable, verified, atomically published). Where OPFS is
    unavailable, it falls back to Cache Storage. Tokenizer JSON and WASM are fetched online.
  - **Low-level OPFS helpers** (`cache_model`, `load_cached_model`,
    `is_model_cached`, `list_cached_models`, `delete_cached_model`,
    `storage_estimate`) remain in the WASM API. They work in windows and workers.
- GGUF preflight (`Flare.inspectModel`) reads only the header before download.
  See [Model inspection and downloads](#model-inspection-and-downloads).
- **Capability detection only**: `supports_webnn()`,
  `supports_webtransport()` and the speech API checks report browser features.
  No WebNN execution backend or AudioWorklet voice pipeline exists. A
  WebTransport loader (`flare-web/js/webtransport-loader.js`) falls back to `fetch`.
  No WebTransport server ships, and the loader is not in the npm package.

### Native, server and edge
- `flare-server`: OpenAI-compatible HTTP server, including `response_format`
  JSON-schema output and `tools` / `tool_choice` with `tool_calls` responses.
  `tokenizer.json` is optional for GPT-2 BPE GGUFs. SSE tokens are sent as they
  are generated. A client that disconnects, or stops reading for 30 seconds,
  cancels its request and frees the model. `--reuse-context` keeps the last
  conversation's context so that follow-up messages start faster; it is off by
  default and meant for a single user. With tools, SSE sends the content
  and the complete calls after generation.
- `flare-native`: in-process `NativeEngine` with a typed Rust API (see
  [Embedding in a Rust app](#embedding-in-a-rust-app)) and a JSON C ABI used by FlareKit.
- `flare-edge`: synchronous `EdgeEngine` (`from_gguf_bytes`,
  `chat_completion`, `chat_completion_stream`) with JSON handlers for edge
  runtimes. `chat_completion_stream` returns all chunks after generation;
  `chat_completion_stream_with` passes each one to a callback as it is generated.
  No Cloudflare Workers / Spin deployment is built or tested in CI.
- [FlareKit](apple/README.md): iOS 18+/macOS Swift package with verified model
  download, persistent cache and Qwen3 Q8_0 CPU generation. Build the
  XCFramework from source. Qwen3 Metal is not implemented.

## Quick start

### Browser SDK

```bash
npm install @sauravpanda/flare   # 0.4.0 or later
```

The [quick start](docs/quick-start.md) goes from an empty folder to a working chat
page in four steps, without a build step.

Or build it from source and try the demo:

```bash
git clone https://github.com/sauravpanda/flarellm
cd flarellm/flare-web
npm ci
npm run build          # wasm-pack build + TypeScript SDK (dist/ and pkg/)
python3 -m http.server 8000
# open http://localhost:8000/demo/
```

Requires Rust with the `wasm32-unknown-unknown` target, `wasm-pack` and Node 18+.
To use a source build in your own app, run `npm pack` in `flare-web` and install
the tarball. Serve `dist/` and `pkg/` with their relative paths intact.

```js
import { Flare } from '@sauravpanda/flare';

const flare = await Flare.init({
  backend: 'cpu',                       // or 'webgpu' (Llama family; Qwen3 from 0.5.0, Granite 4.2 from 0.6.0)
  cache: true,                          // persist model bytes (OPFS, else Cache Storage)
  tokenizerUrl: '/models/tokenizer.json', // required for GPT-2 BPE models such as SmolLM2
  onProgress: (loaded, total) => console.log(loaded, total),
});
await flare.loadModel('/models/model.gguf');   // Q8_0 recommended; see the matrix

const result = await flare.chat({
  message: 'Hello!',
  maxTokens: 64,
  onToken: text => { document.querySelector('#output').textContent += text; },
});
console.log(result.text, result.stopReason);
flare.dispose();
```

`generate({ prompt, ... })` takes a rendered prompt. `chat({ messages, ... })`
or `chat({ message, system, ... })` applies the model's detected template.
`cancel()` or an `AbortSignal` stops generation cooperatively and keeps the model
loaded; the worker is terminated only if it does not stop within `cancelTimeoutMs`.
`countTokens`, `contextLength` and per-result `timings` are covered in
[flare-web/README.md](flare-web/README.md). Entry points:

| Import | Contents |
|---|---|
| `@sauravpanda/flare` | `Flare`, `FlareError`, plus all low-level WASM exports |
| `@sauravpanda/flare/wasm` | Low-level wasm-bindgen API only (`FlareEngine`, `FlareTokenizer`, …) |
| `@sauravpanda/flare/worker` | The compiled module worker used by `Flare` |

See the [browser SDK guide](flare-web/README.md) for sampling options, errors,
cancellation semantics, CSP/CORS requirements and tokenizer limits. For a
Qwen3 example with pinned model URLs, see [QWEN3.md](QWEN3.md).

### Model inspection and downloads

Before downloading, `Flare.inspectModel(url)` reads only the GGUF header
(with an HTTP Range request, or by cancelling the stream). It runs in a
temporary worker and creates no engine. An instance method `flare.inspectModel(url)` also exists.

```js
import { Flare, ModelManager } from '@sauravpanda/flare';

const report = await Flare.inspectModel('/models/model.gguf');
console.log(report.architecture, report.quantization.dominant,
            report.compatibility.cpu.status, report.memory, report.recommendation);

const flare = await Flare.init({
  contextLength: report.recommendation?.contextLength ?? undefined, // cap the KV cache
  preflight: true,   // default: refuse models that cannot run (e.g. Q5_1 layers) or fit in WASM memory
  manifest: { size: 138_000_000, sha256: '…' }, // optional: verified before caching
  cache: true,
  evict: true,       // evict least-recently-used cached models when quota is short
});
const { cacheError } = await flare.loadModel('/models/model.gguf');
if (cacheError) console.warn('Loaded, but not stored:', cacheError);

const models = new ModelManager();   // OPFS-backed by default
console.log(await models.list(), await models.estimate());
await models.delete('/models/model.gguf');
```

The report covers architecture, quantization mix, trained and engine context,
tokenizer requirements, CPU/WebGPU support level (`supported`,
`experimental` or `unsupported`) and an estimated peak memory. The memory
figure is an **estimate**, not a measurement. `ModelManager` also provides
`download`, `get`, `has`, `evict` and `clear`. Downloads resume with
Range plus ETag/Last-Modified, check the manifest size and SHA-256, and are
published atomically. See the [browser SDK guide](flare-web/README.md) for details.

### Low-level WASM API

Use this only if you need direct control. The SDK handles workers and tokenization for you.

```js
import init, { FlareEngine } from '@sauravpanda/flare/wasm';

await init();
const bytes = new Uint8Array(await (await fetch('/models/model.gguf')).arrayBuffer());
const engine = FlareEngine.load(bytes);
const useGpu = await engine.init_gpu();   // false → stays on CPU

const prompt = engine.encode_text(engine.apply_chat_template('Hello!', ''));
// Browser WebGPU decode must use the async API.
await engine.begin_stream_with_params_async(prompt, 64, 0.7, 0.9, 40, 1.1, 0.0);
while (!engine.stream_done()) {
  const id = await engine.next_token_async();
  if (id === undefined) break;
  output.textContent += engine.decode_token_chunk(id);
}
```

`encode_text` uses the embedded GGUF tokenizer. GPT-2 BPE models need
`FlareTokenizer.from_json(...)` with the original `tokenizer.json`, as the SDK does.

### Native

```bash
git clone https://github.com/sauravpanda/flarellm
cd flarellm
cargo build --release

bash scripts/download_baseline_model.sh                                   # SmolLM2-135M Q8_0
cargo run --release -p flarellm-server --example e2e_bench                  # CPU benchmark
cargo run --release -p flarellm-server --example e2e_bench -- --gpu         # GPU decode
cargo run --release -p flarellm-server --example e2e_bench -- --speculative # n-gram speculative A/B
```

### Embedding in a Rust app

`flare_native::NativeEngine` (crate `flarellm-native`, in this workspace and not
published) is the simplest way to run inference in-process, for example from a
Tauri app. It takes typed requests, returns typed steps with usage and timing,
and supports cancellation between tokens. **Preview scope:** CPU only, dense
Qwen3 models up to 1.7B with Q8_0, Q4_0, Q4_K_M or F32 tensors, and a context of
512 tokens by default and 4,096 at most. `count_tokens()` tells what fits; a full
4,096-token context needs about 1.3 GB besides the weights. For other models, use
the low-level API below.

```rust
use flare_native::{GenerationRequest, LoadOptions, NativeEngine, Step};

let options = LoadOptions { context: 2048, threads: std::num::NonZeroUsize::new(4) };
let mut engine = NativeEngine::load("model.gguf", "tokenizer.json", options)?;

engine.begin(GenerationRequest::prompt("Hello", 64))?;
engine.prefill()?;
loop {
    match engine.next()? {
        Step::Text { text, .. } => print!("{text}"),
        Step::Done { text, reason, usage, .. } => {
            println!("{text}\n{reason:?}: {} tokens", usage.generated_tokens);
            break;
        }
    }
}
```

`generate()` runs the whole loop with an `AtomicBool` cancel flag. Share an
engine as `Arc<Mutex<NativeEngine>>`, because it handles one request at a time.
A panic inside the model returns `EngineError::Panicked`, and the engine then
refuses further calls. See the crate docs in [flare-native/src/lib.rs](flare-native/src/lib.rs).

### Low-level Rust API

```rust
use flare_core::generate::Generator;
use flare_core::model::Model;
use flare_core::sampling::SamplingParams;
use flare_loader::gguf::GgufFile;
use flare_loader::weights::load_model_weights;
use std::fs::File;
use std::io::BufReader;

let mut reader = BufReader::new(File::open("model.gguf")?);
let gguf = GgufFile::parse_header(&mut reader)?;
let config = gguf.to_model_config()?;
let weights = load_model_weights(&gguf, &mut reader)?;
let mut model = Model::new(config, weights);

let params = SamplingParams { temperature: 0.7, top_p: 0.9, ..Default::default() };
let mut gen = Generator::new(&mut model, params);
let tokens = gen.generate(
    &prompt_tokens, 128, Some(eos_id),
    || rand::random::<f32>(),
    |token, _| { print!("{}", decode(token)); true },
);
```

### Examples

- [`examples/text-assistant`](examples/text-assistant/README.md): a private
  summarize/rewrite/extract app built on the worker SDK. It pins a model with a
  checksum manifest, works offline after the first load and supports
  Stop/Retry. It ships 24 held-out eval cases and recorded measurements. Its
  results show that the app and SDK work, and that a 135M model is too weak
  for reliable rewrites and action items.
- [`flare-server/examples/json_extract.rs`](flare-server/examples/json_extract.rs):
  schema-constrained JSON extraction ([JSON.md](JSON.md)).
- [`examples/browser-chat`](examples/browser-chat/README.md): a minimal page
  that checks WASM loading and WebGPU detection. It runs no inference.

### LoRA adapters (merge only)

`FlareEngine.merge_lora(bytes)` / `merge_lora_with_alpha(bytes, alpha)` (and
`Model::merge_lora` in Rust) apply SafeTensors LoRA A/B matrices **into the
base weights in place**. The merge is permanent for that engine instance. To
remove an adapter, reload the model. **Reversible hot-swapping is not
implemented**, and the SDK does not expose LoRA.

### P2P inference primitives (no orchestration)

`FlareEngine.embed_token(id)` returns a token's hidden state.
`FlareEngine.output_projection(hidden)` applies the final norm and output head
to produce logits. These are the **only** split-inference primitives. No public
API runs a sub-range of transformer layers, and no WebRTC peer discovery,
transport or scheduling exists. P2P collaborative inference ([#389](../../issues/389))
is a starting point for experiments, not a working feature.

## Architecture

```
flare-core        Core inference (tensor, model, KV cache, sampling, tokenizer, LoRA merge)
flare-loader      Model loading (GGUF, SafeTensors, quantization, progressive)
flare-gpu         wgpu compute backend + WGSL shaders
flare-simd        WASM SIMD128 CPU fallback
flare-web         Browser SDK + wasm-bindgen API (npm: @sauravpanda/flare)
flare-server      Native server with OpenAI-compatible API
flare-edge        Synchronous engine + JSON API for serverless/edge runtimes
flare-native      In-process NativeEngine: typed Rust API + JSON C ABI (used by FlareKit)
apple/            FlareKit Swift package (iOS/macOS)
```

Crates are published under the `flarellm-*` names (for example `flarellm-core`)
and imported as `flare_core` and so on.

### Memory requirements (estimates)

Approximate weight sizes, not measurements. In the browser the measured WASM
heap after loading Qwen3-0.6B is 1.08 GB for the 639 MB Q8_0 file and 0.70 GB for
Q4_K_M ([QWEN3.md](QWEN3.md)). Without the model cache, the SDK also holds the
downloaded file in memory while loading.

| Model | Q8_0 | Q4_K | KV cache (2K) |
|---|---|---|---|
| 135M | ~140 MB | ~75 MB | ~8 MB |
| 1B | ~1.2 GB | ~600 MB | ~32 MB |
| 3B | ~3.5 GB | ~1.8 GB | ~96 MB |

## Roadmap

Statuses below describe what is delivered and tested on `main`. A closed issue
alone does not mean a feature is supported. Proposed next steps and an audit of
the open issues are in [`docs/milestones.md`](docs/milestones.md).

### Delivered
- [x] CPU inference with GGUF parser, sampling and tokenizer. Llama family, Qwen3 and Granite 4.2 are reference-tested
- [x] Worker-based browser SDK with cancellation, errors and disposal ([#520](../../issues/520), #535)
- [x] Packaged browser CI: real WASM inference in Chromium, plus weekly SwiftShader WebGPU and software-Vulkan jobs (#537)
- [x] Correctness fixes: final prompt token (#533), GGUF Q/K RoPE layout (#539), SmolLM2 tokenizer boundaries (#538), WebGPU attention limits (#536), generated JS syntax (#534)
- [x] Qwen3-0.6B Q8_0 on native and WASM CPU (#540)
- [x] Qwen3 up to 1.7B with Q4_0 and Q4_K_M weights on native CPU. An opt-in test compares its text with llama.cpp (#568)
- [x] Llama-family Q4_K_M on native CPU, matching llama.cpp, with prefill at 80–90% of the Q8_0 speed on an M1 Max ([#441](../../issues/441), #577, #582)
- [x] Qwen2.5 on native and WASM CPU with independent references ([#448](../../issues/448)); GPU is refused because the GPU paths do not apply Q/K/V biases
- [x] Granite 4.2 3B: Q8_0 on native CPU, and Q4_K_M in Chromium on CPU and WebGPU ([GRANITE.md](GRANITE.md), [survey](docs/model-survey.md))
- [x] Liquid LFM3 text architecture on CPU and WebGPU, native and browser, with the official 1.7B weights checked in Chromium; they have a revenue-limited license ([LFM3.md](LFM3.md))
- [x] Nanbeige 4.3 architecture on CPU and WebGPU, native and browser, with the official 3B weights checked in Chromium ([survey](docs/model-survey.md))
- [x] Native iOS/macOS FlareKit with model caching and Qwen3 CPU inference (#544)
- [x] Native server with an OpenAI-compatible API
- [x] Apple Accelerate, NEON `sdot` and AVX2 CPU paths
- [x] N-gram speculative decoding and KIVI 2-bit KV cache
- [x] LoRA **merge** (permanent, in place) ([#390](../../issues/390))
- [x] OPFS model caching: the SDK's `ModelManager` and the low-level helpers ([#394](../../issues/394), [#523](../../issues/523))
- [x] GGUF preflight inspection, memory estimate and resumable verified downloads ([#523](../../issues/523), #547)
- [x] Cooperative cancel that keeps the model loaded, chunked prefill, `countTokens` and per-result timings (#551)
- [x] Fully offline browser startup ([#532](../../issues/532))
- [x] Constrained JSON decoding with a JSON Schema subset in core, the SDK and the server ([#524](../../issues/524), #552)
- [x] Tool calling with schema-constrained arguments in core, the SDK and the server ([TOOLS.md](TOOLS.md))
- [x] Typed public Rust API on `NativeEngine` (#550)
- [x] GPT-2 byte-level BPE tokenizers built from GGUF metadata on native (#549)
- [x] Private text-assistant example with task evaluations ([#531](../../issues/531), #548)

### Partial / experimental
- [ ] WebGPU prefill and decode ([#510](../../issues/510)). Llama-family models only, and no physical-GPU CI exists
- [ ] WebGPU subgroup shaders. Verified on software adapters (llvmpipe, SwiftShader) and Apple M1 Max only; other GPU vendors untested ([#386](../../issues/386))
- [ ] Edge runtime: `flare-edge` engine exists, but no Workers/Spin deployment is tested ([#392](../../issues/392))
- [ ] Mistral, Phi-3, Gemma 2, MoE and BitNet. Code exists without reference tests ([#448](../../issues/448))
- [x] Qwen3.5 text models on CPU and WebGPU, native and browser, with the released 0.8B weights checked in Chromium ([survey](docs/model-survey.md))
- [x] Gemma 4 E2B text models on CPU and WebGPU, native and browser, with the official Q4_0 weights checked in Chromium ([survey](docs/model-survey.md#gemma-4-e2b-in-the-browser))
- [x] Browser Q4_0 weights ([#529](../../issues/529))
- [ ] Clean browser performance baseline. Runs on an Apple M1 Max are recorded, but the machine was busy ([BENCHMARKS.md](BENCHMARKS.md), [#532](../../issues/532))
- [x] Publish the SDK in an npm release (0.4.0, [#447](../../issues/447))

### Not implemented
- [ ] LoRA hot-swapping (reversible adapter switching)
- [ ] WebNN execution backend. Only detection exists ([#388](../../issues/388))
- [ ] P2P orchestration over WebRTC. Only embed/output primitives exist ([#389](../../issues/389))
- [ ] MoE on-demand expert loading from OPFS ([#387](../../issues/387))
- [ ] WebTransport weight streaming with a server ([#397](../../issues/397))
- [ ] AudioWorklet voice pipeline. Only speech API detection exists ([#395](../../issues/395))
- [ ] Qwen3 on more GPUs than Apple's

See all [open issues](../../issues) for the full backlog.

## Building

```bash
cargo build --release                                   # native
cargo test --workspace                                  # Rust tests (GPU tests are #[ignore]d)
cargo clippy --workspace --all-targets -- -D warnings   # lint
wasm-pack build flare-web --target web                  # WASM bindings only
(cd flare-web && npm ci && npm run build && npm run test:sdk)  # SDK + tests
wasm-pack build flare-web --target web --features wasm_threads # multi-worker WASM (experimental)
./scripts/build_pgo.sh                                  # PGO build (needs llvm-tools-preview)
```

To run the browser CI checks locally, see [flare-web/tests/browser/README.md](flare-web/tests/browser/README.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

MIT OR Apache-2.0
