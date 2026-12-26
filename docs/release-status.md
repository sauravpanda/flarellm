# Browser release status (#520, #532)

Audit of the acceptance checkboxes in [#520](https://github.com/sauravpanda/flarellm/issues/520)
and [#532](https://github.com/sauravpanda/flarellm/issues/532) against `main`
at `8465bf9` (2026-12-16, after #547), updated for the SDK polish change that
adds cooperative cancellation, the fully offline start, `countTokens` and timings.
Rows about #522, #529 and 4-bit models were updated on 2026-12-24. **Done** means code and tests on `main` satisfy the
box. **Partial** means some of it is delivered and the rest is named. **Open**
means not started or not delivered. The audit edits no issues.

## #520: Worker-backed browser SDK

| Acceptance box | Status | Evidence |
|---|---|---|
| ESM entry for a high-level engine, packaged worker entry, low-level WASM preserved | Done | #535. `flare-web/package.json` exports `.`, `./wasm`, `./worker`. `js/index.ts` re-exports the WASM bindings |
| Real GGUF load, tokenization, chat templates, generation, UTF-8-safe streaming in the worker | Done | #535 `js/worker.ts` (`FlareEngine.load`, `FlareTokenizer.from_json`, `decode_token_chunk`). Correctness fixes #533/#538/#539. Real-model parity: SmolLM2-360M and Qwen3-0.6B ([VALIDATION.md](../flare-web/tests/browser/VALIDATION.md)) |
| Progress, sampling options, cancellation, errors, explicit disposal | Done | #535. `onProgress` (now with `{ asset, source }`: cache hit vs network), sampling fields, `cancel()`/`AbortSignal`, `FlareError` codes, `dispose()`. Generation results carry `timings`. Tests in `tests/sdk.test.mjs`, `tests/worker.test.mjs` |
| Request correlation; concurrent requests; cancellation during load/prefill/decode | Done | Request IDs, `BUSY` rejection (#535). Cancellation is cooperative: chunked prefill (`prefill_step`, ~100 ms slices) and decode yield to the worker's message loop, so the model stays loaded. Worker termination is the fallback after `cancelTimeoutMs`, and cancelling a load terminates immediately. CI checks load → generate → cancel → generate with no reload. Chunked prefill is tested natively and in the worker protocol tests; the browser fixture's 32-token context is too short for a multi-chunk prefill, so long-prefill cancellation on a real model stays a manual check |
| Capability detection and cache access inside workers | Done | #535. OPFS/capability helpers use `js_sys::global()` (`flare-web/src/lib.rs`). The SDK cache uses OPFS (`ModelManager`, #547), falling back to Cache Storage |
| Compile/typecheck wrapper, remove handwritten declarations, derive binding types | Done | #535. `npm run build:sdk` (strict `tsc` against generated `pkg/`). `tests/browser/consumer-typecheck.mts` |
| npm tarball in a browser consumer: load → real streamed answer → cancel → dispose | Done | CI uses a synthetic model (#537, `CI / WASM build`). The real-model check is manual and opt-in (#539, #540; VALIDATION.md) |
| Quick start and demo use the supported SDK, UI responsive | Done | #535 `demo/index.html` imports `Flare`. The README quick start (#522) must be built from source until a release |

**Can #520 be closed?** Yes. Every box has an implementation and tests on
`main`. Known model and format limits are tracked elsewhere: #529 (browser
Q4_0) and publication (#447). One caveat: the real-answer
end-to-end check is manual, not CI. If the box requires CI with a real model,
keep #520 open or move that requirement into #532 §3.

## #532: Reliable browser release

### 1. Establish correct generation

| Box | Status | Evidence |
|---|---|---|
| #518 duplicate final prompt token | Done | #533 (issue closed) |
| Triage #526, #527, #528, #530 | Done | #539 (Q/K RoPE), #536 (attention limits), #534 (JS syntax), #538 (tokenizer). All four issues closed |
| Pinned baseline model/tokenizer + reference; token IDs, first-token logits with tolerances, short greedy generation | Done | SmolLM2-360M Q8_0 and Qwen3-0.6B Q8_0 against pinned llama.cpp `f3f1a8f`. HF tokenizers 0.22.2 IDs. Tolerances in `flare-loader/tests/fixtures/{rope,qwen3}/README.md`. Small fixtures run in CI; full models are opt-in |

### 2. Ship the browser SDK and migrate the demo

| Box | Status | Evidence |
|---|---|---|
| #520 | Done | See the table above (#520 is still open) |
| Route WebGPU decoding through the async API | Done | `worker.ts` uses `begin_stream_with_params_async` / `next_token_async`. `demo/advanced.html` keeps the old low-level path |
| Cancellation during load, prefill and decode | Done | Cooperative between prefill chunks and decode steps; termination only as a timeout fallback and for loads. CI covers decode cancellation without reload and download abort. Long-prefill cancellation on a real model is a manual check (`tests/browser/consumer.mjs`) |
| Demo and quick start use the same SDK | Done | #535 demo. README quick start corrected (#546, #522) |

### 3. Make browser correctness and performance observable

| Box | Status | Evidence / remaining |
|---|---|---|
| #521 actual browser inference and GPU checks with pass/skip reporting | Done (issue closed) | #537. CI now also runs the packaged checks in Firefox and WebKit (CPU); on Linux WebKit the model-cache reuse stage is a reported skip (no usable worker OPFS). Chromium + Apple Metal WebGPU passes locally (`--gpu-system`). Per-browser results and skips in `tests/browser/README.md#browsers---browser`. Remaining: physical GPU in CI, GPU prefill, Firefox/Safari WebGPU, real Safari, more quantizations |
| Verify fresh install, load, first output, cancel, second request, reset/dispose, **cached offline reload** | Done | All steps are in CI. The offline phase of `tests/browser/run.mjs` warms the caches, kills the server, sets the context offline and reloads. It then runs init → load → generate with the WASM, tokenizer and model from the SDK's OPFS cache, the page and SDK modules from a service worker, and asserts that no request reached the network |
| Cold/cached load, TTFT, decode throughput, peak memory | Partial | Load/TTFT/tok/s for tiny models in CI artifacts; the SDK now reports `timings` (load, TTFT, prefill/decode tok/s, total) on every generation. Qwen3 manual numbers in QWEN3.md. **Peak memory not measured** (only WASM heap capacity) |
| Replace placeholders in `benchmarks/baseline.json`; establish variance | Partial | Harness done: `flare-bench` (median/p90 over N runs, raw samples), `scripts/bench_vs_llamacpp.sh`, browser `run.mjs --bench` (cached + warmed, CPU and WebGPU), all recording load and CPU idle. The only run so far was on a busy machine and is provisional; `baseline.json` stays placeholder until `scripts/record_baseline.sh` runs on an idle machine |
| Correctness and task quality as release gates | Partial | Correctness fixtures gate CI. Task-quality gates depend on #531 |

### 4. Prove usefulness with one application

| Box | Status | Evidence |
|---|---|---|
| #531 private text assistant with scored evaluation set | Partial (issue open) | #548: `examples/text-assistant`, 24 held-out cases with a rubric. It now uses `countTokens` and cooperative Stop. Model quality is below the bar (3 of 19 generated cases accepted with SmolLM2-135M); quality work continues in #524 |
| Record task quality, latency, failures, acceptance/retry | Done | #548 README results, a local trial log (accept/reject, retries, timings) and `scripts/measure.mjs`. `GenerationResult.timings` is recorded with each run |

### 5. Align loading behavior and support documentation

| Box | Status | Evidence |
|---|---|---|
| #523 compatibility inspection, memory preflight, resilient loading, cache integrity | Done | #547: `Flare.inspectModel`, the `preflight`/`contextLength`/`manifest`/`evict` options, and `ModelManager` (resumable, SHA-256 verified, atomic OPFS cache) |
| Fetch/cache in workers; document actual loading and the incremental API | Partial | Worker access done (#535, `FlareProgressiveLoader` uses `js_sys::global`). Docs now state that the full GGUF is buffered before parsing (flare-web/README.md, README). **No API supports incremental loading into the engine** |
| #522 tested model/quant/backend/browser matrix and executable setup | Partial | README support matrix and build-from-source quick start are on `main` (#546), and cover 4-bit and Qwen3-1.7B. Remaining: a quick start from the published package. The quick start uses `npm pack`, because the published 0.2.21 package lacks the SDK (#447) |
| Account for #529 before advertising browser Q4_0 | Done | Preflight refuses browser Q4_0 before downloading (#547), and the README matrix marks it **Unsupported**. #529 (external author) is still open; a Q4_0 SmolLM2-135M has since loaded and generated in the WASM build under Node, but no browser test exists |

### Release acceptance (summary)

Still needed before #532 can close:

1. An npm release containing the SDK (#447). Today a new consumer cannot
   install it from npm. The 0.3.0 publish failed for lack of an npm token; the
   workflow now uses npm Trusted Publishing (GitHub OIDC, no secret), which
   needs `npm-publish.yml` registered as a trusted publisher in the package's
   npm settings before a manual `Publish to npm` run with `dry_run` unchecked.
2. ~~Fully offline reload, with WASM, tokenizer and model all served from cache.~~
   Done: `cache: true` / `offline: true`, checked in browser CI.
3. Reproducible measurements on named hardware: run `scripts/record_baseline.sh`
   on an idle machine to replace `baseline.json` (the harness exists), add peak
   memory, and measure physical-GPU WebGPU.
4. Task quality that meets the #531 rubric (the example exists, #548; the pinned
   135M model does not meet the bar, see #524).
5. A decision on #529: fix it, or keep refusing Q4_0 at preflight.

## Model coverage after the 0.3.0 work

A survey of small open-weight models released in 2026 is in
[model-survey.md](model-survey.md). Granite 4.2 3B was added with independent
references ([GRANITE.md](../GRANITE.md)). Its real weights
run natively (Q8_0) and in Chromium on the CPU and GPU (Q4_K_M). Qwen2.5 is now verified on native
and WASM CPU (#448). Its GPU path is refused because the GPU kernels do not
apply Q/K/V biases. Phi-3 remains unverified. LFM3 ([LFM3.md](../LFM3.md))
and Nanbeige 4.3 are fixture-tested on CPU and WebGPU, native and browser, and their
official Q4_K_M weights match llama.cpp in Chromium, apart from near-ties. The same holds
for the official Gemma 4 E2B Q4_0, on the CPU and GPU.
Q4_K_M is checked against llama.cpp on a fixture in native, browser and software-GPU
CI, and on Llama-3.2-1B natively (#577). Qwen3 up to 1.7B runs with Q4_0 and Q4_K_M
on native CPU (#568); 4-bit Qwen3 is untested in the browser. Qwen3.5 text models
run on CPU and WebGPU, native and browser, and match llama.cpp on a fixture. The
released 0.8B Q8_0 matches it in Chromium.
