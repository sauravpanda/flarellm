# Installed package browser check

Build WASM and the SDK first. Install the actual tarball into a retained consumer:

```sh
node .github/scripts/check_wasm_package.mjs /tmp/flare-consumer
cp /absolute/path/tokenizer.json /tmp/flare-consumer/tokenizer.json
python3 flare-web/tests/browser/serve.py /tmp/flare-consumer /absolute/path/model.gguf
```

Open `http://127.0.0.1:8520` in an existing Chrome instance and call `await run()`
from its console (or through an authorized CDP harness). Results appear on the
page and in `window.validation`. Call `run('webgpu')` separately to exercise
async GPU decode. A running UI tick counter checks main-thread responsiveness.
The model stays local. No automated model download or browser launch is involved.

Coverage: failed initialization and load, download progress, actual inference
chunks/result equality, cooperative cancellation after a decoded token, a follow-up
request without a model reload, reset, cancellation while a long prompt prefills
(also without a reload), BUSY rejection, slow download
abort, reload, disposal, and Unicode bytes from the installed WASM binding.
The fixture defaults to `/tokenizer.json`; pass a second argument
`null` to `run('cpu', null)` for a supported embedded SentencePiece vocabulary.
Output quality is deliberately reported separately from lifecycle assertions;
these checks do not establish parity with a reference engine.

## GPU storage and decode regressions (#527)

After installing the packed consumer above, generate the small deterministic
model fixture (no downloads):

```sh
python3 flare-web/tests/browser/make_gpu_fixture.py /tmp/flare-consumer/fixture.gguf
```

In the consumer page's console, run these modes in separate module workers:

```js
for (const mode of ['normal', 'fixture', 'fixture-f32', 'adapter16', 'device16', 'pipeline', 'dispatch', 'dispatch-decode']) {
  const result = await new Promise((resolve, reject) => {
    const worker = new Worker('./gpu-regression.mjs', { type: 'module' });
    worker.onmessage = ({ data }) => { worker.terminate(); resolve(data); };
    worker.onerror = error => { worker.terminate(); reject(error); };
    worker.postMessage({ mode });
  });
  console.log(result);
  if (!result.passed) throw new Error(result.failure);
}
```

The `normal` mode requires the local real model and tokenizer. It checks eight
steps of GPU prefill and decode, and records tokens and logit
statistics. `fixture` and `fixture-f32` compare five CPU/GPU steps with absolute
plus relative tolerance `0.002 + 0.002 * abs(cpu_logit)`, with the prompt in one
pass and in chunks, and check that prefill dispatches GPU work. The generated two-layer
Q8_0 fixture has deterministic nonzero weights, 128-wide square tensors with Q/K exported in GGUF adjacent-pair order, two 64-element heads, and a 128-token vocabulary.
The f32 mode omits the optional shader-f16 device feature to exercise f32 KV.

Fault modes override browser APIs only inside their dedicated worker:

- `adapter16`: report a 16 KiB adapter; initialization must return false before
  requesting a device.
- `device16`: force a 16 KiB device despite a capable adapter. It must generate
  the CPU sequence on the GPU, whose kernels need no more than that.
- `pipeline`: replace the attention entry point with a missing name.
- `dispatch`: exceed the maximum workgroups per dimension in the prefill.
  In both modes the prompt must continue on the CPU with the CPU sequence and no
  error.
- `dispatch-decode`: the same fault in the first decode step.

Decode failures must reject after the prefill token, emit no failed GPU
token, clear stale logits and the stream, switch to CPU, and generate the same
CPU sequence after a fresh prefill. No validation errors may escape their scopes.
Native error recovery tests require a real adapter:

```sh
cargo test -p flarellm-gpu --test decode_errors -- --ignored --nocapture
```

## Automated installed-package coverage (#521)

The ordinary `CI / WASM build` job now drives Chromium from the locked Playwright
version in `flare-web/package-lock.json`. It installs the npm tarball with the
same consumer checker above. No external model downloads or private paths are
needed:

```sh
wasm-pack build flare-web --target web --no-opt
npm ci --prefix flare-web
npm run build:sdk --prefix flare-web
node .github/scripts/check_wasm_package.mjs /tmp/flare-consumer
python3 flare-web/tests/browser/make_ci_fixture.py /tmp/flare-consumer
(cd flare-web && npx playwright install --with-deps chromium)
node flare-web/tests/browser/run.mjs /tmp/flare-consumer
```

For an already running local Chrome, serve with `serve.py ... --ci`, then call
`await runCI()` in the consumer page, or `await runCI({gpu: true})`. Each GPU
fault uses a disposable worker. The CI driver launches a fresh browser/context;
it never attaches to user tabs. Set `BROWSER_PORT` or `BROWSER_ARTIFACTS` to change
its localhost port or artifact directory.

### Browsers (`--browser=`)

`run.mjs` takes `--browser=chromium` (default), `firefox` or `webkit`. Firefox and
WebKit run the CPU path only; `--gpu`/`--gpu-system` are Chromium-only.
`--gpu-system` launches Playwright's full Chromium (new headless mode), because the
headless shell exposes no system adapter on macOS. Results on 2026-12-19:

| Browser | Where | Result |
|---|---|---|
| Chromium 145, CPU | CI (Linux), local macOS 27.0.1 (M1 Max) | Pass |
| Chromium 145, Apple Metal WebGPU | local M1 Max, `--gpu-system` | Pass: GPU fixture, f32 KV, adapter/device/pipeline/dispatch faults. The adapter offers `subgroups`; the device does not request it |
| Firefox 146 (Playwright) | CI (Linux) | Run in CI. Locally the Playwright Firefox build hangs at startup on macOS 27.0.1 (`RenderCompositorSWGL failed mapping default framebuffer`), with or without its sandbox, so it is a local skip |
| WebKit 26 (Playwright) | CI (Linux), local macOS | Pass, except the offline service-worker phase (skipped); on Linux, model-cache reuse is also skipped (no usable worker OPFS) |

WebKit notes. An ephemeral Playwright WebKit context rejects OPFS
(`UnknownError`) and does not share Cache Storage between workers, so `run.mjs`
uses a persistent profile for WebKit. In that profile OPFS works but Cache
Storage drops writes, which the app-shell service worker of the offline phase
depends on; that phase is recorded as skipped. On macOS, WebKit keeps OPFS
outside the profile directory, so the driver clears origin storage before each
run. Running WebKit uncovered an SDK bug, now fixed: WebKit implements only
`FileSystemHandle.move(directory, name)`, and the one-argument call broke every
cached download in Safari. Before the cache-reuse stage, `opfs-probe.mjs` checks
worker OPFS the way the SDK uses it. If WebKit has no usable OPFS (Playwright's
Linux build in CI), the SDK falls back to Cache Storage, which WebKit does not
share between workers, so the stage is recorded as `skipped` with the probe's
error and `modelCacheStore` in the report gives the reason. Any other browser,
or WebKit with usable OPFS, must pass it.

### Fixture and assertions

`fixture.json` pins SHA-256 for the generated 370 KiB GGUF and synthetic tokenizer,
prompt IDs, greedy sampling settings, regression token IDs and logit tolerances.
Generation verifies checksums; the driver verifies them again before launching.
The GGUF uses the existing deterministic two-layer generator: F32 embeddings,
norms and output plus Q8_0 layer matrices. It is redistributable under the repo
license. No trained weights are downloaded. The tokenizer deliberately maps the
first three generated tokens to the three bytes of `€`; actual WASM worker
inference must stream two empty chunks then the complete character.

Assertions cover worker init/load errors, download progress, actual CPU generation,
stream/result equality, token-boundary Unicode, `countTokens`, `contextLength`,
generation timings, progress sources (cache vs network), cooperative cancellation
with no model reload afterwards, reset, BUSY rejection, download abort, disposal,
and 27 prompt + 5 generated tokens at the 32-token context boundary. The CPU CI job
disables GPU and verifies no adapter exists. Cache coverage constructs a fresh
worker with the model download returning HTTP 503.

**Offline start.** After the main run, `run.mjs` opens `offline.html`, which
registers an app-shell service worker (`offline-sw.js`) and precaches only the
page and `Flare.assetUrls().modules`. It then loads and generates once online so
the SDK stores the WASM, tokenizer and model in OPFS. The driver then kills the
HTTP server, calls `context.setOffline(true)` and reloads. `Flare.init({ offline:
true })` → `loadModel` → `generate` must reproduce the pinned tokens, with every
progress event from the cache. An uncached model must fail with reason `OFFLINE`,
and no request may reach the network.

The fixture's 32-token context is too short to exercise multi-chunk prefill
cancellation in the browser. Chunked prefill is covered by native tests
(`forward_prefill_chunk`, `prefill_step`) and the worker protocol tests; the
manual real-model check (`consumer.mjs`) cancels a long prefill.

These are synthetic regression expectations from Flare, **not an independent
trusted generation reference**. `referenceImplementation` is explicitly null.
They do not establish real-answer quality. Original tokenizer parity is checked
separately by the independent fixtures described below.

### GPU jobs and capability requirements

`GPU correctness (software Vulkan)` runs weekly, on workflow dispatch, and on PRs changing that workflow:

- Native: Ubuntu 22.04 + Mesa software Vulkan; executes all ignored `flarellm-gpu`
  library/integration tests through `.github/scripts/run_gpu_tests.py`.
  It discovers ignored tests from Cargo's actual test executables and runs each
  in a separate process, serially, with a 120-second per-test timeout. Crashes,
  timeouts and assertions remain failures, but cannot hide the remaining tests.
  Per-test logs and `results.json` record every pass/failure/not-run state. `FLARE_REQUIRE_GPU=1` converts
  the integration helper's optional adapter skip into an explicit failure.
  Existing unit tests and decode error tests already require an adapter.
  Device creation caps buffer limits at the adapter's advertised values (up to
  1 GiB); the previous unconditional 1 GiB binding request prevented llvmpipe's
  128 MiB adapter from running even tiny kernels. Large-model sharding on these
  lower-limit adapters is not certified by the tiny fixtures.
- Browser: pinned Chromium + SwiftShader, requiring WebGPU initialization. It runs
  f16/default and forced f32 KV comparisons and adapter/device storage, invalid
  pipeline and oversized-dispatch fault regressions against the generated model.
  A missing/insufficient adapter fails, not skips. Default mode uses f16 only
  when the adapter offers it; features are recorded, not assumed.

There were zero repository self-hosted runners when this was implemented. These
jobs use hosted runners and software adapters for correctness only. Physical GPU
coverage needs an available managed runner and remains outstanding. The browser
compares all logits over GPU prefill + four GPU decode steps with
`abs(gpu-cpu) <= 0.002 + 0.002 * abs(cpu)`. The Q4_K_M reference covers mixed
quantized layers; GPU context boundaries remain outside these fixtures. No tolerance is widened to hide failures.
Known native SiLU tolerance and resident shader issues described in VALIDATION.md
remain unresolved on the affected native platforms. The configured Ubuntu 22.04
Mesa 23.2.1 / LLVM 15 stack passes all 44 ignored tests. Ubuntu 24.04's Mesa 25.2.8 /
LLVM 20 stack crashes in Q3_K/Q6_K kernels even with serial execution and LLVM
optimization disabled; it is not the supported native CI stack. See VALIDATION.md
for the comparison. Revalidate all tests before upgrading the runner/driver.

### Reports and performance

Artifacts include `result.json`, console/network/server logs, a screenshot and a
Playwright trace; native jobs preserve adapter/platform/compiler metadata and
full test output. The result reports which browser ran (the others are `not run`),
CPU-job GPU skips and required-GPU failures. Rust tests print their ignored counts.
Load milliseconds, TTFT (first token event, which may be an incomplete UTF-8
character), and decode tokens/second exclude setup. These tiny-model measurements
are informational: hosted runner variance and software GPUs are unsuitable for
physical GPU performance gates. Gather repeated baselines on a stable physical
runner before adding thresholds. No speed threshold is enforced.

Remaining #521 work: independent generation reference fixtures, additional tokenizer
configurations, more quantization/context coverage,
other browser/platform configurations, physical adapters and stable performance
baselines. This change deliberately references rather than closes #521.

The ordinary job also runs `run.mjs ... --gpu --disable-adapter` and requires an
explicit missing-WebGPU error and exit 1. This deliberate failure has its own
artifact subdirectory; setup failures cannot satisfy that assertion. For a
checksum negative test, alter `fixture.gguf` in a disposable consumer and run the
driver: it must exit 1 with `Fixture checksum: fixture.gguf` before browser startup.

## Independent SmolLM2 tokenizer parity (#530)

Every ordinary packed-consumer run also executes `tokenizer-parity.mjs` through
the installed `FlareTokenizer` WASM binding. It compares 81 cases / 498 IDs with
Hugging Face tokenizers 0.22.2 expectations, verifies the reduced JSON checksum,
checks unsupported-pipeline errors, and reproduces the old incorrect IDs by
explicitly selecting legacy (null pre-tokenizer) behavior. Failures propagate
through the existing report/trace/exit-status path. GPU runs use the same check;
no model inference or GPU is needed for tokenizer parity.

The ~18 KiB committed subset preserves original IDs and all relevant merges,
including forbidden cross-boundary merges for the negative controls. It is
verified independently against the full original during fixture generation.
See [provenance, regeneration and supported semantics](../../../flare-core/tests/fixtures/tokenizer/README.md).
CI requires no downloads or Python tokenizer installation. The older synthetic
inference fixture's `referenceImplementation: null` remains accurate.

To additionally test the full, checksum-pinned original JSON with the same runner:

```sh
ORIGINAL_TOKENIZER_JSON=/absolute/path/tokenizer.json \
  node flare-web/tests/browser/run.mjs /tmp/flare-consumer
```

This adds a separate full-original stage to the report. The runner copies the
verified file into the consumer. In a manually served consumer with that file,
call `await runCI({originalTokenizer: true})`.

## Independent GGUF Q/K reference (#526)

The same packed-consumer runner now checks a checksum-pinned GQA model against
16 steps of external llama.cpp logits and tokens. It exercises bulk raw loading,
chunked raw loading, progressive f32 loading and separate raw attachment. GPU
runs cover GPU prefill and decode with default and forced-f32 KV. Source, pinned
revision, regeneration, tolerances and limitations are documented in
`flare-loader/tests/fixtures/rope/README.md`.

The earlier lifecycle fixture retains its exact token expectations. Its generator
now interleaves the original split-half Q/K rows when writing GGUF, so the new
loader restores exactly the original model weights. Only the GGUF checksum
changes; no generated token expectations were replaced.

An optional real-model comparison uses local assets and the same runner:

```sh
ORIGINAL_TOKENIZER_JSON=/path/to/tokenizer.json \
REFERENCE_MODEL_GGUF=/path/to/smollm2-360m-instruct-q8_0.gguf \
REFERENCE_LOGITS_JSON=/path/to/full.reference.json \
node flare-web/tests/browser/run.mjs /tmp/flare-consumer
```

The committed `smollm2-reference.json` can also serve as `REFERENCE_LOGITS_JSON`
for selected-logit checks. Add `--gpu` for hosted Linux SwiftShader, or
`--gpu-system` to use the system adapter in isolated Chromium. Adapter fields,
features and each actual backend are included in the report. These options
launch a dedicated test browser and do not touch existing user tabs. Real-model
checks require the original tokenizer checksum and verify the exact prompt IDs.

## Qwen3

The same CI runner includes the independent Qwen3 GQA/QK-normalization fixture
and original-tokenizer subset. GPU jobs verify its explicit CPU fallback.
See [Qwen3 reproduction](../../../QWEN3.md) for opt-in full-model, original
tokenizer, normal/chunked loading and repeated SDK chat checks.

## Browser benchmark (`run.mjs --bench`)

Throughput of the installed SDK in Playwright Chromium, on the CPU (WASM) and
WebGPU backends. Build and install the consumer as above, place the models
locally, then:

```sh
node .github/scripts/check_wasm_package.mjs /tmp/flare-consumer
node flare-web/tests/browser/run.mjs /tmp/flare-consumer --bench
```

Defaults: SmolLM2-135M Q8_0 (`models/smollm2-135m-instruct-q8_0.gguf` with its
Hugging Face `tokenizer.json` at `models/smollm2-135m-tokenizer.json`; the SDK
requires the original tokenizer for byte-level BPE GGUFs) and
Qwen3-0.6B Q8_0 (`models/Qwen3-0.6B-Q8_0.gguf` with
`models/qwen3-0.6b-tokenizer.json`), prompts of 128/512/2048 tokens, 64
generated tokens, 3 measured runs after one warmup, both backends. Override
with `BENCH_MODELS`, `BENCH_PROMPTS`, `BENCH_GEN`, `BENCH_BACKENDS`,
`BENCH_REPS`, `BENCH_WARMUP`, `BENCH_CHUNKED`, `BENCH_OUT` (see
`bench-driver.mjs`). The bench runs full Chromium in new headless mode
(`BENCH_CHANNEL=chromium`; an empty value selects Playwright's headless shell,
which refuses `measureUserAgentSpecificMemory`). Use `BENCH_HEADED=1` if
headless Chromium exposes no WebGPU adapter.

Storage is emptied before each model x backend, so `firstLoad` is a cold
download from the local server. The model is then reloaded from the SDK's OPFS
cache by a fresh worker; that cached load is the timed one.
Prompts are deterministic word salad trimmed with `countTokens` to the target
length (BOS included). Generation is greedy. Reported per test: TTFT, prefill
tok/s and decode tok/s from the SDK's `GenerationTimings`, and inter-token
latency measured from `onToken` arrivals on the page (worker→page messaging
included), each as median and p90 (slow tail). The adapter's vendor,
architecture, features and key limits are recorded. Output goes to
`benchmarks/browser/<date>-<host>.json`; compare it with
`./scripts/check_perf_regression.sh --browser`.

Each SDK row also has `memory`: the browser process tree's idle and peak RSS
(`treeRss`), the SDK worker's WASM heap high-water mark (`wasmHeapBytes`) and
`measureUserAgentSpecificMemory()` (`uaMemoryBytes`, or `uaMemoryError`); the
bench server sends COOP/COEP (`serve.py --isolate`) so the page is isolated.
Method and limits: [BENCHMARKS.md](../../../BENCHMARKS.md#peak-memory-method-and-limits).

Engine rows (`"api": "engine"`, `bench-engine-worker.mjs`) time the WASM
bindings on token IDs on the CPU: they run for a model without a tokenizer
(the CI fixture) and, with `BENCH_CHUNKED=N`, compare one-pass prefill of N
tokens (`ppN`) with the SDK's chunked, cancellable prefill (`ppN-chunked`,
same chunk sizing and yields as `worker.ts`) and check both pick the same first
token.
