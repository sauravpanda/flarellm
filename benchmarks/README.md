# Benchmarks

Two uses, one harness:

- **Reference results** for the release (#532): real models on named hardware,
  several runs each, recorded in [`baseline.json`](baseline.json) under
  `reference`. They are documentation, not CI gates. (Pending: they are taken
  on an otherwise idle machine.)
- **CI regression check**: the same harness on a synthetic fixture model on the
  GitHub-hosted runner, compared with thresholds derived from that runner's
  run-to-run variance (`baseline.json` → `ci`).

## Running

```sh
# Build what is measured
cargo build --release -p flarellm-server --example release_bench
wasm-pack build flare-web --target web --release
npm ci --prefix flare-web && npm run build:sdk --prefix flare-web
node .github/scripts/check_wasm_package.mjs /tmp/flare-consumer   # installs the packed tarball
(cd flare-web && npx playwright install chromium)

# Reference run: a model with a tokenizer also runs the SDK path
node benchmarks/run.mjs --consumer /tmp/flare-consumer --runs 5 \
  --model smollm2-135m=models/SmolLM2-135M-Instruct-Q8_0.gguf,models/smollm2-135m-instruct-tokenizer.json \
  --out result.json

# CI check, locally
python3 benchmarks/make_bench_fixture.py /tmp/bench-fixture.gguf
node benchmarks/run.mjs --consumer /tmp/flare-consumer --runs 5 --targets native,browser-cpu \
  --model fixture=/tmp/bench-fixture.gguf --prompt 64 --decode 128 --long 1024 --out perf.json
node benchmarks/check.mjs perf.json
```

`run.mjs` options: `--targets native,browser-cpu,browser-webgpu`, `--runs`,
`--prompt` / `--decode` (tokens), `--long` (long-prompt tokens for the chunked
prefill comparison, 0 to skip), `--context` (KV cache size, default 2048). Check
`uptime` first: results record the load average before and after every run
(`loadAvg`, `maxLoadAvg`), and runs on a busy machine are not comparable.

## What each number is

Every run is a new process (native) or a new Chromium with an empty profile
(browser). Generation is greedy.

| Number | Native CPU (`release_bench`) | Browser SDK (`bench.mjs`) | Browser engine (`engine-worker.mjs`) |
|---|---|---|---|
| Load | GGUF parse + weights from the OS file cache, warm after the first run | **Cold**: empty profile, model over HTTP from `127.0.0.1` (no network latency), header preflight, OPFS write, parse. **Cached**: new worker, model from OPFS | Parse only (bytes already fetched) |
| Prompt | Synthetic token IDs, `--prompt` long | A fixed chat message (~85 tokens with the template) through `chat()` | Same synthetic IDs as native |
| TTFT | Prefill + first sample | `timings.ttftMs`: request start in the worker → first token, including tokenization and chunked prefill | One-pass prefill + first token |
| Decode tok/s | `--decode` tokens after the first | `timings.decodeTokensPerSecond` (tokens after the first) | `--decode` tokens after the first |
| Long prompt | One-pass `forward_prefill` vs adaptive chunks | — | One-pass vs the SDK's chunked prefill, same chunk sizing and yields as `worker.ts` |

Prompt lengths differ between the SDK and engine/native columns, so compare TTFT
within a column. The SDK path uses CPU prefill for both backends; with
`backend: 'webgpu'` only decode runs on the GPU.

## Peak memory: method and limits

Peak memory is reported several ways because no single number captures it:

- **Process-tree RSS peak** (`rss.peakBytes`, `peakRssBytes`). The driver samples
  `ps` every 100 ms over the browser's whole process tree (browser, renderer,
  GPU, network and utility processes), or uses `/usr/bin/time -l` for native
  (`maximum resident set size`, plus macOS `peak memory footprint`). It includes
  everything the user pays for: the WASM heap, the JS staging copies of the
  download (the SDK buffers the whole GGUF before parsing, then copies it into
  WASM memory), OPFS write buffers, and GPU buffers in the GPU process. Limits:
  RSS counts shared pages in each process, misses compressed or swapped pages,
  and a 100 ms sample can miss a short spike. `rss.peakOverIdleBytes` subtracts
  the browser's idle footprint measured right before the load (about 0.75 GB
  for headless Chromium on macOS).
- **WASM heap high-water mark** (`wasmHeapBytes`): the SDK worker's
  `WebAssembly.Memory` size after generation. WASM memory never shrinks, so this
  is the heap's peak. It excludes JS objects and GPU memory.
- **`performance.measureUserAgentSpecificMemory()`** (`uaMemoryBytes`):
  Chromium only, and only in a cross-origin isolated page (the bench server
  sends COOP/COEP). It covers JS and WASM memory of the page and its workers, but
  not GPU buffers, decoded-but-released staging buffers that were already
  collected, or browser-process memory. Firefox and Safari do not implement it.
- **GPU allocations** are not measured separately. With WebGPU they show up as
  the larger process-tree peak (the GPU process holds the weights uploaded for
  decode, while the WASM heap still holds the CPU copy used for prefill).

## CI regression check

`make_bench_fixture.py` writes a deterministic 8.7 MB Llama-shaped Q8_0 model
(4 layers, 256 hidden, 4096 vocabulary): no download, no trained weights. The
`perf` job in `ci.yml` builds the release WASM and `release_bench`, runs five
native and five browser-engine runs on the fixture, and `check.mjs` compares
medians with `baseline.json` → `ci.metrics`. Each metric's tolerance comes
from the run-to-run variance observed on the hosted runner (see
`ci.derivation`): a median slower than the baseline by more than the tolerance
fails the job. Faster never fails. Update the baseline (and say why in the PR)
when a change makes things meaningfully faster or the runner image changes.
`PERF_CHECK_MODE=report` turns failures into a report.
