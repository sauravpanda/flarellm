# Private text assistant

Paste text, then choose **Summarize**, **Rewrite** or **Extract action items**.
Everything runs in the browser through the public `@sauravpanda/flare` worker SDK
(`Flare.init`, `loadModel`, `countTokens`, `chat`, `cancel`, `dispose`). The pasted text and the
output never leave the page.

It is also a test of Flare's usefulness: [evals/](evals/) holds 24 held-out
cases, a scoring rubric and recorded results. **Short version: the app,
SDK lifecycle, offline mode and privacy checks work. The pinned 135M model is too
weak for trustworthy rewrites or action items (3 of 19 generated cases accepted).**
See [Results](#results).

## Run it

From the repository root, build the WASM package and the SDK:

```bash
wasm-pack build flare-web --target web
npm ci --prefix flare-web && npm run build:sdk --prefix flare-web
```

Then in this directory:

```bash
cd examples/text-assistant
npm run setup         # npm-packs ../../flare-web and installs the tarball (the package entry point)
npm run fetch-model   # downloads the pinned model + tokenizer into ./models and checks SHA-256
npm run serve         # http://127.0.0.1:8531/
```

`npm run fetch-model -- --gguf /path/SmolLM2-135M-Instruct-Q8_0.gguf --tokenizer /path/tokenizer.json`
links files you already have (checksums are still verified). Once a release containing
the worker SDK is on npm, `npm install @sauravpanda/flare` replaces `npm run setup`.
The page imports `@sauravpanda/flare` and `@sauravpanda/flare/wasm` through an
import map; there is no bundler step.

Open the page, press **Load model** (first visit only, 144.8 MB), paste text and pick
a task. `?backend=webgpu` requests GPU decode; CPU is the default.

`npm test` runs model-free unit tests for prompts, the budget check and the
action-item guard.

## What the app does

- **Worker SDK only.** Load, prefill and decode run in the SDK's module worker. The page
  tracks the longest gap between animation frames during each load and run
  (`maxStallMs`); it stayed at 9 ms (17 ms once) during prefill and decode.
- **Progress and errors.** Byte progress during download; a cached model reports
  "read from the browser cache" instead (the SDK's progress `source`). Failures map to a next step: a
  missing model or tokenizer → `npm run fetch-model`, offline without a cache, WebGPU
  failure → `?backend=cpu`, out of memory, worker crash → Retry.
- **Streaming and controls.** Tokens stream into the output, one DOM write per frame.
  **Stop** calls `AbortController.abort()` → `Flare.cancel()`. The SDK stops
  cooperatively between decode steps (or prefill chunks) and keeps the model loaded,
  so the partial output stays and **Retry** starts at once without a reload. Only a
  worker that does not stop within the SDK's timeout is terminated; the next request
  then reloads from cache. **Copy** and **Clear** do what they say.
- **Context budget.** `flare.countTokens` counts in the SDK worker with the model's own
  tokenizer and chat template (`countTokens({ messages })` includes the template and
  BOS), so there is no second tokenizer on the main thread and no safety margin. The
  limit is the context the engine allocated (`flare.contextLength`). The live counter
  under the input appears once the model is loaded. The app
  budget is **2,048 tokens** (prompt + answer) of the model's 8,192: a 657-token input
  (719 prompt tokens) already takes about 10 s to prefill on CPU, and quality falls off with length. Over-long
  input is rejected with the overage and a target length in tokens and characters. Empty
  input is rejected too. Neither reaches the model.
- **Action items.** The prompt asks for `- task | Owner: … | Due: …`, copied verbatim,
  with `MISSING` for anything the text doesn't say. `checkActionItems` then marks any
  owner or date that does not appear in the source as "[not in text — verify]". It
  **cannot** catch a real name or date paired with the wrong task, which is the
  model's most common error (see results).
- **Privacy.** Every asset is same-origin. The page CSP and the server's worker CSP
  header set `connect-src 'self'`. The app makes only GET requests; prompts and outputs
  are never sent. Verified below.
- **Offline.** `sw.js` caches the app shell and the SDK's JavaScript modules. The SDK's
  `cache: true` keeps the WASM (checked against its build hash), the tokenizer
  (`tokenizerSha256`) and the GGUF (`manifest` size and SHA-256) in OPFS. The service
  worker therefore passes `.wasm`, `.gguf` and `models/` requests through instead of
  storing them twice. When the browser reports offline, the app starts the SDK with
  `offline: true`, which never touches the network. After one successful load, the
  page reloads and generates with the network off.
- **Trial log.** After each result, **Accept** / **Reject** records task, decision, retry
  count and timings in `localStorage`, never text. **Download CSV** exports it. There is no
  telemetry.

## Pinned model

| | |
|---|---|
| Model | SmolLM2-135M-Instruct, Q8_0 GGUF |
| Source | [`bartowski/SmolLM2-135M-Instruct-GGUF`](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) @ `09816acd5d99df7be770d85ea30822623dab342c` |
| File / size / SHA-256 | `SmolLM2-135M-Instruct-Q8_0.gguf`, 144,811,360 bytes, `5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83` |
| Tokenizer | [`HuggingFaceTB/SmolLM2-135M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) @ `12fd25f7…` `tokenizer.json`, 2,104,556 bytes, `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| License | Apache-2.0 (GGUF `general.license`, upstream model card) |
| Context | 8,192 tokens (`llama.context_length`); app budget 2,048 |
| Settings | greedy (`temperature 0`), seed 42, repeat penalty 1.0 (1.1 for Rewrite), prompt `text-assistant-v3` |

**Why this model.** It is the model the repo's browser lifecycle checks already pass
with (PR #535, `flare-web/tests/browser/VALIDATION.md`). It works on CPU and WebGPU and
downloads in seconds. Qwen3-0.6B Q8_0 is the obvious next candidate, but it is CPU-only
in the browser today and decodes at about 3 tok/s (QWEN3.md). Q4_0 GGUFs fail to load
in the browser (#529). The evaluation below says a stronger model is needed;
the app takes any model by editing `src/config.js`.

## Results

Apple M1 Max (10 cores), macOS 27, Chromium 145.0.7632.6 (Playwright 1.58.2, headless,
fresh profile), CPU backend, served from `127.0.0.1`. "Cold" means a fresh profile
loading from localhost, so internet download time is not included. Raw data:
[`evals/results/`](evals/results/). Reproduce: `npm run serve`, then
`node scripts/measure.mjs [--evals]`.

### Load and latency (CPU)

Three back-to-back runs ([`measurements-cpu-run1..3.json`](evals/results/)). Run 1
started at load average 11.6. Other build jobs on the same machine pushed the load up
during runs 2–3, so the table gives run 1, with the three-run range in brackets.

| Measurement | Run 1 | Range (3 runs) |
|---|---|---|
| Cold load: fresh profile, 144.8 MB from localhost, parse | 2.68 s | 2.68–3.96 s |
| Cached load: page reload, model from Cache Storage (pre-#547 SDK) | 1.44 s | 1.44–2.53 s |
| Offline reload: service worker app + cached model | 1.79 s | 1.77–2.39 s |
| Reload after Stop (fresh worker, from cache) | 1.57 s | 1.57–3.03 s |
| Summarize, 156 prompt tokens: TTFT / completion (12 tokens) | 1.21 s / 1.53 s | 1.19–3.60 s / 1.51–4.41 s |
| Rewrite, 101 prompt tokens: TTFT / completion (18 tokens) | 0.72 s / 1.17 s | 0.71–2.60 s / 1.17–3.87 s |
| Action items, 292 prompt tokens: TTFT / completion (85 tokens) | 2.63 s / 5.23 s | 2.63–7.05 s / 5.23–13.9 s |
| Long summarize, 719 prompt tokens: TTFT / completion (108 tokens) | 9.93 s / 14.3 s | 9.93–21.2 s / 14.3–32.2 s |
| Decode rate (quiet run) | 32–38 tok/s | 10–38 tok/s |
| Stop → settled | 22 ms | 21–25 ms |
| Failures | none | none |

**After the SDK moved its model cache to OPFS (#547).** Rerun on the current SDK,
with the size/SHA-256 manifest and `contextLength: 2048`, at load average ~100
([`measurements-cpu-sdk-opfs.json`](evals/results/measurements-cpu-sdk-opfs.json)):
cold load 3.65 s (it now preflights the header and hashes the download), cached
load **0.31 s**, offline reload 0.32 s, reload after Stop 0.31 s. Generation times
and outputs were unchanged (summarize 1.23/1.56 s, rewrite 0.75/1.22 s, action items
2.77/5.45 s, long 9.92/14.4 s), and every behaviour check below passed again.

Prefill dominates: about 270 tokens/s, so TTFT grows linearly with input. That is
why the budget is 2,048 tokens rather than 8,192. WebGPU was not measured for this
report. Per-case times in the eval results file were recorded under heavy machine
load (load average above 150) and are not performance data.

### Behaviour checks (all passed)

Recorded before the SDK made Stop cooperative. Since then Stop keeps the model
loaded, and `scripts/measure.mjs` reports `reloadedAfterStop` (expected `false`).

| Check | Result |
|---|---|
| Empty input | "Paste or type some text first." Model not called |
| 2,819-token input | Rejected: "…exceeds the 2048-token budget by 1010. Shorten it to roughly 1809 input tokens (about 6,332 characters…)". Model not called |
| Stop mid-stream | `ABORTED` within 21–25 ms, partial output kept |
| Retry after Stop | Model reloaded from cache (1.6 s), full answer generated |
| Copy | Clipboard equals the output |
| Cached reload | Model from the SDK cache; page controlled by the service worker |
| Offline reload + generation | `context.setOffline(true)`, reload, load model, extract action items: works |
| Network | 0 non-GET requests, 0 request bodies, 0 other-origin requests, no URL containing input text, in each of the three measurement runs (88–91 requests each). Every request was one of 14 static paths (app files, SDK, WASM, model, tokenizer, `sw.js`). The eval run added only the eval page's own files |
| UI responsiveness | Max frame gap 9–17 ms in every generation; 17–150 ms during model loads (WASM compile and model parse handoff) |

### Task quality (24 held-out cases, prompt v3)

Automatic checks (`scoring.js`) plus human scores against [RUBRIC.md](evals/RUBRIC.md),
scored by the author of this example. Full table: `npm run score -- evals/results/smollm2-135m-q8_0-cpu.json evals/manual-scores.csv`.

| Task | Cases | Refusal cases (correct) | Auto pass | Human accepted (generated) | Automatic metrics |
|---|---|---|---|---|---|
| Summarize | 8 | 3 (3) | 6/8 | 2/5 | fact recall 0.80, 1 invented number |
| Rewrite | 8 | 1 (1) | 2/8 | 0/7 | fact recall 0.43, 2 invented numbers |
| Action items | 8 | 1 (1) | 2/8 | 1/7 | precision 0.55, recall 0.79, owner acc. 0.56, due acc. 0.06 |

**Overall: 3 of 19 generated cases accepted (16%), well below the rubric's 80% bar.**
What failed:

- **Rewrite** drops or corrupts the facts it must keep (invoice `#4471` became `# 4`).
  It followed an instruction embedded in the pasted text ("write a poem"), invented
  events, and once returned a generic assistant disclaimer.
- **Action items** follows the line format and handled the no-action case, but
  shuffles real owners and dates between tasks. The "verify" guard catches only values
  absent from the text (1 case). It missed two dated tasks entirely and listed an
  undecided idea with an invented date. Due dates are right for 1 of 10 matched items.
- **Summarize** is accurate when it copies the input (incident, long council notes),
  but once described the instruction instead and once invented a budget figure.

Prompts were tuned on six separate cases in `evals/dev-cases.jsonl`. Removing the
repetition penalty and adding a worked example for action items gave the biggest gains.
A worked example for Rewrite made the model copy its content, so it was removed.

### Reading these numbers

The useful outcome is the integration: worker SDK, progress, cancel/reload, budget,
offline and privacy all work end to end with no SDK changes. For real use, the next
step is a stronger model. Rerun `node scripts/measure.mjs --evals` with Qwen3-0.6B Q8_0
or SmolLM2-360M/1.7B Q8_0 pinned in `src/config.js`, and compare against this
baseline.

## SDK usability notes (found building this)

The SDK now addresses each note below, and this app uses the fixes. Note 5 is only
partly addressed.

1. **Token counting and model limits.** The app used to load the WASM and tokenizer a
   second time on the main thread and hard-code the 8,192 context. It now calls
   `flare.countTokens` and reads `flare.contextLength`. Overflow fails before
   prefill with `reason: 'CONTEXT_OVERFLOW'`, and the model stays loaded.
2. **Rendered chat template.** `countTokens({ messages })` counts the template the
   worker actually applies, BOS included, so the 16-token safety margin is no
   longer used.
3. **Stop cost a model reload.** `cancel()` is now cooperative and keeps the model
   loaded, so Retry no longer reparses the GGUF (1.6–3.0 s for 145 MB before the
   change).
4. **Only the model was cached.** With `cache: true` the SDK now also keeps the WASM
   and tokenizer in OPFS (verified), and `offline: true` starts with no network. The
   service worker only needs the app shell and SDK modules (`Flare.assetUrls()`).
5. **Progress had no phase.** `onProgress` now reports `{ asset, source }`, so a
   cache hit and a download differ. Parse and GPU initialization after 100% still
   report nothing; `loadModel` resolves with `loadMs` once they finish.
6. **Timing data.** `GenerationResult.timings` reports load, TTFT, prefill/decode
   tokens per second and total time; the app records it with each run.
7. **WASM `eval` import.** Removed: the bindings no longer import `eval`.

## Files

```
index.html, styles.css, src/app.js   UI
src/config.js                        pinned model, budget, sampling
src/tasks.js                         prompts, budget check, output cleanup, action-item guard
sw.js                                offline cache for the app shell and SDK modules
scripts/serve.mjs                    GET-only static server with request log and worker CSP
scripts/fetch-model.mjs              download or link the pinned files, verify SHA-256
scripts/install-local-sdk.mjs        npm-pack flare-web and install it
scripts/measure.mjs                  Chromium driver: timings, controls, offline, request audit, evals
evals/cases.jsonl, dev-cases.jsonl   24 held-out cases, 6 tuning cases (synthetic)
evals/RUBRIC.md, scoring.js          rubric and automatic checks
evals/index.html, runner.js          in-browser eval runner (download results JSON)
evals/score.mjs                      merge results + human scores into a Markdown report
evals/manual-scores.csv              human scores for the recorded run
evals/trial-sheet.csv                sheet for moderated user trials (no pasted text)
evals/results/                       recorded runs
```
