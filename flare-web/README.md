# Flare browser SDK

```bash
npm install @sauravpanda/flare   # 0.4.0 or later; earlier versions lack this SDK
```

New here? The [quick start](https://github.com/sauravpanda/flarellm/blob/main/docs/quick-start.md)
goes from an empty folder to a working chat page.

To build from a checkout instead, run `npm install && npm run build`. The build
generates WASM bindings first, then compiles and typechecks the TypeScript SDK
against those bindings.

```js
import { Flare } from '@sauravpanda/flare';

const flare = await Flare.init({
  backend: 'cpu', // or 'webgpu' to request async GPU decode
  cache: true,   // keep WASM, tokenizer and model in OPFS (see "Offline start")
  onProgress: (loaded, total, { asset, source }) => console.log(asset, source, loaded, total),
  // tokenizerUrl: '/models/tokenizer.json', // optional original HF tokenizer
});
const { contextLength } = await flare.loadModel('/models/model.gguf');
const promptTokens = await flare.countTokens({ message: 'Hello!', system: 'Answer briefly.' });
const controller = new AbortController();
const result = await flare.chat({
  message: 'Hello!',
  system: 'Answer briefly.',
  maxTokens: 64,
  temperature: 0.7,
  topP: 0.9,
  topK: 40,
  repeatPenalty: 1.1,
  signal: controller.signal,
  onToken: text => { document.querySelector('#output').textContent += text; },
});
console.log(result.text, result.tokenIds, result.stopReason, result.timings);
flare.dispose();
```

`generate({prompt, ...options})` accepts a rendered prompt. `chat({messages,
...options})` accepts role/content history. `chat({message, system, ...options})`
formats one user turn. Both use the engine's detected ChatML, Qwen3 non-thinking, Llama3, Phi3, Gemma,
Alpaca or raw template. They do not execute arbitrary Jinja or keep implicit
conversation history. Each generation resets the KV cache. `reset()` clears it explicitly.
Sampling also accepts `minP` and `seed`. `onToken` receives text and the token ID;
a final incomplete UTF-8 suffix is replaced by U+FFFD with token ID `-1`.
Empty text chunks are possible while a multi-byte character is buffered.

## Lifecycle and cancellation

Downloads report incremental byte progress, but the complete GGUF is buffered
before parsing. `onProgress(loaded, total, { asset, source })` names the file
(`'wasm'`, `'tokenizer'` or `'model'`) and whether the bytes came from the
persistent cache (`source: 'cache'`, reported once and complete) or a network
download (`'network'`, one event per chunk). `loadModel` resolves to
`{ contextLength, loadMs, source }`.

Only one operation can run at a time; a concurrent call rejects with
`FlareError.code === 'BUSY'`. All worker responses carry a request ID. Progress
callbacks are local to the instance. Download, parsing, prefill and decode all
run in a module worker.

**Cancellation keeps the model loaded.** `cancel()` or an AbortSignal rejects the
active operation with `ABORTED`. During generation the worker stops
cooperatively: prefill runs in chunks of about 100 ms, decode one token at a time,
and the worker yields to its message loop between them to read the cancel
message. The model stays loaded, so the next request starts at once. `cancel()`
returns a promise that resolves when the instance accepts a new request
(`await flare.cancel(); await flare.generate(...)` works). If the worker does not
stop within `cancelTimeoutMs` (default 2000 ms, e.g. inside one long WASM call),
it is terminated as a fallback and the next request reloads the model (from
cache when enabled). Cancelling `loadModel`, `init` or `inspectModel` terminates
the worker at once, because there is no loaded state to keep. Calling `cancel()`
while idle does nothing. Tokens produced after the cancel request are not
delivered; chunks already delivered to `onToken` remain with the application.
`flare.modelLoaded` reports whether a model is currently loaded.

`loadModel(url, {signal})` supports cancellation. Use `Flare.init()` followed by
`loadModel` when you need to cancel loading; `init({modelUrl})` is a convenience
for uncancellable initialization. URLs resolve relative to the consumer page.
`dispose()` is idempotent, terminates outstanding work with `DISPOSED`, and
permanently closes the instance. Worker crashes reject with `WORKER`, decoding
message failures with `PROTOCOL`, and worker operation failures with `INIT`,
`LOAD`, `GENERATE`, `COUNT` or `RESET`. Most failed operations discard the worker,
so retries initialize cleanly. Errors raised before the engine runs keep it: invalid
options (`reason: 'INVALID_OPTIONS'`), a prompt that does not fit
(`reason: 'CONTEXT_OVERFLOW'`) and `countTokens` failures. Callbacks that throw
reject their operation too.

## Token counting, limits and timings

`flare.contextLength` is the context window the engine allocated (prompt plus
output tokens; `contextLength` in the config lowers it). `countTokens(input)`
counts in the worker with the loaded model's tokenizer, so applications need no
second tokenizer on the main thread:

- `countTokens('raw text')` counts the text alone (no BOS, no template).
- `countTokens({ prompt })`, `countTokens({ message, system })` and
  `countTokens({ messages })` count exactly what `generate`/`chat` would send,
  including the chat template and BOS. A request fits when this count plus
  `maxTokens` is at most `contextLength`.

Every `GenerationResult` has `timings` (milliseconds, measured in the worker):
`loadMs` (a load this call had to do first, otherwise 0), `ttftMs` (request start
to first token: tokenization, prefill and first sample), `promptTokens`,
`reusedTokens`, `prefillMs`, `prefillTokens` (prompt tokens processed by this
request), `prefillTokensPerSecond`, `decodeMs` (first to last token),
`decodeTokens`, `decodeTokensPerSecond` (tokens after the first per second of
`decodeMs`) and `totalMs`.

## Follow-up messages

An instance remembers the tokens it has processed. When the next prompt starts
the same way, as each turn of a chat does, only the rest is processed:
`timings.reusedTokens` says how much was saved. Pass the full `messages` array
every time; the match is made on the final tokens, so edited history, another
system prompt or other tools simply reuse less. Some templates (Qwen3) rewrite
the last reply when it becomes history, so that reply is processed again.

One conversation is kept per instance, in memory only. It is dropped by
`reset()`, by loading a model and when a reply fills the whole context.
`reuseContext: false` turns reuse off for one request. Reuse does the same
arithmetic as a full prefill, but rounding depends on how many tokens are
processed together, and int8 weights amplify it: on Qwen3-0.6B Q8_0 the logits
moved by up to 0.2. Greedy output can therefore differ where two tokens score
almost the same.

## Offline start

With `cache: true` and OPFS (Chromium, Firefox, Safari 17+, in workers), the SDK
stores the WASM binary and the tokenizer JSON next to the model: models in the
OPFS directory `flare-models-v2` (see `ModelManager`), the WASM and tokenizer in
`flare-assets-v1`. Every file is read cache-first:

- The WASM is verified against the size and SHA-256 recorded when the SDK was
  built (`pkg/flare_web_manifest.js`). A copy that does not match is discarded
  and fetched again; a download that does not match fails with
  `reason: 'CHECKSUM'`, because the binary must match the JS glue.
- The tokenizer is hashed when downloaded and re-hashed on every read; pass
  `tokenizerSha256` to pin it. The model is verified against `manifest` when
  one is given.

If the browser has no room for the model or the tokenizer, `loadModel` still
succeeds: the SDK downloads the file again, straight into memory, and says why in
`cacheError` of the result. The next load then needs the network. Call
`ModelManager.download()` yourself to get a `QUOTA` error instead.

The SDK cannot cache the page or its own JavaScript modules; the application's
service worker must. `Flare.assetUrls()` returns `{ modules, wasm }`, the URLs
of the SDK modules to precache (the WASM URL is only needed when OPFS is
unavailable):

```js
// In the page, after registering your service worker:
const shell = ['./', './index.html', './app.js', ...Flare.assetUrls().modules];
await (await caches.open('my-app-v1')).addAll(shell);
// The service worker answers GET requests from that cache first.
```

After one online load, start with `Flare.init({ ..., cache: true, offline: true })`
(or `offline: !navigator.onLine`). Offline mode never touches the network: a file
that is not cached fails at once with `reason: 'OFFLINE'` instead of a network
error. Without OPFS, `cache: true` falls back to Cache Storage for the model only;
the WASM and tokenizer are then fetched normally, so a service worker must
cache them too. Browser CI (`tests/browser/run.mjs`) checks the offline start:
after one online load it stops the HTTP server and takes the browser context
offline, then runs init → load → generate. The page and the SDK modules come
from a service worker, and the WASM, tokenizer and model from the SDK cache. It
asserts that no request reached the network.

Gemma 4 E2B (experimental, CPU and WebGPU) keeps reading its stored file while it runs.
It needs `cache: true` and OPFS; without them `loadModel` rejects before the
download (`requiresStoredFile` in the `inspectModel` report). If the stored file
is deleted while the model is loaded, the next request rejects.

## Packaging and browser requirements

The root ESM export provides `Flare` and preserves the generated WASM exports
(including the default WASM initializer). `@sauravpanda/flare/wasm` explicitly
exposes the low-level API. `@sauravpanda/flare/worker` resolves the compiled module
worker; the wrapper creates it via `new URL('./worker.js', import.meta.url)`.
Use a bundler that supports module worker URLs, or an import map pointing to the
installed `dist/index.js`. Deploy `dist/` and `pkg/` with their relative paths
intact. Serve WASM as `application/wasm`. CSP must permit module workers and
WASM; remote model/tokenizer URLs must allow CORS. WebGPU and Cache Storage
require a secure context (localhost is supported).

CPU is the default. Selecting WebGPU fails loading when device initialization
fails. Capability detection is not an inference correctness guarantee. The
embedded GGUF tokenizer has limited model coverage. GPT-2 byte-level BPE GGUF
models (including SmolLM2) require an original `tokenizerUrl`; loading fails with
a helpful error if it is missing. Original SmolLM2 JSON supports the ordered
`Digits(individual_digits=true)` → `ByteLevel(add_prefix_space=false,
use_regex=true)` pipeline, validated against Hugging Face tokenizers 0.22.2.
Qwen3 supports its exact NFC and Split→ByteLevel pipeline; see the
[Qwen3 quick start and limits](../QWEN3.md). Llama 3's Split→ByteLevel pipeline is supported too. Other explicit pre-tokenizer pipelines fail at load; missing/null pipelines
retain legacy whole-chunk BPE. Encoding does not insert BOS/EOS automatically.
See [tokenizer support and fixture provenance](../flare-core/tests/fixtures/tokenizer/README.md).
The embedded GGUF tokenizer is unchanged. Q4_0 files load too. They suit
WebGPU; on the CPU, Q8_0 and Q4_K_M read prompts about twice as fast. The [support matrix](../README.md#support-matrix) lists
what is tested.

The generated bindings contain no `eval`. Earlier builds imported `eval`
because `FlareEngine.load` logged layer progress with `js_sys::eval`; it now uses
`console.debug` through `web-sys`, so a CSP without `'unsafe-eval'` works (WASM
still needs `'wasm-unsafe-eval'`).

Serve the package directory to try `demo/`. `demo/advanced.html` retains the
previous low-level experimental demo. Run `npm run test:sdk` after building.
For the installed tarball browser test, see `tests/browser/README.md`. Broader CI
and release checks are tracked in #521 and #532.

## Constrained JSON

Pass `jsonSchema` to `generate`/`chat` to get one JSON value that matches a
documented schema subset (objects, arrays, strings, numbers, integers,
booleans, null, `enum`/`const`, `required`, length and item limits). The result
adds `jsonComplete` and, when complete, the parsed `json`; output cut off by
`maxTokens` is never marked complete. Unsupported keywords reject with reason
`INVALID_SCHEMA`. See [JSON.md](../JSON.md).

## Tool calling

Pass `tools` (OpenAI function definitions) and optionally `toolChoice`
(`'auto'` default, `'none'`, `'required'` or `{ name }`) to `chat`. The result
adds `toolCalls: [{ id, name, arguments }]` and `stopReason: 'tool_calls'`;
`text` holds only the content outside the calls. Tool names come from your
list and every call's `arguments` matches that tool's `parameters` schema (the
`jsonSchema` subset). Continue a conversation by appending
`{ role: 'assistant', content: result.text, toolCalls: result.toolCalls }` and
one `{ role: 'tool', toolCallId, content }` per result. Invalid tools reject
with reason `INVALID_TOOLS` and keep the worker. See [TOOLS.md](../TOOLS.md).

## Experimental bounded decisions

Use `flare.decide({ state, question, choices })` to score 2–8 text choices with
one Qwen3 CPU prefill. Returned scores are relative to the offered labels, not
calibrated confidence. See [the contract and evaluation](../DECISIONS.md) and
[the packaged routing demo](demo/routing.html).
