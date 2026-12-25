import init, { FlareEngine, FlareTokenizer, device_info, inspect_gguf_header } from '../pkg/flare_web.js';
import { wasmManifest } from '../pkg/flare_web_manifest.js';
import { FlareError } from './errors.js';
import { ModelManager, OpfsModelStore, assertLoadable, inspectGguf, isQuotaError, networkError, opfsAvailable, readModel } from './models.js';
import type { ProgressSource } from './models.js';
import { sha256Hex } from './sha256.js';
import type { ChatMessage, ProgressAsset } from './index.js';
import type { CountArgs, GenerateArgs, WorkerRequest, WorkerResponse } from './protocol.js';

let engine: FlareEngine | undefined;
let tokenizer: FlareTokenizer | undefined;
let busy = false;
let initialized = false;
/** The request being processed and whether the page asked to cancel it. */
let active: { id: number; cancelled: boolean } | undefined;
let manager: ModelManager | undefined;
/** OPFS directory for the WASM binary and tokenizer files. It is separate
 * from the model store so `ModelManager.list()` keeps listing models only. */
const ASSET_STORE = 'flare-assets-v1';
/** Target wall time of one prefill chunk; bounds cancellation latency. */
const PREFILL_SLICE_MS = 100;

const globalFetch: typeof fetch = (input, init) => fetch(input, init);
const offlineFetch: typeof fetch = async input => {
  const url = typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
  throw new FlareError('OFFLINE', `${url} is not cached and offline mode forbids network access`);
};
/** OPFS-backed manager, or undefined when OPFS is missing or refuses access
 * (e.g. some private-browsing modes), in which case the Cache API is used. */
const usableManager = async (options: { directory?: string; offline?: boolean } = {}) => {
  if (!opfsAvailable()) return undefined;
  const candidate = new ModelManager({
    store: options.directory ? new OpfsModelStore(options.directory) : undefined,
    fetch: options.offline ? offlineFetch : globalFetch,
  });
  try { await candidate.store.list(); return candidate; } catch { return undefined; }
};
const gpuPresent = () => typeof navigator !== 'undefined' && 'gpu' in navigator && !!(navigator as { gpu?: unknown }).gpu;
const post = (message: WorkerResponse) => self.postMessage(message);
const now = () => performance.now();
/** Yield to the worker's task queue (no timer clamping), so a pending
 * `cancel` message can run between prefill chunks and decode steps. */
const yieldToEventLoop = () => new Promise<void>(resolve => {
  if (typeof MessageChannel !== 'function') { setTimeout(resolve, 0); return; }
  const channel = new MessageChannel();
  channel.port1.onmessage = () => { channel.port1.close(); resolve(); };
  channel.port2.postMessage(null);
});
const checkpoint = async () => {
  await yieldToEventLoop();
  if (active?.cancelled) throw new FlareError('ABORTED', 'Operation cancelled');
};

/** Worker API that TypeScript's DOM library leaves out. */
declare const FileReaderSync: { new(): { readAsArrayBuffer(blob: Blob): ArrayBuffer } };
/** Synchronous reads for a tensor that stays in the file. They fail once the
 * stored file is deleted or replaced. */
const readStored = (file: Blob) => {
  const reader = new FileReaderSync();
  return (offset: number, length: number) => new Uint8Array(reader.readAsArrayBuffer(file.slice(offset, offset + length)));
};
/** For a model that keeps reading its file and cannot be used from memory. */
const needsStoredFile = (why: string) => new FlareError('UNSUPPORTED_MODEL',
  `This model reads part of its file while it runs, so the file must be stored in the browser (OPFS): ${why}`);

/** Load a GGUF one tensor at a time, so that WASM memory (which never shrinks)
 * holds the weights once and never the whole file. */
async function loadEngine(file: Blob | Uint8Array<ArrayBuffer>, contextLength?: number): Promise<FlareEngine> {
  const size = file instanceof Uint8Array ? file.length : file.size;
  const read = async (start: number, end: number) => file instanceof Uint8Array
    ? file.subarray(start, end) : new Uint8Array(await file.slice(start, end).arrayBuffer());
  // Only the header's length is needed; the loader reports what is wrong with a bad one.
  const headerBytes = await inspectGguf(file instanceof Uint8Array ? new Blob([file.subarray(0, 64 << 20)]) : file, inspect_gguf_header)
    .then(report => report.bytesRead, () => Math.min(size, 64 << 20));
  const header = await read(0, headerBytes);
  const loader = contextLength ? FlareEngine.begin_load_with_context(header, contextLength) : FlareEngine.begin_load(header);
  const inFile = loader.file_backed_tensor;
  try {
    if (inFile !== undefined && file instanceof Uint8Array) throw needsStoredFile('it is only in memory');
    for (let i = 0; i < loader.total_tensors; i++) {
      if (i === inFile) continue;
      const start = loader.tensor_byte_offset(i);
      loader.load_tensor(i, await read(start, start + loader.tensor_byte_length(i)));
    }
  } catch (error) { loader.free(); throw error; }
  return inFile !== undefined ? loader.finalize_with_file(readStored(file as Blob)) : loader.finalize();
}

/** Bytes of a small asset (WASM binary, tokenizer JSON). With `cache`, the
 * copy in OPFS is used first and re-hashed on every read; a corrupt copy is
 * dropped and fetched again (unless offline). Without OPFS, or when the browser
 * has no room (reported to `onNotStored`), falls back to `fetch` (which an app's
 * service worker or HTTP cache may still answer). */
async function loadAsset(id: number, url: string, asset: ProgressAsset, options: { cache?: boolean; offline?: boolean; sha256?: string; label: string; onNotStored?: (error: unknown) => void }) {
  const progress = (loaded: number, total: number, source: ProgressSource) => post({ id, type: 'progress', loaded, total, asset, source });
  const relabel = (error: unknown) =>
    error instanceof FlareError && error.code === 'HTTP' ? new FlareError('HTTP', error.message.replace(/^Model HTTP/, `${options.label} HTTP`)) : error;
  const store = options.cache || options.offline ? await usableManager({ directory: ASSET_STORE, offline: options.offline }) : undefined;
  if (store) try {
    for (let attempt = 0; attempt < 2; attempt++) {
      const result = await store.download(url, { sha256: options.sha256, computeSha256: true,
        onProgress: (loaded, total, info) => progress(loaded, total, info.source) }).catch(error => { throw relabel(error); });
      const bytes = new Uint8Array(await result.blob.arrayBuffer());
      // Storage corruption or tampering must not reach the parser.
      if (!result.fromCache || sha256Hex(bytes) === result.model.sha256) return bytes;
      await store.delete(url);
    }
    throw new FlareError('CHECKSUM', `Cached ${asset} at ${url} failed verification twice`);
  } catch (error) {
    if (!isQuotaError(error)) throw error;
    options.onNotStored?.(error);
    await store.delete(url).catch(() => {});
  }
  let response: Response;
  try { response = await fetch(url); }
  catch (error) { throw new FlareError('NETWORK', `Could not fetch ${url}: ${error instanceof Error ? error.message : String(error)}`); }
  if (!response.ok) throw new FlareError('HTTP', `${options.label} HTTP ${response.status} for ${url}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (options.sha256 && sha256Hex(bytes) !== options.sha256.toLowerCase()) {
    throw new FlareError('CHECKSUM', `SHA-256 mismatch for ${url}`);
  }
  progress(bytes.length, bytes.length, 'network');
  return bytes;
}

/** Whether a request goes through the tool-calling template path. */
const usesTools = (args: CountArgs | GenerateArgs) => args.tools !== undefined || args.toolChoice !== undefined ||
  (args.messages ?? []).some(m => m?.role === 'tool' || m?.toolCalls !== undefined || m?.tool_calls !== undefined);
/** The JSON request for `apply_tool_chat`/`set_tools`, with SDK message
 * fields (`toolCalls`, `toolCallId`) mapped to OpenAI's. */
const toolRequest = (args: CountArgs | GenerateArgs) => {
  if (args.tools !== undefined && !Array.isArray(args.tools)) throw new FlareError('INVALID_TOOLS', 'tools must be an array');
  const messages: ChatMessage[] | undefined = args.messages ?? (args.message !== undefined
    ? [...(args.system ? [{ role: 'system' as const, content: args.system }] : []), { role: 'user' as const, content: args.message }] : undefined);
  if (!Array.isArray(messages)) throw new FlareError('INVALID_OPTIONS', 'Tool calling needs message or messages');
  const normalized = messages.map(m => {
    if (!m || typeof m !== 'object') throw new FlareError('INVALID_TOOLS', 'Each message must be an object');
    const { toolCalls, toolCallId, ...rest } = m;
    return { ...rest, ...(toolCalls !== undefined && rest.tool_calls === undefined ? { tool_calls: toolCalls } : {}),
      ...(toolCallId !== undefined && rest.tool_call_id === undefined ? { tool_call_id: toolCallId } : {}) };
  });
  let json: string | undefined;
  try { json = JSON.stringify({ messages: normalized, tools: args.tools, toolChoice: args.toolChoice, parallelToolCalls: args.parallelToolCalls }); }
  catch { /* reported below */ }
  if (typeof json !== 'string') throw new FlareError('INVALID_TOOLS', 'tools and messages must be JSON-serializable');
  return json;
};
/** Run a binding that validates tools, reporting failures as `INVALID_TOOLS`. */
const toolCall = <T>(run: () => T): T => {
  try { return run(); } catch (error) {
    if (error instanceof FlareError) throw error;
    throw new FlareError('INVALID_TOOLS', typeof (error as Error)?.message === 'string' ? (error as Error).message : String(error));
  }
};
const renderPrompt = (e: FlareEngine, args: CountArgs | GenerateArgs) => {
  if (usesTools(args)) {
    if (args.prompt !== undefined && args.messages === undefined && args.message === undefined) {
      throw new FlareError('INVALID_OPTIONS', 'tools need message or messages, not prompt');
    }
    const request = toolRequest(args);
    return toolCall(() => e.apply_tool_chat(request));
  }
  const prompt = args.messages !== undefined ? e.apply_chat_messages(JSON.stringify(args.messages))
    : args.message !== undefined ? e.apply_chat_template(args.message, args.system ?? '') : args.prompt;
  if (typeof prompt !== 'string') throw new FlareError('INVALID_OPTIONS', 'Provide prompt, message, or messages');
  return prompt;
};
const encode = (e: FlareEngine, text: string) => tokenizer ? tokenizer.encode(text) : e.encode_text(text);
/** Token IDs exactly as generation feeds them, including BOS. */
const encodePrompt = (e: FlareEngine, prompt: string) => {
  let tokens = encode(e, prompt);
  if (e.add_bos_token && e.bos_token_id !== undefined && tokens[0] !== e.bos_token_id) {
    tokens = new Uint32Array([e.bos_token_id, ...tokens]);
  }
  return tokens;
};

self.onmessage = async ({ data: { id, type, args } }: MessageEvent<WorkerRequest>) => {
  if (type === 'cancel') { if (active?.id === id) active.cancelled = true; return; }
  if (busy) { post({ id, type: 'error', code: 'BUSY', message: 'Worker is busy', recoverable: true }); return; }
  busy = true;
  active = { id, cancelled: false };
  try {
    let value: unknown;
    if (type === 'init') {
      if (args.cache || args.offline) {
        // Cached, verified against the hash recorded when this SDK was built:
        // a stale or corrupt binary would not match the JS glue.
        const wasmUrl = args.wasmUrl ?? new URL('../pkg/flare_web_bg.wasm', self.location.href).href;
        const bytes = await loadAsset(id, wasmUrl, 'wasm', { cache: true, offline: args.offline, sha256: wasmManifest.sha256, label: 'WASM' })
          .catch(error => {
            if (error instanceof FlareError && error.code === 'CHECKSUM') {
              throw new FlareError('CHECKSUM', `${error.message}. The WASM does not match this SDK build (pkg/flare_web_manifest.js); rebuild with npm run build`);
            }
            throw error;
          });
        await init({ module_or_path: bytes });
      } else {
        await init(args.wasmUrl ? { module_or_path: args.wasmUrl } : undefined);
      }
      initialized = true;
      value = JSON.parse(device_info());
    } else {
      if (!initialized) throw new Error('Worker is not initialized');
      if (type === 'inspect') {
        const manager = args.cache !== false ? await usableManager() : undefined;
        const { modelUrl, cache: _cache, ...options } = args;
        const cached = await manager?.get(modelUrl);
        value = await inspectGguf(cached ?? modelUrl, inspect_gguf_header, { fetch: globalFetch, webgpuAvailable: gpuPresent(), ...options });
      } else if (type === 'load') {
        const started = now();
        engine?.free(); engine = undefined;
        tokenizer?.free(); tokenizer = undefined;
        if (args.backend !== undefined && args.backend !== 'cpu' && args.backend !== 'webgpu') throw new Error('Unknown backend');
        if (args.contextLength !== undefined && (!Number.isInteger(args.contextLength) || args.contextLength < 1)) throw new Error('Invalid contextLength');
        const fetcher = args.offline ? offlineFetch : globalFetch;
        const useCache = args.cache || args.offline;
        // OPFS gives resumable, verified, atomically published downloads.
        // Without it, fall back to the Cache API (cached after a successful parse).
        manager = useCache ? await usableManager({ offline: args.offline }) : undefined;
        const cache = useCache && !manager ? await caches.open('flare-models-v1') : undefined;
        let response = await cache?.match(args.modelUrl);
        let source: ProgressSource = response ? 'cache' : 'network';
        // Preflight reads only the header (from the cache when present) and
        // refuses models the selected backend cannot run before downloading.
        // Legacy Cache API entries were validated when they were stored.
        let storedOnly = false;
        if (args.preflight !== false && !response) {
          const cachedBlob = await manager?.get(args.modelUrl, args.manifest);
          const report = await inspectGguf(cachedBlob ?? args.modelUrl, inspect_gguf_header,
            { fetch: fetcher, contextLength: args.contextLength, webgpuAvailable: gpuPresent() });
          assertLoadable(report, args.backend ?? 'cpu');
          storedOnly = report.requiresStoredFile;
          if (storedOnly && !useCache) throw needsStoredFile('set cache: true');
          if (storedOnly && (!manager || typeof FileReaderSync === 'undefined')) {
            throw needsStoredFile('it is not available here, for example in some private windows');
          }
        }
        const progress = (loaded: number, total: number, info: { source: ProgressSource }) =>
          post({ id, type: 'progress', loaded, total, asset: 'model', source: info.source });
        // Set when the browser has no room for a file: it is then used from memory.
        let cacheError: string | undefined;
        const notStored = (error: unknown) => { cacheError ??= error instanceof Error ? error.message : String(error); };
        // A cached model stays on disk and is read tensor by tensor.
        let file: Blob | undefined;
        if (manager) {
          try {
            const result = await manager.download(args.modelUrl, { ...args.manifest, evict: args.evict, onProgress: progress });
            source = result.fromCache ? 'cache' : 'network';
            file = result.blob;
          } catch (error) {
            if (!isQuotaError(error)) throw error;
            notStored(error);
            await manager.delete(args.modelUrl).catch(() => {});
            // Downloading it again into memory would not help.
            if (storedOnly) throw needsStoredFile(`there is no room (${cacheError})`);
          }
        }
        const bytes = file ? undefined : await readModel(args.modelUrl, response ?? await fetcher(args.modelUrl).catch(error => { throw networkError(error, args.modelUrl); }),
          source === 'network' ? args.manifest : undefined, (loaded, total) => progress(loaded, total, { source }));
        try {
          engine = await loadEngine(file ?? bytes!, args.contextLength);
        } catch (error) {
          // A cached file that no longer parses is corrupt: drop it so the next load re-downloads.
          if (manager && /GGUF parse error|Weight load error|Model config error/.test(String(error instanceof Error ? error.message : error))) {
            await manager.delete(args.modelUrl).catch(() => {});
          }
          throw error;
        }
        if (args.tokenizerUrl) {
          const json = await loadAsset(id, args.tokenizerUrl, 'tokenizer', { cache: args.cache, offline: args.offline, sha256: args.tokenizerSha256, label: 'Tokenizer', onNotStored: notStored });
          tokenizer = FlareTokenizer.from_json(new TextDecoder().decode(json));
        }
        if (!tokenizer && JSON.parse(engine.metadata_json)['tokenizer.ggml.model'] === 'gpt2') {
          throw new Error('This GGUF uses byte-level BPE; provide its original tokenizerUrl');
        }
        if (args.backend === 'webgpu' && !await engine.init_gpu()) {
          const architecture = JSON.parse(engine.metadata_json)['general.architecture'];
          throw new Error(architecture === 'qwen2'
            ? 'Qwen2 WebGPU execution is unsupported; select backend: cpu for its Q/K/V biases'
            : architecture === 'nanbeige'
              ? 'Nanbeige WebGPU execution is unsupported; select backend: cpu'
              : architecture === 'qwen35'
                ? 'Qwen3.5 WebGPU execution is unsupported; select backend: cpu'
                : architecture === 'gemma4'
                  ? 'Gemma 4 WebGPU execution is unsupported; select backend: cpu'
                  : 'WebGPU initialization failed');
        }
        // Cache only successfully parsed models. Failures other than lack of room surface to callers.
        if (cache && bytes && source === 'network') {
          await cache.put(args.modelUrl, new Response(bytes)).catch(error => { if (!isQuotaError(error)) throw error; notStored(error); });
        }
        value = { contextLength: engine.max_seq_len, loadMs: now() - started, source, ...(cacheError !== undefined && { cacheError }) };
      } else if (type === 'reset') { engine?.reset(); }
      else if (type === 'count') {
        if (!engine) throw new FlareError('NO_MODEL', 'No model loaded');
        const { text, ...request } = args;
        value = text !== undefined ? encode(engine, text).length : encodePrompt(engine, renderPrompt(engine, request)).length;
      }
      else if (type === 'decide') {
        if (!engine || !tokenizer) throw new Error('Decisions require a loaded Qwen3 model and its original tokenizerUrl');
        const start = now();
        value = { ...JSON.parse(engine.decide(tokenizer, JSON.stringify(args))), decisionMs: now() - start };
      }
      else if (type === 'generate') {
        if (!engine) throw new Error('No model loaded');
        const started = now();
        const maxTokens = args.maxTokens ?? 128;
        const temperature = args.temperature ?? 0;
        const topP = args.topP ?? 1;
        const topK = args.topK ?? 0;
        const minP = args.minP ?? 0;
        const repeatPenalty = args.repeatPenalty ?? 1;
        if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > engine.max_seq_len ||
            !Number.isFinite(temperature) || temperature < 0 ||
            !Number.isFinite(topP) || topP <= 0 || topP > 1 ||
            !Number.isInteger(topK) || topK < 0 || topK > engine.vocab_size ||
            !Number.isFinite(minP) || minP < 0 || minP > 1 ||
            !Number.isFinite(repeatPenalty) || repeatPenalty <= 0) throw new FlareError('INVALID_OPTIONS', 'Invalid sampling options');
        if (args.seed !== undefined && (!Number.isInteger(args.seed) || args.seed < 0 || args.seed > 0xffffffff)) throw new FlareError('INVALID_OPTIONS', 'Invalid seed');
        const tokens = encodePrompt(engine, renderPrompt(engine, args));
        if (!tokens.length) throw new FlareError('INVALID_OPTIONS', 'Prompt is empty');
        if (tokens.length + maxTokens > engine.max_seq_len) {
          throw new FlareError('CONTEXT_OVERFLOW', `Prompt (${tokens.length} tokens) and maxTokens (${maxTokens}) exceed context ${engine.max_seq_len}`);
        }
        const toolMode = usesTools(args);
        if (toolMode && args.jsonSchema !== undefined) throw new FlareError('INVALID_OPTIONS', 'jsonSchema cannot be combined with tools');
        // Keep the processed context, unless the caller wants a full prefill.
        const reuse = args.reuseContext !== false;
        if (reuse) engine.reset_stream(); else engine.reset();
        engine.set_rng_seed(args.seed ?? 0x12345678);
        if (toolMode) {
          const request = toolRequest(args);
          toolCall(() => tokenizer ? engine!.set_tools_with_tokenizer(tokenizer, request) : engine!.set_tools(request));
        }
        const constrained = args.jsonSchema !== undefined || toolMode;
        if (args.jsonSchema !== undefined) {
          let schema: string | undefined;
          try { schema = JSON.stringify(args.jsonSchema); } catch { /* reported below */ }
          if (typeof schema !== 'string' || !args.jsonSchema || typeof args.jsonSchema !== 'object' || Array.isArray(args.jsonSchema)) {
            throw new FlareError('INVALID_SCHEMA', 'jsonSchema must be a JSON Schema object');
          }
          try {
            if (tokenizer) engine.set_json_schema_with_tokenizer(tokenizer, schema);
            else engine.set_json_schema(schema);
          } catch (error) {
            throw new FlareError('INVALID_SCHEMA', typeof (error as Error)?.message === 'string' ? (error as Error).message : String(error));
          }
        }
        // Chunked prefill: each step targets PREFILL_SLICE_MS, then yields so
        // a cancel message is handled without terminating the worker.
        let reusedTokens = 0;
        if (reuse) reusedTokens = engine.begin_stream_reusing(tokens, maxTokens, temperature, topP, topK, repeatPenalty, minP);
        else engine.begin_stream_chunked(tokens, maxTokens, temperature, topP, topK, repeatPenalty, minP);
        const prefillTokens = tokens.length - reusedTokens;
        let chunk = 16;
        for (;;) {
          const stepStart = now();
          if (await engine.prefill_step_async(chunk)) break;
          chunk = Math.min(512, Math.max(4, Math.round(chunk * PREFILL_SLICE_MS / Math.max(1, now() - stepStart))));
          await checkpoint();
        }
        const prefillMs = now() - started;
        await checkpoint();
        const decoder = new TextDecoder();
        const tokenIds: number[] = [];
        let text = '';
        let firstAt: number | undefined, lastAt: number | undefined;
        while (!engine.stream_done) {
          let tokenId: number | undefined;
          try { tokenId = await engine.next_token_async(); } catch (error) {
            const reason = constrained ? engine.json_error : undefined;
            if (reason) throw new FlareError('UNSATISFIABLE', reason);
            throw error;
          }
          if (tokenId === undefined) break;
          lastAt = now(); firstAt ??= lastAt;
          tokenIds.push(tokenId);
          const piece = tokenizer ? decoder.decode(tokenizer.decode_bytes(new Uint32Array([tokenId])), { stream: true }) : engine.decode_token_chunk(tokenId);
          text += piece; post({ id, type: 'token', text: piece, tokenId });
          await checkpoint();
        }
        const tail = tokenizer ? decoder.decode() : engine.flush_decode();
        if (tail) { text += tail; post({ id, type: 'token', text: tail, tokenId: -1 }); }
        const decodeMs = firstAt !== undefined && lastAt !== undefined ? lastAt - firstAt : 0;
        const rate = (count: number, ms: number) => count > 0 && ms > 0 ? count * 1000 / ms : null;
        value = { text, tokenIds, stopReason: engine.stream_stop_reason, timings: {
          ttftMs: firstAt !== undefined ? firstAt - started : null,
          promptTokens: tokens.length, reusedTokens,
          prefillMs, prefillTokens, prefillTokensPerSecond: rate(prefillTokens, prefillMs),
          // The first token comes from the prefill logits; later ones cost a decode step each.
          decodeMs, decodeTokens: tokenIds.length, decodeTokensPerSecond: rate(tokenIds.length - 1, decodeMs),
          totalMs: now() - started } };
        if (toolMode) {
          // Parsed from the constrained bytes: content outside calls, and
          // only calls that closed before the token budget ran out.
          const reply = engine.tool_reply();
          engine.clear_json_schema();
          if (reply === undefined) value = { ...value as object, toolCalls: [] };
          else {
            const parsed = JSON.parse(reply) as { content: string; done: boolean; toolCalls: { id: string; name: string; arguments: string }[] };
            const toolCalls = parsed.toolCalls.map(c => ({ id: c.id, name: c.name, arguments: JSON.parse(c.arguments) }));
            const base = value as { stopReason: string };
            value = { ...base, text: parsed.content, toolCalls,
              stopReason: !parsed.done ? 'length' : toolCalls.length ? 'tool_calls' : base.stopReason };
          }
        } else if (constrained) {
          // Only a closed value that satisfied the schema is parsed; budget
          // exhaustion leaves jsonComplete false and json undefined.
          const jsonComplete = engine.json_complete;
          engine.clear_json_schema();
          value = jsonComplete ? { ...value as object, jsonComplete, json: JSON.parse(text) } : { ...value as object, jsonComplete };
        }
      } else throw new Error(`Unknown operation: ${type}`);
    }
    post({ id, type: 'result', value });
  } catch (error) {
    const cancelled = error instanceof FlareError && error.code === 'ABORTED' && active?.cancelled;
    // A WASM trap may leave a borrowed/invalid object. Cleanup must not hide the error.
    if (type === 'load') {
      try { engine?.free(); tokenizer?.free(); } catch { /* Worker termination remains available. */ }
      engine = undefined; tokenizer = undefined;
    }
    if (cancelled) {
      // Cooperative cancel: drop the partial stream, keep the model loaded and
      // the prompt processed so far, which a retry can reuse.
      try { engine?.reset_stream(); } catch { /* The page falls back to terminating the worker. */ }
      post({ id, type: 'error', code: 'ABORTED', message: 'Operation cancelled', recoverable: true });
    } else {
      // Inspection is a new API and reports specific codes; other operations keep
      // their operation code and carry the specific code as `reason`.
      const reason = error instanceof FlareError ? error.code : undefined;
      const code = type === 'inspect' && reason ? reason : type.toUpperCase();
      // Validation errors are raised before the engine runs, so it is intact.
      const recoverable = reason === 'INVALID_OPTIONS' || reason === 'CONTEXT_OVERFLOW' || reason === 'INVALID_SCHEMA' || reason === 'INVALID_TOOLS' || reason === 'UNSATISFIABLE' || type === 'count';
      post({ id, type: 'error', code, message: error instanceof Error ? error.message : String(error), reason, recoverable });
    }
  } finally { busy = false; active = undefined; }
};
