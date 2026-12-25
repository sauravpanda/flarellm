/** Browser SDK. Low-level generated bindings remain available at /wasm. */
import type { WorkerRequest, WorkerResponse } from './protocol.js';
import { FlareError } from './errors.js';
import type { InspectOptions, ModelInspection, ModelManifest, ProgressSource } from './models.js';
export * from './models.js';
export { Sha256, sha256Hex } from './sha256.js';

export * from '../pkg/flare_web.js';
export { default } from '../pkg/flare_web.js';
/** Which file a progress event is about. */
export type ProgressAsset = 'wasm' | 'tokenizer' | 'model';
export interface ProgressInfo {
  asset: ProgressAsset;
  /** `'cache'`: read from persistent storage (reported once, complete).
   * `'network'`: downloading. */
  source: ProgressSource;
}
export interface FlareConfig {
  modelUrl?: string;
  wasmUrl?: string;
  /** Optional original Hugging Face tokenizer.json; otherwise uses embedded GGUF vocabulary. */
  tokenizerUrl?: string;
  /** Expected SHA-256 (hex) of the tokenizer file, verified before it is used or cached. */
  tokenizerSha256?: string;
  backend?: 'cpu' | 'webgpu';
  /** Persist downloads. The model uses OPFS (resumable, verified, atomically
   * published, see ModelManager) when available, else the Cache API. With
   * OPFS the WASM binary and tokenizer are kept too (directory
   * `flare-assets-v1`) and re-hashed on every read; the WASM must match the
   * hash recorded when the SDK was built. */
  cache?: boolean;
  /** Never use the network for WASM, tokenizer or model: everything must
   * already be cached (implies `cache`). A missing file fails with reason
   * `OFFLINE`. Needs OPFS for the WASM and tokenizer, and the app's own
   * service worker for the page and the SDK modules (see `Flare.assetUrls`). */
  offline?: boolean;
  /** Called for each downloaded chunk, and once for each cache hit. */
  onProgress?: (loaded: number, total: number, info: ProgressInfo) => void;
  /** How long `cancel()` waits for the worker to stop cooperatively (between
   * prefill chunks or decode steps) before terminating it. Default 2000 ms. */
  cancelTimeoutMs?: number;
  /** Allocate the KV cache for at most this many tokens (default: the
   * model's context). Use `inspectModel(...).recommendation.contextLength`
   * when the default does not fit. */
  contextLength?: number;
  /** Inspect the GGUF header before downloading and refuse models that the
   * selected backend cannot run or that would exceed the WASM memory limit
   * at `contextLength` (default true). */
  preflight?: boolean;
  /** Expected size/SHA-256 of the model file; verified before it is cached. */
  manifest?: ModelManifest;
  /** Evict least-recently-used cached models when storage is short. */
  evict?: boolean;
}
export interface InspectModelOptions extends InspectOptions {
  signal?: AbortSignal;
  /** Read the header from the persistent cache when present (default true). */
  cache?: boolean;
  /** WASM URL for the temporary worker used by the static method. */
  wasmUrl?: string;
}
export interface GenerateOptions {
  prompt: string;
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  repeatPenalty?: number;
  seed?: number;
  /** Do not process again the part of the prompt that this instance already
   * processed for the previous request, such as the earlier turns of a chat
   * (default true). The instance keeps one conversation; `reset()` drops it.
   * Rounding differs slightly from a full prefill, so greedy output can change
   * where two tokens score almost the same. `false` processes everything. */
  reuseContext?: boolean;
  /** Constrain the output to one JSON value matching this schema (a
   * documented subset: object, array, string, number, integer, boolean,
   * null, enum/const, properties, required, items, min/maxItems,
   * min/maxLength). Unsupported keywords reject with code `GENERATE`,
   * reason `INVALID_SCHEMA`; a vocabulary that cannot continue the value
   * rejects with reason `UNSATISFIABLE`. The result then carries
   * `jsonComplete` and, when complete, the parsed `json`. Valid JSON is not
   * a guarantee that the extracted content is correct. */
  jsonSchema?: JsonSchema;
  signal?: AbortSignal;
  onToken?: (text: string, tokenId: number) => void;
}
/** JSON Schema object (see `GenerateOptions.jsonSchema` for the subset). */
export type JsonSchema = { [keyword: string]: unknown };
/** A function tool, OpenAI-shaped. `parameters` is a JSON Schema object in
 * the `jsonSchema` subset (`type: 'object'`); unsupported keywords reject
 * with reason `INVALID_TOOLS`. A bare `{ name, description, parameters }`
 * is accepted too. */
export type ToolDefinition =
  | { type: 'function'; function: { name: string; description?: string; parameters?: JsonSchema } }
  | { name: string; description?: string; parameters?: JsonSchema };
/** `auto` (default): the model may answer or call tools. `none`: tools are
 * left out of the prompt. `required`: at least one call. `{ name }`: a call
 * of that tool. */
export type ToolChoice = 'auto' | 'none' | 'required' | { name: string } | { type: 'function'; function: { name: string } };
/** A tool call. `arguments` matches the tool's `parameters` schema. */
export interface ToolCall { id: string; name: string; arguments: Record<string, unknown> }
export interface ChatMessage {
  role: 'system' | 'user' | 'assistant' | 'tool';
  /** Use `''` for an assistant turn that only holds tool calls. */
  content: string;
  /** Assistant tool calls (a result's `toolCalls`, or OpenAI `tool_calls`). */
  toolCalls?: ToolCall[];
  tool_calls?: { id: string; type: 'function'; function: { name: string; arguments: string | Record<string, unknown> } }[];
  /** For `role: 'tool'`: the call this result answers. */
  toolCallId?: string;
  tool_call_id?: string;
}
export interface ChatOptions extends Omit<GenerateOptions, 'prompt'> {
  messages?: ChatMessage[];
  message?: string;
  /** Kept for source compatibility; onToken controls streaming delivery. */
  stream?: boolean;
  system?: string;
  /** Tools the model may call; see TOOLS.md. Tool names and arguments are
   * constrained to these definitions. Not combinable with `jsonSchema`. */
  tools?: ToolDefinition[];
  toolChoice?: ToolChoice;
  /** Allow several calls in one reply (Hermes-style templates; default true). */
  parallelToolCalls?: boolean;
}
/** Wall-clock timings of one generation. */
export interface GenerationTimings {
  /** Model load done by this call because no model was loaded yet (0 otherwise). */
  loadMs: number;
  /** Worker request start → first token: tokenization, prefill and the first sample. */
  ttftMs: number | null;
  /** Prompt length, including the chat template and BOS. */
  promptTokens: number;
  /** Prompt tokens kept from the previous request (see `reuseContext`). */
  reusedTokens: number;
  prefillMs: number;
  /** Prompt tokens processed by this request: `promptTokens - reusedTokens`. */
  prefillTokens: number;
  prefillTokensPerSecond: number | null;
  /** First → last generated token. */
  decodeMs: number;
  decodeTokens: number;
  /** Tokens after the first, per second of `decodeMs`. */
  decodeTokensPerSecond: number | null;
  /** Whole request in the worker, plus `loadMs`. */
  totalMs: number;
}
export interface GenerationResult {
  text: string;
  tokenIds: number[];
  /** `eos` (finished, including a closed JSON value), `tool_calls` (the
   * reply ended with tool calls), `length` (token budget exhausted),
   * `stop_sequence`, or `error`. */
  stopReason: string;
  timings: GenerationTimings;
  /** With `jsonSchema`: whether `text` is one complete value that satisfies
   * the schema. False when the token budget ran out first. */
  jsonComplete?: boolean;
  /** With `jsonSchema` and `jsonComplete`: the parsed value. */
  json?: unknown;
  /** With `tools`: complete calls, in order (empty when the model answered
   * in text). `stopReason` is then `tool_calls`, and `text` holds only the
   * content outside the calls. */
  toolCalls?: ToolCall[];
}
export interface LoadResult {
  /** Context window the KV cache was allocated for (prompt + output tokens). */
  contextLength: number;
  loadMs: number;
  /** Where the model bytes came from. */
  source: ProgressSource;
  /** With `cache: true`: why the model or its tokenizer could not be stored
   * (the browser had no room). The model works, but the next load downloads
   * again. Absent when everything was stored. */
  cacheError?: string;
}
/** A raw string (counted without BOS or chat template), or a request counted
 * exactly as `generate`/`chat` would feed it to the model (template and BOS included). */
export type CountInput = string | { prompt: string } | Pick<ChatOptions, 'message' | 'messages' | 'system' | 'tools' | 'toolChoice'>;
/** Experimental text-only Qwen3 CPU decision; 2..8 unique trimmed choices. */
export interface DecisionOptions<C extends string = string> {
  state: string;
  question: string;
  choices: readonly C[];
  signal?: AbortSignal;
}
export interface DecisionResult<C extends string = string> {
  choice: C;
  /** Original choice index; exact logit ties select the first. */
  index: number;
  /** Original order. Relative candidate scores, NOT calibrated confidence. */
  scores: { choice: C; label: string; tokenId: number; logit: number; score: number }[];
  promptVersion: 'qwen3-choice-v1';
  prompt: string;
  promptIds: number[];
  /** Worker wall time for validation, tokenization and one CPU prefill. */
  decisionMs: number;
}
export { FlareError };
type RequestType = WorkerRequest['type'];
/** Requests the worker interrupts cooperatively, keeping the model loaded.
 * Loading, initialization and inspection have no loaded state worth keeping,
 * so cancelling them terminates the worker at once. */
const COOPERATIVE: ReadonlySet<RequestType> = new Set(['generate', 'decide', 'count', 'reset']);
const SDK_MODULES = ['./index.js', './worker.js', './errors.js', './models.js', './sha256.js',
  '../pkg/flare_web.js', '../pkg/flare_web_manifest.js'];
interface Pending {
  id: number;
  type: RequestType;
  resolve: (value: unknown) => void;
  reject: (reason: unknown) => void;
  onToken?: GenerateOptions['onToken'];
  /** Set once a cooperative cancel was sent; fires the termination fallback. */
  cancelTimer?: ReturnType<typeof setTimeout>;
}
export class Flare {
  private worker?: Worker;
  private pending?: Pending;
  private sequence = 0;
  private busy = false;
  private current?: Promise<unknown>;
  private interruption?: { error: unknown };
  private disposed = false;
  private loaded = false;
  private loadInfo?: LoadResult;
  private config: FlareConfig;
  private info: Record<string, unknown> = {};
  private constructor(config: FlareConfig) {
    this.config = { ...config };
    for (const key of ['modelUrl', 'wasmUrl', 'tokenizerUrl'] as const) {
      if (this.config[key]) this.config[key] = new URL(this.config[key], globalThis.location.href).href;
    }
  }
  static async init(config: FlareConfig = {}): Promise<Flare> {
    const flare = new Flare(config);
    try {
      await flare.exclusive(async () => { await flare.connect(); if (config.modelUrl) await flare.load(); });
      return flare;
    } catch (error) { flare.dispose(); throw error; }
  }
  /** URLs of the SDK's JavaScript modules and WASM binary, for an app's
   * service worker to precache. With `cache: true` (OPFS) the SDK keeps the
   * WASM, tokenizer and model itself; the page and these modules must come
   * from the app's own cache for a fully offline start. */
  static assetUrls(): { modules: string[]; wasm: string } {
    return { modules: SDK_MODULES.map(path => new URL(path, import.meta.url).href),
      wasm: new URL('../pkg/flare_web_bg.wasm', import.meta.url).href };
  }
  get webgpuAvailable(): boolean { return this.info.webgpu === true; }
  get deviceInfo(): Record<string, unknown> { return { ...this.info }; }
  /** Context window of the loaded model in tokens (prompt + output), or
   * undefined before a model is loaded. */
  get contextLength(): number | undefined { return this.loaded ? this.loadInfo?.contextLength : undefined; }
  /** Whether a model is loaded in the worker. */
  get modelLoaded(): boolean { return this.loaded; }
  private exclusive<T>(run: () => Promise<T>, signal?: AbortSignal): Promise<T> {
    if (this.disposed) return Promise.reject(new FlareError('DISPOSED', 'Engine is disposed'));
    if (this.busy) return Promise.reject(new FlareError('BUSY', 'Only one operation may run at a time'));
    if (signal?.aborted) return Promise.reject(new FlareError('ABORTED', 'Operation cancelled'));
    this.busy = true;
    this.interruption = undefined;
    const abort = () => { void this.cancel(); };
    signal?.addEventListener('abort', abort, { once: true });
    const task = (async () => {
      try {
        const result = await run();
        this.checkInterrupted();
        return result;
      }
      finally { signal?.removeEventListener('abort', abort); this.busy = false; }
    })();
    this.current = task;
    return task;
  }
  private checkInterrupted(): void {
    if (this.interruption) throw this.interruption.error;
  }
  private async connect(): Promise<void> {
    this.checkInterrupted();
    if (this.worker) return;
    const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    this.worker = worker;
    worker.onmessage = ({ data }: MessageEvent<WorkerResponse>) => {
      if (this.worker !== worker || data.id !== this.pending?.id) return;
      const pending = this.pending!;
      const cancelling = pending.cancelTimer !== undefined;
      try {
        if (data.type === 'progress') this.config.onProgress?.(data.loaded, data.total, { asset: data.asset, source: data.source });
        else if (data.type === 'token') { if (!cancelling) pending.onToken?.(data.text, data.tokenId); }
        else {
          this.pending = undefined;
          clearTimeout(pending.cancelTimer);
          if (data.type === 'error') {
            const error = cancelling ? this.interruption?.error ?? new FlareError('ABORTED', 'Operation cancelled')
              : new FlareError(data.code, data.message, data.reason);
            // Unexpected failures may leave WASM state invalid: start over.
            if (!data.recoverable) this.destroy(error);
            pending.reject(error);
          } else if (cancelling) pending.reject(this.interruption?.error ?? new FlareError('ABORTED', 'Operation cancelled'));
          else pending.resolve(data.value);
        }
      } catch (error) { this.destroy(error); }
    };
    worker.onerror = event => { event.preventDefault(); if (this.worker === worker) this.destroy(new FlareError('WORKER', event.message)); };
    worker.onmessageerror = () => { if (this.worker === worker) this.destroy(new FlareError('PROTOCOL', 'Cannot deserialize worker response')); };
    const { wasmUrl, cache, offline } = this.config;
    this.info = await this.request<Record<string, unknown>>('init', { wasmUrl, cache, offline });
  }
  private request<T = void>(type: RequestType, args: WorkerRequest['args'] = {}, onToken?: GenerateOptions['onToken']): Promise<T> {
    if (this.interruption) return Promise.reject(this.interruption.error);
    return new Promise((resolve, reject) => {
      const id = ++this.sequence;
      this.pending = { id, type, resolve: value => resolve(value as T), reject, onToken };
      try { this.worker!.postMessage({ id, type, args }); }
      catch (error) { this.destroy(error); }
    });
  }
  private async load(): Promise<LoadResult> {
    if (!this.config.modelUrl) throw new FlareError('NO_MODEL', 'Call loadModel first');
    const { cache, offline, backend, tokenizerUrl, tokenizerSha256, contextLength, preflight, manifest, evict } = this.config;
    const result = await this.request<LoadResult>('load',
      { modelUrl: this.config.modelUrl, cache, offline, backend, tokenizerUrl, tokenizerSha256, contextLength, preflight, manifest, evict });
    this.checkInterrupted();
    this.loaded = true;
    this.loadInfo = result;
    return result;
  }
  /** Ensure the configured model is loaded; returns the time spent loading now. */
  private async ensureLoaded(): Promise<number> {
    await this.connect();
    if (this.loaded) return 0;
    const start = performance.now();
    await this.load();
    return performance.now() - start;
  }
  async loadModel(modelUrl: string, options: { signal?: AbortSignal } = {}): Promise<LoadResult> {
    return this.exclusive(async () => {
      this.config.modelUrl = new URL(modelUrl, globalThis.location.href).href;
      this.loaded = false;
      await this.connect();
      return this.load();
    }, options.signal);
  }
  /** Report architecture, quantization, context, tokenizer, backend
   * compatibility and a peak-memory estimate for a GGUF model, reading only
   * its header (HTTP Range when supported). Does not load the model.
   * Rejects with `MALFORMED_GGUF`, `HTTP`, `NETWORK` or `HEADER_TOO_LARGE`. */
  async inspectModel(modelUrl: string, options: InspectModelOptions = {}): Promise<ModelInspection> {
    return this.exclusive(async () => {
      const { signal, wasmUrl, ...args } = options;
      await this.connect();
      return this.request<ModelInspection>('inspect', { ...args, modelUrl: new URL(modelUrl, globalThis.location.href).href });
    }, options.signal);
  }
  /** `inspectModel` in a temporary worker, without creating an engine. */
  static async inspectModel(modelUrl: string, options: InspectModelOptions = {}): Promise<ModelInspection> {
    const flare = await Flare.init({ wasmUrl: options.wasmUrl });
    try { return await flare.inspectModel(modelUrl, options); }
    finally { flare.dispose(); }
  }
  /** Count tokens with the loaded model's tokenizer, in the worker. A string
   * is counted as raw text; `{ prompt }`, `{ message, system }` or
   * `{ messages }` are counted exactly as `generate`/`chat` would send them,
   * including the chat template and BOS. Loads the configured model if needed. */
  async countTokens(input: CountInput, options: { signal?: AbortSignal } = {}): Promise<number> {
    return this.exclusive(async () => {
      await this.ensureLoaded();
      const args = typeof input === 'string' ? { text: input } : input;
      return this.request<number>('count', args);
    }, options.signal);
  }
  async generate(options: GenerateOptions): Promise<GenerationResult> { return this.generateRequest(options); }
  async chat(options: ChatOptions): Promise<GenerationResult> { return this.generateRequest(options); }
  private async generateRequest(options: GenerateOptions | ChatOptions): Promise<GenerationResult> {
    return this.exclusive(async () => {
      const { signal, onToken, stream: _stream, ...args } = options as ChatOptions & { prompt?: string };
      const loadMs = await this.ensureLoaded();
      const result = await this.request<GenerationResult>('generate', args, onToken);
      // Older workers return no timings.
      if (result.timings) result.timings = { ...result.timings, loadMs, totalMs: result.timings.totalMs + loadMs };
      return result;
    }, options.signal);
  }
  async decide<const C extends string>(options: DecisionOptions<C>): Promise<DecisionResult<C>> {
    return this.exclusive(async () => {
      const { signal, ...args } = options;
      await this.ensureLoaded();
      return this.request<DecisionResult<C>>('decide', args);
    }, options.signal);
  }
  async reset(): Promise<void> {
    return this.exclusive(async () => { if (this.worker) await this.request('reset'); });
  }
  /** Cancel the running operation; it rejects with `ABORTED`.
   *
   * Generation stops cooperatively between prefill chunks or decode steps,
   * so the model stays loaded and the next request starts at once. If the
   * worker does not stop within `cancelTimeoutMs`, it is terminated and the
   * next request reloads the model. Cancelling a load, initialization or
   * inspection terminates the worker immediately. Resolves once the engine
   * accepts a new request; does nothing when idle. */
  cancel(): Promise<void> {
    const settled = (this.current ?? Promise.resolve()).then(() => {}, () => {});
    if (!this.busy) return Promise.resolve();
    const error = new FlareError('ABORTED', 'Operation cancelled');
    const pending = this.pending;
    if (!pending) {
      // Between lifecycle steps: the next step sees the interruption and
      // nothing is dispatched; the worker and model are kept.
      this.interruption ??= { error };
      return settled;
    }
    if (!this.worker || !COOPERATIVE.has(pending.type)) {
      this.destroy(new FlareError('ABORTED', pending.type === 'load'
        ? 'Operation cancelled; the model will load again on the next request' : 'Operation cancelled'));
      return settled;
    }
    if (pending.cancelTimer !== undefined) return settled;
    this.interruption ??= { error };
    pending.cancelTimer = setTimeout(() => {
      if (this.pending === pending) this.destroy(new FlareError('ABORTED', 'Operation cancelled; the worker did not stop in time and the model will reload'));
    }, this.config.cancelTimeoutMs ?? 2000);
    try { this.worker.postMessage({ id: pending.id, type: 'cancel', args: {} } satisfies WorkerRequest); }
    catch (cause) { this.destroy(cause); }
    return settled;
  }
  dispose(): void { this.disposed = true; this.destroy(new FlareError('DISPOSED', 'Engine is disposed')); }
  private destroy(error: unknown): void {
    if (this.busy) this.interruption ??= { error };
    this.worker?.terminate(); this.worker = undefined; this.loaded = false;
    const pending = this.pending; this.pending = undefined;
    if (pending) { clearTimeout(pending.cancelTimer); pending.reject(error); }
  }
}
