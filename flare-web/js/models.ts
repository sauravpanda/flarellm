/** Model preflight and download management.
 *
 * - `inspectGguf` reads only the GGUF header (HTTP Range requests, or a
 *   cancelled streaming GET when the server ignores Range) and asks the WASM
 *   parser for a compatibility and memory report.
 * - `ModelManager` downloads models into a persistent store with resume
 *   (Range + ETag/Last-Modified), size/checksum verification, atomic publish,
 *   quota checks and eviction.
 *
 * Everything here runs in windows and workers and takes its I/O
 * (`fetch`, store, storage estimate) as injectable dependencies. */
import { FlareError } from './errors.js';
import { Sha256, sha256Hex } from './sha256.js';

// ---------------------------------------------------------------------------
// Inspection report (mirrors flare-loader/src/inspect.rs)
// ---------------------------------------------------------------------------

export type SupportLevel = 'supported' | 'experimental' | 'unsupported';
export type KvDtype = 'f32' | 'f16' | 'q8_0';
export interface BackendSupport { status: SupportLevel; reasons: string[] }
export interface FormatUsage { format: string; tensors: number; elements: number; bytes: number }
export interface MemoryEstimate {
  /** Peak bytes outside WASM memory while downloading/assembling. */
  jsStagingBytes: number;
  weightsBytes: number;
  kvCacheBytes: number;
  kvDtype: KvDtype;
  activationBytes: number;
  /** WASM memory high-water mark; WASM memory never shrinks. */
  wasmPeakBytes: number;
  peakBytes: number;
  budgetBytes: number;
  wasmLimitBytes: number;
  fits: boolean;
  /** Weights in GPU buffers. */
  gpuUploadBytes: number | null;
  /** Keys, values and other state in GPU buffers, if stored as f32. */
  gpuStateBytes: number | null;
  gpuFits: boolean | null;
  contextLen: number;
  /** What the estimate assumes; it is not a guarantee of available memory. */
  assumptions: string[];
}
export interface ModelReport {
  ggufVersion: number;
  name: string | null;
  architecture: string | null;
  architectureSupported: boolean;
  headerBytes: number;
  expectedFileBytes: number;
  fileBytes: number | null;
  tensorCount: number;
  parameters: number;
  dimensions: {
    layers: number; hidden: number; heads: number; kvHeads: number;
    headDim: number; feedForward: number; vocab: number; experts: number;
  } | null;
  quantization: {
    fileType: string | null; dominant: string; mixed: boolean;
    bitsPerWeight: number; formats: FormatUsage[];
  };
  context: { trained: number | null; engineDefault: number; estimated: number };
  tokenizer: {
    model: string | null; vocabSize: number | null; hasMerges: boolean; hasScores: boolean;
    bosTokenId: number | null; eosTokenId: number | null; chatTemplate: boolean;
    embeddedUsable: boolean; requiresTokenizerJson: boolean;
  };
  compatibility: { cpu: BackendSupport; webgpu: BackendSupport };
  /** At least one backend is supported or experimental. */
  loadable: boolean;
  /** The model keeps reading its file while it runs: load it with
   * `cache: true` in a browser that has OPFS. */
  requiresStoredFile: boolean;
  memory: MemoryEstimate | null;
  recommendation: { contextLength: number | null; quantization: string | null; message: string } | null;
  warnings: string[];
}
export interface ModelInspection extends ModelReport {
  url: string | null;
  /** The server honoured Range requests (false: streamed and cancelled). */
  rangeSupported: boolean;
  /** Bytes read to inspect the header. */
  bytesRead: number;
}
/** Environment for the estimate; see `InspectOptions` in flare-loader. */
export interface InspectOptions {
  target?: 'browser' | 'native';
  contextLength?: number;
  budgetBytes?: number;
  wasmLimitBytes?: number;
  kvDtype?: KvDtype;
  stagingCopies?: number;
  webgpuAvailable?: boolean;
  gpuMaxBindingBytes?: number;
  gpuMaxBufferBytes?: number;
  gpuBudgetBytes?: number;
}
/** `inspect_gguf_header` from the WASM bindings. */
export type HeaderParser = (prefix: Uint8Array, fileSize: number, optionsJson: string) => string;
export interface InspectRequest extends InspectOptions {
  signal?: AbortSignal;
  fetch?: typeof fetch;
  /** First read size (default 256 KiB); grows geometrically. */
  initialBytes?: number;
  /** Give up past this header size (default 64 MiB). */
  maxHeaderBytes?: number;
}

type ParseStatus = { status: 'need_more_data'; minBytes: number } | { status: 'complete'; report: ModelReport };

const parseContentRange = (value: string | null) => {
  const match = value?.match(/^bytes (\d+)-(\d+)\/(\d+|\*)$/);
  return match ? { start: Number(match[1]), end: Number(match[2]), total: match[3] === '*' ? undefined : Number(match[3]) } : undefined;
};
/** Content-Length is the stored size only without a content coding. */
const identityLength = (response: Response) => {
  const encoding = response.headers.get('content-encoding');
  const length = response.headers.get('content-length');
  return (!encoding || encoding === 'identity') && length !== null && /^\d+$/.test(length) ? Number(length) : undefined;
};
const concat = (a: Uint8Array, b: Uint8Array) => {
  const out = new Uint8Array(a.length + b.length); out.set(a); out.set(b, a.length); return out;
};
const abortError = () => new FlareError('ABORTED', 'Operation cancelled');
const isAbort = (error: unknown) =>
  (error instanceof FlareError && error.code === 'ABORTED') || (error instanceof Error && error.name === 'AbortError');
/** @internal */
export const networkError = (error: unknown, url: string) =>
  isAbort(error) ? abortError() : error instanceof FlareError ? error
    : new FlareError('NETWORK', `Could not fetch ${url}: ${error instanceof Error ? error.message : String(error)}`);

/** Reader that can return part of a chunk and keep the rest for later. */
class ChunkReader {
  private leftover: Uint8Array = new Uint8Array(0);
  constructor(readonly reader: ReadableStreamDefaultReader<Uint8Array>) {}
  /** Read up to `limit` bytes. `done` is true once the stream has ended. */
  async read(limit: number): Promise<{ bytes: Uint8Array; done: boolean }> {
    let out: Uint8Array = this.leftover.subarray(0, limit);
    this.leftover = this.leftover.subarray(out.length);
    while (out.length < limit) {
      const { done, value } = await this.reader.read();
      if (done) return { bytes: out, done: true };
      const take = limit - out.length;
      out = concat(out, value.subarray(0, take));
      this.leftover = value.subarray(take);
    }
    return { bytes: out, done: false };
  }
  cancel(): Promise<void> { return this.reader.cancel(); }
}

/** Inspect a GGUF model from a URL or a local Blob without reading its weights. */
export async function inspectGguf(source: string | Blob, parse: HeaderParser, request: InspectRequest = {}): Promise<ModelInspection> {
  const { signal, fetch: fetcher = globalThis.fetch, initialBytes = 256 << 10, maxHeaderBytes = 64 << 20, ...options } = request;
  const optionsJson = JSON.stringify(options);
  let prefix = new Uint8Array(0);
  let fileSize: number | undefined;
  let rangeSupported = typeof source !== 'string';
  let stream: ChunkReader | undefined;
  let validator: string | undefined;
  let streamEnded = false;
  let want = initialBytes;
  const url = typeof source === 'string' ? source : null;
  if (typeof source !== 'string') fileSize = source.size;
  try {
    for (;;) {
      if (signal?.aborted) throw abortError();
      if (fileSize !== undefined) want = Math.min(want, fileSize);
      if (typeof source !== 'string') {
        prefix = new Uint8Array(await source.slice(0, want).arrayBuffer());
      } else if (prefix.length < want && !streamEnded) {
        if (!stream) {
          const headers: Record<string, string> = { Range: `bytes=${prefix.length}-${want - 1}` };
          if (validator && prefix.length) headers['If-Range'] = validator;
          const response = await fetcher(source, { headers, signal }).catch(e => { throw networkError(e, source); });
          if (response.status === 206) {
            const range = parseContentRange(response.headers.get('content-range'));
            if (!range || range.start !== prefix.length) {
              await response.body?.cancel();
              throw new FlareError('HTTP', `Unexpected Content-Range for ${source}`);
            }
            rangeSupported = true;
            fileSize = range.total ?? fileSize;
            validator ??= response.headers.get('etag') ?? response.headers.get('last-modified') ?? undefined;
            const body = response.body?.getReader();
            if (!body) throw new FlareError('HTTP', `Empty response body for ${source}`);
            const reader = new ChunkReader(body);
            const { bytes, done } = await reader.read(want - prefix.length);
            if (!done) await reader.cancel();
            prefix = concat(prefix, bytes);
            if (bytes.length === 0) streamEnded = true;
          } else if (response.status === 200) {
            // No Range support, or content changed under If-Range: stream
            // from the beginning and cancel once the header is parsed.
            rangeSupported = false;
            prefix = new Uint8Array(0);
            fileSize = identityLength(response);
            const body = response.body?.getReader();
            if (!body) throw new FlareError('HTTP', `Empty response body for ${source}`);
            stream = new ChunkReader(body);
          } else if (response.status === 416 && prefix.length) {
            fileSize = prefix.length; streamEnded = true;
            await response.body?.cancel();
          } else {
            await response.body?.cancel();
            throw new FlareError('HTTP', `Model HTTP ${response.status} for ${source}`);
          }
        }
        if (stream) {
          const { bytes, done } = await stream.read(want - prefix.length);
          prefix = concat(prefix, bytes);
          if (done) { streamEnded = true; fileSize ??= prefix.length; stream = undefined; }
        }
      }
      let status: ParseStatus;
      try { status = JSON.parse(parse(prefix, fileSize ?? -1, optionsJson)); }
      catch (error) {
        throw new FlareError('MALFORMED_GGUF', error instanceof Error ? error.message : String(error));
      }
      if (status.status === 'complete') {
        return { ...status.report, url, rangeSupported, bytesRead: prefix.length };
      }
      if (streamEnded) throw new FlareError('MALFORMED_GGUF', 'Malformed GGUF: file ends inside the header');
      if (status.minBytes > maxHeaderBytes) {
        throw new FlareError('HEADER_TOO_LARGE', `GGUF header is larger than ${maxHeaderBytes} bytes`);
      }
      want = Math.max(status.minBytes, prefix.length + 1);
    }
  } finally {
    await stream?.cancel().catch(() => {});
  }
}

/** Largest context that keeps the estimated WASM peak under its limit, or 0. */
function contextWithinWasmLimit({ wasmPeakBytes, wasmLimitBytes, kvCacheBytes, contextLen }: MemoryEstimate): number {
  const room = wasmLimitBytes - (wasmPeakBytes - kvCacheBytes);
  if (room <= 0 || kvCacheBytes <= 0) return 0;
  // Keep a fifth of the room free: the estimate leaves out fragmentation.
  return Math.floor(0.8 * room / (kvCacheBytes / contextLen) / 256) * 256;
}

/**
 * Throw `UNSUPPORTED_MODEL` unless the chosen backend can load the model, and
 * `MODEL_TOO_LARGE` when its estimated peak exceeds the WASM memory limit, where
 * loading would trap after the whole download.
 */
export function assertLoadable(report: ModelReport, backend: 'cpu' | 'webgpu' = 'cpu'): void {
  const support = report.compatibility[backend];
  if (support.status === 'unsupported') {
    throw new FlareError('UNSUPPORTED_MODEL',
      `${report.name ?? report.architecture ?? 'Model'} is unsupported on ${backend}: ${support.reasons.join('; ')}`);
  }
  const memory = report.memory;
  if (memory && memory.wasmPeakBytes > memory.wasmLimitBytes) {
    const gib = (bytes: number) => `${(bytes / 2 ** 30).toFixed(1)} GiB`;
    const context = contextWithinWasmLimit(memory);
    throw new FlareError('MODEL_TOO_LARGE',
      `${report.name ?? report.architecture ?? 'Model'} needs about ${gib(memory.wasmPeakBytes)} of WASM memory with a `
      + `${memory.contextLen}-token context; the limit is ${gib(memory.wasmLimitBytes)}. `
      + (context > 0 ? `Set contextLength to ${context} or less` : 'Choose a smaller model or quantization')
      + ', or pass preflight: false to try anyway');
  }
}

// ---------------------------------------------------------------------------
// Storage
// ---------------------------------------------------------------------------

export interface StoreWriter {
  write(chunk: Uint8Array): Promise<void>;
  /** Persist what was written. */
  close(): Promise<void>;
  /** Discard what this writer wrote. */
  abort(): Promise<void>;
}
/** Flat key/file store used by `ModelManager`. */
export interface ModelStore {
  /** File contents, or undefined when absent. */
  read(name: string): Promise<Blob | undefined>;
  /** Create or replace a small file in one step. */
  writeText(name: string, text: string): Promise<void>;
  /** Open for writing; `append` keeps existing bytes. */
  openWriter(name: string, append: boolean): Promise<StoreWriter>;
  rename(from: string, to: string): Promise<void>;
  remove(name: string): Promise<void>;
  list(): Promise<string[]>;
}

/** In-memory store: tests, and pages that opt out of persistence. */
export class MemoryModelStore implements ModelStore {
  readonly files = new Map<string, Uint8Array>();
  async read(name: string) { const f = this.files.get(name); return f && new Blob([f as Uint8Array<ArrayBuffer>]); }
  async writeText(name: string, text: string) { this.files.set(name, new TextEncoder().encode(text)); }
  async openWriter(name: string, append: boolean): Promise<StoreWriter> {
    const base = append ? this.files.get(name) ?? new Uint8Array(0) : new Uint8Array(0);
    const chunks: Uint8Array[] = [];
    return {
      write: async chunk => { chunks.push(chunk.slice()); },
      close: async () => { this.files.set(name, chunks.reduce(concat, base)); },
      abort: async () => {},
    };
  }
  async rename(from: string, to: string) {
    const f = this.files.get(from);
    if (!f) throw new Error(`No such file: ${from}`);
    this.files.set(to, f); this.files.delete(from);
  }
  async remove(name: string) { this.files.delete(name); }
  async list() { return [...this.files.keys()]; }
}

interface OpfsWritable { write(data: Uint8Array | string): Promise<void>; seek(position: number): Promise<void>; close(): Promise<void>; abort(): Promise<void> }
interface OpfsFileHandle { getFile(): Promise<File>; createWritable(options?: { keepExistingData?: boolean }): Promise<OpfsWritable>; move?(directory: OpfsDirectory, name: string): Promise<void> }
interface OpfsDirectory {
  getFileHandle(name: string, options?: { create?: boolean }): Promise<OpfsFileHandle>;
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<OpfsDirectory>;
  removeEntry(name: string): Promise<void>;
  keys(): AsyncIterable<string>;
}
const storageManager = () => (globalThis.navigator as Navigator | undefined)?.storage;

/** Whether the Origin Private File System is available here. */
export const opfsAvailable = () => typeof storageManager()?.getDirectory === 'function';

/** Origin Private File System store. Writable streams commit on close, so a
 * crash mid-write never replaces a file with a partial one. */
export class OpfsModelStore implements ModelStore {
  private dir?: Promise<OpfsDirectory>;
  constructor(private readonly directory = 'flare-models-v2') {}
  private root(): Promise<OpfsDirectory> {
    const storage = storageManager();
    if (!storage?.getDirectory) return Promise.reject(new FlareError('STORAGE_UNAVAILABLE', 'Origin Private File System is unavailable'));
    return this.dir ??= (storage.getDirectory() as unknown as Promise<OpfsDirectory>)
      .then(root => root.getDirectoryHandle(this.directory, { create: true }));
  }
  private async handle(name: string, create = false) {
    try { return await (await this.root()).getFileHandle(name, { create }); }
    catch (error) { if (create) throw error; return undefined; }
  }
  async read(name: string) { return (await (await this.handle(name))?.getFile()) ?? undefined; }
  async writeText(name: string, text: string) {
    const writable = await (await this.handle(name, true))!.createWritable();
    await writable.write(text); await writable.close();
  }
  async openWriter(name: string, append: boolean): Promise<StoreWriter> {
    const handle = (await this.handle(name, true))!;
    const size = append ? (await handle.getFile()).size : 0;
    const writable = await handle.createWritable({ keepExistingData: append });
    if (append) await writable.seek(size);
    return { write: chunk => writable.write(chunk), close: () => writable.close(), abort: () => writable.abort() };
  }
  async rename(from: string, to: string) {
    const source = await this.handle(from);
    if (!source) throw new Error(`No such file: ${from}`);
    await this.remove(to);
    // WebKit implements only the two-argument form; Chromium accepts both.
    if (source.move) { await source.move(await this.root(), to); return; }
    const writable = await (await this.handle(to, true))!.createWritable();
    const reader = (await source.getFile()).stream().getReader();
    try {
      for (let r = await reader.read(); !r.done; r = await reader.read()) await writable.write(r.value);
      await writable.close();
    } catch (error) { await writable.abort().catch(() => {}); throw error; }
    await this.remove(from);
  }
  async remove(name: string) {
    try { await (await this.root()).removeEntry(name); }
    catch (error) { if (!(error instanceof Error && error.name === 'NotFoundError')) throw error; }
  }
  async list() {
    const names: string[] = [];
    for await (const name of (await this.root()).keys()) names.push(name);
    return names;
  }
}

// ---------------------------------------------------------------------------
// Download manager
// ---------------------------------------------------------------------------

/** Published (complete, verified) cache entry. */
export interface CachedModel {
  url: string;
  size: number;
  /** SHA-256 hex when a manifest supplied one (verified) or one was computed. */
  sha256: string | null;
  etag: string | null;
  lastModified: string | null;
  completedAt: number;
  lastUsedAt: number;
}
/** Interrupted download that can resume. */
export interface PartialModel { url: string; bytes: number; size: number | null; resumable: boolean }
/** Expected file properties, e.g. from a model manifest. */
export interface ModelManifest { size?: number; sha256?: string }
/** Where loaded bytes came from: the persistent cache or a network download. */
export type ProgressSource = 'cache' | 'network';
export interface DownloadOptions extends ModelManifest {
  signal?: AbortSignal;
  /** `info.source` is `'cache'` for a cache hit (reported once, complete). */
  onProgress?: (loaded: number, total: number, info: { source: ProgressSource }) => void;
  /** Evict least-recently-used models when storage quota is short. */
  evict?: boolean;
  /** Compute SHA-256 even without an expected value (slower). */
  computeSha256?: boolean;
}
export interface DownloadResult { blob: Blob; model: CachedModel; fromCache: boolean; resumedFrom: number }
export interface StorageEstimateResult { usage: number; quota: number; available: number }
export interface ModelManagerOptions {
  store?: ModelStore;
  fetch?: typeof fetch;
  /** `navigator.storage`-like quota source; omit the method to skip quota checks. */
  storage?: { estimate?(): Promise<{ usage?: number; quota?: number }> };
  now?: () => number;
}

interface PartialMeta { url: string; size: number | null; etag: string | null; lastModified: string | null; sha256: string | null }

const RECORD = '.json', DATA = '.gguf', PART = '.part', PART_META = '.part.json';
const formatBytes = (n: number) => n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(1)} GB` : `${Math.ceil(n / (1 << 20))} MB`;

/** Whether the browser refused to store data for lack of space. @internal */
export const isQuotaError = (error: unknown) => error instanceof FlareError
  ? error.code === 'QUOTA' : (error as { name?: unknown } | undefined)?.name === 'QuotaExceededError';

/** Read a model into memory without storing it. The manifest's size and SHA-256
 * are checked as for stored downloads. @internal */
export async function readModel(url: string, response: Response, manifest: ModelManifest = {},
  onProgress?: (loaded: number, total: number) => void): Promise<Uint8Array<ArrayBuffer>> {
  if (!response.ok) {
    await response.body?.cancel().catch(() => {});
    throw new FlareError('HTTP', `Model HTTP ${response.status} for ${url}`);
  }
  if (!response.body) throw new FlareError('HTTP', `Empty response body for ${url}`);
  const reported = identityLength(response);
  if (manifest.size !== undefined && reported !== undefined && reported !== manifest.size) {
    await response.body.cancel().catch(() => {});
    throw new FlareError('SIZE_MISMATCH', `Server reports ${reported} bytes for ${url}; manifest expects ${manifest.size}`);
  }
  const total = manifest.size ?? reported;
  const hasher = manifest.sha256 ? new Sha256() : undefined;
  // With a known size, fill one buffer instead of holding the model twice.
  const buffer = total === undefined ? undefined : new Uint8Array(total);
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  const reader = response.body.getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (total !== undefined && loaded + value.length > total) throw new FlareError('SIZE_MISMATCH', `${url} is larger than ${total} bytes`);
      if (buffer) buffer.set(value, loaded); else chunks.push(value);
      hasher?.update(value);
      loaded += value.length;
      onProgress?.(loaded, total ?? 0);
    }
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw networkError(error, url);
  }
  if (total !== undefined && loaded !== total) throw new FlareError('SIZE_MISMATCH', `Downloaded ${loaded} of ${total} bytes for ${url}`);
  const digest = hasher?.hex();
  if (digest !== undefined && digest !== manifest.sha256!.toLowerCase()) {
    throw new FlareError('CHECKSUM', `SHA-256 mismatch for ${url}: expected ${manifest.sha256}, got ${digest}`);
  }
  if (buffer) return buffer;
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

export class ModelManager {
  readonly store: ModelStore;
  private readonly fetcher: typeof fetch;
  private readonly storage?: ModelManagerOptions['storage'];
  private readonly now: () => number;
  constructor(options: ModelManagerOptions = {}) {
    this.store = options.store ?? new OpfsModelStore();
    this.fetcher = options.fetch ?? ((...args) => globalThis.fetch(...args));
    this.storage = 'storage' in options ? options.storage : storageManager();
    this.now = options.now ?? Date.now;
  }

  /** Stable storage key for a URL. */
  static keyFor(url: string): string { return sha256Hex(url).slice(0, 32); }

  private async readJson<T>(name: string): Promise<T | undefined> {
    const blob = await this.store.read(name);
    if (!blob) return undefined;
    try { return JSON.parse(await blob.text()) as T; } catch { return undefined; }
  }

  /** A complete entry whose data file is present with the recorded size. */
  private async validEntry(url: string, manifest: ModelManifest = {}): Promise<{ key: string; record: CachedModel; blob: Blob } | undefined> {
    const key = ModelManager.keyFor(url);
    const record = await this.readJson<CachedModel>(key + RECORD);
    if (!record) return undefined;
    const blob = await this.store.read(key + DATA);
    const expectedSha = manifest.sha256?.toLowerCase();
    const valid = record.url === url && blob?.size === record.size
      && (manifest.size === undefined || manifest.size === record.size)
      && (!expectedSha || record.sha256 === expectedSha);
    if (!valid || !blob) { await this.removeEntry(key); return undefined; }
    return { key, record, blob };
  }

  /** Cached model data, or undefined. Stale or corrupt entries are removed. */
  async get(url: string, manifest: ModelManifest = {}): Promise<Blob | undefined> {
    const entry = await this.validEntry(url, manifest);
    if (!entry) return undefined;
    entry.record.lastUsedAt = this.now();
    await this.store.writeText(entry.key + RECORD, JSON.stringify(entry.record)).catch(() => {});
    return entry.blob;
  }

  async has(url: string, manifest: ModelManifest = {}): Promise<boolean> {
    return (await this.validEntry(url, manifest)) !== undefined;
  }

  async estimate(): Promise<StorageEstimateResult | undefined> {
    const estimate = await this.storage?.estimate?.().catch(() => undefined);
    if (!estimate || typeof estimate.quota !== 'number') return undefined;
    const usage = estimate.usage ?? 0;
    return { usage, quota: estimate.quota, available: Math.max(0, estimate.quota - usage) };
  }

  /** Complete and partial entries. */
  async list(): Promise<{ models: CachedModel[]; partial: PartialModel[] }> {
    const names = await this.store.list();
    const models: CachedModel[] = [], partial: PartialModel[] = [];
    for (const name of names) {
      if (name.endsWith(PART_META)) {
        const key = name.slice(0, -PART_META.length);
        const meta = await this.readJson<PartialMeta>(name);
        const data = await this.store.read(key + PART);
        if (meta) partial.push({ url: meta.url, bytes: data?.size ?? 0, size: meta.size, resumable: !!(meta.etag || meta.lastModified) });
      } else if (name.endsWith(RECORD)) {
        const record = await this.readJson<CachedModel>(name);
        if (record && (await this.validEntry(record.url))) models.push(record);
      }
    }
    return { models: models.sort((a, b) => b.lastUsedAt - a.lastUsedAt), partial };
  }

  private async removeEntry(key: string) {
    // Remove the record first so a half-deleted entry is never considered valid.
    await this.store.remove(key + RECORD);
    await this.store.remove(key + DATA);
  }
  private async removePartial(key: string) {
    await this.store.remove(key + PART_META);
    await this.store.remove(key + PART);
  }

  /** Delete a model and any partial download of it. */
  async delete(url: string): Promise<void> {
    const key = ModelManager.keyFor(url);
    await this.removeEntry(key); await this.removePartial(key);
  }

  /** Delete every model, partial download and orphaned file in the store. */
  async clear(): Promise<void> {
    for (const name of await this.store.list()) await this.store.remove(name);
  }

  /** Delete least-recently-used models until their total is at most
   * `maxBytes` (default 0) or `freeBytes` more would be available. Returns the
   * evicted URLs. */
  async evict(options: { maxBytes?: number; freeBytes?: number; keep?: string[] } = {}): Promise<string[]> {
    const { models } = await this.list();
    const keep = new Set(options.keep ?? []);
    let total = models.reduce((sum, m) => sum + m.size, 0);
    let freed = 0;
    const evicted: string[] = [];
    for (const model of [...models].reverse()) {
      const enough = options.freeBytes !== undefined ? freed >= options.freeBytes : total <= (options.maxBytes ?? 0);
      if (enough) break;
      if (keep.has(model.url)) continue;
      await this.delete(model.url);
      total -= model.size; freed += model.size; evicted.push(model.url);
    }
    return evicted;
  }

  private async ensureSpace(url: string, needed: number, evict: boolean) {
    const estimate = await this.estimate();
    if (!estimate || needed <= estimate.available) return;
    if (evict) {
      await this.evict({ freeBytes: needed - estimate.available, keep: [url] });
      const after = await this.estimate();
      if (!after || needed <= after.available) return;
      estimate.available = after.available;
    }
    throw new FlareError('QUOTA',
      `Model needs ${formatBytes(needed)} more storage but only ${formatBytes(estimate.available)} is available; ` +
      'delete cached models or free disk space');
  }

  /** Download into the store (or return the cached copy). Interrupted
   * downloads resume when the server supports Range and a validator; changed
   * content restarts from zero. The entry becomes visible only after size and
   * checksum verification. */
  async download(url: string, options: DownloadOptions = {}): Promise<DownloadResult> {
    const { signal, onProgress, evict = false } = options;
    const expectedSha = options.sha256?.toLowerCase();
    if (expectedSha !== undefined && !/^[0-9a-f]{64}$/.test(expectedSha)) throw new FlareError('CHECKSUM', 'Manifest sha256 must be 64 hex characters');
    if (signal?.aborted) throw abortError();
    const cached = await this.validEntry(url, options);
    if (cached) {
      cached.record.lastUsedAt = this.now();
      await this.store.writeText(cached.key + RECORD, JSON.stringify(cached.record)).catch(() => {});
      onProgress?.(cached.record.size, cached.record.size, { source: 'cache' });
      return { blob: cached.blob, model: cached.record, fromCache: true, resumedFrom: 0 };
    }
    const key = ModelManager.keyFor(url);
    let meta = await this.readJson<PartialMeta>(key + PART_META);
    let have = (await this.store.read(key + PART))?.size ?? 0;
    const resumable = meta && meta.url === url && (meta.etag || meta.lastModified)
      && (!expectedSha || !meta.sha256 || meta.sha256 === expectedSha)
      && (options.size === undefined || meta.size === null || meta.size === options.size)
      && (meta.size === null || have <= meta.size);
    if (!resumable) { await this.removePartial(key); have = 0; meta = undefined; }

    let response = await this.request(url, have, meta, signal);
    let append = false;
    if (have && response.status === 206) {
      const range = parseContentRange(response.headers.get('content-range'));
      const etag = response.headers.get('etag');
      if (range?.start === have && (!meta?.etag || !etag || etag === meta.etag)) append = true;
    } else if (have && response.status === 416 && meta?.size === have) {
      append = true; // Everything was already written.
    }
    if (have && !append) {
      // Content changed (If-Range answered 200) or the range did not line up.
      await response.body?.cancel().catch(() => {});
      await this.removePartial(key); have = 0; meta = undefined;
      response = await this.request(url, 0, undefined, signal);
    }
    if (!response.ok && !(append && response.status === 416)) {
      await response.body?.cancel().catch(() => {});
      throw new FlareError('HTTP', `Model HTTP ${response.status} for ${url}`);
    }
    const encoded = !!response.headers.get('content-encoding') && response.headers.get('content-encoding') !== 'identity';
    const serverTotal = response.status === 206
      ? parseContentRange(response.headers.get('content-range'))?.total
      : response.status === 416 ? meta?.size ?? undefined : identityLength(response);
    const total = options.size ?? serverTotal ?? meta?.size ?? undefined;
    if (options.size !== undefined && serverTotal !== undefined && serverTotal !== options.size) {
      await response.body?.cancel().catch(() => {});
      throw new FlareError('SIZE_MISMATCH', `Server reports ${serverTotal} bytes for ${url}; manifest expects ${options.size}`);
    }
    const validators = encoded ? { etag: null, lastModified: null } : {
      etag: response.headers.get('etag') ?? meta?.etag ?? null,
      lastModified: response.headers.get('last-modified') ?? meta?.lastModified ?? null,
    };
    if (total !== undefined) await this.ensureSpace(url, Math.max(0, total - have), evict);
    await this.store.writeText(key + PART_META, JSON.stringify({ url, size: total ?? null, ...validators, sha256: expectedSha ?? null } satisfies PartialMeta));

    const hasher = expectedSha || options.computeSha256 ? new Sha256() : undefined;
    if (hasher && have) {
      const reader = (await this.store.read(key + PART))!.stream().getReader();
      for (let r = await reader.read(); !r.done; r = await reader.read()) hasher.update(r.value);
    }
    let loaded = have;
    if (response.status !== 416) {
      const reader = response.body?.getReader();
      if (!reader) throw new FlareError('HTTP', `Empty response body for ${url}`);
      const writer = await this.store.openWriter(key + PART, append);
      try {
        for (;;) {
          if (signal?.aborted) throw abortError();
          const { done, value } = await reader.read();
          if (done) break;
          if (total !== undefined && loaded + value.length > total) throw new FlareError('SIZE_MISMATCH', `${url} is larger than ${total} bytes`);
          await writer.write(value);
          hasher?.update(value);
          loaded += value.length;
          onProgress?.(loaded, total ?? 0, { source: 'network' });
        }
        await writer.close();
      } catch (error) {
        await reader.cancel().catch(() => {});
        const quota = error instanceof Error && error.name === 'QuotaExceededError';
        // Keep written bytes so the download can resume, except when they are
        // known bad or could not be stored.
        if (quota || (error instanceof FlareError && error.code === 'SIZE_MISMATCH')) {
          await writer.abort().catch(() => {});
          await this.removePartial(key);
        } else await writer.close().catch(() => {});
        if (quota) throw new FlareError('QUOTA', `Browser storage quota exceeded while saving ${url}; delete cached models or free disk space`);
        throw networkError(error, url);
      }
    }
    const written = (await this.store.read(key + PART))?.size ?? 0;
    if (total !== undefined && written !== total) {
      // A short body can resume; nothing is published.
      throw new FlareError('SIZE_MISMATCH', `Downloaded ${written} of ${total} bytes for ${url}; retry to resume`);
    }
    const digest = hasher?.hex() ?? null;
    if (expectedSha && digest !== expectedSha) {
      await this.removePartial(key);
      throw new FlareError('CHECKSUM', `SHA-256 mismatch for ${url}: expected ${expectedSha}, got ${digest}`);
    }
    // Publish: move the data into place, then write the record that makes it visible.
    await this.store.rename(key + PART, key + DATA);
    const time = this.now();
    const model: CachedModel = { url, size: written, sha256: digest, ...validators, completedAt: time, lastUsedAt: time };
    await this.store.writeText(key + RECORD, JSON.stringify(model));
    await this.store.remove(key + PART_META);
    const blob = (await this.store.read(key + DATA))!;
    return { blob, model, fromCache: false, resumedFrom: append ? have : 0 };
  }

  private async request(url: string, have: number, meta: PartialMeta | undefined, signal?: AbortSignal) {
    const headers: Record<string, string> = {};
    if (have && meta) {
      headers.Range = `bytes=${have}-`;
      headers['If-Range'] = meta.etag ?? meta.lastModified!;
    }
    try { return await this.fetcher(url, { headers, signal }); }
    catch (error) { throw networkError(error, url); }
  }
}
