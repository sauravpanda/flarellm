import { test, before } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { initSync, inspect_gguf_header } from '../pkg/flare_web.js';
import { ModelManager, MemoryModelStore, OpfsModelStore, inspectGguf, assertLoadable } from '../dist/models.js';
import { Sha256, sha256Hex } from '../dist/sha256.js';
import { FlareError } from '../dist/errors.js';

const root = new URL('..', import.meta.url);
let llamaQ8, qwen3;
before(() => {
  initSync({ module: readFileSync(new URL('pkg/flare_web_bg.wasm', root)) });
  // Same deterministic generator the packaged browser CI uses (PR #537).
  const dir = mkdtempSync(join(tmpdir(), 'flare-models-test-'));
  try {
    execFileSync('python3', [new URL('tests/browser/make_gpu_fixture.py', root).pathname, join(dir, 'fixture.gguf')]);
    llamaQ8 = new Uint8Array(readFileSync(join(dir, 'fixture.gguf')));
  } finally { rmSync(dir, { recursive: true, force: true }); }
  qwen3 = new Uint8Array(readFileSync(new URL('../flare-loader/tests/fixtures/qwen3/gqa.gguf', root)));
});

/** Header-only GGUF writer; tensor data is zero-filled to the declared size. */
function gguf({ arch = 'llama', layerType = 8, metadata = {} } = {}) {
  const enc = new TextEncoder(), parts = [];
  const u32 = v => { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v, true); parts.push(b); };
  const u64 = v => { const b = new Uint8Array(8); new DataView(b.buffer).setBigUint64(0, BigInt(v), true); parts.push(b); };
  const str = s => { const b = enc.encode(s); u64(b.length); parts.push(b); };
  const meta = { 'general.architecture': arch, 'llama.embedding_length': 64, 'llama.block_count': 1,
    'llama.attention.head_count': 4, 'llama.context_length': 2048, 'llama.feed_forward_length': 128, ...metadata };
  const blockBytes = { 0: [1, 4], 2: [32, 18], 7: [32, 24], 8: [32, 34] };
  const tensors = [['token_embd.weight', [64, 32], 0], ['output_norm.weight', [64], 0], ['blk.0.attn_norm.weight', [64], 0], ['blk.0.ffn_norm.weight', [64], 0]];
  for (const [n, d] of [['attn_q', [64, 64]], ['attn_k', [64, 64]], ['attn_v', [64, 64]], ['attn_output', [64, 64]], ['ffn_gate', [64, 128]], ['ffn_up', [64, 128]], ['ffn_down', [128, 64]]]) {
    tensors.push([`blk.0.${n}.weight`, d, layerType]);
  }
  parts.push(enc.encode('GGUF')); u32(3); u64(tensors.length); u64(Object.keys(meta).length);
  for (const [k, v] of Object.entries(meta)) { str(k); if (typeof v === 'string') { u32(8); str(v); } else { u32(4); u32(v); } }
  let offset = 0;
  for (const [name, dims, type] of tensors) {
    str(name); u32(dims.length); dims.forEach(u64); u32(type); u64(offset);
    const [block, bytes] = blockBytes[type];
    offset += Math.ceil(dims.reduce((a, b) => a * b) / block) * bytes;
    offset = Math.ceil(offset / 32) * 32;
  }
  const headerLength = parts.reduce((n, p) => n + p.length, 0);
  const out = new Uint8Array(Math.ceil(headerLength / 32) * 32 + offset);
  let at = 0; for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

/** Fake HTTP origin with optional Range/ETag support and failure injection. */
function origin(initial, options = {}) {
  const state = { body: initial, etag: '"v1"', range: true, validators: true, offline: false, failAfter: undefined, quotaAt: undefined, requests: [], pulled: 0, chunk: 4096, ...options };
  state.fetch = async (url, init = {}) => {
    const headers = new Headers(init.headers);
    state.requests.push({ url, range: headers.get('range'), ifRange: headers.get('if-range') });
    if (state.offline) throw new TypeError('Failed to fetch');
    if (String(url).endsWith('/missing.gguf')) return new Response('missing', { status: 404 });
    const body = state.body, out = new Headers();
    if (state.validators) { out.set('etag', state.etag); out.set('last-modified', 'Tue, 01 Dec 2026 00:00:00 GMT'); }
    let start = 0, end = body.length - 1, status = 200;
    const range = headers.get('range')?.match(/^bytes=(\d+)-(\d*)$/);
    const ifRange = headers.get('if-range');
    if (state.range && range && (!ifRange || ifRange === state.etag)) {
      start = Number(range[1]); end = range[2] ? Math.min(Number(range[2]), end) : end;
      if (start > body.length - 1) { out.set('content-range', `bytes */${body.length}`); return new Response(null, { status: 416, headers: out }); }
      status = 206; out.set('content-range', `bytes ${start}-${end}/${body.length}`);
    }
    out.set('content-length', String(end - start + 1));
    let at = start, sent = 0;
    const stream = new ReadableStream({
      pull(controller) {
        if (state.failAfter !== undefined && sent >= state.failAfter) { controller.error(new TypeError('network connection lost')); return; }
        if (at > end) { controller.close(); return; }
        const next = body.slice(at, Math.min(at + state.chunk, end + 1));
        at += next.length; sent += next.length; state.pulled += next.length;
        controller.enqueue(next);
      },
    }, { highWaterMark: 0 });
    return new Response(stream, { status, headers: out });
  };
  return state;
}
const storage = (quota, usage = () => 0) => ({ estimate: async () => ({ quota, usage: usage() }) });
const manager = (server, extra = {}) => new ModelManager({ store: new MemoryModelStore(), fetch: server.fetch, storage: undefined, ...extra });
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const bytesOf = async blob => new Uint8Array(await blob.arrayBuffer());
const URL_A = 'https://models.test/a.gguf', URL_B = 'https://models.test/b.gguf';

test('SHA-256 matches node:crypto across block boundaries and incremental updates', () => {
  for (const n of [0, 1, 55, 56, 63, 64, 65, 1000, 100_001]) {
    const data = new Uint8Array(n).map((_, i) => (i * 31 + 7) & 255);
    assert.equal(sha256Hex(data), sha(data));
    const h = new Sha256();
    for (let i = 0; i < n; i += 37) h.update(data.subarray(i, i + 37));
    assert.equal(h.hex(), sha(data));
  }
  assert.equal(sha256Hex('abc'), 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
});

test('inspectModel reads only the header with Range requests', async () => {
  const server = origin(llamaQ8);
  const report = await inspectGguf(URL_A, inspect_gguf_header, { fetch: server.fetch, initialBytes: 64 });
  assert.equal(report.architecture, 'llama');
  assert.equal(report.quantization.dominant, 'Q8_0');
  assert.equal(report.compatibility.cpu.status, 'supported');
  assert.equal(report.fileBytes, llamaQ8.length);
  assert.equal(report.expectedFileBytes, llamaQ8.length);
  assert.ok(report.rangeSupported);
  assert.ok(report.bytesRead <= 64 << 10 && report.bytesRead < llamaQ8.length / 4, `read ${report.bytesRead} of ${llamaQ8.length}`);
  assert.ok(server.requests.length > 1 && server.requests.every(r => r.range), 'grew the prefix with ranges');
  assert.ok(server.requests.slice(1).every(r => r.ifRange === '"v1"'), 'later ranges are conditional');
  assert.equal(report.context.trained, 32);
  assert.equal(report.memory.kvDtype, 'f32');
  assert.ok(report.memory.fits && report.memory.assumptions.length > 0);
  assert.equal(report.tokenizer.vocabSize, null);
  assert.ok(report.warnings.some(w => w.includes('tokenizerUrl')));
});

test('inspectModel falls back to a cancelled stream without Range support', async () => {
  const big = new Uint8Array(4 << 20); big.set(llamaQ8);
  const server = origin(big, { range: false });
  const report = await inspectGguf(URL_A, inspect_gguf_header, { fetch: server.fetch, initialBytes: 1024 });
  assert.equal(report.rangeSupported, false);
  assert.equal(report.architecture, 'llama');
  assert.equal(server.requests.length, 1);
  assert.ok(server.pulled < big.length / 4, `pulled ${server.pulled} of ${big.length}`);
  assert.equal(report.fileBytes, big.length);
});

test('inspectModel reports unsupported models instead of loading them', async () => {
  const q4 = await inspectGguf(new Blob([gguf({ layerType: 2 })]), inspect_gguf_header);
  assert.equal(q4.quantization.dominant, 'Q4_0');
  assert.doesNotThrow(() => assertLoadable(q4, 'cpu'));

  const report = await inspectGguf(new Blob([gguf({ layerType: 7 })]), inspect_gguf_header);
  assert.equal(report.quantization.dominant, 'Q5_1');
  assert.equal(report.compatibility.cpu.status, 'unsupported');
  assert.match(report.compatibility.cpu.reasons.join(), /Q5_1 layer weights cannot be decoded/);
  assert.equal(report.loadable, false);
  assert.throws(() => assertLoadable(report), e => e instanceof FlareError && e.code === 'UNSUPPORTED_MODEL');

  const arch = await inspectGguf(new Blob([gguf({ arch: 'mamba' })]), inspect_gguf_header);
  assert.equal(arch.architectureSupported, false);
  assert.throws(() => assertLoadable(arch), { code: 'UNSUPPORTED_MODEL' });

  const qwen = await inspectGguf(new Blob([qwen3]), inspect_gguf_header);
  assert.equal(qwen.architecture, 'qwen3');
  assert.equal(qwen.context.engineDefault <= 512, true);
  assert.doesNotThrow(() => assertLoadable(qwen, 'cpu'));
  assert.doesNotThrow(() => assertLoadable(qwen, 'webgpu'));
});

test('models that exceed the WASM memory limit are refused with a usable context', async () => {
  const report = await inspectGguf(new Blob([gguf()]), inspect_gguf_header);
  const GiB = 2 ** 30;
  const sized = (weights, contextLen, kvPerToken) => ({ ...report, memory: { ...report.memory, contextLen,
    kvCacheBytes: contextLen * kvPerToken, wasmPeakBytes: weights + contextLen * kvPerToken, wasmLimitBytes: 4 * GiB } });
  assert.doesNotThrow(() => assertLoadable(sized(3 * GiB, 8192, 65536)));
  assert.throws(() => assertLoadable(sized(3 * GiB, 131072, 65536)), error => {
    assert.equal(error.code, 'MODEL_TOO_LARGE');
    const context = Number(/contextLength to (\d+)/.exec(error.message)[1]);
    assert.ok(context >= 8192, `suggested ${context}`);
    assert.doesNotThrow(() => assertLoadable(sized(3 * GiB, context, 65536)));
    return true;
  });
  // No context is small enough when the weights alone are too large.
  assert.throws(() => assertLoadable(sized(4.2 * GiB, 128, 65536)), /smaller model or quantization/);
  assert.doesNotThrow(() => assertLoadable({ ...report, memory: null }));
});

test('inspectModel recommends a context when over budget and rejects malformed input', async () => {
  const blob = new Blob([gguf()]);
  const full = await inspectGguf(blob, inspect_gguf_header);
  const over = await inspectGguf(blob, inspect_gguf_header, { budgetBytes: full.memory.peakBytes - full.memory.kvCacheBytes / 2 });
  assert.equal(over.memory.fits, false);
  assert.ok(over.recommendation.contextLength < 2048 && over.recommendation.contextLength >= 1024);
  assert.match(over.recommendation.message, /context fits/);

  await assert.rejects(inspectGguf(new Blob([new Uint8Array(64).fill(7)]), inspect_gguf_header), { code: 'MALFORMED_GGUF' });
  const truncated = origin(llamaQ8.slice(0, 200));
  await assert.rejects(inspectGguf(URL_A, inspect_gguf_header, { fetch: truncated.fetch, initialBytes: 64 }), { code: 'MALFORMED_GGUF' });
  await assert.rejects(inspectGguf('https://models.test/missing.gguf', inspect_gguf_header, { fetch: origin(llamaQ8).fetch }), { code: 'HTTP' });
  await assert.rejects(inspectGguf(URL_A, inspect_gguf_header, { fetch: origin(llamaQ8, { offline: true }).fetch }), { code: 'NETWORK' });
  await assert.rejects(inspectGguf(URL_A, inspect_gguf_header, { fetch: origin(llamaQ8).fetch, initialBytes: 64, maxHeaderBytes: 128 }), { code: 'HEADER_TOO_LARGE' });
});

test('interrupted download resumes with Range and If-Range, then verifies the checksum', async () => {
  const server = origin(llamaQ8, { failAfter: 50_000 });
  const m = manager(server);
  await assert.rejects(m.download(URL_A, { sha256: sha(llamaQ8) }), { code: 'NETWORK' });
  assert.equal(await m.has(URL_A), false, 'partial downloads are never usable');
  const { partial } = await m.list();
  const kept = Math.ceil(50_000 / 4096) * 4096; // whole chunks written before the failure
  assert.deepEqual(partial.map(p => [p.url, p.bytes, p.resumable]), [[URL_A, kept, true]]);
  server.failAfter = undefined;
  const progress = [];
  const result = await m.download(URL_A, { sha256: sha(llamaQ8), onProgress: (loaded, total) => progress.push([loaded, total]) });
  assert.equal(result.resumedFrom, kept);
  assert.equal(server.requests.at(-1).range, `bytes=${kept}-`);
  assert.equal(server.requests.at(-1).ifRange, '"v1"');
  assert.deepEqual(await bytesOf(result.blob), llamaQ8);
  assert.equal(result.model.sha256, sha(llamaQ8));
  assert.ok(progress[0][0] > kept && progress.at(-1)[0] === llamaQ8.length && progress.at(-1)[1] === llamaQ8.length);
  assert.deepEqual((await m.list()).partial, []);
});

test('cancel keeps the partial download for a later resume', async () => {
  const server = origin(llamaQ8);
  const m = manager(server);
  const controller = new AbortController();
  await assert.rejects(m.download(URL_A, { signal: controller.signal, onProgress: loaded => { if (loaded > 20_000) controller.abort(); } }), { code: 'ABORTED' });
  const result = await m.download(URL_A);
  assert.ok(result.resumedFrom > 20_000);
  assert.deepEqual(await bytesOf(result.blob), llamaQ8);
});

test('changed content restarts the download instead of splicing versions', async () => {
  const server = origin(llamaQ8, { failAfter: 30_000 });
  const m = manager(server);
  await assert.rejects(m.download(URL_A), { code: 'NETWORK' });
  const updated = llamaQ8.slice(); updated[updated.length - 1] ^= 0xff;
  Object.assign(server, { body: updated, etag: '"v2"', failAfter: undefined });
  const result = await m.download(URL_A);
  assert.equal(result.resumedFrom, 0);
  assert.equal(server.requests.at(-2).ifRange, '"v1"', 'asked conditionally; origin answered 200');
  assert.equal(server.requests.at(-1).range, null, 'restarted from zero');
  assert.deepEqual(await bytesOf(result.blob), updated);
  assert.equal(result.model.etag, '"v2"');
});

test('downloads without validators restart rather than resume', async () => {
  const server = origin(llamaQ8, { failAfter: 30_000, validators: false });
  const m = manager(server);
  await assert.rejects(m.download(URL_A), { code: 'NETWORK' });
  assert.equal((await m.list()).partial[0].resumable, false);
  server.failAfter = undefined;
  const result = await m.download(URL_A);
  assert.equal(result.resumedFrom, 0);
  assert.equal(server.requests.at(-1).range, null);
});

test('manifest size and checksum failures publish nothing', async () => {
  const m = manager(origin(llamaQ8));
  await assert.rejects(m.download(URL_A, { sha256: '0'.repeat(64) }), { code: 'CHECKSUM' });
  await assert.rejects(m.download(URL_A, { size: llamaQ8.length + 1 }), { code: 'SIZE_MISMATCH' });
  await assert.rejects(m.download(URL_A, { sha256: 'not-hex' }), { code: 'CHECKSUM' });
  assert.equal(await m.has(URL_A), false);
  assert.deepEqual(await m.list(), { models: [], partial: [] });
});

test('quota shortfalls fail with an understandable error or evict old models', async () => {
  const store = new MemoryModelStore();
  const used = () => [...store.files.values()].reduce((n, f) => n + f.length, 0);
  const m = manager(origin(llamaQ8), { store, storage: storage(llamaQ8.length + 1000, used) });
  await m.download(URL_B);
  const error = await m.download(URL_A).catch(e => e);
  assert.equal(error.code, 'QUOTA');
  assert.match(error.message, /needs .* more storage but only .* is available/);
  assert.equal(await m.has(URL_A), false);
  const result = await m.download(URL_A, { evict: true });
  assert.equal(result.fromCache, false);
  assert.equal(await m.has(URL_B), false, 'least recently used model was evicted');
  assert.equal(await m.has(URL_A), true);
});

test('QuotaExceededError while writing is reported as QUOTA and discards the partial', async () => {
  const store = new MemoryModelStore();
  const openWriter = store.openWriter.bind(store);
  store.openWriter = async (name, append) => {
    const writer = await openWriter(name, append);
    let written = 0;
    return { ...writer, write: async chunk => {
      written += chunk.length;
      if (written > 10_000) throw Object.assign(new Error('quota'), { name: 'QuotaExceededError' });
      return writer.write(chunk);
    } };
  };
  const m = manager(origin(llamaQ8), { store });
  await assert.rejects(m.download(URL_A), { code: 'QUOTA' });
  assert.deepEqual(await m.list(), { models: [], partial: [] });
});

test('stale and corrupt cache entries are discarded and re-downloaded', async () => {
  const server = origin(llamaQ8);
  const store = new MemoryModelStore();
  const m = manager(server, { store });
  await m.download(URL_A);
  const key = ModelManager.keyFor(URL_A);
  // Truncated data file (e.g. storage corruption).
  store.files.set(`${key}.gguf`, llamaQ8.slice(0, 100));
  assert.equal(await m.get(URL_A), undefined);
  assert.equal(store.files.has(`${key}.json`), false);
  // Data published but record never written (crash between the two steps).
  await m.download(URL_A);
  store.files.delete(`${key}.json`);
  assert.equal(await m.has(URL_A), false);
  // A manifest with a new checksum makes the old entry stale.
  const requests = server.requests.length;
  const fresh = await m.download(URL_A, { sha256: sha(llamaQ8) });
  assert.equal(fresh.fromCache, false);
  assert.ok(server.requests.length > requests);
  const updated = llamaQ8.slice(); updated[0] ^= 1;
  server.body = updated;
  const replaced = await m.download(URL_A, { sha256: sha(updated) });
  assert.equal(replaced.fromCache, false);
  assert.deepEqual(await bytesOf(replaced.blob), updated);
  // Unparseable record.
  store.files.set(`${key}.json`, new TextEncoder().encode('{not json'));
  assert.equal(await m.get(URL_A), undefined);
});

test('offline reload uses the published cache for both download and inspection', async () => {
  const server = origin(llamaQ8);
  const store = new MemoryModelStore();
  await manager(server, { store }).download(URL_A, { sha256: sha(llamaQ8) });
  server.offline = true;
  const m = manager(server, { store });
  const result = await m.download(URL_A, { sha256: sha(llamaQ8) });
  assert.equal(result.fromCache, true);
  assert.deepEqual(await bytesOf(result.blob), llamaQ8);
  const report = await inspectGguf(await m.get(URL_A), inspect_gguf_header);
  assert.equal(report.architecture, 'llama');
  await assert.rejects(m.download(URL_B), { code: 'NETWORK' });
});

test('list, delete, evict and clear manage cached models', async () => {
  let now = 0;
  const m = manager(origin(llamaQ8), { now: () => ++now });
  await m.download(URL_A); await m.download(URL_B);
  await m.get(URL_A); // A is now most recently used.
  assert.deepEqual((await m.list()).models.map(e => e.url), [URL_A, URL_B]);
  assert.deepEqual(await m.evict({ maxBytes: llamaQ8.length }), [URL_B]);
  await m.delete(URL_A);
  assert.deepEqual((await m.list()).models, []);
  await m.download(URL_A);
  await m.clear();
  assert.deepEqual(await m.store.list(), []);
});

// WebKit implements only FileSystemHandle.move(directory, name); a one-argument
// call throws "Not enough arguments" and broke every cached download in Safari.
test('OPFS rename uses the two-argument move that WebKit requires', async () => {
  const files = new Map();
  const dir = {
    async getFileHandle(name, { create } = {}) {
      if (!files.has(name)) { if (!create) throw Object.assign(new Error('missing'), { name: 'NotFoundError' }); files.set(name, ''); }
      return {
        async getFile() { return new Blob([files.get(name)]); },
        async createWritable() { let data = ''; return { async write(c) { data += c; }, async close() { files.set(name, data); }, async abort() {}, async seek() {} }; },
        async move(destination, newName) {
          if (arguments.length < 2) throw new TypeError('Not enough arguments');
          assert.equal(destination, dir);
          files.set(newName, files.get(name)); files.delete(name);
        },
      };
    },
    async getDirectoryHandle() { return dir; },
    async removeEntry(name) { if (!files.delete(name)) throw Object.assign(new Error('missing'), { name: 'NotFoundError' }); },
    async *keys() { yield* files.keys(); },
  };
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  Object.defineProperty(globalThis, 'navigator', { configurable: true, value: { storage: { getDirectory: async () => dir } } });
  try {
    const store = new OpfsModelStore('test');
    await store.writeText('a.part', 'payload');
    await store.rename('a.part', 'a');
    assert.deepEqual(await store.list(), ['a']);
    assert.equal(await (await store.read('a')).text(), 'payload');
  } finally {
    if (descriptor) Object.defineProperty(globalThis, 'navigator', descriptor); else delete globalThis.navigator;
  }
});
