import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
// Run the compiled worker protocol against a controlled engine. Real bindings
// and model inference are covered separately by the installed browser consumer.
const source = (await readFile(new URL('../dist/worker.js', import.meta.url), 'utf8')).replace(/^import .*;$/gm, '');
const models = await import('../dist/models.js');
const { FlareError } = await import('../dist/errors.js');
const { sha256Hex } = await import('../dist/sha256.js');
const report = (overrides = {}) => ({ status: 'complete', report: { name: 'fake', architecture: 'llama', loadable: true,
  compatibility: { cpu: { status: 'supported', reasons: [] }, webgpu: { status: 'supported', reasons: [] } }, ...overrides } });
function worker(overrides = {}, { header = report(), loads = [] } = {}) {
  const messages = [], calls = [];
  let freed = 0, reset = 0, streamResets = 0, cursor = 0, prefilled = 0;
  const prefillLength = overrides.prefillLength ?? 1;
  const engine = {
    free() { freed++; }, reset() { reset++; cursor = 0; },
    reset_stream() { streamResets++; cursor = 0; },
    metadata_json: '{}', max_seq_len: 100, vocab_size: 10,
    init_gpu: async () => true, apply_chat_messages: json => JSON.parse(json).map(m => m.content).join(' '),
    apply_chat_template: (user, system) => `${system} ${user}`,
    encode_text: text => { calls.push(['encode', text]); return new Uint32Array([3]); },
    set_rng_seed: seed => calls.push(['seed', seed]),
    begin_stream_chunked: (...args) => { calls.push(['prefill', ...args]); prefilled = 0; },
    begin_stream_reusing: (...args) => { calls.push(['prefill', ...args]); prefilled = 0; return overrides.reused ?? 0; },
    prefill_step_async: async chunk => { calls.push(['step', chunk]); prefilled += chunk; return prefilled >= prefillLength; },
    next_token_async: async () => cursor++,
    get stream_done() { return cursor === 3; },
    decode_token_chunk: id => ['a', 'b', 'c'][id], flush_decode: () => '', stream_stop_reason: 'length',
    ...overrides,
  };
  const self = { postMessage: msg => messages.push(msg) };
  const context = {
    self, TextDecoder, Uint8Array, Uint32Array, Response, JSON, MessageChannel, setTimeout, performance, URL,
    wasmManifest: { size: 2, sha256: sha256Hex(new Uint8Array([1, 2])) }, sha256Hex, OpfsModelStore: models.OpfsModelStore,
    init: async () => {}, device_info: () => '{"webgpu":true}',
    Blob,
    // One tensor that covers the whole two-byte file.
    FlareEngine: {
      begin_load: header => context.FlareEngine.begin_load_with_context(header),
      begin_load_with_context: (header, contextLength) => {
        const parts = [];
        return { total_tensors: header.length, tensor_byte_offset: i => i, tensor_byte_length: () => 1,
          load_tensor: (i, bytes) => parts.push(...bytes), free() {},
          finalize: () => { loads.push([contextLength ? 'load_with_context' : 'load', parts, contextLength]); return engine; } };
      } },
    FlareError, ModelManager: models.ModelManager, assertLoadable: models.assertLoadable,
    inspectGguf: models.inspectGguf, opfsAvailable: () => false,
    isQuotaError: models.isQuotaError, networkError: models.networkError, readModel: models.readModel,
    inspect_gguf_header: () => JSON.stringify(header),
    FlareTokenizer: { from_json: () => ({ free() {}, encode: () => new Uint32Array([2]), decode_bytes: ids => new Uint8Array([[0xe2], [0x82], [0xac]][ids[0]]) }) },
    fetch: async () => new Response(new Uint8Array([1, 2])),
    caches: { open: async () => ({ match: async () => undefined, put: async () => {} }) },
  };
  vm.runInNewContext(source, context);
  let id = 0;
  return { messages, calls, engine, context, self, freed: () => freed, reset: () => reset, streamResets: () => streamResets, id: () => id,
    send: (type, args = {}) => self.onmessage({ data: { id: ++id, type, args } }) };
}
test('worker streams async engine output and forwards all sampling parameters', async () => {
  const w = worker(); await w.send('init'); await w.send('load', { modelUrl: '/model', cache: true });
  await w.send('generate', { prompt: 'hi', maxTokens: 3, temperature: .7, topP: .8, topK: 4, repeatPenalty: 1.2, minP: .1, seed: 7 });
  assert.deepEqual(w.messages.filter(m => m.type === 'token').map(m => m.text), ['a','b','c']);
  assert.deepEqual(w.calls.find(c => c[0] === 'prefill').slice(2), [3,.7,.8,4,1.2,.1]);
  assert.equal(w.messages.at(-1).value.text, 'abc');
  assert.deepEqual([w.reset(), w.streamResets()], [0, 1]);
});
test('original tokenizer bytes stream a complete Unicode character', async () => {
  const w = worker(); await w.send('init'); await w.send('load', { modelUrl: '/model', tokenizerUrl: '/tok' });
  await w.send('generate', { messages: [{ role: 'user', content: 'hello' }], maxTokens: 3 });
  assert.deepEqual(w.messages.filter(m => m.type === 'token').map(m => m.text), ['', '', '€']);
  assert.equal(w.messages.at(-1).value.text, '€');
});
test('worker rejects overlapping requests while an async decode step holds an engine borrow', async () => {
  let release;
  const w = worker({ next_token_async: () => new Promise(resolve => { release = resolve; }) });
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  const generation = w.send('generate', { prompt: 'x', maxTokens: 3 });
  while (!release) await new Promise(resolve => setImmediate(resolve));
  await w.send('reset');
  assert.equal(w.messages.at(-1).code, 'BUSY');
  assert.deepEqual([w.reset(), w.streamResets()], [0, 1]);
  w.send('cancel', {}); // targets another id: ignored
  release(undefined); await generation;
  assert.equal(w.messages.at(-1).type, 'result');
});
test('cancel between prefill chunks stops cooperatively and keeps the engine', async () => {
  const w = worker({ prefillLength: 1e5 });
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  const generation = w.send('generate', { prompt: 'x', maxTokens: 3 });
  const id = w.id();
  // Let a few chunks run, then deliver the cancel message like the page would.
  for (let i = 0; i < 3; i++) await new Promise(resolve => setImmediate(resolve));
  w.self.onmessage({ data: { id, type: 'cancel', args: {} } });
  await generation;
  const last = w.messages.at(-1);
  assert.deepEqual([last.type, last.code, last.recoverable], ['error', 'ABORTED', true]);
  assert.ok(w.calls.filter(c => c[0] === 'step').length >= 2, 'prefill ran in several steps');
  assert.equal(w.freed(), 0, 'model stays loaded');
  assert.equal(w.messages.some(m => m.type === 'token'), false);
  await w.send('generate', { prompt: 'again', maxTokens: 3 });
  assert.equal(w.messages.at(-1).type, 'result');
});
test('cancel between decode steps returns ABORTED after streamed tokens', async () => {
  const w = worker();
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  const generation = w.send('generate', { prompt: 'x', maxTokens: 3 });
  const id = w.id();
  while (!w.messages.some(m => m.type === 'token')) await new Promise(resolve => setImmediate(resolve));
  w.self.onmessage({ data: { id, type: 'cancel', args: {} } });
  await generation;
  assert.equal(w.messages.at(-1).code, 'ABORTED');
  assert.ok(w.messages.filter(m => m.type === 'token').length < 3);
});
test('count, timings and load result', async () => {
  const w = worker({ add_bos_token: true, bos_token_id: 1 });
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  assert.deepEqual(Object.keys(w.messages.at(-1).value).sort(), ['contextLength', 'loadMs', 'source']);
  assert.equal(w.messages.at(-1).value.contextLength, 100);
  await w.send('count', { text: 'raw' }); assert.equal(w.messages.at(-1).value, 1);
  await w.send('count', { message: 'hi', system: 's' }); assert.equal(w.messages.at(-1).value, 2, 'chat count includes BOS');
  await w.send('generate', { prompt: 'x', maxTokens: 3 });
  const { timings } = w.messages.at(-1).value;
  assert.equal(timings.prefillTokens, 2); assert.equal(timings.decodeTokens, 3);
  for (const key of ['ttftMs', 'prefillMs', 'decodeMs', 'totalMs']) assert.equal(typeof timings[key], 'number', key);
  await w.send('generate', { prompt: 'x', maxTokens: 99 });
  assert.deepEqual([w.messages.at(-1).reason, w.messages.at(-1).recoverable], ['CONTEXT_OVERFLOW', true]);
});
test('requests keep the processed context unless reuse is turned off', async () => {
  const w = worker({ encode_text: () => new Uint32Array([3, 4, 5, 6]), reused: 3 });
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  await w.send('generate', { prompt: 'x', maxTokens: 3 });
  let { timings } = w.messages.at(-1).value;
  assert.deepEqual([timings.promptTokens, timings.reusedTokens, timings.prefillTokens], [4, 3, 1]);
  assert.deepEqual([w.reset(), w.streamResets()], [0, 1], 'the context survives between requests');
  await w.send('generate', { prompt: 'x', maxTokens: 3, reuseContext: false });
  ({ timings } = w.messages.at(-1).value);
  assert.deepEqual([timings.promptTokens, timings.reusedTokens, timings.prefillTokens], [4, 0, 4]);
  assert.deepEqual([w.reset(), w.streamResets()], [1, 1]);
  await w.send('reset');
  assert.equal(w.reset(), 2, 'reset() drops the context');
});
test('tokenizer and WASM come from the asset cache with progress sources; offline never fetches', async () => {
  const store = new models.MemoryModelStore();
  const fetched = [];
  const w = worker();
  w.context.opfsAvailable = () => true;
  w.context.OpfsModelStore = class { constructor() { return store; } };
  w.context.ModelManager = class extends models.ModelManager {
    constructor(options) { super({ ...options, store, storage: {} }); }
  };
  w.context.fetch = async url => { fetched.push(String(url)); return new Response(String(url).endsWith('.wasm') ? new Uint8Array([1, 2]) : '{"model":{}}'); };
  w.context.init = async options => { w.calls.push(['init', options.module_or_path]); };
  await w.send('init', { wasmUrl: 'https://x.test/flare.wasm', cache: true });
  assert.deepEqual(w.calls.at(-1), ['init', new Uint8Array([1, 2])]);
  await w.send('load', { modelUrl: 'https://x.test/m.gguf', tokenizerUrl: 'https://x.test/tok.json', cache: true, preflight: false });
  assert.equal(w.messages.at(-1).type, 'result', JSON.stringify(w.messages.at(-1)));
  const progress = w.messages.filter(m => m.type === 'progress').map(m => `${m.asset}:${m.source}`);
  assert.deepEqual([...new Set(progress)], ['wasm:network', 'model:network', 'tokenizer:network']);
  const before = fetched.length;
  w.messages.length = 0;
  await w.send('init', { wasmUrl: 'https://x.test/flare.wasm', offline: true });
  await w.send('load', { modelUrl: 'https://x.test/m.gguf', tokenizerUrl: 'https://x.test/tok.json', offline: true });
  assert.equal(w.messages.at(-1).type, 'result', JSON.stringify(w.messages.at(-1)));
  assert.equal(w.messages.at(-1).value.source, 'cache');
  assert.equal(fetched.length, before, 'offline start made no requests');
  assert.deepEqual([...new Set(w.messages.filter(m => m.type === 'progress').map(m => `${m.asset}:${m.source}`))], ['wasm:cache', 'model:cache', 'tokenizer:cache']);
  // Corrupt the cached tokenizer: offline it cannot be re-fetched.
  const key = models.ModelManager.keyFor('https://x.test/tok.json') + '.gguf';
  store.files.set(key, new TextEncoder().encode('{"model":{"x":1}}'.slice(0, 12)));
  await w.send('load', { modelUrl: 'https://x.test/m.gguf', tokenizerUrl: 'https://x.test/tok.json', offline: true });
  assert.equal(w.messages.at(-1).reason, 'OFFLINE');
  // A missing asset fails offline with a specific reason.
  await w.send('load', { modelUrl: 'https://x.test/other.gguf', offline: true });
  assert.deepEqual([w.messages.at(-1).code, w.messages.at(-1).reason], ['LOAD', 'OFFLINE']);
});
const quotaError = () => Object.assign(new Error('quota'), { name: 'QuotaExceededError' });
/** A worker with OPFS whose writes fail for files matching `full`. */
function fullStorage(full, { estimate, files }) {
  const stores = [], w = worker();
  w.context.opfsAvailable = () => true;
  w.context.OpfsModelStore = class { constructor(directory) { this.directory = directory; } };
  w.context.ModelManager = class extends models.ModelManager {
    constructor(options) {
      const store = new models.MemoryModelStore();
      const openWriter = store.openWriter.bind(store);
      if (options.store ? full.assets : full.model) store.openWriter = async (name, append) => {
        const writer = await openWriter(name, append);
        return { ...writer, write: async () => { throw quotaError(); } };
      };
      stores.push(store);
      super({ ...options, store, storage: { estimate } });
    }
  };
  w.context.fetch = async url => { w.calls.push(['fetch', url]); const body = files[url]; return new Response(body, { status: body ? 200 : 404, headers: body ? { 'content-length': String(body.length) } : {} }); };
  return { w, stores };
}
const files = { 'https://x.test/m.gguf': new Uint8Array([5, 6, 7]), 'https://x.test/tok.json': '{"model":{}}' };
const roomy = async () => ({ quota: 1e9, usage: 0 }), none = async () => ({ quota: 1, usage: 1 });
test('a model the browser will not store still loads, verified, and reports why', async () => {
  const manifest = { size: 3, sha256: sha256Hex(new Uint8Array([5, 6, 7])) };
  for (const estimate of [roomy, none]) {
    const { w, stores } = fullStorage({ model: true }, { estimate, files });
    const loads = [];
    const begin = w.context.FlareEngine.begin_load_with_context;
    w.context.FlareEngine.begin_load_with_context = header => {
      const loader = begin(header), parts = [];
      return { ...loader, load_tensor: (i, bytes) => parts.push(...bytes), finalize: () => { loads.push(parts); return w.engine; } };
    };
    await w.send('init');
    await w.send('load', { modelUrl: 'https://x.test/m.gguf', manifest, cache: true, preflight: false });
    const last = w.messages.at(-1);
    assert.equal(last.type, 'result', JSON.stringify(last));
    assert.equal(last.value.source, 'network');
    assert.match(last.value.cacheError, /storage/);
    assert.deepEqual(loads, [[5, 6, 7]]);
    assert.ok(stores.every(store => store.files.size === 0), 'no partial data is left');
    assert.deepEqual({ ...w.messages.filter(m => m.type === 'progress').at(-1) }, { id: 2, type: 'progress', loaded: 3, total: 3, asset: 'model', source: 'network' });
    // The manifest is still enforced.
    for (const [bad, reason] of [[{ ...manifest, sha256: '0'.repeat(64) }, 'CHECKSUM'], [{ size: 4 }, 'SIZE_MISMATCH']]) {
      await w.send('load', { modelUrl: 'https://x.test/m.gguf', manifest: bad, cache: true, preflight: false });
      assert.deepEqual([w.messages.at(-1).code, w.messages.at(-1).reason], ['LOAD', reason]);
    }
    assert.equal(loads.length, 1);
  }
});
test('a model that reads its file while it runs needs that file in OPFS', async () => {
  const url = 'https://x.test/m.gguf', header = report({ requiresStoredFile: true });
  const start = estimate => {
    const { w } = fullStorage({ model: !estimate }, { estimate: estimate ?? none, files });
    w.context.inspect_gguf_header = () => JSON.stringify(header);
    w.context.FileReaderSync = class { constructor() { this.readAsArrayBuffer = blob => { w.calls.push(['read', blob.size]); return new ArrayBuffer(blob.size); }; } };
    const begin = w.context.FlareEngine.begin_load_with_context;
    w.context.FlareEngine.begin_load_with_context = bytes => ({ ...begin(bytes), file_backed_tensor: 1,
      load_tensor: i => w.calls.push(['tensor', i]),
      finalize: () => assert.fail('the file was not passed on'),
      finalize_with_file: read => { w.calls.push(['bytes', read(1, 2).length]); return w.engine; } });
    return w;
  };
  const whole = w => w.calls.filter(c => c[0] === 'fetch').length;
  const stored = start(roomy);
  await stored.send('init'); await stored.send('load', { modelUrl: url, cache: true });
  assert.equal(stored.messages.at(-1).type, 'result', JSON.stringify(stored.messages.at(-1)));
  // The tensor in the file is skipped; its reader returns parts of the file.
  assert.deepEqual(stored.calls.filter(c => c[0] !== 'fetch'), [['tensor', 0], ['tensor', 2], ['read', 2], ['bytes', 2]]);

  const refuse = async (w, args, message) => {
    await w.send('init'); await w.send('load', { modelUrl: url, ...args });
    const { type, code, reason, message: actual } = w.messages.at(-1);
    assert.deepEqual([type, code, reason], ['error', 'LOAD', 'UNSUPPORTED_MODEL'], actual);
    assert.match(actual, message);
    assert.ok(!w.messages.some(m => m.type === 'progress' && m.asset === 'model'), 'nothing is downloaded');
  };
  await refuse(start(roomy), {}, /set cache: true/);
  const without = start(roomy);
  without.context.opfsAvailable = () => false;
  await refuse(without, { cache: true }, /not available here/);
  const old = start(roomy);
  delete old.context.FileReaderSync;
  await refuse(old, { cache: true }, /not available here/);
  // No second download into memory, where the model could not run.
  const full = start();
  await refuse(full, { cache: true }, /no room/);
  assert.ok(whole(full) <= 2, `${whole(full)} requests`);
  // Without preflight the loader still refuses a file that is only in memory.
  const unchecked = start(roomy);
  await unchecked.send('init'); await unchecked.send('load', { modelUrl: url, preflight: false });
  assert.match(unchecked.messages.at(-1).message, /only in memory/);
});
test('a tokenizer the browser will not store is used from memory', async () => {
  const { w } = fullStorage({ assets: true }, { estimate: roomy, files });
  await w.send('init');
  await w.send('load', { modelUrl: 'https://x.test/m.gguf', tokenizerUrl: 'https://x.test/tok.json', cache: true, preflight: false });
  assert.equal(w.messages.at(-1).type, 'result', JSON.stringify(w.messages.at(-1)));
  assert.match(w.messages.at(-1).value.cacheError, /tok\.json/);
});
test('Cache Storage without room does not fail a loaded model; other failures do', async () => {
  for (const [error, type] of [[quotaError(), 'result'], [new Error('broken'), 'error']]) {
    const w = worker();
    w.context.caches = { open: async () => ({ match: async () => undefined, put: async () => { throw error; } }) };
    await w.send('init'); await w.send('load', { modelUrl: '/model', cache: true });
    assert.equal(w.messages.at(-1).type, type);
    if (type === 'result') assert.match(w.messages.at(-1).value.cacheError, /quota/);
  }
});
test('a cached WASM that does not match the build hash is refetched', async () => {
  const store = new models.MemoryModelStore();
  const w = worker();
  w.context.opfsAvailable = () => true;
  w.context.ModelManager = class extends models.ModelManager { constructor(options) { super({ ...options, store, storage: {} }); } };
  w.context.fetch = async () => new Response(new Uint8Array([9, 9]));
  await w.send('init', { wasmUrl: 'https://x.test/flare.wasm', cache: true });
  assert.deepEqual([w.messages.at(-1).code, w.messages.at(-1).reason], ['INIT', 'CHECKSUM']);
  assert.match(w.messages.at(-1).message, /does not match this SDK build/);
});
test('load failures free resources and require another successful load', async () => {
  const w = worker({ init_gpu: async () => false });
  await w.send('init'); await w.send('load', { modelUrl: '/model', backend: 'webgpu' });
  assert.equal(w.messages.at(-1).code, 'LOAD'); assert.equal(w.freed(), 1);
  await w.send('generate', { prompt: 'x' }); assert.equal(w.messages.at(-1).code, 'GENERATE');
});
test('BPE GGUF requires an explicit original tokenizer rather than returning encoded markers', async () => {
  const w = worker({ metadata_json: '{"tokenizer.ggml.model":"gpt2"}' });
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  assert.match(w.messages.at(-1).message, /tokenizerUrl/);
});
test('invalid sampling and context limits reject before prefill', async () => {
  const w = worker(); await w.send('init'); await w.send('load', { modelUrl: '/model' });
  for (const options of [{ maxTokens: -1 }, { maxTokens: 100 }, { temperature: NaN }, { topP: 0 }, { topK: -1 }, { minP: 2 }, { repeatPenalty: 0 }, { seed: -1 }]) {
    await w.send('generate', { prompt: 'x', maxTokens: 3, ...options });
    assert.equal(w.messages.at(-1).code, 'GENERATE');
  }
  assert.equal(w.calls.some(c => c[0] === 'prefill'), false);
});
test('preflight refuses an unsupported model before downloading its weights', async () => {
  const fetched = [];
  const w = worker({}, { header: report({ loadable: false, compatibility: {
    cpu: { status: 'unsupported', reasons: ['Q4_0 layer weights trap during browser CPU warmup (issue #529)'] },
    webgpu: { status: 'unsupported', reasons: ['same'] } } }) });
  w.context.fetch = async (url, init) => { fetched.push(init?.headers?.Range); return new Response(new Uint8Array([1, 2])); };
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  const error = w.messages.at(-1);
  assert.equal(error.code, 'LOAD'); assert.equal(error.reason, 'UNSUPPORTED_MODEL');
  assert.match(error.message, /#529/);
  assert.deepEqual(fetched, ['bytes=0-262143'], 'only the header range was requested');
});
test('preflight can be skipped and contextLength reaches the engine', async () => {
  const loads = [];
  const w = worker({}, { header: { status: 'need_more_data', minBytes: 1 << 30 }, loads });
  await w.send('init'); await w.send('load', { modelUrl: '/model', preflight: false, contextLength: 256 });
  assert.equal(w.messages.at(-1).type, 'result');
  assert.equal(loads[0][0], 'load_with_context'); assert.equal(loads[0][2], 256);
  await w.send('load', { modelUrl: '/model', contextLength: 0, preflight: false });
  assert.match(w.messages.at(-1).message, /contextLength/);
});
test('inspect reports specific error codes', async () => {
  const w = worker({}, { header: report({ architecture: 'qwen3' }) });
  await w.send('init'); await w.send('inspect', { modelUrl: '/model' });
  assert.equal(w.messages.at(-1).value.architecture, 'qwen3');
  w.context.inspect_gguf_header = () => { throw new Error('Malformed GGUF: bad magic'); };
  await w.send('inspect', { modelUrl: '/model' });
  assert.equal(w.messages.at(-1).code, 'MALFORMED_GGUF');
});
test('jsonSchema installs the constraint and returns the parsed value only when complete', async () => {
  const schemas = [];
  let complete = true;
  const w = worker({
    set_json_schema: schema => schemas.push(['gguf', schema]),
    set_json_schema_with_tokenizer: (tokenizer, schema) => schemas.push(['tokenizer', schema]),
    clear_json_schema: () => schemas.push(['clear']),
    decode_token_chunk: id => ['{"a"', ':', '1}'][id], stream_stop_reason: 'eos',
  });
  // Spreading overrides would freeze a getter; define it on the engine.
  Object.defineProperty(w.engine, 'json_complete', { get: () => complete });
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  const jsonSchema = { type: 'object', properties: { a: { type: 'integer' } }, required: ['a'] };
  await w.send('generate', { prompt: 'x', maxTokens: 3, jsonSchema });
  assert.deepEqual(schemas, [['gguf', JSON.stringify(jsonSchema)], ['clear']]);
  // The worker runs in another realm: compare plain JSON.
  const { timings, ...value } = JSON.parse(JSON.stringify(w.messages.at(-1).value));
  assert.equal(timings.decodeTokens, 3);
  assert.deepEqual(value, { text: '{"a":1}', tokenIds: [0, 1, 2], stopReason: 'eos', jsonComplete: true, json: { a: 1 } });
  // Budget exhaustion: never labelled complete, never parsed.
  complete = false;
  await w.send('generate', { prompt: 'x', maxTokens: 3, jsonSchema });
  assert.equal(w.messages.at(-1).value.jsonComplete, false);
  assert.equal('json' in w.messages.at(-1).value, false);
  // Without jsonSchema the result shape is unchanged.
  await w.send('generate', { prompt: 'x', maxTokens: 3 });
  assert.equal('jsonComplete' in w.messages.at(-1).value, false);
});
test('jsonSchema uses the original tokenizer and reports schema and constraint errors', async () => {
  const seen = [];
  const w = worker({
    set_json_schema_with_tokenizer: (tokenizer, schema) => {
      seen.push(typeof tokenizer.decode_bytes);
      if (schema.includes('pattern')) throw new Error('unsupported JSON schema feature: keyword "pattern" at #');
    },
    clear_json_schema() {}, json_complete: false, json_error: 'no token in the vocabulary can continue the JSON output',
    next_token_async: async () => { throw new Error('no token'); },
  });
  await w.send('init'); await w.send('load', { modelUrl: '/model', tokenizerUrl: '/tok' });
  await w.send('generate', { prompt: 'x', maxTokens: 3, jsonSchema: { type: 'string', pattern: 'a+' } });
  assert.equal(w.messages.at(-1).code, 'GENERATE');
  assert.equal(w.messages.at(-1).reason, 'INVALID_SCHEMA');
  assert.match(w.messages.at(-1).message, /unsupported JSON schema feature: keyword "pattern" at #$/);
  assert.equal(w.messages.at(-1).recoverable, true);
  await w.send('generate', { prompt: 'x', maxTokens: 3, jsonSchema: ['not', 'an', 'object'] });
  assert.equal(w.messages.at(-1).reason, 'INVALID_SCHEMA');
  await w.send('generate', { prompt: 'x', maxTokens: 3, jsonSchema: { type: 'string' } });
  assert.equal(w.messages.at(-1).reason, 'UNSATISFIABLE');
  assert.equal(w.messages.at(-1).recoverable, true);
  assert.deepEqual(seen, ['function', 'function']);
});
test('tools render through apply_tool_chat, install the tool constraint and return parsed calls', async () => {
  const seen = [];
  let reply = { content: 'Checking.', done: true, toolCalls: [{ id: 'call_1', name: 'get_weather', arguments: '{"city":"Oslo"}' }] };
  const w = worker({
    apply_tool_chat: json => { seen.push(['render', JSON.parse(json)]); return 'PROMPT'; },
    set_tools: json => seen.push(['gguf', JSON.parse(json).toolChoice]),
    set_tools_with_tokenizer: (tokenizer, json) => seen.push(['tokenizer', JSON.parse(json).toolChoice]),
    tool_reply: () => reply === undefined ? undefined : JSON.stringify(reply),
    clear_json_schema: () => seen.push(['clear']), stream_stop_reason: 'eos',
  });
  await w.send('init'); await w.send('load', { modelUrl: '/model' });
  const tools = [{ type: 'function', function: { name: 'get_weather', parameters: { type: 'object', properties: { city: { type: 'string' } } } } }];
  const messages = [
    { role: 'user', content: 'Weather?' },
    { role: 'assistant', content: '', toolCalls: [{ id: 'c0', name: 'get_weather', arguments: { city: 'Rome' } }] },
    { role: 'tool', toolCallId: 'c0', content: 'sunny' },
    { role: 'user', content: 'And Oslo?' },
  ];
  await w.send('generate', { messages, tools, toolChoice: 'required', maxTokens: 3 });
  const { timings, ...value } = JSON.parse(JSON.stringify(w.messages.at(-1).value));
  assert.equal(timings.decodeTokens, 3);
  assert.deepEqual(value, { text: 'Checking.', tokenIds: [0, 1, 2], stopReason: 'tool_calls',
    toolCalls: [{ id: 'call_1', name: 'get_weather', arguments: { city: 'Oslo' } }] });
  // SDK message fields are mapped to OpenAI's before rendering.
  const rendered = seen.find(s => s[0] === 'render')[1];
  assert.deepEqual(rendered.messages[1].tool_calls, [{ id: 'c0', name: 'get_weather', arguments: { city: 'Rome' } }]);
  assert.equal(rendered.messages[2].tool_call_id, 'c0');
  assert.equal('toolCalls' in rendered.messages[1], false);
  assert.deepEqual(seen.filter(s => s[0] !== 'render'), [['gguf', 'required'], ['clear']]);
  assert.deepEqual(w.calls.filter(c => c[0] === 'encode').map(c => c[1]), ['PROMPT']);
  // Budget exhaustion inside a call: no complete call, stop reason length.
  reply = { content: '', done: false, toolCalls: [] };
  await w.send('generate', { message: 'x', tools, maxTokens: 3 });
  assert.equal(w.messages.at(-1).value.stopReason, 'length');
  assert.equal(w.messages.at(-1).value.toolCalls.length, 0);
  // toolChoice none: no constraint, plain text, empty toolCalls.
  reply = undefined;
  await w.send('generate', { message: 'x', tools, toolChoice: 'none', maxTokens: 3 });
  assert.equal(w.messages.at(-1).value.text, 'abc');
  assert.equal(w.messages.at(-1).value.stopReason, 'eos');
  assert.equal(w.messages.at(-1).value.toolCalls.length, 0);
});
test('invalid tools are recoverable INVALID_TOOLS errors and cannot be combined with jsonSchema', async () => {
  const w = worker({
    apply_tool_chat: json => { if (json.includes('pattern')) throw new Error('tool "f": unsupported JSON schema feature: keyword "pattern"'); return 'P'; },
    set_tools_with_tokenizer() {}, tool_reply: () => undefined, clear_json_schema() {},
  });
  await w.send('init'); await w.send('load', { modelUrl: '/model', tokenizerUrl: '/tok' });
  await w.send('generate', { maxTokens: 3, message: 'x', tools: [{ name: 'f', parameters: { type: 'object', properties: { q: { type: 'string', pattern: 'a' } } } }] });
  assert.equal(w.messages.at(-1).code, 'GENERATE');
  assert.equal(w.messages.at(-1).reason, 'INVALID_TOOLS');
  assert.match(w.messages.at(-1).message, /pattern/);
  assert.equal(w.messages.at(-1).recoverable, true);
  await w.send('generate', { maxTokens: 3, message: 'x', tools: 'nope' });
  assert.equal(w.messages.at(-1).reason, 'INVALID_TOOLS');
  await w.send('generate', { maxTokens: 3, message: 'x', tools: [{ name: 'f' }], jsonSchema: { type: 'string' } });
  assert.equal(w.messages.at(-1).reason, 'INVALID_OPTIONS');
  await w.send('generate', { maxTokens: 3, prompt: 'raw', tools: [{ name: 'f' }] });
  assert.equal(w.messages.at(-1).reason, 'INVALID_OPTIONS');
  // Counting a tool request renders it exactly as generation does.
  await w.send('count', { message: 'x', tools: [{ name: 'f' }] });
  assert.equal(w.messages.at(-1).type, 'result');
});
