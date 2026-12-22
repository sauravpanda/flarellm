import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { Flare } from '../dist/index.js';
const workers = [];
globalThis.location = new URL('https://example.test/app/');
const timings = { ttftMs: 3, prefillMs: 2, prefillTokens: 4, prefillTokensPerSecond: 2000, decodeMs: 0, decodeTokens: 1, decodeTokensPerSecond: null, totalMs: 10 };
const results = { init: { webgpu: true }, load: { contextLength: 64, loadMs: 5, source: 'network' }, count: 7,
  generate: { text: 'hi', tokenIds: [1], stopReason: 'max_tokens', timings }, decide: { choice: 'a' } };
class FakeWorker {
  static failInit = false;
  static hold = '';
  /** Simulate a worker stuck in synchronous WASM: cancel messages are ignored. */
  static ignoreCancel = false;
  constructor(url, options) {
    assert.ok(url.pathname.endsWith('/dist/worker.js'));
    assert.equal(options.type, 'module');
    workers.push(this); this.messages = [];
  }
  postMessage(message) {
    this.messages.push(message);
    if (message.type === 'cancel') {
      if (!FakeWorker.ignoreCancel) queueMicrotask(() => this.emit(message.id, { type: 'error', code: 'ABORTED', message: 'cancelled', recoverable: true }));
      return;
    }
    if (message.type === FakeWorker.hold) return;
    queueMicrotask(() => this.emit(message.id, FakeWorker.failInit && message.type === 'init'
      ? { type: 'error', code: 'INIT', message: 'bad wasm' }
      : { type: 'result', value: structuredClone(results[message.type] ?? null) }));
  }
  emit(id, data) { this.onmessage({ data: { id, ...data } }); }
  terminate() { this.terminated = true; }
}
globalThis.Worker = FakeWorker;
beforeEach(() => { workers.length = 0; FakeWorker.hold = ''; FakeWorker.failInit = false; FakeWorker.ignoreCancel = false; });
const tick = () => new Promise(resolve => setImmediate(resolve));
test('initialization failure terminates worker and returns a structured error', async () => {
  FakeWorker.failInit = true;
  await assert.rejects(Flare.init(), { code: 'INIT' });
  assert.equal(workers[0].terminated, true);
});
test('public config URLs resolve relative to the consumer and capabilities are copied', async () => {
  const f = await Flare.init({ modelUrl: 'model.gguf' });
  assert.equal(workers[0].messages[1].args.modelUrl, 'https://example.test/app/model.gguf');
  assert.equal(f.webgpuAvailable, true);
  f.deviceInfo.webgpu = false;
  assert.equal(f.webgpuAvailable, true); f.dispose();
});
test('cancel during load terminates the worker, ignores stale replies, and reloads on the next request', async () => {
  const f = await Flare.init();
  FakeWorker.hold = 'load';
  const controller = new AbortController();
  const pending = f.loadModel('/model.gguf', { signal: controller.signal });
  await tick();
  await assert.rejects(f.reset(), { code: 'BUSY' });
  controller.abort();
  await assert.rejects(pending, { code: 'ABORTED' });
  const old = workers[0]; assert.equal(old.terminated, true);
  FakeWorker.hold = '';
  const result = await f.generate({ prompt: 'again' });
  old.emit(999, { type: 'error', code: 'STALE' });
  assert.equal(result.text, 'hi');
  assert.deepEqual(workers[1].messages.map(m => m.type), ['init', 'load', 'generate']);
  await f.reset(); f.dispose(); f.dispose();
  await assert.rejects(f.generate({ prompt: 'no' }), { code: 'DISPOSED' });
});
for (const stage of ['generate', 'decide']) test(`cancel during ${stage} is cooperative and keeps the model loaded`, async () => {
  const f = await Flare.init();
  await f.loadModel('/model.gguf');
  FakeWorker.hold = stage;
  const controller = new AbortController();
  const tokens = [];
  const pending = stage === 'decide' ? f.decide({ state: 'ticket', question: 'queue?', choices: ['a', 'b'], signal: controller.signal })
    : f.generate({ prompt: 'hello', signal: controller.signal, onToken: text => tokens.push(text) });
  await tick();
  await assert.rejects(f.reset(), { code: 'BUSY' });
  controller.abort();
  const w = workers[0], id = w.messages.at(-2).id;
  assert.deepEqual(w.messages.at(-1), { id, type: 'cancel', args: {} });
  w.emit(id, { type: 'token', text: 'late', tokenId: 1 });
  await assert.rejects(pending, { code: 'ABORTED' });
  assert.deepEqual(tokens, [], 'tokens after cancel are not delivered');
  assert.equal(w.terminated, undefined);
  FakeWorker.hold = '';
  assert.equal((await f.generate({ prompt: 'again' })).text, 'hi');
  assert.equal(workers.length, 1);
  assert.deepEqual(w.messages.map(m => m.type), ['init', 'load', stage, 'cancel', 'generate']);
  f.dispose();
});
test('cancel() resolves once a new request is accepted; idle cancel is a no-op', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  await f.cancel();
  FakeWorker.hold = 'generate';
  const pending = f.generate({ prompt: 'x' });
  await tick();
  const cancelled = f.cancel();
  void f.cancel(); void f.cancel(); // repeated calls send one cancel message
  await cancelled;
  await assert.rejects(pending, { code: 'ABORTED' });
  FakeWorker.hold = '';
  assert.equal((await f.generate({ prompt: 'y' })).text, 'hi');
  assert.equal(workers.length, 1); assert.equal(workers[0].messages.filter(m => m.type === 'cancel').length, 1);
  f.dispose();
});
test('a worker that ignores cancel is terminated after cancelTimeoutMs and the model reloads', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf', cancelTimeoutMs: 20 });
  FakeWorker.hold = 'generate'; FakeWorker.ignoreCancel = true;
  const pending = f.generate({ prompt: 'x' });
  await tick();
  const start = Date.now();
  await f.cancel();
  await assert.rejects(pending, { code: 'ABORTED' });
  assert.ok(Date.now() - start >= 15);
  assert.equal(workers[0].terminated, true);
  FakeWorker.hold = '';
  const result = await f.generate({ prompt: 'again' });
  assert.deepEqual(workers[1].messages.map(m => m.type), ['init', 'load', 'generate']);
  assert.ok(result.timings.loadMs >= 0); f.dispose();
});
test('request correlation, streaming callback, worker failure and recovery', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  FakeWorker.hold = 'generate';
  const chunks = [];
  const promise = f.generate({ prompt: 'hello', onToken: text => chunks.push(text) });
  await new Promise(resolve => setImmediate(resolve));
  const w = workers[0], id = w.messages.at(-1).id;
  w.emit(id - 1, { type: 'result', value: 'stale' });
  w.emit(id, { type: 'token', text: '世界', tokenId: 5 });
  assert.deepEqual(chunks, ['世界']);
  w.onerror({ preventDefault() {}, message: 'crash' });
  await assert.rejects(promise, { code: 'WORKER' });
  FakeWorker.hold = '';
  await f.generate({ prompt: 'again' }); f.dispose();
});
test('dispose rejects an active request; pre-aborted signals do not dispatch', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  const count = workers[0].messages.length;
  await assert.rejects(f.generate({ prompt: 'x', signal: AbortSignal.abort() }), { code: 'ABORTED' });
  assert.equal(workers[0].messages.length, count);
  FakeWorker.hold = 'generate';
  const p = f.generate({ prompt: 'x' });
  await new Promise(resolve => setImmediate(resolve)); f.dispose();
  await assert.rejects(p, { code: 'DISPOSED' });
});
test('consumer callback failure rejects instead of stranding a request', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  FakeWorker.hold = 'generate';
  const p = f.generate({ prompt: 'x', onToken() { throw new Error('callback'); } });
  await new Promise(resolve => setImmediate(resolve));
  workers[0].emit(workers[0].messages.at(-1).id, { type: 'token', text: 'x' });
  await assert.rejects(p, /callback/); assert.equal(workers[0].terminated, true); f.dispose();
});
test('abort during worker reinitialization terminates it before reload', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  FakeWorker.hold = 'generate';
  const first = f.generate({ prompt: 'x' });
  await tick(); workers[0].onerror({ preventDefault() {}, message: 'crash' });
  await assert.rejects(first, { code: 'WORKER' });
  FakeWorker.hold = 'init';
  const controller = new AbortController();
  const p = f.generate({ prompt: 'x', signal: controller.signal });
  controller.abort(); await assert.rejects(p, { code: 'ABORTED' });
  assert.equal(workers[1].terminated, true);
  assert.deepEqual(workers[1].messages.map(m => m.type), ['init']); f.dispose();
});
test('message deserialization failure rejects active work', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  FakeWorker.hold = 'generate';
  const p = f.generate({ prompt: 'x' });
  await new Promise(resolve => setImmediate(resolve));
  workers[0].onmessageerror(); await assert.rejects(p, { code: 'PROTOCOL' });
  assert.equal(workers[0].terminated, true); f.dispose();
});
test('immediate abort between awaited lifecycle steps preserves ABORTED and dispatches no generation', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  const controller = new AbortController();
  const p = f.generate({ prompt: 'x', signal: controller.signal });
  controller.abort(); await assert.rejects(p, { code: 'ABORTED' });
  assert.deepEqual(workers[0].messages.map(m => m.type), ['init', 'load']);
  assert.equal((await f.generate({ prompt: 'retry' })).text, 'hi'); f.dispose();
});

test('decision request correlation and transport omit AbortSignal', async () => {
  const f = await Flare.init({modelUrl:'/model.gguf'});
  FakeWorker.hold='decide';
  const p=f.decide({state:'ticket',question:'Queue?',choices:['billing','other'],signal:new AbortController().signal});
  await new Promise(resolve=>setImmediate(resolve));
  const w=workers[0],m=w.messages.at(-1);
  assert.deepEqual(m.args,{state:'ticket',question:'Queue?',choices:['billing','other']});
  w.emit(m.id-1,{type:'result',value:'stale'});
  await assert.rejects(f.chat({message:'busy'}),{code:'BUSY'});
  w.emit(m.id,{type:'error',code:'DECIDE',message:'context overflow'});
  await assert.rejects(p,{code:'DECIDE'});
  assert.equal(w.terminated,true);f.dispose();
});

test('countTokens, contextLength, load result and timings', async () => {
  const f = await Flare.init();
  assert.equal(f.contextLength, undefined);
  const loaded = await f.loadModel('/model.gguf');
  assert.deepEqual(loaded, { contextLength: 64, loadMs: 5, source: 'network' });
  assert.equal(f.contextLength, 64); assert.equal(f.modelLoaded, true);
  assert.equal(await f.countTokens('hello'), 7);
  assert.equal(await f.countTokens({ messages: [{ role: 'user', content: 'hi' }] }), 7);
  const w = workers[0];
  assert.deepEqual(w.messages.filter(m => m.type === 'count').map(m => m.args), [{ text: 'hello' }, { messages: [{ role: 'user', content: 'hi' }] }]);
  const result = await f.generate({ prompt: 'x' });
  assert.equal(result.timings.loadMs, 0); assert.equal(result.timings.totalMs, 10);
  f.dispose();
});
test('recoverable worker errors keep the worker and model', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  FakeWorker.hold = 'generate';
  const p = f.generate({ prompt: 'x', maxTokens: 1e6 });
  await tick();
  const w = workers[0];
  w.emit(w.messages.at(-1).id, { type: 'error', code: 'GENERATE', reason: 'CONTEXT_OVERFLOW', message: 'too long', recoverable: true });
  await assert.rejects(p, { code: 'GENERATE', reason: 'CONTEXT_OVERFLOW' });
  assert.equal(w.terminated, undefined); assert.equal(f.contextLength, 64);
  FakeWorker.hold = '';
  await f.generate({ prompt: 'y' }); assert.equal(workers.length, 1); f.dispose();
});
test('progress reports asset and cache/network source; offline and cache settings reach the worker', async () => {
  const events = [];
  const f = await Flare.init({ cache: true, offline: true, tokenizerUrl: 'tok.json', tokenizerSha256: 'ab',
    onProgress: (loaded, total, info) => events.push([loaded, total, info]) });
  assert.deepEqual(workers[0].messages[0].args, { wasmUrl: undefined, cache: true, offline: true });
  FakeWorker.hold = 'load';
  const p = f.loadModel('m.gguf');
  await tick();
  const w = workers[0], m = w.messages.at(-1);
  assert.equal(m.args.offline, true); assert.equal(m.args.tokenizerSha256, 'ab');
  assert.equal(m.args.tokenizerUrl, 'https://example.test/app/tok.json');
  w.emit(m.id, { type: 'progress', loaded: 9, total: 9, asset: 'model', source: 'cache' });
  w.emit(m.id, { type: 'result', value: { contextLength: 8, loadMs: 1, source: 'cache' } });
  assert.equal((await p).source, 'cache');
  assert.deepEqual(events, [[9, 9, { asset: 'model', source: 'cache' }]]);
  f.dispose();
});
test('assetUrls lists the SDK modules and WASM for service-worker precaching', () => {
  const { modules, wasm } = Flare.assetUrls();
  assert.ok(wasm.endsWith('/pkg/flare_web_bg.wasm'));
  for (const suffix of ['/dist/index.js', '/dist/worker.js', '/pkg/flare_web.js', '/pkg/flare_web_manifest.js']) {
    assert.ok(modules.some(url => url.endsWith(suffix)), suffix);
  }
});
test('jsonSchema is sent to the worker and json results are returned', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  FakeWorker.hold = 'generate';
  const jsonSchema = { type: 'object', properties: { task: { type: 'string' } }, required: ['task'] };
  const promise = f.chat({ message: 'extract', jsonSchema, maxTokens: 64 });
  await new Promise(resolve => setImmediate(resolve));
  const w = workers[0], sent = w.messages.at(-1);
  assert.deepEqual(sent.args, { message: 'extract', jsonSchema, maxTokens: 64 });
  w.emit(sent.id, { type: 'result', value: { text: '{"task":"x"}', tokenIds: [1], stopReason: 'eos', jsonComplete: true, json: { task: 'x' } } });
  const result = await promise;
  assert.equal(result.jsonComplete, true);
  assert.deepEqual(result.json, { task: 'x' });
  FakeWorker.hold = '';
  // A schema error is a structured GENERATE error with a specific reason.
  FakeWorker.hold = 'generate';
  const bad = f.generate({ prompt: 'x', jsonSchema: { type: 'string', pattern: 'x' } });
  await new Promise(resolve => setImmediate(resolve));
  const id = workers[0].messages.at(-1).id;
  workers[0].emit(id, { type: 'error', code: 'GENERATE', message: 'unsupported JSON schema feature', reason: 'INVALID_SCHEMA', recoverable: true });
  await assert.rejects(bad, { code: 'GENERATE', reason: 'INVALID_SCHEMA' });
  FakeWorker.hold = ''; f.dispose();
});
test('tools, toolChoice and tool messages are sent to the worker and toolCalls returned', async () => {
  const f = await Flare.init({ modelUrl: '/model.gguf' });
  FakeWorker.hold = 'generate';
  const tools = [{ type: 'function', function: { name: 'get_weather', parameters: { type: 'object', properties: { city: { type: 'string' } } } } }];
  const messages = [{ role: 'user', content: 'Weather in Oslo?' }];
  const promise = f.chat({ messages, tools, toolChoice: { name: 'get_weather' }, parallelToolCalls: false, maxTokens: 64 });
  await tick();
  const w = workers[0], sent = w.messages.at(-1);
  assert.deepEqual(sent.args, { messages, tools, toolChoice: { name: 'get_weather' }, parallelToolCalls: false, maxTokens: 64 });
  const toolCalls = [{ id: 'call_1', name: 'get_weather', arguments: { city: 'Oslo' } }];
  w.emit(sent.id, { type: 'result', value: { text: '', tokenIds: [1], stopReason: 'tool_calls', toolCalls, timings } });
  const result = await promise;
  assert.equal(result.stopReason, 'tool_calls');
  assert.deepEqual(result.toolCalls, toolCalls);
  // An invalid tool keeps the worker (recoverable) and rejects with a reason.
  FakeWorker.hold = 'generate';
  const bad = f.chat({ message: 'x', tools: [{ name: 'bad name' }] });
  await tick();
  workers[0].emit(workers[0].messages.at(-1).id, { type: 'error', code: 'GENERATE', message: 'invalid tool', reason: 'INVALID_TOOLS', recoverable: true });
  await assert.rejects(bad, { code: 'GENERATE', reason: 'INVALID_TOOLS' });
  assert.equal(workers[0].terminated, undefined);
  FakeWorker.hold = ''; f.dispose();
});
