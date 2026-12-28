// The same installed consumer is driven by CI and the local Chrome harness.
import { decisionCI } from './decision.mjs';
import { tokenizerParity } from './tokenizer-parity.mjs';
import { Flare } from '@sauravpanda/flare';
import init, { FlareEngine, FlareTokenizer } from '@sauravpanda/flare/wasm';
const assert = (value, message) => { if (!value) throw new Error(message); };
const equal = (a, b, message) => assert(JSON.stringify(a) === JSON.stringify(b), `${message}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`);
const rejects = async (promise, code) => {
  try { await promise; } catch (error) { assert(error.code === code, `Expected ${code}: ${error}`); return; }
  throw new Error(`Expected rejection ${code}`);
};
const workerRun = mode => new Promise((resolve, reject) => {
  const worker = new Worker('./gpu-regression.mjs', { type: 'module' });
  const timer = setTimeout(() => { worker.terminate(); reject(new Error(`${mode} timed out`)); }, 60000);
  const finish = () => { clearTimeout(timer); worker.terminate(); };
  worker.onmessage = ({ data }) => { finish(); data.passed ? resolve(data) : reject(new Error(JSON.stringify(data))); };
  worker.onerror = event => { finish(); reject(new Error(event.message)); };
  worker.postMessage({ mode, synthetic: true });
});
const ropeRun = (gpu, forceF32 = false, qwen = false, granite = false, qwen2 = false, q4km = false, qwen35 = false) => new Promise((resolve, reject) => {
  const worker = new Worker('./rope-reference.mjs', { type: 'module' });
  const timer = setTimeout(() => { worker.terminate(); reject(new Error('Reference timed out')); }, 120000);
  const finish = () => { clearTimeout(timer); worker.terminate(); };
  worker.onmessage = ({ data }) => { finish(); data.passed ? resolve(data) : reject(new Error(JSON.stringify(data))); };
  worker.onerror = e => { finish(); reject(new Error(e.message)); };
  worker.postMessage({ gpu, forceF32, qwen, granite, qwen2, q4km, qwen35 });
});
const layerFormats = gpu => new Promise((resolve, reject) => {
  const worker = new Worker('./layer-formats.mjs', { type: 'module' });
  const timer = setTimeout(() => { worker.terminate(); reject(new Error('Layer formats timed out')); }, 120000);
  const finish = () => { clearTimeout(timer); worker.terminate(); };
  worker.onmessage = ({ data }) => { finish(); data.passed ? resolve(data) : reject(new Error(JSON.stringify(data))); };
  worker.onerror = event => { finish(); reject(new Error(event.message)); };
  worker.postMessage({ gpu });
});
const cpuOnlyReference = (name, gpu) => new Promise((resolve, reject) => {
  const worker = new Worker(`./${name}-reference.mjs`, { type: 'module' });
  const timer = setTimeout(() => { worker.terminate(); reject(new Error(`${name} reference timed out`)); }, 120000);
  const finish = () => { clearTimeout(timer); worker.terminate(); };
  worker.onmessage = ({ data }) => { finish(); data.passed ? resolve(data) : reject(new Error(JSON.stringify(data))); };
  worker.onerror = event => { finish(); reject(new Error(event.message)); };
  worker.postMessage({ gpu });
});
const opfsProbe = () => new Promise(resolve => {
  const worker = new Worker('./opfs-probe.mjs', { type: 'module' });
  const timer = setTimeout(() => { worker.terminate(); resolve({ usable: false, reason: 'OPFS probe timed out' }); }, 30000);
  const finish = data => { clearTimeout(timer); worker.terminate(); resolve(data); };
  worker.onmessage = ({ data }) => finish(data);
  worker.onerror = e => finish({ usable: false, reason: e.message || 'OPFS probe worker failed' });
});
/** The SDK sizes prompt chunks by time, so every size must give the same logits. */
const chunkSizes = async url => {
  const engine = FlareEngine.load(new Uint8Array(await (await fetch(url)).arrayBuffer()));
  try {
    const last = Math.min(engine.max_seq_len - 4, 47);
    for (let length = last - 3; length <= last; length++) {
      const prompt = Uint32Array.from({ length }, (_, i) => 3 + (i * 7) % 24);
      let reference;
      for (const chunk of [4, 5, 7, 8, 13, 16, 18, 32, 512]) {
        engine.reset();
        engine.begin_stream_chunked(prompt, 3, 0, 1, 0, 1, 0);
        while (!engine.prefill_step(chunk)) { /* next chunk */ }
        const steps = [];
        while (!engine.stream_done && engine.next_token() !== undefined) steps.push(Array.from(engine.last_logits));
        const logits = steps.flat();
        assert(logits.length && logits.every(Number.isFinite), 'Generation must produce logits');
        reference ??= logits;
        assert(logits.length === reference.length && logits.every((x, i) => x === reference[i]),
          `${url}: chunks of ${chunk} change the logits of a ${length}-token prompt`);
      }
    }
    return last;
  } finally { engine.free(); }
};
/** Load with `cache: true` while run.mjs keeps the origin's quota too small. */
window.runFullStorage = async () => {
  const fixture = await (await fetch('/fixture.json')).json();
  const flare = await Flare.init({ backend: 'cpu', tokenizerUrl: '/tokenizer.json', cache: true });
  try {
    const url = '/model.gguf#full';
    const loaded = await flare.loadModel(url);
    assert(loaded.source === 'network' && loaded.cacheError, `Load must report why nothing was stored: ${JSON.stringify(loaded)}`);
    const generated = await flare.generate({ prompt: fixture.prompt, maxTokens: fixture.tokenIds.length, temperature: 0 });
    equal(generated.tokenIds, fixture.tokenIds, 'Generation from memory');
    return { cacheError: loaded.cacheError };
  } finally { flare.dispose(); }
};
window.runCI = async ({ gpu = false, originalTokenizer = false, browser = 'chromium' } = {}) => {
  const report = { passed: false, platform: navigator.platform, userAgent: navigator.userAgent,
    stages: [], metrics: { backend: 'cpu', informational: true }, coverage: { chromium: 'not run', firefox: 'not run', webkit: 'not run', [browser]: 'running',
      gpu: gpu ? 'required' : 'skipped: CPU job', independentReference: 'tokenizer pending; generation not implemented' } };
  const record = (name, detail = {}) => {
    report.stages.push({ name, status: 'passed', ...detail });
    document.querySelector('#result').textContent = JSON.stringify(report, null, 2);
  };
  let flare;
  try {
    const fixture = await (await fetch('/fixture.json')).json();
    report.fixture = fixture;
    await init();
    record('independent Llama GGUF logits and load paths', await ropeRun(gpu));
    if (gpu) record('independent Llama GGUF logits with f32 KV', await ropeRun(true, true));
    record('independent Qwen3 logits, tied output, dimensions and load paths', await ropeRun(gpu, false, true));
    record('independent Granite logits, attention scale and load paths', await ropeRun(gpu, false, false, true));
    record('independent Qwen2 logits, Q/K/V biases, tied output and load paths', await ropeRun(gpu, false, false, false, true));
    record('independent Q4_K_M (Q4_K + Q6_K) logits, RoPE factors, load paths and SDK generation', await ropeRun(gpu, false, false, false, false, true));
    record('independent LFM3 logits, sliding window, prompt chunks and load paths', await cpuOnlyReference('lfm3', gpu));
    record('independent Nanbeige logits, looped layers, prompt chunks and load paths', await cpuOnlyReference('nanbeige', gpu));
    record('independent Gemma 4 logits, per-layer table read from the stored file, and refusals', await cpuOnlyReference('gemma4', gpu));
    record('independent Qwen3.5 logits, recurrent and gated layers and load paths', await ropeRun(gpu, false, false, false, false, false, true));
    record(gpu ? 'Q4_0 layers: logits and SDK generation' : 'Q4_0, F16, Q5_0 and mixed layer formats: logits, load paths and SDK generation', await layerFormats(gpu));
    record('CPU logits do not depend on the prompt chunk size', {
      longestPrompts: [await chunkSizes('/decision-fixture.gguf'), await chunkSizes('/rope-reference/gqa.gguf'), await chunkSizes('/q4km-reference/gqa.gguf')] });
    record('independent Qwen3 tokenizer IDs', await tokenizerParity('/qwen3-tokenizer/qwen3-reduced.json', 'qwen3'));
    record('independent Qwen3.5 tokenizer IDs', await tokenizerParity('/qwen35-tokenizer/qwen35-reduced.json', 'qwen35'));
    const parity = await tokenizerParity();
    if (originalTokenizer) record('full original-tokenizer IDs', await tokenizerParity('/original-tokenizer.json'));
    record('independent original-tokenizer IDs', parity);
    record('bounded decisions: independent logits/scores and SDK lifecycle', await decisionCI());
    report.coverage.independentReference = 'SmolLM2 tokenizer and pinned llama.cpp GQA logits passed';
    const tokenizer = FlareTokenizer.from_json(await (await fetch('/tokenizer.json')).text());
    try { equal(Array.from(tokenizer.encode(fixture.prompt)), fixture.promptIds, 'Pinned synthetic tokenizer IDs'); }
    finally { tokenizer.free(); }
    record('synthetic tokenizer IDs');
    await rejects(Flare.init({ wasmUrl: '/missing.wasm' }), 'INIT');
    const config = { backend: 'cpu', tokenizerUrl: '/tokenizer.json', cache: true };
    flare = await Flare.init(config);
    report.device = flare.deviceInfo;
    await rejects(flare.loadModel('/missing.gguf'), 'LOAD');
    let progress = 0;
    const events = [];
    flare.dispose();
    flare = await Flare.init({ ...config, onProgress: (loaded, total, info) => { progress = loaded; events.push(`${info.asset}:${info.source}`); } });
    const loadStart = performance.now();
    const loaded = await flare.loadModel('/model.gguf');
    report.metrics.loadMs = performance.now() - loadStart;
    assert(progress > 0, 'No model download progress');
    assert(events.includes('model:network') && events.includes('tokenizer:network'), `Progress sources: ${[...new Set(events)]}`);
    assert(loaded.source === 'network' && loaded.contextLength > 0 && flare.contextLength === loaded.contextLength, `Load result ${JSON.stringify(loaded)}`);
    equal(await flare.countTokens(fixture.prompt), fixture.promptIds.length, 'countTokens in the worker');
    assert(await flare.countTokens({ prompt: fixture.prompt }) >= fixture.promptIds.length, 'Prompt count');
    record('worker initialization, failed load recovery, model download, countTokens', { loaded });
    const options = { prompt: fixture.prompt, ...fixture.sampling };
    let text = '', chunks = [], times = [];
    const start = performance.now();
    const generated = await flare.generate({ ...options, onToken: (chunk, id) => {
      text += chunk; chunks.push(chunk); if (id >= 0) times.push(performance.now());
    } });
    equal(generated.tokenIds, fixture.tokenIds, 'Pinned regression tokens');
    equal(generated.text, text, 'Streaming/result equality');
    assert(text.startsWith('€') && chunks[0] === '' && chunks[1] === '' && chunks[2] === '€', 'UTF-8 bytes did not stream across token boundaries');
    assert(times.length === 5, 'Missing token events');
    const { timings } = generated;
    assert(timings && timings.loadMs === 0 && timings.decodeTokens === 5 && timings.prefillTokens >= fixture.promptIds.length
      && timings.ttftMs > 0 && timings.totalMs >= timings.ttftMs, `Timings ${JSON.stringify(timings)}`);
    report.metrics.workerTimings = timings;
    report.metrics.ttftMs = times[0] - start;
    report.metrics.decodeIntervalMs = times.at(-1) - times[0];
    report.metrics.decodeTokensPerSecond = report.metrics.decodeIntervalMs > 0
      ? 1000 * (times.length - 1) / report.metrics.decodeIntervalMs : null;
    record('actual CPU inference and Unicode streaming', { generated, chunks });
    let count = 0;
    const modelEvents = () => events.filter(event => event.startsWith('model:')).length;
    const before = modelEvents();
    const cancelStart = performance.now();
    await rejects(flare.generate({ ...options, onToken: () => { if (++count === 1) flare.cancel(); } }), 'ABORTED');
    report.metrics.cancelSettleMs = performance.now() - cancelStart;
    assert(flare.modelLoaded, 'Cooperative cancel unloaded the model');
    const reused = await flare.generate(options);
    equal(reused.tokenIds, fixture.tokenIds, 'Generation after cancellation');
    assert(reused.timings.reusedTokens > 0 && reused.timings.reusedTokens + reused.timings.prefillTokens === reused.timings.promptTokens,
      `Context reuse ${JSON.stringify(reused.timings)}`);
    const fresh = await flare.generate({ ...options, reuseContext: false });
    equal(fresh.tokenIds, fixture.tokenIds, 'Generation without reuse');
    equal(fresh.timings.reusedTokens, 0, 'Reuse turned off');
    equal(modelEvents(), before, 'Generation after cancellation reloaded the model');
    await flare.reset();
    const afterReset = await flare.generate(options);
    equal(afterReset.tokenIds, fixture.tokenIds, 'Generation after reset');
    equal(afterReset.timings.reusedTokens, 0, 'reset() drops the context');
    const pending = flare.generate(options);
    await rejects(flare.generate(options), 'BUSY');
    await flare.cancel();
    await rejects(pending, 'ABORTED');
    equal((await flare.generate(options)).tokenIds, fixture.tokenIds, 'Generation right after awaited cancel');
    equal(modelEvents(), before, 'Cancel reloaded the model');
    record('cooperative cancel without model reload, reset, concurrent request rejection');
    const controller = new AbortController();
    const loading = flare.loadModel('/slow-model.gguf', { signal: controller.signal });
    setTimeout(() => controller.abort(), 50);
    await rejects(loading, 'ABORTED');
    await flare.loadModel('/model.gguf');
    record('download abort and reload');
    // Disable the model origin, then construct a fresh worker. WASM/tokenizer
    // remain online here; run.mjs checks a fully offline start afterwards.
    // When WebKit has no usable worker OPFS (seen in Playwright's Linux build
    // in CI), the SDK falls back to Cache Storage, which WebKit does not share
    // between workers; the stage is then reported as skipped with the probe's
    // error. A browser with usable OPFS must pass it.
    const opfs = await opfsProbe();
    report.modelCacheStore = opfs.usable ? 'opfs' : `unusable: ${opfs.reason}`;
    if (browser === 'webkit' && !opfs.usable) {
      record('fresh worker model-cache reuse with model origin unavailable',
        { status: 'skipped', reason: `WebKit worker OPFS unusable (${opfs.reason}); Cache Storage fallback is not shared between workers` });
    } else {
      await fetch('/__model_offline', { method: 'POST' });
      try {
        assert((await fetch('/model.gguf')).status === 503, 'Model origin is still available');
        flare.dispose();
        const sources = [];
        flare = await Flare.init({ ...config, onProgress: (loaded, total, info) => sources.push(`${info.asset}:${info.source}`) });
        assert((await flare.loadModel('/model.gguf')).source === 'cache', 'Model not loaded from cache');
        assert(sources.includes('model:cache') && !sources.includes('model:network'), `Cache progress ${sources}`);
        equal((await flare.generate(options)).tokenIds, fixture.tokenIds, 'Cached model generation');
      } finally { await fetch('/__model_online', { method: 'POST' }); }
      record('fresh worker model-cache reuse with model origin unavailable');
    }
    flare.dispose();
    await rejects(flare.generate(options), 'DISPOSED');
    record('disposal');
    const engine = FlareEngine.load(new Uint8Array(await (await fetch('/fixture.gguf')).arrayBuffer()));
    try {
      // The public SDK CPU default must also work when no adapter exists.
      assert(JSON.parse(engine.backend_info()).backend === 'cpu', 'Default backend is not CPU');
      await engine.begin_stream_with_params_async(new Uint32Array(Array(27).fill(2)), 5, 0, 1, 0, 1, 0);
      let steps = 0;
      while (!engine.stream_done) {
        assert(await engine.next_token_async() !== undefined, 'Context boundary ended early');
        assert(engine.last_logits.length === 128 && engine.last_logits.every(Number.isFinite) && engine.last_logits.some(v => Math.abs(v) > 0.01), 'Boundary logits invalid');
        steps++;
      }
      assert(steps === 5, 'Context boundary must decode all five steps');
    } finally { engine.free(); }
    record('CPU context boundary (27 prompt + 5 output = 32)');
    if (gpu) {
      report.coverage.gpu = 'failed';
      assert(navigator.gpu, 'Required WebGPU API unavailable');
      const adapter = await navigator.gpu.requestAdapter();
      assert(adapter, 'Required WebGPU adapter unavailable');
      report.adapter = { info: adapter.info?.toJSON?.() ?? {
        vendor: adapter.info?.vendor, architecture: adapter.info?.architecture,
        device: adapter.info?.device, description: adapter.info?.description },
        features: [...adapter.features], storage: adapter.limits.maxComputeWorkgroupStorageSize };
      for (const mode of ['fixture', 'fixture-f32', 'adapter16', 'device16', 'pipeline', 'dispatch', 'dispatch-decode']) {
        const result = await workerRun(mode);
        if (mode === 'fixture') {
          report.coverage.shaderF16 = result.devices.some(device => device.features.includes('shader-f16'))
            ? 'passed' : 'skipped: adapter/device did not enable shader-f16';
          report.coverage.subgroups = result.devices.some(device => device.features.includes('subgroups'))
            ? 'enabled' : 'skipped: device did not enable subgroups';
        }
        record(`GPU ${mode}`, { result });
      }
      report.coverage.gpu = 'passed';
    }
    const skipped = report.stages.filter(stage => stage.status === 'skipped').map(stage => stage.name);
    report.coverage[browser] = skipped.length ? `passed; skipped: ${skipped.join(', ')}` : 'passed';
    report.passed = true;
  } catch (error) {
    report.error = { message: error.message, stack: error.stack };
    report.coverage[browser] = 'failed';
  } finally {
    flare?.dispose();
    window.ciValidation = report;
    document.querySelector('#result').textContent = JSON.stringify(report, null, 2);
  }
  return report;
};
