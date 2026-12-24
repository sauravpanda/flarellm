// Browser throughput benchmark for the installed SDK (driven by run.mjs --bench).
//
// For every backend x model: download once into the SDK's persistent cache,
// reload from that cache (the timed load), warm up, then for every prompt
// length run `reps` greedy generations of `genTokens` tokens and report
// TTFT, prefill tok/s, decode tok/s and inter-token latency (median and p90
// over the measured runs). All timings except ITL come from the SDK's own
// worker-side `GenerationTimings`; ITL is the gap between `onToken` callbacks
// on the page, so it includes worker -> page message latency, which is what an
// application observes.
//
// Storage is emptied before each model x backend, so `firstLoad` is a cold
// download from the local server; the timed `cachedLoad` reads OPFS.
// Memory per model x backend: process-tree RSS of the browser (idle before,
// peak during, sampled by the driver), the SDK worker's WASM heap after the
// tests (WASM memory only grows, so this is its high-water mark) and
// `performance.measureUserAgentSpecificMemory()` when the page is isolated.
//
// A model without a tokenizer runs only the engine section
// (bench-engine-worker.mjs: WASM CPU timings on token IDs). With
// `chunkedPrompt`, the CPU engine section also compares one-pass prefill
// against the SDK's chunked, cancellable prefill (`ppN` vs `ppN-chunked`).
import { Flare } from '@sauravpanda/flare';

// Deterministic word salad: avoids a natural sentence end, so models rarely
// emit EOS before the generation budget, and is identical on every run.
const WORDS = ('river valley farmer harvest winter stone bridge market lantern copper ' +
  'garden window morning silver letter mountain village quiet forest ancient road music ' +
  'library candle orchard harbor captain journey northern bright careful remember ' +
  'kitchen measure travel distant golden simple narrow gentle thunder meadow island ' +
  'workshop carpenter painter teacher student number question answer reason pattern ' +
  'circle square number table window evening summer autumn spring cloud rain wind ' +
  'paper pencil engine signal planet orbit comet crystal shadow mirror tunnel castle').split(' ');

function words(count) {
  let state = 0x2545f491;
  const out = [];
  for (let i = 0; i < count; i++) {
    state ^= state << 13; state ^= state >>> 17; state ^= state << 5; state >>>= 0;
    out.push(WORDS[state % WORDS.length]);
  }
  return out.join(' ') + ' and the';
}

/** Longest word-salad prompt whose token count (BOS included) is <= target. */
async function promptOfTokens(flare, target) {
  let lo = 1, hi = target;
  let best = { text: words(1), tokens: await flare.countTokens({ prompt: words(1) }) };
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    const text = words(mid);
    const tokens = await flare.countTokens({ prompt: text });
    if (tokens <= target) { best = { text, tokens }; lo = mid + 1; } else hi = mid - 1;
  }
  return best;
}

const percentile = (values, p) => {
  const v = values.filter(x => typeof x === 'number' && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return null;
  return v[Math.min(v.length, Math.max(1, Math.ceil(p / 100 * v.length))) - 1];
};
const summary = values => ({ median: percentile(values, 50), p90: percentile(values, 90) });

/** Median/p90 summary of generation runs; for a rate "p90" is the slow tail (10th percentile). */
function summarizeRuns(runs) {
  const rate = key => ({ ...summary(runs.map(r => r[key])), p90: percentile(runs.map(r => r[key]), 10) });
  return {
    ttftMs: summary(runs.map(r => r.ttftMs)),
    prefillTokS: rate('prefillTokensPerSecond'),
    decodeTokS: rate('decodeTokensPerSecond'),
    itlMs: summary(runs.flatMap(r => r.itlMs ?? [])),
  };
}

async function uaMemory() {
  if (!self.crossOriginIsolated) return { error: 'page is not cross-origin isolated' };
  if (!performance.measureUserAgentSpecificMemory) return { error: 'measureUserAgentSpecificMemory is unavailable' };
  try { return { bytes: (await performance.measureUserAgentSpecificMemory()).bytes }; }
  catch (error) { return { error: `${error?.name}: ${error?.message}` }; }
}

/** Empty the origin's OPFS and Cache Storage, so the first load is a cold download. */
async function clearStorage() {
  const root = await navigator.storage?.getDirectory?.().catch(() => null);
  if (root) for await (const name of root.keys()) await root.removeEntry(name, { recursive: true });
  for (const key of await caches.keys()) await caches.delete(key);
}

/** Engine-level CPU timings on token IDs (no tokenizer needed). */
function benchEngine(model, opts, promptLengths, log) {
  const contextLength = Math.max(opts.chunkedPrompt || 0, ...promptLengths.map(n => n + opts.genTokens)) + 32;
  return new Promise((resolve, reject) => {
    const worker = new Worker('./bench-engine-worker.mjs', { type: 'module' });
    worker.onerror = e => { worker.terminate(); reject(new Error(e.message)); };
    worker.onmessage = ({ data }) => {
      worker.terminate();
      if (data.error) { reject(new Error(data.error)); return; }
      for (const test of data.tests) {
        if (test.skipped) continue;
        Object.assign(test, summarizeRuns(test.runs));
        test.runs = test.runs.map(({ itlMs, first, ...rest }) => rest);
        log(`${model.name} engine ${test.test}: ttft ${test.ttftMs.median?.toFixed(0)} ms` +
          (test.decodeTokS.median ? `, decode ${test.decodeTokS.median.toFixed(1)} tok/s` : ''));
      }
      resolve({ contextLength, ...data });
    };
    worker.postMessage({ modelUrl: model.url, contextLength, promptLengths, genTokens: opts.genTokens,
      reps: opts.reps, warmup: opts.warmup, chunkedPrompt: opts.chunkedPrompt });
  });
}

async function adapterReport() {
  if (!navigator.gpu) return { available: false };
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { available: true, adapter: null };
  const info = adapter.info ?? (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
  const limits = {};
  for (const key of ['maxBufferSize', 'maxStorageBufferBindingSize', 'maxComputeWorkgroupStorageSize',
    'maxComputeInvocationsPerWorkgroup', 'maxComputeWorkgroupsPerDimension']) limits[key] = adapter.limits[key];
  return {
    available: true,
    adapter: { vendor: info.vendor, architecture: info.architecture, device: info.device, description: info.description,
      isFallbackAdapter: info.isFallbackAdapter ?? adapter.isFallbackAdapter ?? null },
    features: [...adapter.features].sort(),
    limits,
  };
}

async function benchOne(model, backend, opts, log) {
  const { promptLengths, genTokens, reps, warmup } = opts;
  const contextLength = Math.max(...promptLengths) + genTokens + 32;
  const config = { backend, cache: true, preflight: false, contextLength,
    ...(model.tokenizerUrl ? { tokenizerUrl: model.tokenizerUrl } : {}) };
  const out = { model: model.name, file: model.file, tokenizerSha256: model.tokenizerSha256 ?? null, backend, contextLength };

  await clearStorage();
  await window.benchMemory?.('start');
  // 1) Populate the persistent cache: a cold download into empty storage.
  let flare = await Flare.init(config);
  try { out.firstLoad = await flare.loadModel(model.url); } finally { flare.dispose(); }
  // 2) The timed load: a fresh worker reading the cached model.
  flare = await Flare.init(config);
  try {
    out.cachedLoad = await flare.loadModel(model.url);
    out.deviceInfo = flare.deviceInfo;
    const warm = await promptOfTokens(flare, Math.min(128, ...promptLengths));
    for (let i = 0; i < warmup; i++) await flare.generate({ prompt: warm.text, maxTokens: Math.min(16, genTokens), temperature: 0, reuseContext: false });
    out.tests = [];
    for (const target of promptLengths) {
      const test = `pp${target}+tg${genTokens}`;
      // The SDK may allocate less context than requested (Qwen3 is capped at
      // 512 tokens in the browser): record the skip instead of failing.
      if (target + genTokens > out.cachedLoad.contextLength) {
        out.tests.push({ test, skipped: `prompt + generation exceeds the engine context (${out.cachedLoad.contextLength})` });
        log(`${model.name} ${backend} ${test}: skipped (context ${out.cachedLoad.contextLength})`);
        continue;
      }
      try {
      const prompt = await promptOfTokens(flare, target);
      const runs = [];
      for (let r = 0; r < reps; r++) {
        const arrivals = [];
        const result = await flare.generate({ prompt: prompt.text, maxTokens: genTokens, temperature: 0, reuseContext: false,
          onToken: () => arrivals.push(performance.now()) });
        const itl = arrivals.slice(1).map((t, i) => t - arrivals[i]);
        runs.push({ ...result.timings, stopReason: result.stopReason, itlMs: itl });
      }
      const result = {
        test, promptTokens: prompt.tokens, genTokens,
        runs: runs.map(({ itlMs, ...rest }) => rest),
        ...summarizeRuns(runs),
        shortRuns: runs.filter(r => r.decodeTokens < genTokens).length,
      };
      out.tests.push(result);
      log(`${model.name} ${backend} ${test}: ttft ${result.ttftMs.median?.toFixed(0)} ms, ` +
        `prefill ${result.prefillTokS.median?.toFixed(1)} tok/s, decode ${result.decodeTokS.median?.toFixed(1)} tok/s`);
      } catch (error) {
        out.tests.push({ test, error: { code: error?.code, reason: error?.reason, message: String(error?.message ?? error) } });
        log(`${model.name} ${backend} ${test}: ${error?.message ?? error}`);
      }
    }
    const ua = await uaMemory();
    out.memory = { wasmHeapBytes: await window.benchWasmHeap?.() ?? null, uaMemoryBytes: ua.bytes ?? null,
      ...(ua.error ? { uaMemoryError: ua.error } : {}) };
  } finally {
    flare.dispose();
    out.memory = { ...out.memory, treeRss: await window.benchMemory?.('end') ?? null };
  }
  return out;
}

window.runBench = async opts => {
  const log = line => { console.log(`bench: ${line}`); document.querySelector('#result').textContent += `\n${line}`; };
  const report = { userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency,
    crossOriginIsolated: self.crossOriginIsolated, webgpu: await adapterReport(), results: [] };
  for (const backend of opts.backends) {
    for (const model of opts.models) {
      const engineTests = !model.tokenizerUrl || (backend === 'cpu' && opts.chunkedPrompt);
      if (engineTests && backend === 'cpu') {
        try {
          await window.benchMemory?.('start');
          const engine = await benchEngine(model, opts, model.tokenizerUrl ? [] : opts.promptLengths, log);
          report.results.push({ model: model.name, file: model.file, backend: 'cpu', api: 'engine', ...engine,
            memory: { treeRss: await window.benchMemory?.('end') ?? null } });
        } catch (error) {
          log(`${model.name} engine: ${error?.message ?? error}`);
          report.results.push({ model: model.name, file: model.file, backend: 'cpu', api: 'engine',
            error: { message: String(error?.message ?? error) } });
        }
      }
      if (!model.tokenizerUrl) {
        if (backend !== 'cpu') report.results.push({ model: model.name, file: model.file, backend, skipped: 'no tokenizer: engine section is CPU only' });
        continue;
      }
      try { report.results.push({ api: 'sdk', ...await benchOne(model, backend, opts, log) }); }
      catch (error) {
        log(`${model.name} ${backend}: ${error?.message ?? error}`);
        report.results.push({ model: model.name, file: model.file, backend,
          error: { code: error?.code, reason: error?.reason, message: String(error?.message ?? error) } });
      }
    }
  }
  window.benchResult = report;
  return report;
};
window.benchReady = true;
