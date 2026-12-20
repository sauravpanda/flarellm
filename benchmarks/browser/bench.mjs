// Page side of benchmarks/run.mjs. One call measures a cold load (empty
// storage, model over localhost), one generation, memory, then a cached load
// in a fresh worker. The driver owns process-level memory sampling.
import { Flare } from '@sauravpanda/flare';

const show = value => { document.querySelector('#result').textContent = JSON.stringify(value, null, 2); return value; };

// Chromium-only and needs cross-origin isolation (the driver's server sends
// COOP/COEP). Counts JS and WASM memory of the page and its workers; GPU
// buffers and browser-process staging are outside its scope.
async function uaMemory() {
  if (!self.crossOriginIsolated || typeof performance.measureUserAgentSpecificMemory !== 'function') return null;
  const result = await performance.measureUserAgentSpecificMemory();
  return { bytes: result.bytes, breakdown: result.breakdown.filter(entry => entry.bytes > 0)
    .map(entry => ({ bytes: entry.bytes, types: entry.types, scope: entry.attribution.map(a => a.scope).join(',') })) };
}

// Driven step by step from benchmarks/run.mjs, which reads the worker's WASM
// heap between `generate` and `cached`.
let flare, config, firstTokens;
window.sdk = {
  async cold({ modelUrl, tokenizerUrl, backend, contextLength }) {
    config = { backend, tokenizerUrl, cache: true, contextLength };
    flare = await Flare.init(config);
    const started = performance.now();
    const loaded = await flare.loadModel(modelUrl);
    return { ms: performance.now() - started, source: loaded.source, contextLength: loaded.contextLength,
      crossOriginIsolated: self.crossOriginIsolated, device: flare.deviceInfo ?? null };
  },
  async generate({ prompt, maxTokens }) {
    // Chat (template applied) so instruct models answer rather than stop at once.
    const promptTokens = await flare.countTokens({ message: prompt });
    const result = await flare.chat({ message: prompt, maxTokens, temperature: 0 });
    firstTokens = result.tokenIds;
    return { promptTokens, ...result.timings, stopReason: result.stopReason, tokens: result.tokenIds.length };
  },
  memory: uaMemory,
  async cached({ modelUrl, prompt, maxTokens }) {
    flare.dispose();
    flare = await Flare.init(config);
    const started = performance.now();
    const loaded = await flare.loadModel(modelUrl);
    const ms = performance.now() - started;
    const again = await flare.chat({ message: prompt, maxTokens, temperature: 0 });
    return { ms, source: loaded.source, generation: again.timings,
      sameTokens: JSON.stringify(again.tokenIds) === JSON.stringify(firstTokens) };
  },
  dispose() { flare?.dispose(); flare = undefined; },
};

// Tokenizer-free engine timings (also used by the CI regression check).
window.engineBench = options => new Promise((resolve, reject) => {
  const worker = new Worker('./engine-worker.mjs', { type: 'module' });
  worker.onmessage = ({ data }) => { worker.terminate(); data.error ? reject(new Error(data.error)) : resolve(show(data)); };
  worker.onerror = event => { worker.terminate(); reject(new Error(event.message)); };
  worker.postMessage(options);
});
window.benchReady = true;
