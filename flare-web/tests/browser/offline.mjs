// Fully offline start: run.mjs calls prepareOffline() online, then stops the
// server, switches the browser context offline, reloads and calls runOffline().
import { Flare } from '@sauravpanda/flare';
const CACHE = 'flare-offline-shell-v1';
const config = { backend: 'cpu', tokenizerUrl: '/tokenizer.json', cache: true };
const show = value => { document.querySelector('#result').textContent = JSON.stringify(value, null, 2); return value; };
const fixture = async () => (await fetch('/fixture.json')).json();

window.prepareOffline = async () => {
  const registration = await navigator.serviceWorker.register('./offline-sw.js');
  await navigator.serviceWorker.ready;
  if (!navigator.serviceWorker.controller) {
    await new Promise(resolve => navigator.serviceWorker.addEventListener('controllerchange', resolve, { once: true }));
  }
  // App shell + SDK modules only; the SDK caches WASM, tokenizer and model.
  const { modules, wasm } = Flare.assetUrls();
  await (await caches.open(CACHE)).addAll(['./offline.html', './offline.mjs', '/fixture.json', ...modules]);
  const pinned = await fixture();
  const flare = await Flare.init(config);
  try {
    await flare.loadModel('/model.gguf');
    const result = await flare.generate({ prompt: pinned.prompt, ...pinned.sampling });
    return show({ scope: registration.scope, controlled: Boolean(navigator.serviceWorker.controller),
      wasmInShell: Boolean(await (await caches.open(CACHE)).match(wasm)), tokenIds: result.tokenIds });
  } finally { flare.dispose(); }
};

window.runOffline = async () => {
  const report = { passed: false, online: navigator.onLine, controlled: Boolean(navigator.serviceWorker.controller), progress: [] };
  let flare;
  try {
    const pinned = await fixture();
    const start = performance.now();
    flare = await Flare.init({ ...config, offline: true,
      onProgress: (loaded, total, info) => report.progress.push({ ...info, loaded, total }) });
    report.initMs = performance.now() - start;
    report.load = await flare.loadModel('/model.gguf');
    report.contextLength = flare.contextLength;
    const result = await flare.generate({ prompt: pinned.prompt, ...pinned.sampling });
    report.tokenIds = result.tokenIds;
    report.timings = result.timings;
    if (JSON.stringify(result.tokenIds) !== JSON.stringify(pinned.tokenIds)) throw new Error(`Offline tokens ${result.tokenIds} != ${pinned.tokenIds}`);
    const sources = new Set(report.progress.map(p => `${p.asset}:${p.source}`));
    for (const asset of ['wasm', 'tokenizer', 'model']) {
      if (!sources.has(`${asset}:cache`) || sources.has(`${asset}:network`)) throw new Error(`${asset} was not served from the SDK cache: ${[...sources]}`);
    }
    if (report.load.source !== 'cache') throw new Error(`Model source ${report.load.source}`);
    // A file that was never cached fails fast with a specific reason.
    try { await flare.loadModel('/never-cached.gguf'); throw new Error('Uncached model loaded offline'); }
    catch (error) { report.uncached = { code: error.code, reason: error.reason }; if (error.reason !== 'OFFLINE') throw error; }
    report.passed = true;
  } catch (error) {
    report.error = { message: error.message, code: error.code, reason: error.reason, stack: error.stack };
  } finally { flare?.dispose(); }
  return show(report);
};
