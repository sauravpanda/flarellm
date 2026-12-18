import { Flare, ModelManager } from '@sauravpanda/flare';
import initWasm, { FlareTokenizer } from '@sauravpanda/flare/wasm';
import { MODEL, BUDGET, SAMPLING, DEFAULT_BACKEND } from './config.js';
import { TASKS, buildMessages, checkBudget, checkActionItems, formatActionItems, cleanOutput, samplingFor } from './tasks.js';

// The SDK caches models in OPFS (ModelManager) and falls back to this Cache
// Storage bucket when OPFS is unavailable.
const LEGACY_MODEL_CACHE = 'flare-models-v1';
// Expected size and SHA-256: the SDK verifies the download before caching it.
const manifest = { size: MODEL.gguf.bytes, sha256: MODEL.gguf.sha256 };
const TRIAL_KEY = 'text-assistant-trials-v1';

const $ = id => document.getElementById(id);
const els = {
  status: $('status'), modelInfo: $('model-info'), load: $('load'), cacheState: $('cache-state'),
  progressWrap: $('progress-wrap'), progress: $('progress'), progressText: $('progress-text'),
  input: $('input'), budget: $('budget'), clear: $('clear'),
  taskButtons: [...document.querySelectorAll('[data-task]')],
  taskLabel: $('task-label'), stop: $('stop'), retry: $('retry'), copy: $('copy'),
  error: $('error'), output: $('output'), note: $('note'), metrics: $('metrics'),
  trial: $('trial'), trialCount: $('trial-count'), footer: $('footer'),
};

const params = new URLSearchParams(location.search);
const backend = params.get('backend') === 'webgpu' ? 'webgpu' : params.get('backend') === 'cpu' ? 'cpu' : DEFAULT_BACKEND;
const modelUrl = new URL(MODEL.gguf.path, location.href).href;
const tokenizerUrl = new URL(MODEL.tokenizer.path, location.href).href;

const state = {
  flare: undefined,
  loaded: false,
  busy: false,
  counter: undefined,        // main-thread tokenizer used only for budget checks
  last: undefined,           // { task, text } of the last request, for Retry
  retries: 0,                // retries of the current text+task, for the trial log
  controller: undefined,
  result: undefined,         // metrics of the last finished run
};
/** Timing records for automation and the README (no text content). */
window.textAssistant = { runs: [], loads: [], backend };

// ---------- UI responsiveness meter ----------
const stall = { max: 0, last: 0, active: false };
function frame(now) {
  if (stall.active && stall.last) stall.max = Math.max(stall.max, now - stall.last);
  stall.last = now;
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
const measureStalls = () => { stall.max = 0; stall.last = 0; stall.active = true; };
const stopStalls = () => { stall.active = false; return Math.round(stall.max); };

// ---------- helpers ----------
const mb = n => (n / 1e6).toFixed(1);
const ms = n => n < 1000 ? `${Math.round(n)} ms` : `${(n / 1000).toFixed(2)} s`;
function setStatus(text, kind = '') { els.status.textContent = text; els.status.dataset.kind = kind; }
function showError(message) { els.error.hidden = !message; els.error.textContent = message || ''; }

/** Turn SDK and browser failures into something a user can act on. */
function explain(error) {
  const code = error?.code;
  const message = String(error?.message || error);
  const reason = error?.reason;
  if (code === 'ABORTED' || reason === 'ABORTED') return 'Stopped.';
  if (reason === 'CHECKSUM' || reason === 'SIZE_MISMATCH') return `The downloaded model does not match the pinned file (${message}). It was not cached. Run "npm run fetch-model" to re-download and verify it, then reload.`;
  if (reason === 'QUOTA' || reason === 'STORAGE_UNAVAILABLE') return `The browser has no room to store the model (${message}). Free some site storage or leave private browsing, then try again.`;
  if (reason === 'UNSUPPORTED_MODEL' || reason === 'MALFORMED_GGUF' || reason === 'HEADER_TOO_LARGE') return `The model file was rejected before download (${message}). Check that models/ holds the pinned file from "npm run fetch-model".`;
  if (!navigator.onLine && !state.loaded) {
    return 'You are offline and the model is not cached yet. Connect once and load the model; after that the app works offline.';
  }
  if (code === 'INIT') return `The WebAssembly engine failed to start (${message}). Check that the example was installed with "npm run setup", and use a current Chromium, Firefox or Safari.`;
  if (/Model HTTP 404/.test(message)) return `The model file was not found at ${MODEL.gguf.path}. Run "npm run fetch-model" in examples/text-assistant, then reload.`;
  if (/Tokenizer HTTP 404/.test(message)) return `The tokenizer was not found at ${MODEL.tokenizer.path}. Run "npm run fetch-model", then reload.`;
  if (/HTTP \d+/.test(message)) return `Downloading the model failed (${message}). Check the local server and try Load model again.`;
  if (/Failed to fetch|NetworkError|network/i.test(message)) return `A network error interrupted the download (${message}). Check the connection and try again; a partial download is not cached.`;
  if (/WebGPU/.test(message)) return `${message}. Open the page with ?backend=cpu to use the CPU path.`;
  if (/exceed context|prompt is empty/.test(message)) return `The request did not fit the model's context (${message}). Shorten the text.`;
  if (/memory|allocation|RangeError/i.test(message)) return `The browser ran out of memory (${message}). Close other tabs and reload the page.`;
  if (code === 'WORKER' || code === 'PROTOCOL') return `The inference worker crashed (${message}). Press Retry; the model reloads from cache.`;
  if (code === 'BUSY') return 'Another request is still running. Press Stop first.';
  return `${code ? `${code}: ` : ''}${message}`;
}

function setBusy(busy) {
  state.busy = busy;
  for (const b of els.taskButtons) b.disabled = busy;
  els.load.disabled = busy || state.loaded;
  els.stop.disabled = !busy;
  els.retry.disabled = busy || !state.last;
  els.clear.disabled = busy;
  els.output.setAttribute('aria-busy', String(busy));
}

// ---------- model ----------
async function isModelCached() {
  try { if (await new ModelManager().has(modelUrl, manifest)) return true; } catch { /* OPFS unavailable */ }
  try { return Boolean(await (await caches.open(LEGACY_MODEL_CACHE)).match(modelUrl)); } catch { return false; }
}

async function ensureEngine() {
  if (state.flare) return state.flare;
  state.flare = await Flare.init({
    backend, tokenizerUrl, cache: true, manifest,
    // Size the KV cache for the app's budget instead of the model's 8,192 tokens.
    contextLength: BUDGET.contextTokens,
    onProgress: (loaded, total) => {
      els.progressWrap.hidden = false;
      const expected = total || MODEL.gguf.bytes;
      els.progress.value = loaded / expected;
      els.progressText.textContent = `${mb(loaded)} / ${mb(expected)} MB`;
    },
  });
  return state.flare;
}

async function loadModel() {
  if (state.loaded) return;
  const cached = await isModelCached();
  setBusy(true); showError('');
  setStatus(cached ? 'Loading model from cache…' : `Downloading model (${mb(MODEL.gguf.bytes)} MB)…`, 'busy');
  measureStalls();
  const start = performance.now();
  const controller = new AbortController();
  state.controller = controller;
  try {
    const flare = await ensureEngine();
    await flare.loadModel(modelUrl, { signal: controller.signal });
    const loadMs = performance.now() - start;
    state.loaded = true;
    window.textAssistant.loads.push({ cached, loadMs, maxStallMs: stopStalls(), backend, at: new Date().toISOString() });
    setStatus(`Ready (${backend.toUpperCase()}, loaded ${cached ? 'from cache' : 'from network'} in ${ms(loadMs)})`, 'ok');
    els.cacheState.textContent = 'Model cached for offline use.';
  } catch (error) {
    stopStalls();
    state.flare?.dispose(); state.flare = undefined;
    setStatus('Model not loaded', error?.code === 'ABORTED' ? '' : 'error');
    showError(error?.code === 'ABORTED' ? 'Download stopped. Press Load model to start again.' : explain(error));
  } finally {
    state.controller = undefined;
    els.progressWrap.hidden = true;
    setBusy(false);
    updateBudget();
  }
}

// ---------- token budget ----------
let counterReady;
function initCounter() {
  counterReady ??= (async () => {
    await initWasm();
    const response = await fetch(tokenizerUrl);
    if (!response.ok) throw new Error(`Tokenizer HTTP ${response.status}`);
    state.counter = FlareTokenizer.from_json(await response.text());
  })();
  return counterReady;
}
const countTokens = text => state.counter.encode(text).length;

let budgetTimer;
function updateBudget() {
  clearTimeout(budgetTimer);
  budgetTimer = setTimeout(() => {
    const text = els.input.value;
    if (!state.counter) { els.budget.textContent = `${text.length.toLocaleString()} characters`; return; }
    if (!text.trim()) { els.budget.textContent = `Budget: ${BUDGET.contextTokens} tokens (prompt + answer)`; els.budget.dataset.kind = ''; return; }
    // The rewrite task reserves the most output, so report against it.
    const check = checkBudget({ task: 'rewrite', text, countTokens, budget: BUDGET });
    const tokens = check.inputTokens;
    els.budget.dataset.kind = check.ok ? '' : 'warn';
    els.budget.textContent = check.ok
      ? `${tokens.toLocaleString()} tokens of ${BUDGET.contextTokens} budget`
      : `${tokens.toLocaleString()} tokens — too long for some tasks (budget ${BUDGET.contextTokens})`;
  }, 150);
}

// ---------- generation ----------
async function run(task, { retry = false } = {}) {
  if (state.busy) return;
  const text = retry && state.last ? state.last.text : els.input.value;
  if (retry && state.last) task = state.last.task;
  showError(''); els.note.textContent = ''; els.metrics.textContent = ''; els.trial.hidden = true;
  els.taskLabel.textContent = `— ${TASKS[task].label}`;

  try { await initCounter(); } catch (error) { showError(explain(error)); return; }
  const check = checkBudget({ task, text, countTokens, budget: BUDGET });
  if (!check.ok) { els.output.textContent = ''; showError(check.message); return; }

  const sameRequest = state.last && state.last.task === task && state.last.text === text;
  state.retries = sameRequest ? state.retries + 1 : 0;
  state.last = { task, text };

  if (!state.loaded) { await loadModel(); if (!state.loaded) return; }

  setBusy(true);
  els.output.textContent = '';
  setStatus('Generating…', 'busy');
  const controller = new AbortController();
  state.controller = controller;
  // Batch DOM writes per frame so a fast token stream cannot flood layout.
  let pending = '';
  let scheduled = false;
  const flush = () => { els.output.textContent += pending; pending = ''; scheduled = false; };
  const start = performance.now();
  let firstToken;
  let tokens = 0;
  measureStalls();
  const record = { task, backend, inputTokens: check.inputTokens, promptTokens: check.promptTokens, maxTokens: check.maxTokens, retries: state.retries };
  try {
    const flare = state.flare;
    const result = await flare.chat({
      messages: buildMessages(task, text),
      maxTokens: check.maxTokens,
      ...samplingFor(task, SAMPLING),
      signal: controller.signal,
      onToken: chunk => {
        firstToken ??= performance.now();
        tokens++;
        pending += chunk;
        if (!scheduled) { scheduled = true; requestAnimationFrame(flush); }
      },
    });
    flush();
    const end = performance.now();
    Object.assign(record, {
      ok: true, ttftMs: firstToken - start, totalMs: end - start,
      outputTokens: result.tokenIds.length, stopReason: result.stopReason,
      decodeTokPerS: result.tokenIds.length > 1 ? (result.tokenIds.length - 1) / ((end - firstToken) / 1000) : null,
    });
    let finalText = cleanOutput(result.text);
    if (task === 'actions') {
      const checked = checkActionItems(finalText, text);
      finalText = formatActionItems(checked);
      const flagged = checked.items.filter(i => i.flags.some(f => f.endsWith('not-in-text'))).length;
      record.actionItems = checked.items.length; record.flaggedItems = flagged;
      els.note.textContent = flagged
        ? `${flagged} item(s) name an owner or date that does not appear in your text. They are marked "verify"; the model may have guessed.`
        : 'Owners and dates shown are copied from your text; MISSING means the text does not say.';
    } else if (result.stopReason === 'length') {
      els.note.textContent = 'The answer reached its length limit and may be cut off.';
    }
    els.output.textContent = finalText || '(The model returned no text. Press Retry or rephrase the input.)';
    state.result = record;
    els.metrics.textContent = `First token ${ms(record.ttftMs)} · completed in ${ms(record.totalMs)} · ${record.outputTokens} tokens` +
      (record.decodeTokPerS ? ` · ${record.decodeTokPerS.toFixed(1)} tok/s` : '') + ` · ${record.inputTokens} input tokens`;
    els.trial.hidden = false;
    setStatus(`Ready (${backend.toUpperCase()})`, 'ok');
  } catch (error) {
    flush();
    record.ok = false; record.error = error?.code || 'ERROR'; record.totalMs = performance.now() - start;
    if (firstToken) record.ttftMs = firstToken - start;
    // cancel() and worker failures terminate the worker; the next request reloads from cache.
    state.loaded = false;
    if (error?.code === 'ABORTED') {
      els.note.textContent = 'Stopped. Partial output is shown. The next request reloads the model from cache.';
      setStatus('Stopped', '');
    } else {
      showError(explain(error));
      setStatus('Generation failed', 'error');
    }
  } finally {
    record.maxStallMs = stopStalls();
    record.at = new Date().toISOString();
    window.textAssistant.runs.push(record);
    state.controller = undefined;
    setBusy(false);
    els.copy.disabled = !els.output.textContent;
  }
}

// ---------- trial log (no content) ----------
const readTrials = () => { try { return JSON.parse(localStorage.getItem(TRIAL_KEY) || '[]'); } catch { return []; } };
function renderTrials() { els.trialCount.textContent = `${readTrials().length} entries.`; }
function recordTrial(accepted) {
  const r = state.result;
  if (!r) return;
  const trials = readTrials();
  trials.push({
    at: r.at, task: r.task, accepted, retries: r.retries, backend: r.backend,
    inputTokens: r.inputTokens, outputTokens: r.outputTokens,
    ttftMs: Math.round(r.ttftMs), totalMs: Math.round(r.totalMs),
  });
  localStorage.setItem(TRIAL_KEY, JSON.stringify(trials));
  els.trial.hidden = true;
  renderTrials();
}
function downloadTrials() {
  const rows = readTrials();
  const header = ['at', 'task', 'accepted', 'retries', 'backend', 'inputTokens', 'outputTokens', 'ttftMs', 'totalMs'];
  const csv = [header.join(','), ...rows.map(r => header.map(h => r[h]).join(','))].join('\n');
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  link.download = 'text-assistant-trials.csv';
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// ---------- wiring ----------
els.load.addEventListener('click', loadModel);
for (const b of els.taskButtons) b.addEventListener('click', () => run(b.dataset.task));
els.retry.addEventListener('click', () => run(state.last?.task, { retry: true }));
els.stop.addEventListener('click', () => state.controller?.abort());
els.copy.addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(els.output.textContent); els.note.textContent = 'Copied to clipboard.'; }
  catch { els.note.textContent = 'Copy failed: the browser denied clipboard access. Select the text and copy it manually.'; }
});
els.clear.addEventListener('click', () => {
  els.input.value = ''; els.output.textContent = ''; els.note.textContent = ''; els.metrics.textContent = '';
  els.taskLabel.textContent = ''; els.trial.hidden = true; showError('');
  state.last = undefined; state.retries = 0; els.retry.disabled = true; els.copy.disabled = true;
  updateBudget(); els.input.focus();
});
els.input.addEventListener('input', updateBudget);
for (const b of document.querySelectorAll('[data-accept]')) b.addEventListener('click', () => recordTrial(b.dataset.accept === 'yes'));
$('trial-download').addEventListener('click', downloadTrials);
$('trial-reset').addEventListener('click', () => { localStorage.removeItem(TRIAL_KEY); renderTrials(); });
window.addEventListener('online', () => { els.footer.dataset.offline = 'false'; renderFooter(); });
window.addEventListener('offline', () => { els.footer.dataset.offline = 'true'; renderFooter(); });
window.addEventListener('pagehide', () => state.flare?.dispose());

function renderFooter() {
  els.footer.textContent = `${MODEL.name} (${MODEL.license}) · ${mb(MODEL.gguf.bytes)} MB · backend ${backend} · ` +
    `budget ${BUDGET.contextTokens} tokens · ${navigator.onLine ? 'online' : 'offline'} · ` +
    `${navigator.serviceWorker?.controller ? 'app cached for offline use' : 'app not cached yet'}`;
}

async function start() {
  els.modelInfo.textContent = `${MODEL.name} · ${mb(MODEL.gguf.bytes)} MB download · ${MODEL.license} · ` +
    `revision ${MODEL.gguf.revision.slice(0, 7)} · ${backend.toUpperCase()}`;
  renderTrials(); setBusy(false); renderFooter();
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.register('./sw.js').then(() => navigator.serviceWorker.ready).then(renderFooter)
      .catch(error => console.warn('Service worker registration failed; offline reload unavailable', error));
    navigator.serviceWorker.addEventListener('controllerchange', renderFooter);
  }
  initCounter().then(updateBudget).catch(error => {
    els.budget.textContent = 'Token counter unavailable.';
    showError(explain(error));
  });
  const cached = await isModelCached();
  els.cacheState.textContent = cached ? 'Model is cached; loading…' : `Not downloaded yet (${mb(MODEL.gguf.bytes)} MB, stored in this browser).`;
  setStatus(cached ? 'Loading…' : 'Model not loaded');
  // Only load automatically when no download is needed.
  if (cached) loadModel();
}
start();
