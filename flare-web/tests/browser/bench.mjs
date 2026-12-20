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

  // 1) Populate the persistent cache (network or already cached).
  let flare = await Flare.init(config);
  try { out.firstLoad = await flare.loadModel(model.url); } finally { flare.dispose(); }
  // 2) The timed load: a fresh worker reading the cached model.
  flare = await Flare.init(config);
  try {
    out.cachedLoad = await flare.loadModel(model.url);
    out.deviceInfo = flare.deviceInfo;
    const warm = await promptOfTokens(flare, Math.min(128, ...promptLengths));
    for (let i = 0; i < warmup; i++) await flare.generate({ prompt: warm.text, maxTokens: Math.min(16, genTokens), temperature: 0 });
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
        const result = await flare.generate({ prompt: prompt.text, maxTokens: genTokens, temperature: 0,
          onToken: () => arrivals.push(performance.now()) });
        const itl = arrivals.slice(1).map((t, i) => t - arrivals[i]);
        runs.push({ ...result.timings, stopReason: result.stopReason, itlMs: itl });
      }
      const result = {
        test, promptTokens: prompt.tokens, genTokens,
        runs: runs.map(({ itlMs, ...rest }) => rest),
        ttftMs: summary(runs.map(r => r.ttftMs)),
        prefillTokS: summary(runs.map(r => r.prefillTokensPerSecond)),
        decodeTokS: summary(runs.map(r => r.decodeTokensPerSecond)),
        itlMs: summary(runs.flatMap(r => r.itlMs)),
        shortRuns: runs.filter(r => r.decodeTokens < genTokens).length,
      };
      // For a throughput metric "p90" is the slow tail: the 10th percentile rate.
      result.prefillTokS.p90 = percentile(runs.map(r => r.prefillTokensPerSecond), 10);
      result.decodeTokS.p90 = percentile(runs.map(r => r.decodeTokensPerSecond), 10);
      out.tests.push(result);
      log(`${model.name} ${backend} ${test}: ttft ${result.ttftMs.median?.toFixed(0)} ms, ` +
        `prefill ${result.prefillTokS.median?.toFixed(1)} tok/s, decode ${result.decodeTokS.median?.toFixed(1)} tok/s`);
      } catch (error) {
        out.tests.push({ test, error: { code: error?.code, reason: error?.reason, message: String(error?.message ?? error) } });
        log(`${model.name} ${backend} ${test}: ${error?.message ?? error}`);
      }
    }
  } finally { flare.dispose(); }
  return out;
}

window.runBench = async opts => {
  const log = line => { console.log(`bench: ${line}`); document.querySelector('#result').textContent += `\n${line}`; };
  const report = { userAgent: navigator.userAgent, hardwareConcurrency: navigator.hardwareConcurrency,
    crossOriginIsolated: self.crossOriginIsolated, webgpu: await adapterReport(), results: [] };
  for (const backend of opts.backends) {
    for (const model of opts.models) {
      try { report.results.push(await benchOne(model, backend, opts, log)); }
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
