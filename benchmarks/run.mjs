// Release benchmark driver: native CPU, browser WASM CPU and browser WebGPU.
//
//   node benchmarks/run.mjs --consumer /tmp/flare-consumer \
//     --model smollm2-135m=models/SmolLM2-135M-Instruct-Q8_0.gguf,models/tokenizer.json \
//     [--model ...] [--runs 5] [--targets native,browser-cpu,browser-webgpu] \
//     [--prompt 64] [--decode 64] [--long 1536] [--context 2048] [--out result.json]
//
// The consumer is an installed npm tarball (`node .github/scripts/check_wasm_package.mjs DIR`).
// A model with a tokenizer also runs the SDK (cold/cached load, `timings`,
// memory); without one only the tokenizer-free engine timings run. Every run is
// a fresh process (native) or a fresh browser (browser), and the driver samples
// the resident memory of the whole process tree while it runs. See
// benchmarks/README.md for what each number means and its limits.
import assert from 'node:assert/strict';
import { execFile, execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream, statSync } from 'node:fs';
import { copyFile, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import os from 'node:os';
import { extname, resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const argv = process.argv.slice(2);
const option = (name, fallback) => { const i = argv.indexOf(name); return i >= 0 ? argv[i + 1] : fallback; };
const consumer = resolve(option('--consumer', '/tmp/flare-consumer'));
const runs = Number(option('--runs', 5));
const targets = option('--targets', 'native,browser-cpu,browser-webgpu').split(',');
const promptTokens = Number(option('--prompt', 64));
const decode = Number(option('--decode', 64));
const longTokens = Number(option('--long', 1536));
const contextLength = Number(option('--context', 2048));
const nativeBin = resolve(root, option('--native-bin', 'target/release/examples/release_bench'));
const out = option('--out');
const port = Number(option('--port', 8650));
const models = argv.flatMap((arg, i) => arg === '--model' ? [argv[i + 1]] : []).map(spec => {
  const [name, files] = spec.split('=');
  const [gguf, tokenizer] = files.split(',').map(path => resolve(path));
  return { name, gguf, tokenizer };
});
assert(models.length, 'Pass at least one --model name=path.gguf[,tokenizer.json]');

// A fixed English prompt for the SDK path; its token count is reported per model.
const SDK_PROMPT = 'Write a detailed, friendly reply to this note, at least 150 words. The quarterly planning meeting moved to Thursday '
  + 'because the design review ran long. Maria will present the revised launch timeline, Dev will cover the '
  + 'budget changes, and everyone should bring their top three risks for the next release. Please read the '
  + 'draft roadmap before the meeting and add comments directly to the document.';

const sh = (cmd, args) => { try { return execFileSync(cmd, args, { encoding: 'utf8' }).trim(); } catch { return null; } };
const sha256 = path => new Promise((done, fail) => {
  const hash = createHash('sha256');
  createReadStream(path).on('data', d => hash.update(d)).on('end', () => done(hash.digest('hex'))).on('error', fail);
});

function stats(values) {
  const v = values.filter(x => typeof x === 'number' && Number.isFinite(x));
  if (!v.length) return null;
  const mean = v.reduce((a, b) => a + b, 0) / v.length;
  const sd = v.length > 1 ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1)) : 0;
  const sorted = [...v].sort((a, b) => a - b);
  const median = sorted.length % 2 ? sorted[(sorted.length - 1) / 2] : (sorted[sorted.length / 2 - 1] + sorted[sorted.length / 2]) / 2;
  const round = x => Math.round(x * 100) / 100;
  return { n: v.length, mean: round(mean), median: round(median), sd: round(sd), cvPct: mean ? round(sd / mean * 100) : null,
    min: round(sorted[0]), max: round(sorted.at(-1)) };
}
const pick = (items, path) => items.map(item => path.split('.').reduce((o, k) => o?.[k], item));
const summarize = (items, paths) => Object.fromEntries(paths.map(path => [path, stats(pick(items, path))]));

// Resident memory of a process and all its descendants, in bytes. RSS counts
// shared pages once per process and excludes compressed/swapped pages, so it is
// an approximation of the real footprint, not an exact figure.
// Asynchronous: a synchronous `ps` every 100 ms would block the event loop
// that also serves the model files, and slow the download it measures.
const psTable = () => new Promise(done => execFile('ps', ['-A', '-o', 'pid=,ppid=,rss='], (error, stdout) => done(error ? null : stdout)));
async function treeRss(rootPid) {
  const table = await psTable();
  if (!table) return null;
  const rows = table.trim().split('\n').map(line => line.trim().split(/\s+/).map(Number));
  const children = new Map();
  for (const [pid, ppid] of rows) children.set(ppid, [...(children.get(ppid) ?? []), pid]);
  const rss = new Map(rows.map(([pid, , kb]) => [pid, kb * 1024]));
  let total = 0;
  for (const stack = [rootPid]; stack.length;) {
    const pid = stack.pop();
    total += rss.get(pid) ?? 0;
    stack.push(...(children.get(pid) ?? []));
  }
  return total;
}
function sampler(pid) {
  let peak = 0, last = 0, pending = null, stopped = false;
  const tick = () => pending ??= treeRss(pid).then(v => { if (v) { last = v; peak = Math.max(peak, v); } pending = null; });
  tick();
  const timer = setInterval(tick, 100);
  return {
    now: async () => { await pending; await tick(); return last; },
    stop: async () => { if (!stopped) { stopped = true; clearInterval(timer); await pending; await tick(); } return peak; },
  };
}

async function native(model) {
  const results = [];
  const timeArgs = process.platform === 'darwin' ? ['-l'] : ['-v'];
  for (let i = 0; i < runs; i++) {
    const load = os.loadavg()[0];
    const child = spawn('/usr/bin/time', [...timeArgs, nativeBin, '--model', model.gguf, '--context', String(contextLength),
      '--prompt', String(promptTokens), '--decode', String(decode), '--long', String(longTokens)]);
    let stdout = '', stderr = '';
    child.stdout.on('data', d => { stdout += d; });
    child.stderr.on('data', d => { stderr += d; });
    const code = await new Promise(done => child.on('exit', done));
    assert.equal(code, 0, `release_bench failed: ${stderr}`);
    const result = JSON.parse(stdout.trim().split('\n').at(-1));
    // macOS: bytes; Linux GNU time: kilobytes.
    const mac = stderr.match(/(\d+)\s+maximum resident set size/);
    const gnu = stderr.match(/Maximum resident set size \(kbytes\): (\d+)/);
    result.peakRssBytes = mac ? Number(mac[1]) : gnu ? Number(gnu[1]) * 1024 : null;
    const footprint = stderr.match(/(\d+)\s+peak memory footprint/);
    if (footprint) result.peakFootprintBytes = Number(footprint[1]);
    result.loadAvg = [load, os.loadavg()[0]];
    results.push(result);
    console.error(`native ${model.name} #${i + 1}: ttft ${result.ttft_ms} ms, decode ${result.decode_tok_s} tok/s, rss ${(result.peakRssBytes / 2 ** 20).toFixed(0)} MiB`);
  }
  return { runs: results, summary: summarize(results, ['load_ms', 'ttft_ms', 'prefill_tok_s', 'decode_tok_s', 'peakRssBytes',
    'peakFootprintBytes', 'long.single_prefill_ms', 'long.chunked_prefill_ms', 'long.chunked_overhead_pct']) };
}

// Static server for the consumer plus /models/<file>. COOP/COEP make the page
// cross-origin isolated so measureUserAgentSpecificMemory is available.
function serve() {
  const files = new Map(models.flatMap(m => [[`/models/${m.name}.gguf`, m.gguf], ...(m.tokenizer ? [[`/models/${m.name}.json`, m.tokenizer]] : [])]));
  const types = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
  const server = createServer((request, response) => {
    const path = decodeURIComponent(new URL(request.url, 'http://x').pathname);
    const file = files.get(path) ?? resolve(consumer, '.' + path);
    if (!file.startsWith(consumer) && !files.has(path)) { response.writeHead(403).end(); return; }
    let stat;
    try { stat = statSync(file); } catch { response.writeHead(404).end(); return; }
    // Range and ETag like an ordinary static host, so the SDK's header
    // preflight and resumable download take their normal paths.
    const etag = `"${stat.size}-${stat.mtimeMs}"`;
    const headers = { 'Content-Type': types[extname(file)] ?? 'application/octet-stream', 'Accept-Ranges': 'bytes', ETag: etag,
      'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp', 'Cache-Control': 'no-store' };
    const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? '');
    const ifRange = request.headers['if-range'];
    let start = 0, end = stat.size - 1, status = 200;
    if (range && (!ifRange || ifRange === etag)) {
      start = Number(range[1]); end = range[2] ? Math.min(Number(range[2]), end) : end; status = 206;
      if (start > end) { response.writeHead(416, { 'Content-Range': `bytes */${stat.size}` }).end(); return; }
      headers['Content-Range'] = `bytes ${start}-${end}/${stat.size}`;
    }
    headers['Content-Length'] = end - start + 1;
    response.writeHead(status, headers);
    const began = performance.now();
    const stream = createReadStream(file, { start, end });
    stream.pipe(response);
    if (process.env.BENCH_LOG_REQUESTS) response.on('close', () => console.error(`  ${request.method} ${path} ${status} ${start}-${end} ${(performance.now() - began).toFixed(0)} ms`));
    response.on('close', () => stream.destroy());
  });
  return new Promise(done => server.listen(port, '127.0.0.1', () => done(server)));
}

let chromium;
async function withBrowser(gpu, body) {
  // Full Chromium in new headless mode: the headless shell has no system
  // WebGPU adapter on macOS. The same binary serves CPU and WebGPU runs. A
  // fresh persistent profile per run gives an empty cache (a cold load) and a
  // disk-based storage quota; incognito-style contexts size their quota from
  // free memory and can refuse a large model.
  const profile = await mkdtemp(resolve(os.tmpdir(), 'flare-bench-'));
  const context = await chromium.launchPersistentContext(profile, { headless: true, channel: 'chromium',
    args: gpu ? ['--enable-unsafe-webgpu'] : [] });
  // The browser's main process carries the profile path on its command line.
  const pid = Number(sh('pgrep', ['-f', '-o', `user-data-dir=${profile}`]));
  assert(pid > 0, 'Could not find the browser process');
  const memory = sampler(pid);
  try {
    const page = context.pages()[0] ?? await context.newPage();
    await page.goto(`http://127.0.0.1:${port}/bench.html`);
    await page.waitForFunction(() => window.benchReady);
    const idle = await memory.now();
    const load = os.loadavg()[0];
    const result = await body(page);
    const peak = await memory.stop();
    const version = await page.evaluate(() => navigator.userAgentData?.getHighEntropyValues(['fullVersionList'])
      .then(v => v.fullVersionList.find(b => b.brand === 'Chromium')?.version)).catch(() => null);
    return { ...result, browser: version, rss: { idleBytes: idle, peakBytes: peak, peakOverIdleBytes: peak - idle },
      loadAvg: [load, os.loadavg()[0]] };
  } finally { await memory.stop(); await context.close(); await rm(profile, { recursive: true, force: true }); }
}

const sdkWorker = page => page.workers().find(worker => worker.url().endsWith('/dist/worker.js'));
async function sdkRun(model, backend) {
  return withBrowser(backend === 'webgpu', async page => {
    const args = { modelUrl: `/models/${model.name}.gguf`, tokenizerUrl: `/models/${model.name}.json`, backend, contextLength,
      prompt: SDK_PROMPT, maxTokens: decode };
    const cold = await page.evaluate(a => window.sdk.cold(a), args);
    const generation = await page.evaluate(a => window.sdk.generate(a), args);
    // WASM memory only grows, so its size after generation is the heap's high-water mark.
    const wasmHeapBytes = await sdkWorker(page)?.evaluate(async () => {
      const module = await import(new URL('../pkg/flare_web.js', self.location.href).href);
      return (await module.default()).memory.buffer.byteLength;
    }).catch(() => null);
    const uaMemory = await page.evaluate(() => window.sdk.memory());
    const cached = await page.evaluate(a => window.sdk.cached(a), args);
    await page.evaluate(() => window.sdk.dispose());
    return { cold, generation, wasmHeapBytes, uaMemoryBytes: uaMemory?.bytes ?? null, uaMemory, cached };
  });
}
async function engineRun(model) {
  return withBrowser(false, page => page.evaluate(a => window.engineBench(a),
    { modelUrl: `/models/${model.name}.gguf`, contextLength, promptTokens, decode, longTokens }));
}

async function browserTarget(model, backend) {
  const result = {};
  if (model.tokenizer) {
    if (backend === 'webgpu' && /qwen3/i.test(model.name)) {
      result.sdk = { skipped: 'Qwen3 WebGPU execution is unsupported (Q/K normalization); the SDK refuses backend webgpu' };
    } else {
      const items = [];
      for (let i = 0; i < runs; i++) {
        items.push(await sdkRun(model, backend));
        const r = items.at(-1);
        console.error(`browser-${backend} sdk ${model.name} #${i + 1}: cold ${r.cold.ms.toFixed(0)} ms, cached ${r.cached.ms.toFixed(0)} ms, ttft ${r.generation.ttftMs?.toFixed(0)} ms, decode ${r.generation.decodeTokensPerSecond?.toFixed(1)} tok/s, peak ${(r.rss.peakBytes / 2 ** 20).toFixed(0)} MiB`);
      }
      result.sdk = { runs: items, summary: summarize(items, ['cold.ms', 'cached.ms', 'generation.promptTokens', 'generation.ttftMs',
        'generation.prefillTokensPerSecond', 'generation.decodeTokensPerSecond', 'cached.generation.ttftMs',
        'cached.generation.decodeTokensPerSecond', 'wasmHeapBytes', 'uaMemoryBytes', 'rss.peakBytes', 'rss.peakOverIdleBytes']) };
    }
  }
  if (backend === 'cpu') {
    const items = [];
    for (let i = 0; i < runs; i++) {
      items.push(await engineRun(model));
      const r = items.at(-1);
      console.error(`browser-cpu engine ${model.name} #${i + 1}: ttft ${r.ttftMs.toFixed(0)} ms, decode ${r.decodeTokensPerSecond.toFixed(1)} tok/s, long ${r.long ? r.long.chunkedOverheadPct.toFixed(1) + '%' : '-'}`);
    }
    result.engine = { runs: items, summary: summarize(items, ['loadMs', 'ttftMs', 'prefillTokensPerSecond', 'decodeTokensPerSecond',
      'long.singleTtftMs', 'long.chunkedTtftMs', 'long.chunkedOverheadPct', 'rss.peakBytes']) };
  }
  return result;
}

const report = {
  date: new Date().toISOString(),
  host: { cpu: sh('sysctl', ['-n', 'machdep.cpu.brand_string']) ?? os.cpus()[0]?.model, cores: os.cpus().length,
    memoryBytes: os.totalmem(), os: `${os.type()} ${os.release()}`, macos: sh('sw_vers', ['-productVersion']) },
  runtime: { node: process.version, commit: sh('git', ['-C', root, 'rev-parse', '--short', 'HEAD']),
    dirty: Boolean(sh('git', ['-C', root, 'status', '--porcelain'])), rustc: sh('rustc', ['--version']) },
  settings: { runs, promptTokens, decode, longTokens, contextLength, sdkPrompt: SDK_PROMPT, sdkMaxTokens: decode },
  models: {}, results: {},
};
for (const model of models) {
  report.models[model.name] = { file: model.gguf.split('/').at(-1), bytes: statSync(model.gguf).size, sha256: await sha256(model.gguf),
    tokenizerSha256: model.tokenizer ? await sha256(model.tokenizer) : null };
}
let server;
try {
  if (targets.some(t => t.startsWith('browser'))) {
    ({ chromium } = await import(resolve(root, 'flare-web/node_modules/playwright/index.mjs')));
    for (const name of ['bench.html', 'bench.mjs', 'engine-worker.mjs']) await copyFile(resolve(here, 'browser', name), resolve(consumer, name));
    const manifest = await readFile(resolve(consumer, 'node_modules/@sauravpanda/flare/pkg/flare_web_manifest.js'), 'utf8');
    report.runtime.wasmSha256 = manifest.match(/"sha256":"([0-9a-f]+)"/)?.[1];
    report.runtime.sdkVersion = JSON.parse(await readFile(resolve(consumer, 'node_modules/@sauravpanda/flare/package.json'), 'utf8')).version;
    server = await serve();
  }
  for (const model of models) {
    const result = report.results[model.name] = {};
    if (targets.includes('native')) result.native = await native(model);
    if (targets.includes('browser-cpu')) result.browserCpu = await browserTarget(model, 'cpu');
    if (targets.includes('browser-webgpu')) result.browserWebgpu = await browserTarget(model, 'webgpu');
  }
  report.maxLoadAvg = Math.max(...JSON.stringify(report.results).match(/"loadAvg":\[[^\]]*\]/g)?.flatMap(s => JSON.parse(s.slice(10))) ?? [0]);
} finally { server?.close(); }
const text = JSON.stringify(report, null, 2);
if (out) await writeFile(resolve(out), text + '\n');
else console.log(text);
