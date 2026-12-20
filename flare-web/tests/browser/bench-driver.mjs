// `node run.mjs <consumer> --bench`: reproducible browser throughput run.
//
// Serves an installed consumer (see README "Browser benchmark") plus local
// GGUF files, drives bench.html in Playwright Chromium with the system WebGPU
// adapter, and writes benchmarks/browser/<date>-<host>.json.
//
// Environment:
//   BENCH_MODELS        comma list of name=gguf[:tokenizer.json]
//                       [smollm2-135m-q8_0=models/smollm2-135m-instruct-q8_0.gguf:models/smollm2-135m-tokenizer.json,
//                        qwen3-0.6b-q8_0=models/Qwen3-0.6B-Q8_0.gguf:models/qwen3-0.6b-tokenizer.json]
//   BENCH_PROMPTS       prompt lengths in tokens [128,512,2048]
//   BENCH_GEN           generated tokens per run [64]
//   BENCH_BACKENDS      cpu,webgpu
//   BENCH_REPS          measured runs per test [3]
//   BENCH_WARMUP        warmup generations per model [1]
//   BENCH_CHUNKED       prompt length for the CPU one-pass vs chunked prefill
//                       comparison (engine section); 0 skips it [0]
//   BENCH_OUT           output JSON path [benchmarks/browser/<date>-<host>.json]
//   BENCH_HOST          host label for the default path [CPU model slug]
//   BENCH_CHANNEL       Playwright Chromium channel [chromium: full Chromium,
//                       new headless]; empty selects the headless shell
//   BENCH_HEADED=1      run a visible browser window (some GPUs are only
//                       exposed to headed Chromium)
//   BENCH_NOTE          free-form note stored with the result
//   BROWSER_PORT        [a free port]
//
// `conditions` in the JSON records load averages and CPU idle share before
// and after the run; a busy machine marks the result provisional (fine for
// A/B ratios, never for a baseline).
//
// Memory: the driver samples the resident set of the browser's whole process
// tree (browser, GPU, renderer and worker processes; the static server is
// excluded) every 100 ms with `ps`. RSS counts pages shared between processes
// once per process and leaves out compressed or swapped pages, so it
// approximates the footprint; see BENCHMARKS.md.
import assert from 'node:assert/strict';
import { spawn, execFile, execFileSync } from 'node:child_process';
import { copyFile, mkdir, rm, symlink, writeFile, access, readFile } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { createServer } from 'node:net';
import { cpus, totalmem, platform, release, arch, loadavg } from 'node:os';
import { basename, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const here = dirname(fileURLToPath(import.meta.url));
const repo = resolve(here, '../../..');
const env = process.env;
const list = (value, fallback) => (value ?? fallback).split(',').map(s => s.trim()).filter(Boolean);
const slug = s => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
/** CPU idle share (%) from `top` (macOS) or /proc/stat (Linux), else null. */
const cpuIdle = () => {
  try {
    const out = execFileSync('top', ['-l', '2', '-s', '1', '-n', '0'], { encoding: 'utf8' });
    const line = out.split('\n').filter(l => l.startsWith('CPU usage')).pop();
    const m = line && line.match(/([\d.]+)% idle/);
    if (m) return Number(m[1]);
  } catch {}
  try {
    const read = () => execFileSync('head', ['-1', '/proc/stat'], { encoding: 'utf8' }).trim().split(/\s+/).slice(1).map(Number);
    const a = read(); execFileSync('sleep', ['1']); const b = read();
    const total = b.reduce((x, y) => x + y, 0) - a.reduce((x, y) => x + y, 0);
    return 100 * ((b[3] + b[4]) - (a[3] + a[4])) / Math.max(1, total);
  } catch { return null; }
};
const git = args => { try { return execFileSync('git', args, { cwd: repo, encoding: 'utf8' }).trim(); } catch { return ''; } };

// Resident bytes of every descendant of `root` except the `exclude` subtree.
// Asynchronous: a synchronous `ps` every 100 ms would stall the event loop.
const psTable = () => new Promise(done => execFile('ps', ['-A', '-o', 'pid=,ppid=,rss='], (error, stdout) => done(error ? null : stdout)));
async function treeRss(root, exclude) {
  const table = await psTable();
  if (!table) return null;
  const rows = table.trim().split('\n').map(line => line.trim().split(/\s+/).map(Number));
  const children = new Map();
  for (const [pid, ppid] of rows) children.set(ppid, [...(children.get(ppid) ?? []), pid]);
  const rss = new Map(rows.map(([pid, , kb]) => [pid, kb * 1024]));
  let total = 0;
  for (const stack = [...(children.get(root) ?? [])]; stack.length;) {
    const pid = stack.pop();
    if (pid === exclude) continue;
    total += rss.get(pid) ?? 0;
    stack.push(...(children.get(pid) ?? []));
  }
  return total;
}
function rssSampler(exclude) {
  let idle = null, peak = 0, pending = null;
  const tick = () => pending ??= treeRss(process.pid, exclude).then(v => { if (v) peak = Math.max(peak, v); pending = null; return v; });
  const timer = setInterval(tick, 100);
  return {
    start: async () => { await pending; idle = await tick(); peak = idle ?? 0; },
    end: async () => { await pending; await tick(); return { idleBytes: idle, peakBytes: peak, peakOverIdleBytes: idle === null ? null : peak - idle }; },
    stop: () => clearInterval(timer),
  };
}

const freePort = () => new Promise((ok, fail) => {
  const probe = createServer().once('error', fail).listen(0, '127.0.0.1', () => {
    const { port } = probe.address();
    probe.close(() => ok(port));
  });
});

export async function runBench(argv) {
  const consumer = resolve(argv.find(a => !a.startsWith('--')) || '/tmp/flare-consumer');
  const port = Number(env.BROWSER_PORT) || await freePort();
  const models = list(env.BENCH_MODELS,
    'smollm2-135m-q8_0=models/smollm2-135m-instruct-q8_0.gguf:models/smollm2-135m-tokenizer.json,' +
    'qwen3-0.6b-q8_0=models/Qwen3-0.6B-Q8_0.gguf:models/qwen3-0.6b-tokenizer.json').map(spec => {
    const [name, paths] = spec.split('=');
    const [gguf, tokenizer] = paths.split(':');
    return { name, gguf: resolve(repo, gguf), tokenizer: tokenizer && resolve(repo, tokenizer) };
  });
  const opts = {
    promptLengths: list(env.BENCH_PROMPTS, '128,512,2048').map(Number),
    genTokens: Number(env.BENCH_GEN || 64),
    backends: list(env.BENCH_BACKENDS, 'cpu,webgpu'),
    reps: Number(env.BENCH_REPS || 3),
    warmup: Number(env.BENCH_WARMUP || 1),
    chunkedPrompt: Number(env.BENCH_CHUNKED || 0),
  };

  // Stage the bench page and models into the consumer. Models are symlinked
  // (python's static server follows links), so nothing large is copied.
  for (const name of ['bench.html', 'bench.mjs', 'bench-engine-worker.mjs']) await copyFile(resolve(here, name), resolve(consumer, name));
  await access(resolve(consumer, 'node_modules/@sauravpanda/flare/dist/index.js'));
  const staged = resolve(consumer, 'bench-models');
  await rm(staged, { recursive: true, force: true });
  await mkdir(staged, { recursive: true });
  const pageModels = [];
  for (const m of models) {
    await access(m.gguf);
    await symlink(m.gguf, resolve(staged, basename(m.gguf)));
    const entry = { name: m.name, file: basename(m.gguf), url: `/bench-models/${basename(m.gguf)}` };
    if (m.tokenizer) {
      await access(m.tokenizer);
      await symlink(m.tokenizer, resolve(staged, basename(m.tokenizer)));
      entry.tokenizerUrl = `/bench-models/${basename(m.tokenizer)}`;
      entry.tokenizerSha256 = createHash('sha256').update(await readFile(m.tokenizer)).digest('hex');
    }
    pageModels.push(entry);
  }

  const cpu = cpus()[0]?.model ?? 'unknown';
  const date = new Date().toISOString().slice(0, 10);
  const out = resolve(repo, env.BENCH_OUT || `benchmarks/browser/${date}-${env.BENCH_HOST || slug(cpu)}.json`);
  const report = {
    schema: 1, tool: 'flare-browser-bench', date,
    commit: git(['rev-parse', '--short', 'HEAD']), dirty: git(['status', '--porcelain', '--untracked-files=no']) !== '',
    hardware: { cpu, logicalCpus: cpus().length, memoryGiB: Math.round(totalmem() / 2 ** 30), os: platform(), osVersion: release(), arch: arch() },
    node: process.version, options: opts,
  };
  const start = { load: loadavg(), idle: cpuIdle() };

  const server = spawn('python3', [resolve(here, 'serve.py'), consumer, models[0].gguf, '--port', String(port), '--isolate']);
  const logs = [];
  server.stdout.on('data', d => logs.push(String(d)));
  server.stderr.on('data', d => logs.push(String(d)));
  let browser;
  const rss = rssSampler(server.pid);
  try {
    const url = `http://127.0.0.1:${port}`;
    for (let attempt = 0; ; attempt++) {
      try { if ((await fetch(`${url}/bench.html`)).ok) break; } catch {}
      assert(server.exitCode === null && attempt < 300, `bench server did not start: ${logs.join('')}`);
      await new Promise(r => setTimeout(r, 100));
    }
    // Full Chromium in new headless mode by default: Playwright's headless
    // shell refuses measureUserAgentSpecificMemory. BENCH_CHANNEL= (empty)
    // selects the headless shell.
    const channel = env.BENCH_CHANNEL ?? 'chromium';
    browser = await chromium.launch({ headless: env.BENCH_HEADED !== '1', ...(channel ? { channel } : {}),
      args: ['--enable-unsafe-webgpu', '--enable-gpu', '--ignore-gpu-blocklist'] });
    report.browser = `Chromium ${browser.version()}${channel ? ` (${channel})` : ' (headless shell)'}`;
    const page = await (await browser.newContext()).newPage();
    await page.exposeFunction('benchMemory', phase => phase === 'start' ? rss.start() : rss.end());
    // WASM memory of the newest SDK worker; it only grows, so this is its peak.
    await page.exposeFunction('benchWasmHeap', async () => {
      const worker = page.workers().filter(w => w.url().endsWith('/dist/worker.js')).at(-1);
      return worker?.evaluate(async () => {
        const module = await import(new URL('../pkg/flare_web.js', self.location.href).href);
        return (await module.default()).memory.buffer.byteLength;
      }).catch(() => null) ?? null;
    });
    page.on('console', m => { const t = m.text(); if (t.startsWith('bench:')) console.error(t); });
    page.on('pageerror', e => console.error(`pageerror: ${e}`));
    await page.goto(`${url}/bench.html`);
    await page.waitForFunction(() => window.benchReady === true);
    const result = await page.evaluate(o => window.runBench(o), { ...opts, models: pageModels });
    Object.assign(report, result);
    if (opts.backends.includes('webgpu') && !result.webgpu?.adapter) {
      console.error('warning: no WebGPU adapter in this browser; webgpu rows are errors (try BENCH_HEADED=1)');
    }
  } finally {
    rss.stop();
    await browser?.close();
    server.kill();
  }
  const end = { load: loadavg(), idle: cpuIdle() };
  const busy = [start, end].some(c => c.load[0] > cpus().length * 0.25 || (c.idle !== null && c.idle < 80));
  report.conditions = {
    loadAvgStart: start.load, loadAvgEnd: end.load, cpuIdlePctStart: start.idle, cpuIdlePctEnd: end.idle,
    provisional: busy,
    caveat: busy ? 'Recorded on a busy machine: absolute tok/s are depressed and noisy. Use only for A/B ratios; do not use as a baseline.' : null,
    note: env.BENCH_NOTE ?? null,
  };
  if (busy) console.error('warning: machine was busy; result marked provisional');
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, JSON.stringify(report, null, 2) + '\n');
  console.error(`wrote ${out}`);
  return report.results?.every(r => !r.error) ? 0 : 1;
}
