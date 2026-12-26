// The released Granite 4.2 3B Q4_K_M in Chromium: answers against llama.cpp, then
// CPU against WebGPU speed.
//
//   node benchmarks/granite_browser.mjs CONSUMER MODEL.gguf OUT.json [rounds]
//
// CONSUMER is a folder with @sauravpanda/flare installed (for example from
// .github/scripts/check_wasm_package.mjs). Both backends stay loaded in their own
// page (about 2.8 GB of WASM memory each) and take turns, so each round compares
// them under the same load. A round is a 128-token prompt and 12 generated tokens.
import { createReadStream } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { cpus, loadavg } from 'node:os';
import { basename, dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const [consumerArg, modelPath, outPath, roundsArg] = process.argv.slice(2);
if (!outPath) throw new Error('usage: granite_browser.mjs CONSUMER MODEL OUT [rounds]');
const here = dirname(fileURLToPath(import.meta.url)), rounds = Number(roundsArg ?? 10);
const { chromium } = createRequire(resolve(here, '../flare-web/tests/browser/run.mjs'))('playwright');
const packageDir = resolve(consumerArg, 'node_modules/@sauravpanda/flare');
const { version } = JSON.parse(await readFile(resolve(packageDir, 'package.json')));
const { cases } = JSON.parse(await readFile(resolve(here, '../flare-loader/tests/fixtures/granite/real-q4km.json')));
const { size } = await stat(modelPath);
const types = { '.js': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer(async (request, response) => {
  const path = new URL(request.url, 'http://localhost').pathname;
  if (path === '/') { response.setHeader('content-type', 'text/html'); response.end('<!doctype html><title>granite</title>'); return; }
  const file = path === '/model.gguf' ? modelPath : path.startsWith('/sdk/') ? resolve(packageDir, path.slice(5)) : undefined;
  const info = file && (file === modelPath || file.startsWith(packageDir + sep)) ? await stat(file).catch(() => undefined) : undefined;
  if (!info?.isFile()) { response.statusCode = 404; response.end(); return; }
  response.setHeader('content-type', types[extname(file)] ?? 'application/octet-stream');
  const range = /^bytes=(\d+)-(\d+)$/.exec(request.headers.range ?? '');
  const [start, end] = range ? [Number(range[1]), Math.min(Number(range[2]), info.size - 1)] : [0, info.size - 1];
  if (range) { response.statusCode = 206; response.setHeader('content-range', `bytes ${start}-${end}/${info.size}`); }
  response.setHeader('content-length', end - start + 1);
  createReadStream(file, { start, end }).pipe(response);
});
await new Promise(done => server.listen(0, '127.0.0.1', done));

/** Load the model, leaving `window.engine` ready. */
const load = async ({ gpu, size }) => {
  const sdk = await import('/sdk/pkg/flare_web.js'), wasm = await sdk.default(), started = performance.now();
  window.gpuErrors = [];
  if (gpu) {
    const requestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (descriptor) {
      const device = await requestDevice.call(this, descriptor);
      device.addEventListener('uncapturederror', ({ error }) => window.gpuErrors.push(error.message));
      return device;
    };
  }
  const range = async (start, length) => new Uint8Array(await (await fetch('/model.gguf',
    { headers: { Range: `bytes=${start}-${start + length - 1}` } })).arrayBuffer());
  const loader = sdk.FlareEngine.begin_load_with_context(await range(0, Math.min(size, 24 << 20)), 512);
  for (let i = 0; i < loader.total_tensors; i++)
    loader.load_tensor(i, await range(Number(loader.tensor_byte_offset(i)), Number(loader.tensor_byte_length(i))));
  window.engine = loader.finalize();
  if (gpu && !await window.engine.init_gpu()) throw new Error('Granite must run on WebGPU');
  window.start = async (ids, tokens) => {
    window.engine.reset();
    window.engine.begin_stream_chunked(new Uint32Array(ids), tokens, 0, 1, 0, 1, 0);
    while (!await window.engine.prefill_step_async(64)) { /* next chunk */ }
  };
  return { load_ms: performance.now() - started, wasm_bytes: wasm.memory.buffer.byteLength };
};

/** Follow the reference until the first different token. Every log-probability the
 * reference puts above -3 (5%) is compared. */
const check = async cases => {
  const results = [];
  for (const { promptIds, steps } of cases) {
    await window.start(promptIds, steps.length);
    let matched = 0, max_error = 0, different = null;
    for (const [step, { token, top }] of steps.entries()) {
      const actual = await window.engine.next_token_async(), logits = window.engine.last_logits;
      const max = logits.reduce((a, b) => Math.max(a, b), -Infinity);
      const norm = max + Math.log(logits.reduce((sum, value) => sum + Math.exp(value - max), 0));
      for (const [id, expected] of top)
        if (expected > -3) max_error = Math.max(max_error, Math.abs(logits[id] - norm - expected));
      if (logits[token] !== max) { different = { step, token: actual, expected: token, reference_gap: top[0][1] - top[1][1] }; break; }
      matched++;
    }
    results.push({ steps: steps.length, matched, max_error, different });
  }
  return results;
};

const sample = async ids => {
  const started = performance.now();
  await window.start(ids, 12);
  const tokens = [await window.engine.next_token_async()], first = performance.now();
  while (tokens.length < 12) tokens.push(await window.engine.next_token_async());
  if (tokens.includes(undefined)) throw new Error('generation stopped early');
  return { ttft_ms: first - started, decode_tokens_per_second: 11e3 / (performance.now() - first), tokens };
};

const browser = await chromium.launch({ channel: 'chromium',
  args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-features=Vulkan,WebGPU'] });
try {
  const load_avg_start = loadavg(), pages = {}, results = {};
  // Real text: a question, its reference answer, and another question.
  const ids = cases.slice(3).flatMap(({ promptIds, steps }) => [...promptIds, ...steps.map(step => step.token)]).slice(0, 128);
  for (const backend of ['cpu', 'webgpu']) {
    const page = pages[backend] = await browser.newPage();
    page.setDefaultTimeout(0);
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    results[backend] = { load: await page.evaluate(load, { gpu: backend === 'webgpu', size }), reference: await page.evaluate(check, cases) };
    await page.evaluate(sample, ids); // warm-up, dropped
    console.log(backend, JSON.stringify(results[backend]));
  }
  const samples = [];
  for (let round = 1; round <= rounds; round++) {
    const entry = { round };
    for (const backend of round % 2 ? ['cpu', 'webgpu'] : ['webgpu', 'cpu']) entry[backend] = await pages[backend].evaluate(sample, ids);
    samples.push(entry);
    console.log(round, ...['cpu', 'webgpu'].map(b => `${b} ${entry[b].ttft_ms.toFixed(0)} ms ${entry[b].decode_tokens_per_second.toFixed(1)} tok/s`));
  }
  for (const backend of Object.keys(pages)) results[backend].gpu_errors = await pages[backend].evaluate(() => window.gpuErrors);
  await writeFile(outPath, JSON.stringify({ schema: 1, tool: 'granite_browser', package: `@sauravpanda/flare@${version}`,
    date: new Date().toISOString().slice(0, 10), model: basename(modelPath), browser: `Chromium ${browser.version()}`,
    cpu: cpus()[0].model, load_avg_start, load_avg_end: loadavg(), prompt_tokens: ids.length, generated_tokens: 12,
    results, rounds: samples }) + '\n');
} finally { await browser.close(); server.close(); }
