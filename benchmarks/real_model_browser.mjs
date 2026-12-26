// A released model in Chromium: its answers against llama.cpp, then its speed.
//
//   node benchmarks/real_model_browser.mjs CONSUMER LLAMA_SERVER MODEL.gguf OUT.json \
//     [--tokenizer tokenizer.json] [--backends cpu,webgpu] [--rounds 10] [--context 1024] \
//     [--llama-gpu-layers 0] [--baseline CONSUMER]
//
// CONSUMER is a folder with @sauravpanda/flare installed (for example from
// .github/scripts/check_wasm_package.mjs). Flare renders and tokenizes the chat
// prompts, llama-server answers the same token IDs (on the CPU, unless --llama-gpu-layers is
// given), and each backend then follows those answers. For the speed test every backend stays loaded in its own page
// and they take turns, so each round compares them under the same load.
// --baseline adds an older package, on the first backend, as another participant.
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { createReadStream } from 'node:fs';
import { mkdtemp, readFile, rm, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { cpus, loadavg, tmpdir } from 'node:os';
import { basename, dirname, extname, join, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const { values: options, positionals } = parseArgs({ allowPositionals: true, options: {
  tokenizer: { type: 'string' }, backends: { type: 'string', default: 'cpu,webgpu' },
  rounds: { type: 'string', default: '10' }, context: { type: 'string', default: '1024' },
  'llama-gpu-layers': { type: 'string', default: '0' }, baseline: { type: 'string' } } });
const [consumerArg, llamaServer, modelPath, outPath] = positionals;
if (!outPath) throw new Error('usage: real_model_browser.mjs CONSUMER LLAMA_SERVER MODEL OUT [options]');
const backends = options.backends.split(','), rounds = Number(options.rounds), context = Number(options.context);
const here = dirname(fileURLToPath(import.meta.url));
const { chromium } = createRequire(resolve(here, '../flare-web/tests/browser/run.mjs'))('playwright');
const installed = consumer => resolve(consumer, 'node_modules/@sauravpanda/flare');
const packages = { sdk: installed(consumerArg), ...(options.baseline && { baseline: installed(options.baseline) }) };
const packageDir = packages.sdk, first = backends[0];
if (options.baseline) backends.push('baseline');
const { version } = JSON.parse(await readFile(resolve(packageDir, 'package.json')));

const passage = 'The harbour town had two lighthouses. The older one, built of grey stone in 1821, stood on the northern cliff and burned oil until 1904. '
  + 'The newer one, a white iron tower, was raised on the breakwater in 1931 after three fishing boats were lost in a single winter. '
  + 'For forty years a keeper named Agnes Moreau looked after both. Every evening she walked the two miles between them, whatever the weather, '
  + 'and wrote the hour, the wind and the passing ships in a green notebook. When the lamps were made automatic in 1971 she gave the notebooks, '
  + 'sixty-two of them, to the town library. A student later used them to show that storms from the west had become more frequent. ';
const chats = [
  [{ role: 'user', content: 'What is the capital of France?' }],
  [{ role: 'system', content: 'You are a concise assistant.' }, { role: 'user', content: 'What is 2 + 2?' }],
  [{ role: 'user', content: 'Explain why the sky is blue in three sentences.' }],
  [{ role: 'user', content: 'Write a Python function that returns the n-th Fibonacci number.' }],
  [{ role: 'user', content: 'Translate to French, German and Japanese: "Good morning, how are you? 😊"' }],
  [{ role: 'user', content: `${passage}\n\nHow many notebooks did the keeper give to the library, and what did a student learn from them?` }],
];

// Runs in a dedicated worker, as in the SDK: reading a stored file needs one.
const workerSource = `
import init, { FlareEngine, FlareTokenizer } from '/PACKAGE/pkg/flare_web.js';
let engine, tokenizer, wasm; const gpuErrors = [];
const start = async (ids, tokens) => {
  engine.reset();
  engine.begin_stream_chunked(new Uint32Array(ids), tokens, 0, 1, 0, 1, 0);
  while (!await engine.prefill_step_async(64)) { /* next chunk */ }
};
const calls = {
  async load({ gpu, hasTokenizer, size, context }) {
    wasm = await init();
    const started = performance.now();
    if (gpu) {
      const requestDevice = GPUAdapter.prototype.requestDevice;
      GPUAdapter.prototype.requestDevice = async function (descriptor) {
        const device = await requestDevice.call(this, descriptor);
        device.addEventListener('uncapturederror', ({ error }) => gpuErrors.push(error.message));
        return device;
      };
    }
    const range = async (from, length) => new Uint8Array(await (await fetch('/model.gguf',
      { headers: { Range: \`bytes=\${from}-\${from + length - 1}\` } })).arrayBuffer());
    const loader = FlareEngine.begin_load_with_context(await range(0, Math.min(size, 32 << 20)), context);
    const inFile = loader.file_backed_tensor;
    for (let i = 0; i < loader.total_tensors; i++)
      if (i !== inFile) loader.load_tensor(i, await range(Number(loader.tensor_byte_offset(i)), Number(loader.tensor_byte_length(i))));
    if (inFile === undefined) engine = loader.finalize();
    else {
      // This model keeps reading its file, which the SDK stores in OPFS.
      const handle = await (await navigator.storage.getDirectory()).getFileHandle('model.gguf', { create: true });
      await (await fetch('/model.gguf')).body.pipeTo(await handle.createWritable());
      const file = await handle.getFile(), reader = new FileReaderSync();
      engine = loader.finalize_with_file((from, length) => new Uint8Array(reader.readAsArrayBuffer(file.slice(from, from + length))));
    }
    if (hasTokenizer) tokenizer = FlareTokenizer.from_json(await (await fetch('/tokenizer.json')).text());
    if (gpu && !await engine.init_gpu()) throw new Error('The model must run on WebGPU');
    return { load_ms: performance.now() - started, wasm_bytes: wasm.memory.buffer.byteLength };
  },
  prompts: chats => chats.map(chat => {
    const prompt = engine.apply_chat_messages(JSON.stringify(chat));
    let ids = [...(tokenizer ? tokenizer.encode(prompt) : engine.encode_text(prompt))];
    if (engine.add_bos_token && engine.bos_token_id !== undefined && ids[0] !== engine.bos_token_id) ids = [engine.bos_token_id, ...ids];
    return { prompt, ids };
  }),
  // Follow the reference until the first different token. Every log-probability that
  // the reference puts above -3 (5%) is compared.
  async check(cases) {
    const results = [];
    for (const { ids, steps } of cases) {
      await start(ids, steps.length);
      let matched = 0, max_error = 0, different = null;
      for (const [step, { token, top }] of steps.entries()) {
        const actual = await engine.next_token_async(), logits = engine.last_logits;
        const max = logits.reduce((a, b) => Math.max(a, b), -Infinity);
        const norm = max + Math.log(logits.reduce((sum, value) => sum + Math.exp(value - max), 0));
        for (const [id, expected] of top) if (expected > -3) max_error = Math.max(max_error, Math.abs(logits[id] - norm - expected));
        if (logits[token] !== max) { different = { step, token: actual ?? null, expected: token, reference_gap: top.length ? top[0][1] - top[1][1] : null }; break; }
        matched++;
      }
      results.push({ steps: steps.length, matched, max_error, different });
    }
    return results;
  },
  async sample(ids) {
    const started = performance.now();
    await start(ids, 12);
    const tokens = [await engine.next_token_async()], first = performance.now();
    while (tokens.length < 12) tokens.push(await engine.next_token_async());
    if (tokens.includes(undefined)) throw new Error('generation stopped early');
    return { ttft_ms: first - started, decode_tokens_per_second: 11e3 / (performance.now() - first), tokens };
  },
  end: () => ({ gpu_errors: gpuErrors, wasm_bytes_end: wasm.memory.buffer.byteLength }),
};
self.onmessage = async ({ data: [call, argument] }) => {
  try { self.postMessage({ value: await calls[call](argument) }); }
  catch (error) { self.postMessage({ error: String(error?.stack ?? error) }); }
};
self.postMessage('ready');
`;

const files = { '/model.gguf': resolve(modelPath), ...(options.tokenizer && { '/tokenizer.json': resolve(options.tokenizer) }) };
const types = { '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
const server = createServer(async (request, response) => {
  const path = new URL(request.url, 'http://localhost').pathname;
  if (path === '/') { response.setHeader('content-type', 'text/html'); response.end('<!doctype html><title>real model</title>'); return; }
  const [, name, ...rest] = path.split('/'), root = packages[name];
  if (root && rest[0] === 'worker.js') { response.setHeader('content-type', 'text/javascript'); response.end(workerSource.replace('PACKAGE', name)); return; }
  const file = files[path] ?? (root ? resolve(root, ...rest) : undefined);
  const info = file && (files[path] || file.startsWith(root + sep)) ? await stat(file).catch(() => undefined) : undefined;
  if (!info?.isFile()) { response.statusCode = 404; response.end(); return; }
  response.setHeader('content-type', types[extname(file)] ?? 'application/octet-stream');
  const range = /^bytes=(\d+)-(\d+)$/.exec(request.headers.range ?? '');
  const [start, end] = range ? [Number(range[1]), Math.min(Number(range[2]), info.size - 1)] : [0, info.size - 1];
  if (range) { response.statusCode = 206; response.setHeader('content-range', `bytes ${start}-${end}/${info.size}`); }
  response.setHeader('content-length', end - start + 1);
  createReadStream(file, { start, end }).pipe(response);
});
await new Promise(done => server.listen(0, '127.0.0.1', done));

/** Greedy answers of llama-server on the CPU, with the ten likeliest tokens of each step. */
async function references(cases) {
  const port = 18431, url = `http://127.0.0.1:${port}`;
  const child = spawn(llamaServer, ['-m', modelPath, '-ngl', options['llama-gpu-layers'], '-t', '4', '-c', String(context), '-np', '1',
    '--host', '127.0.0.1', '--port', String(port), '--no-warmup'], { stdio: ['ignore', 'ignore', 'pipe'] });
  let log = '', exited = false;
  child.stderr.on('data', data => { log = (log + data).slice(-3000); });
  child.on('exit', () => { exited = true; });
  try {
    for (let i = 0; !(await fetch(`${url}/health`).then(r => r.ok, () => false)); i++) {
      if (exited || i > 240) throw new Error(`llama-server did not start: ${log}`);
      await new Promise(done => setTimeout(done, 500));
    }
    const results = [];
    for (const { ids } of cases) {
      const response = await fetch(`${url}/completion`, { method: 'POST', body: JSON.stringify(
        // A GGUF can carry sampling defaults, such as LFM3's repetition penalty.
        { prompt: ids, n_predict: 64, samplers: ['top_k'], top_k: 1, temperature: 0, repeat_penalty: 1, presence_penalty: 0, frequency_penalty: 0, n_probs: 10, return_tokens: true, cache_prompt: false }) });
      if (!response.ok) throw new Error(await response.text());
      const { content, stop_type, tokens, completion_probabilities: scores } = await response.json();
      // The server leaves out the scores of tokens that end inside a character.
      const steps = tokens.map(token => ({ token, top: scores[0]?.id === token
        ? scores.shift().top_logprobs.map(({ id, logprob }) => [id, Number(logprob.toFixed(5))]) : [] }));
      if (scores.length) throw new Error('scores do not follow the tokens');
      if (steps.some(({ token, top }) => top.length && top[0][0] !== token)) throw new Error('the reference is not greedy');
      results.push({ text: content, stop: stop_type, steps });
    }
    return results;
  } finally { child.kill(); }
}

const digest = createHash('sha256');
for await (const chunk of createReadStream(modelPath)) digest.update(chunk);
const { size } = await stat(modelPath);
// One browser for each backend: a hidden tab gets little processor time. They use
// normal profiles, because a private one would keep stored files in memory.
const profiles = await mkdtemp(join(tmpdir(), 'flare-real-model-')), browsers = {};
try {
  const load_avg_start = loadavg(), pages = {}, results = {};
  const call = (backend, name, argument) => pages[backend].evaluate(message => new Promise((done, fail) => {
    window.worker.onmessage = ({ data }) => data.error ? fail(new Error(data.error)) : done(data.value);
    window.worker.onerror = event => fail(new Error(event.message || 'worker failed'));
    window.worker.postMessage(message);
  }), [name, argument]);
  let cases, ids;
  for (const backend of backends) {
    const browser = browsers[backend] = await chromium.launchPersistentContext(join(profiles, backend), { channel: 'chromium',
      args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-features=Vulkan,WebGPU'] });
    const page = pages[backend] = browser.pages()[0] ?? await browser.newPage();
    page.setDefaultTimeout(0);
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    await page.evaluate(name => new Promise((done, fail) => {
      window.worker = new Worker(`/${name}/worker.js`, { type: 'module' });
      window.worker.onmessage = done;
      window.worker.onerror = event => fail(new Error(event.message || 'worker failed'));
    }), backend === 'baseline' ? 'baseline' : 'sdk');
    const gpu = (backend === 'baseline' ? first : backend) === 'webgpu';
    results[backend] = { load: await call(backend, 'load', { gpu, hasTokenizer: !!options.tokenizer, size, context }) };
    if (!cases) {
      const prompts = await call(backend, 'prompts', chats), answers = await references(prompts);
      cases = prompts.map((prompt, i) => ({ messages: chats[i], ...prompt, ...answers[i] }));
      for (const { ids, stop, text } of cases) console.log(`${ids.length} tokens, ${stop}: ${JSON.stringify(text)}`);
      ids = cases.slice(2).flatMap(({ ids, steps }) => [...ids, ...steps.map(step => step.token)]).slice(0, 128);
    }
    results[backend].reference = await call(backend, 'check', cases);
    console.log(backend, JSON.stringify(results[backend]));
  }
  const samples = [];
  if (rounds) for (const backend of backends) await call(backend, 'sample', ids); // warm-up, dropped
  for (let round = 1; round <= rounds; round++) {
    const entry = { round };
    for (const backend of round % 2 ? backends : [...backends].reverse()) entry[backend] = await call(backend, 'sample', ids);
    samples.push(entry);
    console.log(round, ...backends.map(b => `${b} ${entry[b].ttft_ms.toFixed(0)} ms ${entry[b].decode_tokens_per_second.toFixed(1)} tok/s`));
  }
  for (const backend of backends) Object.assign(results[backend], await call(backend, 'end'));
  await writeFile(outPath, JSON.stringify({ schema: 1, tool: 'real_model_browser', package: `@sauravpanda/flare@${version}`,
    date: new Date().toISOString().slice(0, 10), model: basename(modelPath), model_sha256: digest.digest('hex'),
    browser: `Chromium ${browsers[backends[0]].browser()?.version() ?? 'unknown'}`, cpu: cpus()[0].model, load_avg_start, load_avg_end: loadavg(), context,
    prompt_tokens: ids.length, generated_tokens: 12,
    reference_device: options['llama-gpu-layers'] === '0' ? 'CPU' : 'GPU', results, rounds: samples, reference: cases }) + '\n');
} finally {
  await Promise.all(Object.values(browsers).map(browser => browser.close()));
  await rm(profiles, { recursive: true, force: true });
  server.close();
  server.closeAllConnections();
}
