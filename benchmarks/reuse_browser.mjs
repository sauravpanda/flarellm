// Follow-up messages with and without context reuse, in Chromium through the SDK.
//
//   node benchmarks/reuse_browser.mjs CONSUMER MODEL.gguf tokenizer.json OUT.json [cpu,webgpu] [rounds]
//
// CONSUMER is a folder with @sauravpanda/flare installed (for example from
// .github/scripts/check_wasm_package.mjs). As in reuse_ttft.mjs, each round asks
// one new question after a fixed chat, with reuse and without, in alternating
// order. Before every reuse sample the engine has last seen the same chat with a
// different question. Times are the SDK's `timings`, measured in the worker.
import { createReadStream } from 'node:fs';
import { readFile, stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { cpus, loadavg } from 'node:os';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const [consumerArg, modelPath, tokenizerPath, outPath, backendsArg, roundsArg] = process.argv.slice(2);
if (!outPath) throw new Error('usage: reuse_browser.mjs CONSUMER MODEL TOKENIZER OUT [backends] [rounds]');
const here = dirname(fileURLToPath(import.meta.url)), consumer = resolve(consumerArg);
const { chromium } = createRequire(resolve(here, '../flare-web/tests/browser/run.mjs'))('playwright');
const packageDir = resolve(consumer, 'node_modules/@sauravpanda/flare');
const { version } = JSON.parse(await readFile(resolve(packageDir, 'package.json')));
const files = { '/model.gguf': resolve(modelPath), '/tokenizer.json': resolve(tokenizerPath), '/chat.mjs': resolve(here, 'reuse_chat.mjs') };
const types = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
const server = createServer(async (request, response) => {
  const path = new URL(request.url, 'http://localhost').pathname;
  if (path === '/') { response.setHeader('content-type', 'text/html'); response.end('<!doctype html><title>reuse</title>'); return; }
  const file = files[path] ?? (path.startsWith('/sdk/') ? resolve(packageDir, path.slice(5)) : undefined);
  const info = file && (file.startsWith(packageDir + sep) || files[path]) ? await stat(file).catch(() => undefined) : undefined;
  if (!info?.isFile()) { response.statusCode = 404; response.end(); return; }
  response.setHeader('content-type', types[extname(file)] ?? 'application/octet-stream');
  response.setHeader('content-length', info.size);
  createReadStream(file).pipe(response);
});
await new Promise(done => server.listen(0, '127.0.0.1', done));

const measure = async ({ backend, rounds }) => {
  const { Flare } = await import('/sdk/dist/index.js');
  const { TURNS, question } = await import('/chat.mjs');
  const flare = await Flare.init({ backend, tokenizerUrl: '/tokenizer.json', contextLength: 1024 });
  await flare.loadModel('/model.gguf');
  const run = async (turns, ask, reuseContext) => {
    const messages = TURNS.slice(0, turns).flatMap(([user, assistant]) =>
      [{ role: 'user', content: user }, { role: 'assistant', content: assistant }]);
    const { timings, tokenIds } = await flare.chat({ messages: [...messages, { role: 'user', content: ask }],
      maxTokens: 8, temperature: 0, reuseContext });
    return { ttft_ms: timings.ttftMs, prompt_tokens: timings.promptTokens, reused: timings.reusedTokens, tokens: tokenIds };
  };
  const cases = [];
  for (const turns of [1, 2, 4]) {
    const samples = [];
    for (let i = -1; i < rounds; i++) { // round -1 warms up and is dropped
      const sample = {};
      const withReuse = async () => { await run(turns, question(i + 9), true); sample.reuse = await run(turns, question(i + 1), true); };
      const without = async () => { sample.full = await run(turns, question(i + 1), false); };
      if (i % 2) { await withReuse(); await without(); } else { await without(); await withReuse(); }
      if (i >= 0) samples.push({ round: i + 1, first: i % 2 ? 'reuse' : 'full', ...sample });
    }
    cases.push({ history_turns: turns, rounds: samples });
  }
  flare.dispose();
  return cases;
};

const loadStart = loadavg(), results = {};
const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-gpu', '--ignore-gpu-blocklist'] });
try {
  for (const backend of (backendsArg ?? 'cpu,webgpu').split(',')) {
    const page = await (await browser.newContext()).newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    results[backend] = await page.evaluate(measure, { backend, rounds: Number(roundsArg ?? 10) });
    await page.context().close();
    for (const { history_turns: turns, rounds } of results[backend]) {
      console.log(backend, turns, rounds[0].full.prompt_tokens, `reused ${rounds[0].reuse.reused}`,
        rounds.map(r => (r.full.ttft_ms / r.reuse.ttft_ms).toFixed(1)).join(' '),
        `same tokens ${rounds.filter(r => String(r.full.tokens) === String(r.reuse.tokens)).length}/${rounds.length}`);
    }
  }
  await writeFile(outPath, JSON.stringify({
    schema: 1, tool: 'reuse_browser', package: `@sauravpanda/flare@${version}`, date: new Date().toISOString().slice(0, 10),
    model: modelPath.split('/').pop(), browser: `Chromium ${browser.version()}`, cpu: cpus()[0].model,
    load_avg_start: loadStart, load_avg_end: loadavg(), generated_tokens: 8, results,
  }, null, 1) + '\n');
} finally { await browser.close(); server.close(); }
