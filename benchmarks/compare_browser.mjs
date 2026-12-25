// Compare builds or backends in Chromium through the SDK, side by side.
//
//   node benchmarks/compare_browser.mjs MODEL.gguf tokenizer.json OUT.json NAME=CONSUMER:BACKEND ... [rounds]
//
// CONSUMER is a folder with @sauravpanda/flare installed (for example from
// .github/scripts/check_wasm_package.mjs) and BACKEND is cpu or webgpu. Each one
// loads the model once in its own page, so a round takes seconds. In a round each
// gives three 32-token replies to the same new prompts, in reversed order in odd
// rounds. Times are the SDK's `timings`, measured in the worker.
import { createReadStream } from 'node:fs';
import { stat, writeFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { cpus, loadavg } from 'node:os';
import { dirname, extname, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const [modelPath, tokenizerPath, outPath, ...rest] = process.argv.slice(2);
const variants = rest.filter(arg => arg.includes('=')).map(arg => {
  const [, name, consumer, backend] = /^([\w-]+)=(.+):(cpu|webgpu)$/.exec(arg) ?? [];
  if (!name) throw new Error(`expected NAME=CONSUMER:BACKEND, got ${arg}`);
  return { name, backend, directory: resolve(consumer, 'node_modules/@sauravpanda/flare') };
});
const roundCount = Number(rest.find(arg => /^\d+$/.test(arg)) ?? 10);
if (!variants.length) throw new Error('usage: compare_browser.mjs MODEL TOKENIZER OUT NAME=CONSUMER:BACKEND ... [rounds]');

const here = dirname(fileURLToPath(import.meta.url));
const { chromium } = createRequire(resolve(here, '../flare-web/tests/browser/run.mjs'))('playwright');
const types = { '.js': 'text/javascript', '.json': 'application/json', '.wasm': 'application/wasm' };
const locate = path => {
  if (path === '/model.gguf') return resolve(modelPath);
  if (path === '/tokenizer.json') return resolve(tokenizerPath);
  const variant = variants.find(({ name }) => path.startsWith(`/${name}/`));
  const file = variant && resolve(variant.directory, path.slice(variant.name.length + 2));
  return file?.startsWith(variant.directory + sep) ? file : undefined;
};
const server = createServer(async (request, response) => {
  const path = new URL(request.url, 'http://localhost').pathname;
  if (path === '/') { response.setHeader('content-type', 'text/html'); response.end('<!doctype html><title>compare</title>'); return; }
  const file = locate(path), info = file && await stat(file).catch(() => undefined);
  if (!info?.isFile()) { response.statusCode = 404; response.end(); return; }
  response.setHeader('content-type', types[extname(file)] ?? 'application/octet-stream');
  response.setHeader('content-length', info.size);
  createReadStream(file).pipe(response);
});
await new Promise(done => server.listen(0, '127.0.0.1', done));

const load = async ({ name, backend }) => {
  const { Flare } = await import(`/${name}/dist/index.js`);
  globalThis.flare = await Flare.init({ backend, tokenizerUrl: '/tokenizer.json', contextLength: 512 });
  await globalThis.flare.loadModel('/model.gguf');
};
const reply = async message => {
  const { timings, tokenIds } = await globalThis.flare.chat({ message, maxTokens: 32, temperature: 0 });
  return { timings, tokens: tokenIds.join() };
};
const text = 'Explain how a river shapes the land it flows through, from its source in the mountains to the sea. '.repeat(5);

const loadStart = loadavg(), rounds = [], sameReplies = Object.fromEntries(variants.map(({ name }) => [name, 0]));
let promptTokens;
const browser = await chromium.launch({ channel: 'chromium', args: ['--enable-unsafe-webgpu', '--enable-gpu', '--ignore-gpu-blocklist'] });
try {
  for (const variant of variants) {
    variant.page = await browser.newPage();
    await variant.page.goto(`http://127.0.0.1:${server.address().port}/`);
    await variant.page.evaluate(load, { name: variant.name, backend: variant.backend });
    await variant.page.evaluate(reply, `Warm-up. ${text}`);
  }
  for (let round = 0; round < roundCount; round++) {
    const samples = { round }, replies = {};
    for (const { name, page } of round % 2 ? [...variants].reverse() : variants) {
      const sample = { ttft_ms: [], decode_tok_s: [], total_ms: [] };
      replies[name] = [];
      await new Promise(done => setTimeout(done, 300));
      for (let i = 0; i < 3; i++) {
        const { timings, tokens } = await page.evaluate(reply, `${round}${i} ${text}`);
        promptTokens = timings.promptTokens;
        sample.ttft_ms.push(Number(timings.ttftMs.toFixed(1)));
        sample.decode_tok_s.push(Number(timings.decodeTokensPerSecond.toFixed(2)));
        sample.total_ms.push(Number(timings.totalMs.toFixed(1)));
        replies[name].push(tokens);
      }
      samples[name] = sample;
    }
    for (const { name } of variants) sameReplies[name] += replies[name].filter((r, i) => r === replies[variants[0].name][i]).length;
    rounds.push(samples);
  }
  await writeFile(outPath, JSON.stringify({
    schema: 1, tool: 'compare_browser', date: new Date().toISOString().slice(0, 10), model: modelPath.split('/').pop(),
    browser: `Chromium ${browser.version()}`, cpu: cpus()[0].model, load_avg_start: loadStart, load_avg_end: loadavg(),
    prompt_tokens: promptTokens, generated_tokens: 32,
    same_replies_as_first: { ...sameReplies, of: roundCount * 3 }, rounds,
  }, null, 1) + '\n');
  console.log(`${outPath}: same replies as ${variants[0].name}, of ${roundCount * 3}:`, JSON.stringify(sameReplies));
} finally { await browser.close(); server.close(); }
