// Follow docs/quick-start.md in an empty folder: run its commands, save its page
// and use it in Chromium.
//   node quick-start.mjs CONSUMER       packs this checkout (after a build) and
//                                       serves a small fixture for the model
//   node quick-start.mjs --published    installs from npm and downloads the
//                                       real model (145 MB)
import assert from 'node:assert/strict';
import { execFileSync, spawn } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const published = process.argv[2] === '--published', consumer = !published && resolve(process.argv[2]);
const packageRoot = fileURLToPath(new URL('../../', import.meta.url));
const guide = await readFile(new URL('../../../docs/quick-start.md', import.meta.url), 'utf8');
const blocks = [...guide.matchAll(/^```(\w+)\n([\s\S]*?)^```$/gm)].map(([, language, text]) => ({ language, text }));
assert.deepEqual(blocks.map(block => block.language), ['bash', 'html', 'bash'], 'install, page, server');
const [install, page, serve] = blocks.map(block => block.text);

/** The fixture's reduced tokenizer with a name for every other Qwen3 token: the
 * untrained fixture model may generate any of them. */
const fixtureTokenizer = async () => {
  const tokenizer = JSON.parse(await readFile(join(consumer, 'decision/tokenizer-reduced.json'), 'utf8'));
  const used = new Set([...Object.values(tokenizer.model.vocab), ...tokenizer.added_tokens.map(token => token.id)]);
  for (let id = 0; id < 151_936; id++) if (!used.has(id)) tokenizer.model.vocab[`t${id}`] = id;
  return JSON.stringify(tokenizer);
};

const temporary = await mkdtemp(join(tmpdir(), 'flare-quick-start-'));
let server, browser;
try {
  let commands = install;
  if (!published) {
    const [packed] = JSON.parse(execFileSync('npm', ['pack', '--json', '--ignore-scripts', '--pack-destination', temporary],
      { cwd: packageRoot, encoding: 'utf8' }));
    commands = install.replace('npm install @sauravpanda/flare\n', `npm install "${join(temporary, packed.filename)}"\n`);
    assert.notEqual(commands, install);
  }
  execFileSync('bash', ['-euc', commands], { cwd: temporary, stdio: 'inherit' });
  const folder = join(temporary, 'flare-hello');
  await writeFile(join(folder, 'index.html'), page);

  // The documented command, on a free port.
  const port = await new Promise(done => {
    const probe = createServer().listen(0, '127.0.0.1', () => { const { port } = probe.address(); probe.close(() => done(port)); });
  });
  const command = serve.trim().replace(/ 8000$/, ` ${port}`);
  assert.notEqual(command, serve.trim());
  const [program, ...args] = command.split(' ');
  server = spawn(program, args, { cwd: folder, stdio: 'ignore' });
  const url = `http://localhost:${port}/`;
  for (let attempt = 0; !await fetch(url).then(r => r.ok, () => false); attempt++) {
    assert(attempt < 100 && server.exitCode === null, 'the documented server did not start');
    await new Promise(done => setTimeout(done, 100));
  }

  const tokenizer = published ? undefined : await fixtureTokenizer();
  browser = await chromium.launch();
  const context = await browser.newContext();
  const remote = new Set();
  await context.route(target => target.origin !== new URL(url).origin, async route => {
    const target = new URL(route.request().url());
    remote.add(target.pathname);
    if (published) return route.continue();
    const headers = { 'access-control-allow-origin': '*' };
    if (target.pathname.endsWith('.gguf')) await route.fulfill({ path: join(consumer, 'decision-fixture.gguf'), headers });
    else await route.fulfill({ body: tokenizer, headers });
  });
  const tab = await context.newPage(), errors = [];
  tab.on('pageerror', error => errors.push(error.message));
  const settled = () => tab.waitForFunction(() => /^(Ready|Error)/.test(document.querySelector('#status').textContent), null, { timeout: 300_000 });
  await tab.goto(url);
  await settled();
  assert.equal(await tab.textContent('#status'), 'Ready');
  assert.equal(remote.size, 2, 'the model and its tokenizer');
  await tab.click('#send');
  await tab.waitForFunction(() => document.querySelector('#output').textContent.length > 0
    || document.querySelector('#status').textContent.startsWith('Error'), null, { timeout: 120_000 });
  await settled();
  assert.equal(await tab.textContent('#status'), 'Ready');
  const answer = await tab.textContent('#output');
  if (published) assert.match(answer, /Paris/);

  // The second visit uses the cached model.
  remote.clear();
  await tab.reload();
  await settled();
  assert.equal(await tab.textContent('#status'), 'Ready');
  assert.deepEqual([...remote], [], 'a second visit downloads nothing');
  assert.deepEqual(errors, []);
  console.log(`ok   the quick start works from ${published ? 'npm' : 'this checkout'}; answer: ${JSON.stringify(answer.slice(0, 200))}`);
} finally {
  await browser?.close();
  server?.kill();
  await rm(temporary, { recursive: true, force: true });
}
