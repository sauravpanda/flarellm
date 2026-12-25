// Test the assembled demo site in Chromium, without using the network.
//   node demo.mjs SITE [CONSUMER]     CONSUMER holds fixture.gguf and tokenizer.json
//   DEMO_MODEL_DIR=dir node demo.mjs SITE     also runs the pinned SmolLM2-135M
import assert from 'node:assert/strict';
import { createReadStream, existsSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join, normalize, resolve } from 'node:path';
import { chromium } from 'playwright';

const site = resolve(process.argv[2]), consumer = process.argv[3] && resolve(process.argv[3]);
const modelDir = process.env.DEMO_MODEL_DIR;
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json' };
const send = (response, file) => {
  if (!existsSync(file) || !statSync(file).isFile()) { response.writeHead(404); response.end(); return; }
  response.writeHead(200, { 'content-type': TYPES[extname(file)] ?? 'application/octet-stream',
    'content-length': statSync(file).size, 'access-control-allow-origin': '*' });
  createReadStream(file).pipe(response);
};
const server = createServer((request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url, 'http://x').pathname));
  if (path.startsWith('/models/') && consumer) return send(response, join(consumer, path.slice(8)));
  if (path.startsWith('/pinned/') && modelDir) return send(response, join(modelDir, path.slice(8)));
  // Same prefix as GitHub Pages, so an absolute path would fail here too.
  if (path.startsWith('/flarellm/')) return send(response, join(site, path.slice(10) || 'index.html'));
  response.writeHead(404); response.end();
});
await new Promise(done => server.listen(0, '127.0.0.1', done));
const origin = `http://127.0.0.1:${server.address().port}`, home = `${origin}/flarellm/`;
const browser = await chromium.launch();
const ok = name => console.log(`ok   ${name}`);
try {
  const context = await browser.newContext();
  let downloads = 0;
  await context.route(url => new URL(url).origin !== origin, route => {
    const url = route.request().url();
    if (modelDir && url.includes('/SmolLM2-135M-Instruct')) {
      downloads++;
      const file = url.endsWith('.gguf') ? 'SmolLM2-135M-Instruct-Q8_0.gguf' : 'smollm2-135m-instruct-tokenizer.json';
      return route.fulfill({ status: 302, headers: { location: `${origin}/pinned/${file}`, 'access-control-allow-origin': '*' } });
    }
    return route.abort();
  });
  const page = await context.newPage(), errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const status = text => page.waitForFunction(t => document.querySelector('#status').textContent.includes(t), text, { timeout: 120000 });
  await page.goto(home);

  const cards = page.locator('#gallery li');
  await cards.first().waitFor();
  assert.equal(await cards.count(), 3);
  assert.match(await cards.first().textContent(), /SmolLM2 135M.*145 MB.*Not downloaded/s);
  for (const [size, count] of [['small', 1], ['medium', 1], ['large', 1], ['', 3]]) {
    await page.selectOption('#size', size);
    assert.equal(await cards.count(), count, `size filter ${size || 'all'}`);
  }
  ok('gallery lists three models, smallest first, and filters by size');

  for (const path of ['', 'routing.html']) {
    await page.goto(home + path);
    const links = await page.$$eval('a[href]', nodes => nodes.map(node => node.href));
    for (const link of links.filter(link => link.startsWith(origin))) {
      assert.equal((await page.request.get(link)).status(), 200, `broken link ${link} on /${path}`);
    }
  }
  ok('every link inside the site works');

  await page.goto(home);
  await cards.first().getByRole('button').waitFor();
  if (!modelDir) {
    await cards.first().getByRole('button').click();
    await page.waitForFunction(() => /:/.test(document.querySelector('#status').textContent) && !document.querySelector('#load').disabled);
    assert(await page.locator('#send').isDisabled());
    ok('a failed download shows an error and the page recovers');
  }
  if (consumer) {
    await page.locator('summary').click();
    await page.fill('#model', `${origin}/models/fixture.gguf`);
    await page.fill('#tokenizer', `${origin}/models/tokenizer.json`);
    await page.click('#load');
    await status('is ready');
    await page.fill('#prompt', 'Hel');
    await page.click('#send');
    // The fixture's tiny vocabulary cannot spell a chat template, so the request
    // must fail visibly and leave the model usable.
    await status('encode error');
    assert(!(await page.locator('#send').isDisabled()));
    ok('a custom model loads, and a failed request leaves it usable');
  }
  if (modelDir) {
    const run = async message => {
      await page.fill('#prompt', message);
      await page.click('#send');
      await page.waitForFunction(() => /Done|length limit/.test(document.querySelector('#status').textContent), null, { timeout: 120000 });
      return { reply: await page.locator('#chat p').last().textContent(), timings: await page.textContent('#timings') };
    };
    await cards.first().getByRole('button').click();
    await status('is ready');
    const first = await run('What is the capital of France?');
    assert.match(first.reply, /Paris/);
    const second = await run('Name one river there.');
    assert.match(second.timings, /prompt tokens reused/);
    console.log(JSON.stringify({ first, second }, null, 1));
    await page.fill('#prompt', 'Write a long story about a lighthouse.');
    await page.click('#send');
    await page.waitForFunction(() => document.querySelector('#chat p:last-of-type').textContent.length > 20, null, { timeout: 60000 });
    await page.click('#cancel');
    await status('Cancelled');
    assert(!(await page.locator('#send').isDisabled()), 'the model should stay loaded after cancelling');
    ok('the pinned model answers, reuses context and survives a cancel');

    const before = downloads;
    await page.reload();
    await page.waitForFunction(() => /Downloaded/.test(document.querySelector('#gallery li').textContent.replace('Not downloaded', '')));
    await cards.first().getByRole('button').click();
    await status('is ready');
    assert.equal(downloads, before, 'the cached model should not be downloaded again');
    await page.click('#clear');
    await page.waitForFunction(() => document.querySelector('#gallery li').textContent.includes('Not downloaded'));
    ok('a downloaded model is marked, loads without the network and can be deleted');
  }
  assert.deepEqual(errors, []);
} finally { await browser.close(); server.close(); }
