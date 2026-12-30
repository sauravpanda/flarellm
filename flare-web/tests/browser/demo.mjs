// Test the assembled demo site in Chromium, without using the network.
//   node demo.mjs SITE [CONSUMER]     CONSUMER holds fixture.gguf and tokenizer.json
//   DEMO_MODEL_DIR=dir node demo.mjs SITE     also runs the pinned SmolLM2-135M
//   DEMO_GPU_MODEL_DIR=dir node demo.mjs SITE     also runs Qwen3.5, Granite and the device test on this machine's GPU
import assert from 'node:assert/strict';
import { createReadStream, existsSync, mkdtempSync, rmSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { extname, join, normalize, resolve } from 'node:path';
import { chromium } from 'playwright';

const site = resolve(process.argv[2]), consumer = process.argv[3] && resolve(process.argv[3]);
const modelDir = process.env.DEMO_MODEL_DIR, gpuModelDir = process.env.DEMO_GPU_MODEL_DIR;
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
  if (path.startsWith('/gpu/') && gpuModelDir) return send(response, join(gpuModelDir, path.slice(5)));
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
  assert.equal(await cards.count(), 5);
  assert.match(await cards.first().textContent(), /SmolLM2 135M.*145 MB.*Not downloaded/s);
  for (const [size, count] of [['small', 1], ['medium', 1], ['large', 3], ['', 5]]) {
    await page.selectOption('#size', size);
    assert.equal(await cards.count(), count, `size filter ${size || 'all'}`);
  }
  assert.match(await cards.nth(4).textContent(), /Granite 4\.2 3B.*2\.2 GB/s);
  ok('gallery lists five models, smallest first, and filters by size');

  for (const [adapter, text] of [[false, 'No GPU found'], [true, 'Runs on your GPU']]) {
    const other = await browser.newContext();
    await other.addInitScript(found => Object.defineProperty(navigator, 'gpu',
      { value: { requestAdapter: async () => found ? {} : null } }), adapter);
    const view = await other.newPage();
    await view.goto(home);
    const card = view.locator('#gallery li');
    await card.first().waitFor();
    for (const index of [3, 4]) assert((await card.nth(index).textContent()).includes(text), `card ${index}: ${text}`);
    assert(!/GPU/.test(await card.first().textContent()));
    await other.close();
  }
  ok('the GPU models say whether this device has one');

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
    await page.click('#test');
    await status('Device test finished');
    assert.match(await page.inputValue('#result'), /^Flare device test, version 1\n.*\nCPU: failed, [A-Z]+: /s);
    assert(!(await page.locator('#test').isDisabled()));
    ok('a device test that cannot run says why');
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
    await context.grantPermissions(['clipboard-read', 'clipboard-write'], { origin });
    await page.click('#test');
    await status('Device test finished');
    const result = await page.inputValue('#result');
    assert.match(result, /CPU: first word \d+ ms, writing [\d.]+ tokens\/s/);
    await page.click('#copy');
    await page.waitForFunction(() => document.querySelector('#copy').textContent === 'Copied');
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), result);
    assert(await page.locator('#send').isDisabled());
    await page.click('#test');
    await status('run 1');
    await page.click('#cancel');
    await status('Cancelled');
    assert(await page.locator('#report').isHidden());
    assert.equal(downloads, before);
    console.log(result);
    ok('the device test measures the CPU, copies its result and can be cancelled');
    await page.click('#clear');
    await page.waitForFunction(() => document.querySelector('#gallery li').textContent.includes('Not downloaded'));
    ok('a downloaded model is marked, loads without the network and can be deleted');
  }
  if (gpuModelDir) {
    // A profile on disk, because private windows have too little storage.
    const profile = mkdtempSync(join(tmpdir(), 'flare-demo-'));
    const real = await chromium.launchPersistentContext(profile, { channel: 'chromium',
      args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--enable-features=Vulkan,WebGPU'] });
    try {
      await real.route(url => new URL(url).origin !== origin, route => {
        const url = route.request().url(), model = url.match(/granite|qwen|smollm2/i)[0].toLowerCase();
        const file = url.endsWith('.gguf') ? url.split('/').pop() : `${model}-tokenizer.json`;
        return route.fulfill({ status: 302, headers: { location: `${origin}/gpu/${file}`, 'access-control-allow-origin': '*' } });
      });
      const view = await real.newPage();
      view.on('pageerror', error => errors.push(error.message));
      await view.goto(home);
      for (const name of ['Qwen3.5 0.8B', 'Granite 4.2 3B']) {
        const card = view.locator('#gallery li', { hasText: name });
        await card.getByRole('button').click();
        await view.waitForFunction(() => !document.querySelector('#load').disabled, null, { timeout: 180000 });
        assert.equal(await view.textContent('#status'), `${name} is ready on the GPU.`);
        assert.match(await card.textContent(), /Downloaded/);
        const answers = [];
        for (const message of ['What is the capital of France?', 'Name one river there.']) {
          await view.fill('#prompt', message);
          await view.click('#send');
          await view.waitForFunction(() => !document.querySelector('#load').disabled, null, { timeout: 120000 });
          assert.match(await view.textContent('#status'), /Done|length limit/);
          answers.push([await view.locator('#chat p').last().textContent(), await view.textContent('#timings')]);
        }
        assert.match(answers[0][0], /Paris/);
        console.log(name, JSON.stringify(answers));
      }
      ok('Qwen3.5 and Granite answer on the GPU');
      await view.click('#test');
      await view.waitForFunction(() => !document.querySelector('#load').disabled, null, { timeout: 120000 });
      const result = await view.inputValue('#result');
      console.log(result);
      for (const label of ['CPU', 'GPU']) assert.match(result, new RegExp(`^${label}: first word \\d+ ms`, 'm'));
      ok('the device test measures the CPU and the GPU');
    } finally { await real.close(); rmSync(profile, { recursive: true, force: true }); }
  }
  assert.deepEqual(errors, []);
} finally { await browser.close(); server.close(); }
