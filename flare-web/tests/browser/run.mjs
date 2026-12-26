// Portable CI driver. Local interactive testing can call runCI via Chrome CDP.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, mkdtemp, readFile, writeFile, copyFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, firefox, webkit } from 'playwright';

const here = dirname(fileURLToPath(import.meta.url));
// Throughput benchmark mode (see bench-driver.mjs); skips the CI checks below.
if (process.argv.includes('--bench')) {
  const { runBench } = await import('./bench-driver.mjs');
  process.exit(await runBench(process.argv.slice(2)));
}
const consumer = resolve(process.argv[2] || '/tmp/flare-consumer');
const output = resolve(process.env.BROWSER_ARTIFACTS || 'browser-artifacts');
const systemGpu = process.argv.includes('--gpu-system');
const gpu = systemGpu || process.argv.includes('--gpu');
// --browser=chromium (default) | firefox | webkit. Firefox and WebKit run the
// CPU path only; GPU flags are Chromium-specific.
const browserName = process.argv.find(arg => arg.startsWith('--browser='))?.slice(10) || 'chromium';
const engines = { chromium, firefox, webkit };
if (!engines[browserName]) throw new Error(`Unknown --browser=${browserName}`);
if (gpu && browserName !== 'chromium') throw new Error('--gpu/--gpu-system are Chromium-only');
// Optional local full-source check; ordinary CI needs only the committed subset.
const originalTokenizer = process.env.ORIGINAL_TOKENIZER_JSON;
const realModel = process.env.REFERENCE_MODEL_GGUF;
const realReference = process.env.REFERENCE_LOGITS_JSON;
const qwen = process.env.REFERENCE_ARCHITECTURE === 'qwen3';
const port = Number(process.env.BROWSER_PORT || 8520);
await mkdir(output, { recursive: true });
let browser, server, context, page, profile;
const logs = [];
const pageErrors = [];
const report = { passed: false, node: process.version, platform: process.platform, browserName,
  gpuRequested: gpu, adapterDisabled: process.argv.includes('--disable-adapter'), backend: gpu ? (systemGpu ? 'system WebGPU adapter' : 'SwiftShader software Vulkan (correctness only)') : 'CPU/WASM, GPU disabled' };
try {
  const fixture = JSON.parse(await readFile(resolve(consumer, 'fixture.json'), 'utf8'));
  for (const [name, hash] of Object.entries(fixture.sha256)) {
    assert.equal(createHash('sha256').update(await readFile(resolve(consumer, name))).digest('hex'), hash, `Fixture checksum: ${name}`);
  }
  const reference = JSON.parse(await readFile(resolve(consumer, 'tokenizer-parity/reference.json'), 'utf8'));
  assert.equal(createHash('sha256').update(await readFile(resolve(consumer, 'tokenizer-parity/smollm2-reduced.json'))).digest('hex'), reference.fixtureSha256, 'Tokenizer parity fixture checksum');
  if (originalTokenizer) {
    assert.equal(createHash('sha256').update(await readFile(originalTokenizer)).digest('hex'), qwen ? 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4' : reference.originalSha256, 'Original tokenizer checksum');
    await copyFile(originalTokenizer, resolve(consumer, 'original-tokenizer.json'));
  }
  if (realModel) {
    assert(realReference && originalTokenizer, 'Real reference requires model, logits JSON and original tokenizer');
    await copyFile(realModel, resolve(consumer, 'real.gguf'));
    await copyFile(realReference, resolve(consumer, 'real-reference.json'));
  }
  server = spawn('python3', [resolve(here, 'serve.py'), consumer, resolve(consumer, 'fixture.gguf'), '--ci', '--port', String(port)]);
  server.stdout.on('data', data => logs.push(`server: ${data}`));
  server.stderr.on('data', data => logs.push(`server: ${data}`));
  let serverError;
  server.on('error', error => { serverError = error; });
  const url = `http://127.0.0.1:${port}`;
  for (let attempt = 0; ; attempt++) {
    if (serverError) throw serverError;
    assert(server.exitCode === null, `Server exited: ${server.exitCode}`);
    try { if ((await fetch(`${url}/fixture.json`)).ok) break; } catch {}
    assert(attempt < 100, 'Consumer server did not start');
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  if (browserName === 'webkit') {
    // An ephemeral WebKit context rejects OPFS and does not share Cache
    // Storage between workers, so the cache stages need a real profile.
    profile = await mkdtemp(resolve(tmpdir(), 'flare-webkit-'));
    context = await webkit.launchPersistentContext(profile, { headless: true });
    report.browser = `WebKit (Playwright ${browserName})`;
  } else {
    browser = browserName === 'chromium'
      // The headless shell has no system adapter on macOS; full Chromium's new
      // headless mode does.
      ? await chromium.launch({ headless: true, ...(systemGpu ? { channel: 'chromium' } : {}), args: gpu && !process.argv.includes('--disable-adapter')
        ? (systemGpu ? ['--enable-unsafe-webgpu'] : ['--enable-unsafe-webgpu', '--use-angle=swiftshader', '--enable-features=Vulkan', '--use-vulkan=swiftshader'])
        : ['--disable-gpu', '--disable-features=WebGPU'] })
      // Firefox: keep the CPU job adapter-free, as with Chromium's flags.
      : await firefox.launch({ headless: true, firefoxUserPrefs: { 'dom.webgpu.enabled': false } });
    report.browser = `${browserName} ${browser.version()}`;
    context = await browser.newContext();
  }
  await context.tracing.start({ screenshots: true, snapshots: true, sources: true });
  page = await context.newPage();
  page.on('console', message => logs.push(`console ${message.type()}: ${message.text()}`));
  page.on('pageerror', error => { pageErrors.push(String(error)); logs.push(`pageerror: ${error.stack}`); });
  page.on('requestfailed', request => logs.push(`requestfailed: ${request.url()} ${request.failure()?.errorText}`));
  await page.goto(url);
  await page.waitForFunction(() => typeof window.runCI === 'function');
  // Start from empty origin storage: Playwright's WebKit on macOS keeps OPFS
  // outside the profile directory, so it survives between runs.
  await page.evaluate(async () => {
    const root = await navigator.storage?.getDirectory?.().catch(() => null);
    if (root) for await (const name of root.keys()) await root.removeEntry(name, { recursive: true });
    for (const key of await caches.keys()) await caches.delete(key);
  });
  // The timeout also bounds a stuck worker or WASM request.
  await page.evaluate(options => { window.runCI(options); }, { gpu, originalTokenizer: Boolean(originalTokenizer) && !qwen, browser: browserName });
  await page.waitForFunction(() => window.ciValidation, null, { timeout: gpu && !systemGpu ? 300000 : 180000 });
  report.result = await page.evaluate(() => window.ciValidation);
  assert(report.result.passed, JSON.stringify(report.result.error));
  if (realModel) {
    report.realReference = await page.evaluate(({ gpu, qwen }) => new Promise((resolve, reject) => {
      const worker = new Worker('./rope-reference.mjs', { type: 'module' });
      const timer = setTimeout(() => { worker.terminate(); reject(new Error('Real-model reference timed out')); }, 240000);
      worker.onmessage = ({ data }) => { clearTimeout(timer); worker.terminate(); resolve(data); };
      worker.onerror = event => { clearTimeout(timer); worker.terminate(); reject(new Error(event.message)); };
      worker.postMessage({ gpu, real: true, qwen });
    }), { gpu, qwen });
    assert(report.realReference.passed, JSON.stringify(report.realReference));
  }
  if (process.env.DECISION_EVAL === '1') {
    assert(realModel && qwen, 'Decision evaluation requires pinned Qwen model and tokenizer');
    await page.evaluate(() => {
      import('./decision.mjs').then(m => m.decisionCI(true)).then(
        result => { window.decisionResult = result; },
        error => { window.decisionFailure = String(error); });
    });
    await page.waitForFunction(() => window.decisionLoaded || window.decisionFailure, null, { timeout: 60000 });
    const sdkWorker = page.workers().find(worker => worker.url().endsWith('/dist/worker.js'));
    if (sdkWorker) report.decisionWasmCapacityBytes = await sdkWorker.evaluate(async () => {
      const module = await import(new URL('../pkg/flare_web.js', self.location.href).href);
      // init returns the already-initialized module in this worker.
      return (await module.default()).memory.buffer.byteLength;
    });
    await page.waitForFunction(() => window.decisionResult || window.decisionFailure, null, { timeout: 1800000 });
    const failure = await page.evaluate(() => window.decisionFailure);
    assert(!failure, failure);
    report.decisions = await page.evaluate(() => window.decisionResult);
    await page.goto(`${url}/node_modules/@sauravpanda/flare/demo/routing.html`);
    await page.locator('#model').fill('/real.gguf');
    await page.locator('#tokenizer').fill('/original-tokenizer.json');
    await page.locator('#load').click();
    await page.waitForFunction(() => document.querySelector('#status').textContent.startsWith('Ready'), null, { timeout: 60000 });
    await page.locator('#decide').click();
    await page.waitForSelector('#prediction', { timeout: 120000 });
    report.routingDemo = { prediction: await page.locator('#prediction').textContent(),
      status: await page.locator('#status').textContent(), rows: await page.locator('tbody tr').count() };
    assert.equal(report.routingDemo.rows, 4, 'Routing demo must display all scores');
    await page.screenshot({ path: resolve(output, 'routing-demo.png'), fullPage: true });
    await page.locator('#dispose').click();
  }
  if (browserName === 'chromium') {
    const cdp = await context.newCDPSession(page);
    await cdp.send('Storage.overrideQuotaForOrigin', { origin: new URL(url).origin, quotaSize: 1024 });
    report.fullStorage = await page.evaluate(() => window.runFullStorage());
    await cdp.send('Storage.overrideQuotaForOrigin', { origin: new URL(url).origin });
  }
  // Playwright's WebKit build on macOS cannot host the app-shell service
  // worker: Cache Storage drops writes in a persistent profile and is not
  // shared between workers in an ephemeral one, and an offline reload fails
  // with an internal error. The SDK's own OPFS cache is exercised by the
  // cache-reuse stage above when worker OPFS is usable.
  if (browserName === 'webkit') {
    const opfs = report.result?.modelCacheStore === 'opfs' ? 'OPFS model cache covered by runCI'
      : `OPFS model cache not covered either (${report.result?.modelCacheStore ?? 'unknown'})`;
    report.offline = { skipped: `Playwright WebKit Cache Storage/service-worker limitation; ${opfs}` };
  } else {
    // Fully offline start (#532): warm the SDK caches online, then stop the
    // server and take the browser offline. The page and SDK modules come from
    // an app-shell service worker; WASM, tokenizer and model must come from
    // the SDK's own OPFS cache.
    await page.goto(`${url}/offline.html`);
    await page.waitForFunction(() => typeof window.prepareOffline === 'function');
    report.offlineWarmup = await page.evaluate(() => window.prepareOffline());
    assert(report.offlineWarmup.controlled, 'Offline page is not controlled by its service worker');
    assert(!report.offlineWarmup.wasmInShell, 'The app shell must not hold the WASM for this check');
    const exited = new Promise(resolve => server.once('exit', resolve));
    server.kill();
    await exited;
    await context.setOffline(true);
    const network = [];
    context.on('requestfinished', async request => {
      const response = await request.response().catch(() => null);
      if (!response?.fromServiceWorker()) network.push(request.url());
    });
    await page.reload();
    await page.waitForFunction(() => typeof window.runOffline === 'function');
    report.offline = await page.evaluate(() => window.runOffline());
    report.offline.networkRequests = network;
    assert(report.offline.passed, JSON.stringify(report.offline.error));
    assert.equal(report.offline.online, false, 'Browser context is not offline');
    assert.deepEqual(network, [], 'Requests reached the network while offline');
  }
  if (!gpu) {
    const adapter = await page.evaluate(async () => Boolean(await navigator.gpu?.requestAdapter()));
    // Playwright's WebKit exposes no switch to hide WebGPU; the SDK still runs
    // with backend: 'cpu', so record the adapter instead of failing.
    if (browserName === 'webkit') report.cpuWithoutAdapter = adapter ? 'skipped: WebKit adapter present, CPU backend forced' : 'passed';
    else {
      assert.equal(adapter, false, 'CPU fallback job unexpectedly has a GPU adapter');
      report.cpuWithoutAdapter = 'passed';
    }
  }
  assert.equal(pageErrors.length, 0, `Uncaught page errors: ${pageErrors.join('; ')}`);
  report.passed = true;
} catch (error) {
  report.error = { message: error.message, stack: error.stack };
  process.exitCode = 1;
} finally {
  if (page) await page.screenshot({ path: resolve(output, 'browser.png'), fullPage: true }).catch(error => logs.push(String(error)));
  if (context) await context.tracing.stop({ path: resolve(output, 'trace.zip') }).catch(error => logs.push(String(error)));
  await browser?.close();
  if (!browser) await context?.close().catch(() => {});
  if (profile) await rm(profile, { recursive: true, force: true });
  server?.kill();
  await writeFile(resolve(output, 'result.json'), JSON.stringify(report, null, 2));
  await writeFile(resolve(output, 'browser.log'), logs.join('\n'));
  console.log(JSON.stringify(report, null, 2));
}
