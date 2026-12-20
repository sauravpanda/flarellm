// Drive the app in a fresh Chromium profile and record load/inference timings,
// Stop/Retry/budget behaviour, offline reload and every network request.
// Optionally runs the evaluation set too.
//
//   npm run serve &            # in another terminal
//   node scripts/measure.mjs [--backend cpu|webgpu] [--model <id>] [--evals | --evals-only [--set dev]] [--headed] [--base http://127.0.0.1:8531/]
//
// --model picks a pinned model from src/config.js (default: the app default).
// --evals-only skips the app measurements; --set dev runs the prompt-tuning cases.
//
// Needs Playwright. It uses the repository's pinned copy in flare-web/node_modules
// (npm ci --prefix flare-web && npx --prefix flare-web playwright install chromium).
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir, cpus, platform, release, arch } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const args = process.argv.slice(2);
const option = (name, fallback) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : fallback; };
const backend = option('--backend', 'cpu');
const base = option('--base', 'http://127.0.0.1:8531/');
const modelId = option('--model', '');
const evalsOnly = args.includes('--evals-only');
const set = option('--set', 'eval');
const query = `backend=${backend}${modelId ? `&model=${encodeURIComponent(modelId)}` : ''}`;
const { MODEL, MODELS } = await import('../src/config.js');
const model = modelId ? MODELS[modelId] : MODEL;
if (!model) throw new Error(`Unknown --model ${modelId}; one of ${Object.keys(MODELS).join(', ')}`);
const tag = `${model.id}-${backend}`;
const root = fileURLToPath(new URL('..', import.meta.url));

async function importPlaywright() {
  try { return await import('playwright'); }
  catch { return import(new URL('../../../flare-web/node_modules/playwright/index.mjs', import.meta.url).href); }
}
const { chromium } = await importPlaywright();
const cases = Object.fromEntries((await readFile(join(root, 'evals/cases.jsonl'), 'utf8'))
  .split('\n').filter(Boolean).map(l => JSON.parse(l)).map(c => [c.id, c]));

const profile = await mkdtemp(join(tmpdir(), 'flare-text-assistant-'));
const context = await chromium.launchPersistentContext(profile, {
  channel: 'chromium', headless: !args.includes('--headed'),
  args: backend === 'webgpu' ? ['--enable-unsafe-webgpu'] : [],
  permissions: ['clipboard-read', 'clipboard-write'],
});
const requests = [];
context.on('request', r => requests.push({ method: r.method(), url: r.url(), bodyBytes: r.postDataBuffer()?.length ?? 0, phase: currentPhase }));
let currentPhase = 'start';
const page = context.pages()[0] ?? await context.newPage();
const consoleErrors = [];
page.on('console', m => {
  if (m.type() === 'error') consoleErrors.push(m.text());
  if (m.text().startsWith('[eval] ')) console.log(m.text().slice(7));
});
page.on('pageerror', e => console.log('pageerror', e.message));
const report = {
  schema: 1, at: new Date().toISOString(), backend, base,
  environment: { browser: `Chromium ${context.browser()?.version() ?? ''}`.trim(), os: `${platform()} ${release()} ${arch()}`, cpu: cpus()[0]?.model, cores: cpus().length },
  loads: [], runs: [], checks: {},
};

const state = () => page.evaluate(() => ({ loads: window.textAssistant.loads.length, runs: window.textAssistant.runs.length }));
// Function predicates: the page's CSP forbids string evaluation.
const waitOpts = { timeout: 600_000, polling: 100 };
async function waitLoaded(count) { await page.waitForFunction(n => window.textAssistant?.loads.length >= n, count, waitOpts); }
async function waitRuns(count) { await page.waitForFunction(n => window.textAssistant?.runs.length >= n, count, waitOpts); }
async function lastRun() { return page.evaluate(() => window.textAssistant.runs.at(-1)); }
async function lastLoad() { return page.evaluate(() => window.textAssistant.loads.at(-1)); }
async function runTask(id, label = id) {
  const c = cases[id];
  const before = (await state()).runs;
  await page.fill('#input', c.input);
  await page.click(`[data-task="${c.task}"]`);
  await waitRuns(before + 1);
  const run = { label, case: id, ...(await lastRun()), output: await page.textContent('#output') };
  report.runs.push(run);
  console.log(`${label}: ttft ${Math.round(run.ttftMs)} ms, total ${Math.round(run.totalMs)} ms, ${run.outputTokens} tokens, max stall ${run.maxStallMs} ms`);
  return run;
}

try {
  if (!evalsOnly) {
  currentPhase = 'cold-load';
  await page.goto(`${base}?${query}`);
  await page.waitForFunction(() => document.querySelector('#status').textContent.includes('not loaded'));
  await page.click('#load');
  await waitLoaded(1);
  report.loads.push({ label: 'cold (fresh profile, localhost)', ...(await lastLoad()) });
  console.log('cold load', report.loads.at(-1));

  currentPhase = 'inference';
  for (const id of ['sum-01-project-update', 'rw-01-rude-email', 'act-01-full']) await runTask(id);
  for (const id of ['sum-01-project-update', 'rw-01-rude-email', 'act-01-full']) await runTask(id, `${id} (repeat)`);
  await runTask('sum-07-long-fits', 'long input prefill');

  currentPhase = 'controls';
  // Budget: empty and over-long input never reach the model.
  const runsBefore = (await state()).runs;
  await page.click('#clear');
  await page.click('[data-task="summarize"]');
  report.checks.emptyMessage = await page.textContent('#error');
  await page.fill('#input', cases['sum-08-too-long'].input);
  await page.click('[data-task="summarize"]');
  report.checks.tooLongMessage = await page.textContent('#error');
  report.checks.budgetBlockedModel = (await state()).runs === runsBefore;
  // Stop after the first streamed token, then Retry.
  await page.fill('#input', cases['rw-08-long'].input);
  await page.click('[data-task="rewrite"]');
  await page.waitForFunction(() => document.querySelector('#output').textContent.length > 0, undefined, { timeout: 120_000 });
  const stopAt = Date.now();
  await page.click('#stop');
  await waitRuns(runsBefore + 1);
  report.checks.stop = { ...(await lastRun()), settleMs: Date.now() - stopAt, note: await page.textContent('#note') };
  const loadsBeforeRetry = (await state()).loads;
  await page.click('#retry');
  await waitRuns(runsBefore + 2);
  report.checks.retryAfterStop = await lastRun();
  // Stop is cooperative: the retry must reuse the loaded model.
  report.checks.reloadedAfterStop = (await state()).loads !== loadsBeforeRetry;
  report.checks.retryLoadMs = report.checks.retryAfterStop.timings?.loadMs;
  await page.click('#copy');
  report.checks.copyMatchesOutput = (await page.evaluate(() => navigator.clipboard.readText())) === (await page.textContent('#output'));

  currentPhase = 'cached-load';
  const loads = (await state()).loads;
  await page.reload();
  await waitLoaded(1);
  report.loads.push({ label: 'cached (page reload)', ...(await lastLoad()) });
  console.log('cached load', report.loads.at(-1));
  report.checks.serviceWorkerControlled = await page.evaluate(() => Boolean(navigator.serviceWorker.controller));
  await runTask('act-01-full', 'after cached reload');

  currentPhase = 'offline';
  await context.setOffline(true);
  await page.reload();
  await waitLoaded(1);
  report.loads.push({ label: 'offline reload (cached app + model)', ...(await lastLoad()) });
  report.checks.offlineFooter = await page.textContent('#footer');
  report.checks.offlineRun = await runTask('act-01-full', 'offline');
  await context.setOffline(false);
  void loads;
  }

  if (args.includes('--evals') || evalsOnly) {
    currentPhase = 'evals';
    await page.goto(`${base}evals/?${query}&set=${set}`);
    const results = await page.evaluate(() => window.runEvals(), undefined);
    results.environment = report.environment;
    const file = join(root, `evals/results/${set === 'dev' ? 'dev-' : ''}${tag}.json`);
    await writeFile(file, `${JSON.stringify(results, null, 2)}\n`);
    console.log('eval summary', JSON.stringify(results.summary, null, 2), `-> ${file}`);
  }
} finally {
  // Privacy: every request must be a same-origin GET without a body, and no URL may carry input text.
  const origin = new URL(base).origin;
  const markers = ['Riverside', '4471', 'Maria', 'bus lanes', 'support queue'];
  report.requests = {
    total: requests.length,
    nonGet: requests.filter(r => r.method !== 'GET'),
    withBody: requests.filter(r => r.bodyBytes > 0),
    otherOrigins: requests.filter(r => !r.url.startsWith(origin) && !r.url.startsWith('blob:') && !r.url.startsWith('data:')),
    urlsWithInputText: requests.filter(r => markers.some(m => decodeURIComponent(r.url).includes(m))),
    distinctPaths: [...new Set(requests.map(r => new URL(r.url).pathname))].sort(),
    byPhase: requests.reduce((acc, r) => { (acc[r.phase] ??= []).push(`${r.method} ${new URL(r.url).pathname}`); return acc; }, {}),
  };
  report.consoleErrors = consoleErrors;
  const file = join(root, `evals/results/measurements-${tag}${evalsOnly ? '-evals' : ''}.json`);
  await writeFile(file, `${JSON.stringify(report, null, 2)}\n`);
  console.log(`requests: ${requests.length}, non-GET ${report.requests.nonGet.length}, bodies ${report.requests.withBody.length}, other origins ${report.requests.otherOrigins.length} -> ${file}`);
  await context.close();
  await rm(profile, { recursive: true, force: true });
}
