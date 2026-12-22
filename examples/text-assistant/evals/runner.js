// Runs every case in cases.jsonl through the same prompts, budget check and SDK
// calls as the app, then applies the automatic checks. Results stay in the page
// until you download them; nothing is uploaded.
import { Flare } from '@sauravpanda/flare';
import initWasm, { FlareTokenizer } from '@sauravpanda/flare/wasm';
import { MODEL, BUDGET, SAMPLING, DEFAULT_BACKEND } from '../src/config.js';
import { PROMPT_VERSION, buildMessages, checkBudget, outputText, requestOptions, samplingFor } from '../src/tasks.js';
import { scoreCase, summarise } from './scoring.js';

const log = document.getElementById('log');
const write = line => { log.textContent += `${line}\n`; console.info(`[eval] ${line}`); };
const params = new URLSearchParams(location.search);
const backend = params.get('backend') || DEFAULT_BACKEND;

// ?set=dev uses the separate prompt-tuning cases, so the evaluation set stays held out.
async function loadCases(set = params.get('set') || 'eval') {
  const text = await (await fetch(set === 'dev' ? './dev-cases.jsonl' : './cases.jsonl')).text();
  return text.split('\n').filter(Boolean).map(line => JSON.parse(line));
}

window.runEvals = async ({ only, set } = {}) => {
  const cases = (await loadCases(set)).filter(c => !only || only.includes(c.id));
  await initWasm();
  const counter = FlareTokenizer.from_json(await (await fetch(new URL(MODEL.tokenizer.path, new URL('../', location.href)))).text());
  const countTokens = s => counter.encode(s).length;
  const start = performance.now();
  const flare = await Flare.init({
    backend, cache: true, contextLength: BUDGET.contextTokens, tokenizerUrl: new URL(MODEL.tokenizer.path, new URL('../', location.href)).href,
  });
  await flare.loadModel(new URL(MODEL.gguf.path, new URL('../', location.href)).href);
  const loadMs = performance.now() - start;
  write(`loaded ${MODEL.name} (${backend}) in ${Math.round(loadMs)} ms`);
  const records = [];
  try {
    for (const c of cases) {
      const record = { id: c.id, task: c.task };
      const check = checkBudget({ task: c.task, text: c.input, countTokens, budget: BUDGET });
      record.inputTokens = check.inputTokens; record.promptTokens = check.promptTokens; record.maxTokens = check.maxTokens;
      if (!check.ok) {
        record.refusal = check.reason; record.message = check.message;
      } else {
        const t0 = performance.now();
        let first;
        try {
          const result = await flare.chat({
            messages: buildMessages(c.task, c.input), maxTokens: check.maxTokens, ...samplingFor(c.task, SAMPLING), ...requestOptions(c.task),
            onToken: () => { first ??= performance.now(); },
          });
          const t1 = performance.now();
          Object.assign(record, {
            output: outputText(c.task, result), rawOutput: result.text, outputTokens: result.tokenIds.length, stopReason: result.stopReason,
            ...(result.jsonComplete === undefined ? {} : { jsonComplete: result.jsonComplete }),
            decodeTokPerS: result.tokenIds.length > 1 ? Number(((result.tokenIds.length - 1) / ((t1 - first) / 1000)).toFixed(2)) : null,
            ttftMs: Math.round(first - t0), totalMs: Math.round(t1 - t0), timings: result.timings,
          });
        } catch (error) { record.error = `${error.code || 'ERROR'}: ${error.message}`; }
      }
      record.score = scoreCase(c, record);
      records.push(record);
      write(`${record.score.pass ? 'PASS' : 'FAIL'} ${c.id} ${record.totalMs ? `${record.totalMs} ms` : record.refusal || record.error || ''}`);
    }
  } finally { flare.dispose(); counter.free(); }
  const results = {
    schema: 1, set: params.get('set') || 'eval', promptVersion: PROMPT_VERSION, at: new Date().toISOString(), userAgent: navigator.userAgent,
    model: { id: MODEL.id, name: MODEL.name, gguf: MODEL.gguf, tokenizer: MODEL.tokenizer, license: MODEL.license },
    settings: { backend, budget: BUDGET, sampling: SAMPLING }, loadMs: Math.round(loadMs),
    summary: summarise(records.map(r => ({ task: r.task, score: r.score }))), records,
  };
  window.evalResults = results;
  write(JSON.stringify(results.summary, null, 2));
  document.getElementById('download').disabled = false;
  return results;
};

document.getElementById('run').addEventListener('click', async event => {
  event.target.disabled = true;
  try { await window.runEvals(); } catch (error) { write(`ERROR ${error.code || ''} ${error.message}`); }
  finally { event.target.disabled = false; }
});
document.getElementById('download').addEventListener('click', () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(window.evalResults, null, 2)], { type: 'application/json' }));
  link.download = `text-assistant-eval-${backend}.json`;
  link.click();
});
