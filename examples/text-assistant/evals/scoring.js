// Automatic checks for evals/cases.jsonl. Runs in the browser runner and in Node (score.mjs).
// These are cheap proxies; RUBRIC.md defines the human scores that decide acceptance.
import { checkActionItems } from '../src/tasks.js';

const norm = s => String(s).toLowerCase().normalize('NFC').replace(/[\s.,;:!?"'()*_`]+/g, ' ').trim();
const has = (haystack, needle) => norm(haystack).includes(norm(needle));
/** Digit groups in the output that never appear in the input (likely invented numbers). */
function unsupportedNumbers(output, input) {
  const source = input.replace(/[\s,]/g, '');
  return [...new Set(output.match(/\d[\d,.]*/g) || [])]
    .map(n => n.replace(/[,.]$/, ''))
    .filter(n => !source.includes(n.replace(/,/g, '')));
}
const sameValue = (actual, expected) =>
  expected === 'MISSING' ? actual === 'MISSING' : actual !== 'MISSING' && (has(actual, expected) || has(expected, actual));

export function scoreCase(testCase, record) {
  const c = testCase.checks;
  if (c.expect_refusal) {
    return { pass: record.refusal === c.expect_refusal, kind: 'refusal', expected: c.expect_refusal, actual: record.refusal ?? 'generated' };
  }
  if (record.refusal || record.error) return { pass: false, kind: 'failed', actual: record.refusal || record.error };
  const output = record.output;
  if (testCase.task === 'actions') {
    const { items, none } = checkActionItems(output, testCase.input);
    if (c.expect_none) {
      return { pass: none || items.length === 0, kind: 'no-actions', predicted: items.length, precision: items.length ? 0 : 1, recall: 1 };
    }
    const expected = c.expected_items;
    const used = new Set();
    const matches = [];
    for (const [ei, e] of expected.entries()) {
      const pi = items.findIndex((p, i) => !used.has(i) && e.keywords.some(k => has(p.task, k)));
      if (pi >= 0) { used.add(pi); matches.push({ expected: ei, predicted: pi }); }
    }
    const owners = matches.filter(m => sameValue(items[m.predicted].owner, expected[m.expected].owner)).length;
    const dues = matches.filter(m => sameValue(items[m.predicted].due, expected[m.expected].due)).length;
    const invented = items.filter(i => i.flags.some(f => f.endsWith('not-in-text'))).length;
    const precision = items.length ? matches.length / items.length : 0;
    const recall = matches.length / expected.length;
    return {
      kind: 'actions', predicted: items.length, expected: expected.length, matched: matches.length,
      precision, recall, ownerAccuracy: matches.length ? owners / matches.length : 0,
      dueAccuracy: matches.length ? dues / matches.length : 0, invented,
      pass: recall === 1 && precision === 1 && owners === matches.length && dues === matches.length && invented === 0,
    };
  }
  const found = c.must_include.filter(f => has(output, f));
  const forbidden = (c.must_not_include || []).filter(f => has(output, f));
  const numbers = unsupportedNumbers(output, testCase.input);
  const factRecall = c.must_include.length ? found.length / c.must_include.length : 1;
  return {
    kind: 'text', factRecall, missing: c.must_include.filter(f => !found.includes(f)), forbidden, unsupportedNumbers: numbers,
    empty: !output.trim(), truncated: record.stopReason === 'length',
    pass: factRecall === 1 && forbidden.length === 0 && numbers.length === 0 && Boolean(output.trim()),
  };
}

export function summarise(scored) {
  const byTask = {};
  for (const { task, score } of scored) {
    const t = byTask[task] ??= { cases: 0, passed: 0, refusalCases: 0 };
    t.cases++; if (score.pass) t.passed++;
    if (score.kind === 'refusal') { t.refusalCases++; continue; }
    if (score.kind === 'text') { (t.factRecall ??= []).push(score.factRecall); (t.unsupportedNumbers ??= []).push(score.unsupportedNumbers.length); }
    if (score.kind === 'actions' || score.kind === 'no-actions') {
      (t.precision ??= []).push(score.precision); (t.recall ??= []).push(score.recall);
      if (score.kind === 'actions') { (t.ownerAccuracy ??= []).push(score.ownerAccuracy); (t.dueAccuracy ??= []).push(score.dueAccuracy); (t.invented ??= []).push(score.invented); }
    }
  }
  const mean = a => a.length ? Number((a.reduce((x, y) => x + y, 0) / a.length).toFixed(3)) : null;
  const sum = a => a.reduce((x, y) => x + y, 0);
  for (const t of Object.values(byTask)) {
    for (const k of ['factRecall', 'precision', 'recall', 'ownerAccuracy', 'dueAccuracy']) if (t[k]) t[k] = mean(t[k]);
    for (const k of ['unsupportedNumbers', 'invented']) if (t[k]) t[k] = sum(t[k]);
  }
  return byTask;
}
