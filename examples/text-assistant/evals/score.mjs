// Combine an eval results file with human scores and print a Markdown report.
//   node evals/score.mjs results/smollm2-135m-q8_0-cpu.json [manual-scores.csv]
//   node evals/score.mjs results/<file>.json --template > my-scores.csv   (blank sheet)
import { readFile } from 'node:fs/promises';

const [resultsFile, second] = process.argv.slice(2);
if (!resultsFile) { console.error('usage: node evals/score.mjs <results.json> [manual-scores.csv | --template]'); process.exit(2); }
const results = JSON.parse(await readFile(resultsFile, 'utf8'));
const generated = results.records.filter(r => !r.score || r.score.kind !== 'refusal');

if (second === '--template') {
  console.log('id,task,factual,instruction,usefulness,notes');
  for (const r of generated) console.log(`${r.id},${r.task},,,,`);
  process.exit(0);
}

function parseCsv(text) {
  const rows = [];
  for (const line of text.split('\n').filter(l => l.trim())) {
    const cells = []; let cell = ''; let quoted = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (quoted) { if (ch === '"' && line[i + 1] === '"') { cell += '"'; i++; } else if (ch === '"') quoted = false; else cell += ch; }
      else if (ch === '"') quoted = true; else if (ch === ',') { cells.push(cell); cell = ''; } else cell += ch;
    }
    cells.push(cell); rows.push(cells);
  }
  const [header, ...body] = rows;
  return body.map(r => Object.fromEntries(header.map((h, i) => [h.trim(), (r[i] ?? '').trim()])));
}
const manual = second ? Object.fromEntries(parseCsv(await readFile(second, 'utf8')).map(r => [r.id, r])) : {};

const pct = (a, b) => b ? `${Math.round((a / b) * 100)}%` : '—';
const fmt = v => v === undefined || v === null ? '—' : typeof v === 'number' ? (Number.isInteger(v) ? String(v) : v.toFixed(2)) : String(v);
console.log(`Model: ${results.model.name} @ ${results.model.gguf.revision.slice(0, 7)} · backend ${results.settings.backend} · prompt ${results.promptVersion} · ${results.at}`);
console.log(`Browser: ${results.userAgent}\n`);
console.log('| Case | Auto | Facts / P·R | Factual | Instr. | Useful | Accepted | TTFT ms | Total ms | Notes |');
console.log('|---|---|---|---|---|---|---|---|---|---|');
const perTask = {};
for (const r of results.records) {
  const s = r.score;
  const m = manual[r.id];
  const t = perTask[r.task] ??= { cases: 0, auto: 0, generated: 0, scored: 0, accepted: 0, refusals: 0 };
  t.cases++; if (s.pass) t.auto++;
  let accepted = '—';
  if (s.kind === 'refusal') { t.refusals++; accepted = s.pass ? 'n/a (refused)' : 'no'; }
  else {
    t.generated++;
    if (m && m.factual !== '') {
      t.scored++;
      const ok = Number(m.factual) === 2 && Number(m.instruction) >= 1 && Number(m.usefulness) >= 1;
      if (ok) t.accepted++;
      accepted = ok ? 'yes' : 'no';
    }
  }
  const detail = s.kind === 'text' ? `facts ${fmt(s.factRecall)}${s.unsupportedNumbers.length ? `, +num ${s.unsupportedNumbers.join(' ')}` : ''}`
    : s.kind === 'actions' ? `P ${fmt(s.precision)} R ${fmt(s.recall)} owner ${fmt(s.ownerAccuracy)} due ${fmt(s.dueAccuracy)}${s.invented ? ` invented ${s.invented}` : ''}`
      : s.kind === 'no-actions' ? `predicted ${s.predicted}` : `${s.expected} → ${s.actual}`;
  console.log(`| ${r.id} | ${s.pass ? 'pass' : 'fail'} | ${detail} | ${m?.factual || '—'} | ${m?.instruction || '—'} | ${m?.usefulness || '—'} | ${accepted} | ${fmt(r.ttftMs)} | ${fmt(r.totalMs)} | ${(m?.notes || '').replace(/\|/g, '/')} |`);
}
console.log('\n| Task | Cases | Auto pass | Refusal cases | Human accepted (generated) |');
console.log('|---|---|---|---|---|');
for (const [task, t] of Object.entries(perTask)) {
  console.log(`| ${task} | ${t.cases} | ${t.auto}/${t.cases} | ${t.refusals} | ${t.scored ? `${t.accepted}/${t.scored} (${pct(t.accepted, t.scored)})` : 'not scored'} |`);
}
const all = Object.values(perTask).reduce((a, t) => ({ accepted: a.accepted + t.accepted, scored: a.scored + t.scored }), { accepted: 0, scored: 0 });
console.log(`\nOverall human acceptance: ${all.accepted}/${all.scored} (${pct(all.accepted, all.scored)}) of generated cases.`);
console.log('Automatic summary:', JSON.stringify(results.summary));
