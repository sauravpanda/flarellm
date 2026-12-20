// CI performance regression check on the synthetic fixture.
//
//   node benchmarks/check.mjs result.json [benchmarks/baseline.json]
//
// `result.json` comes from `benchmarks/run.mjs --model fixture=...`. Each
// metric in baseline.json `ci.metrics` has the median measured on the CI runner
// and a tolerance derived from run-to-run variance there (see `ci.derivation`).
// A metric fails when its median is worse than the baseline by more than the
// tolerance. Faster results never fail; update the baseline when a change makes
// things meaningfully faster so later regressions are caught.
import { readFileSync, appendFileSync } from 'node:fs';

const [resultPath, baselinePath = new URL('./baseline.json', import.meta.url).pathname] = process.argv.slice(2);
if (!resultPath) { console.error('usage: check.mjs result.json [baseline.json]'); process.exit(2); }
const result = JSON.parse(readFileSync(resultPath, 'utf8'));
const { ci } = JSON.parse(readFileSync(baselinePath, 'utf8'));
if (!ci) { console.log(`No "ci" section in ${baselinePath}; nothing to compare (report only).`); process.exit(0); }
const fixture = result.results?.[ci.model];
if (!fixture) { console.error(`No results for model "${ci.model}" in ${resultPath}`); process.exit(2); }
if (result.models?.[ci.model]?.sha256 !== ci.fixtureSha256) {
  console.error(`Fixture checksum ${result.models?.[ci.model]?.sha256} differs from baseline ${ci.fixtureSha256}; regenerate the baseline`);
  process.exit(2);
}

const lookup = path => path.split('.').reduce((o, k) => o?.[k], fixture);
const rows = [];
let failed = false;
for (const [path, spec] of Object.entries(ci.metrics)) {
  const median = lookup(`${path}`)?.median;
  if (typeof median !== 'number') { rows.push([path, '—', spec.baseline, 'missing']); failed = true; continue; }
  // higherIsBetter: throughput. Otherwise a duration.
  const change = spec.higherIsBetter ? median / spec.baseline - 1 : spec.baseline / median - 1;
  const regressed = change < -spec.tolerance;
  failed ||= regressed;
  rows.push([path, median, spec.baseline, `${(change * 100).toFixed(1)}% (limit -${(spec.tolerance * 100).toFixed(0)}%)`, regressed ? 'REGRESSED' : 'ok']);
}
const table = ['| Metric | Median | Baseline | Change (+ is better) | Status |', '|---|---:|---:|---|---|',
  ...rows.map(r => `| ${r.join(' | ')} |`)].join('\n');
console.log(table);
console.log(`\nRunner load average during the run: max ${result.maxLoadAvg?.toFixed?.(2) ?? 'n/a'}`);
if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, `## Performance check (fixture)\n\n${table}\n`);
if (failed && process.env.PERF_CHECK_MODE !== 'report') {
  console.error('\nPerformance regression beyond the variance-derived tolerance. See benchmarks/README.md.');
  process.exit(1);
}
