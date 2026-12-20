// CI performance regression check on the synthetic fixture
// (benchmarks/make_bench_fixture.py), for flare-bench and browser-bench JSON.
//
//   node benchmarks/check.mjs --fixture F.gguf --native native.json --browser browser.json [--baseline B]
//   node benchmarks/check.mjs derive --fixture F.gguf --native a.json,b.json,... --browser a.json,b.json,...
//
// Metric keys in baseline.json `ci.metrics`:
//   native:<test>:<path>           a flare-bench result row, e.g. native:tg128:median_tok_s
//   browser:<api>/<test>:<path>    a CPU row of the browser bench, e.g.
//                                  browser:engine/pp64+tg128:decodeTokS.median
// Each has the median measured on GitHub's ubuntu-24.04 runners and a
// tolerance derived from the spread between CI runs (`ci.derivation`). A
// metric fails when it is worse than its baseline by more than its tolerance.
// Faster results never fail; re-derive the baseline after a real speed-up so
// later regressions are caught. Without a `ci` section the check only reports.
//
// `derive` prints a `ci` section from several CI runs' artifacts (one native
// and one browser file per run): baseline = median of the runs, tolerance =
// max(MIN_TOLERANCE, 4 x the runs' relative standard deviation).
import { readFileSync, appendFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const MIN_TOLERANCE = 0.15;
const METRICS = [
  ['native:pp64:median_tok_s', true], ['native:pp1024:median_tok_s', true],
  ['native:pp1024-chunked:median_tok_s', true], ['native:tg128:median_tok_s', true],
  ['browser:engine/pp64+tg128:ttftMs.median', false], ['browser:engine/pp64+tg128:decodeTokS.median', true],
  ['browser:engine/pp1024:ttftMs.median', false], ['browser:engine/pp1024-chunked:ttftMs.median', false],
];

const argv = process.argv.slice(2);
const derive = argv[0] === 'derive';
const opt = name => { const i = argv.indexOf(`--${name}`); return i < 0 ? undefined : argv[i + 1]; };
const read = path => JSON.parse(readFileSync(path, 'utf8'));
const fixturePath = opt('fixture');
const nativePaths = (opt('native') ?? '').split(',').filter(Boolean);
const browserPaths = (opt('browser') ?? '').split(',').filter(Boolean);
if (!fixturePath || !nativePaths.length || !browserPaths.length) {
  console.error('usage: check.mjs [derive] --fixture F.gguf --native N.json[,..] --browser B.json[,..] [--baseline baseline.json]');
  process.exit(2);
}
const fixtureSha256 = createHash('sha256').update(readFileSync(fixturePath)).digest('hex');

function lookup(native, browser, key) {
  const [source, selector, path] = key.split(':');
  let row;
  if (source === 'native') row = native.results?.find(r => r.test === selector);
  else {
    const [api, test] = selector.split('/');
    row = browser.results?.find(r => r.api === api && r.backend === 'cpu')?.tests?.find(t => t.test === test);
  }
  const value = path.split('.').reduce((o, k) => o?.[k], row);
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}
const median = v => { const s = [...v].sort((a, b) => a - b); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };

if (derive) {
  if (nativePaths.length !== browserPaths.length || nativePaths.length < 3) {
    console.error('derive needs the same number (>= 3) of native and browser files, one pair per CI run');
    process.exit(2);
  }
  const runs = nativePaths.map((path, i) => [read(path), read(browserPaths[i])]);
  const metrics = {};
  for (const [key, higherIsBetter] of METRICS) {
    const values = runs.map(([n, b]) => lookup(n, b, key)).filter(v => v !== null);
    if (values.length < 3) { console.error(`skipping ${key}: only ${values.length} values`); continue; }
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const sd = Math.sqrt(values.reduce((a, b) => a + (b - mean) ** 2, 0) / (values.length - 1));
    const round = x => Math.round(x * 1000) / 1000;
    metrics[key] = { baseline: round(median(values)), tolerance: round(Math.max(MIN_TOLERANCE, 4 * sd / mean)),
      higherIsBetter, cvPct: round(100 * sd / mean), n: values.length };
  }
  console.log(JSON.stringify({ ci: { fixture: 'benchmarks/make_bench_fixture.py', fixtureSha256, runner: 'ubuntu-24.04',
    derivation: `baseline = median of ${runs.length} CI runs; tolerance = max(${MIN_TOLERANCE}, 4 x relative sd between runs)`,
    metrics } }, null, 2));
  process.exit(0);
}

const baselinePath = opt('baseline') ?? new URL('./baseline.json', import.meta.url).pathname;
const native = read(nativePaths[0]);
const browser = read(browserPaths[0]);
const { ci } = read(baselinePath);
const rows = [];
let failed = false;
if (!ci) {
  for (const [key] of METRICS) rows.push([key, lookup(native, browser, key)?.toFixed(2) ?? 'missing', '—', '—', 'report only']);
} else if (ci.fixtureSha256 !== fixtureSha256) {
  console.error(`Fixture checksum ${fixtureSha256} differs from baseline ${ci.fixtureSha256}; re-derive the baseline`);
  process.exit(2);
} else {
  for (const [key, spec] of Object.entries(ci.metrics)) {
    const value = lookup(native, browser, key);
    if (value === null) { rows.push([key, 'missing', spec.baseline, '—', 'MISSING']); failed = true; continue; }
    // higherIsBetter: throughput. Otherwise a duration.
    const change = spec.higherIsBetter ? value / spec.baseline - 1 : spec.baseline / value - 1;
    const regressed = change < -spec.tolerance;
    failed ||= regressed;
    rows.push([key, value.toFixed(2), spec.baseline, `${(change * 100).toFixed(1)}% (limit -${(spec.tolerance * 100).toFixed(0)}%)`, regressed ? 'REGRESSED' : 'ok']);
  }
}
const table = ['| Metric | Value | Baseline | Change (+ is better) | Status |', '|---|---:|---:|---|---|',
  ...rows.map(r => `| ${r.join(' | ')} |`)].join('\n');
console.log(table);
console.log(`\nLoad average at start: native ${native.conditions?.load_avg_start?.[0] ?? 'n/a'}, browser ${browser.conditions?.loadAvgStart?.[0]?.toFixed?.(2) ?? 'n/a'}`);
if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, `## Performance check (fixture)\n\n${table}\n`);
if (failed && process.env.PERF_CHECK_MODE !== 'report') {
  console.error('\nPerformance regression beyond the variance-derived tolerance. See BENCHMARKS.md.');
  process.exit(1);
}
