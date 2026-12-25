// Follow-up messages with and without context reuse, on the packaged WASM engine.
//
//   node benchmarks/reuse_ttft.mjs PACKAGE_DIR MODEL.gguf tokenizer.json OUT.json [rounds]
//
// PACKAGE_DIR is an installed @sauravpanda/flare (or flare-web after a build).
// Each round asks one new question after a fixed Qwen3 chat history, once with
// reuse and once without, in alternating order. Before every reuse sample the
// engine has last seen the same history with a different question, as in a chat.
// Wall time depends on machine load; process CPU time barely does, and the
// engine is single-threaded, so both are recorded.
import { readFile, writeFile } from 'node:fs/promises';
import { cpus, loadavg } from 'node:os';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [packageDir, modelPath, tokenizerPath, outPath, roundsArg] = process.argv.slice(2);
if (!outPath) throw new Error('usage: reuse_ttft.mjs PACKAGE_DIR MODEL TOKENIZER OUT [rounds]');
const ROUNDS = Number(roundsArg ?? 10), GENERATE = 8;
const pkg = resolve(packageDir, 'pkg');
const wasm = await import(pathToFileURL(`${pkg}/flare_web.js`));
await wasm.default({ module_or_path: await readFile(`${pkg}/flare_web_bg.wasm`) });
const { version } = JSON.parse(await readFile(resolve(packageDir, 'package.json')));
const tokenizer = wasm.FlareTokenizer.from_json(await readFile(tokenizerPath, 'utf8'));
const engine = wasm.FlareEngine.load_with_context(new Uint8Array(await readFile(modelPath)), 1024);

const TURNS = [
  ['I am planning a small vegetable garden. What should I grow first?',
    'Start with plants that forgive mistakes. Lettuce, radishes, bush beans and courgettes all grow quickly and need little care. Radishes are ready in about four weeks, so you will see a result early. Give each plant enough room, water in the morning, and keep notes about what worked.'],
  ['My garden gets sun only in the afternoon. Does that change anything?',
    'A little. Afternoon sun is hot, so leafy plants such as lettuce and spinach may wilt or go to seed in summer. Plant them where something taller gives shade. Beans, courgettes and tomatoes like the warmth, as long as they get about six hours of light. Water deeply, because the soil dries faster on that side.'],
  ['How do I prepare the soil before planting?',
    'Remove weeds with their roots, then loosen the top twenty centimetres with a fork. Mix in a layer of compost about five centimetres deep. If water stands on the surface after rain, add more compost or build a raised bed. Let the bed settle for a week, rake it level, and plant when the soil is moist but not sticky.'],
  ['What do I do about slugs?',
    'Check under pots and boards in the evening and remove them by hand. Water in the morning so the surface is dry at night. Copper tape works on pots, and a shallow dish of beer traps some of them. Protect seedlings with a cut plastic bottle until they are strong enough to survive a few bites.'],
];
const SUBJECTS = ['Tomatoes', 'Basil', 'Carrots', 'Onions', 'Peppers', 'Spinach', 'Pumpkins', 'Garlic',
  'Cabbage', 'Potatoes', 'Strawberries', 'Mint', 'Beetroot', 'Peas', 'Cucumbers', 'Leeks'];
const question = i => `${SUBJECTS[i % SUBJECTS.length]}: when should I plant them, and how far apart?`;
const encode = (turns, ask) => tokenizer.encode(
  TURNS.slice(0, turns).map(([u, a]) => `<|im_start|>user\n${u}<|im_end|>\n<|im_start|>assistant\n${a}<|im_end|>\n`).join('')
  + `<|im_start|>user\n${ask}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`);

function run(ids, reuse) {
  if (reuse) engine.reset_stream(); else engine.reset();
  const cpu = process.cpuUsage(), start = performance.now();
  const args = [ids, GENERATE, 0, 1, 0, 1, 0];
  let reused = 0;
  if (reuse) reused = engine.begin_stream_reusing(...args); else engine.begin_stream_chunked(...args);
  while (!engine.prefill_step(64));
  const tokens = [engine.next_token()];
  const wallMs = performance.now() - start, used = process.cpuUsage(cpu);
  while (!engine.stream_done) {
    const id = engine.next_token();
    if (id === undefined) break;
    tokens.push(id);
  }
  return { wall_ms: wallMs, cpu_ms: (used.user + used.system) / 1000, reused, tokens };
}

const cases = [];
const loadStart = loadavg();
for (const turns of [1, 2, 4]) {
  const rounds = [];
  for (let i = -1; i < ROUNDS; i++) { // round -1 warms up and is dropped
    const ids = encode(turns, question(i + 1)), other = encode(turns, question(i + 9));
    const sample = {};
    const withReuse = () => { run(other, true); sample.reuse = run(ids, true); };
    const without = () => { sample.full = run(ids, false); };
    if (i % 2) { withReuse(); without(); } else { without(); withReuse(); }
    if (i >= 0) rounds.push({ round: i + 1, prompt_tokens: ids.length, first: i % 2 ? 'reuse' : 'full', ...sample });
  }
  cases.push({ history_turns: turns, rounds });
  console.log(turns, rounds[0].prompt_tokens, rounds.map(r => (r.full.cpu_ms / r.reuse.cpu_ms).toFixed(1)).join(' '));
}
await writeFile(outPath, JSON.stringify({
  schema: 1, tool: 'reuse_ttft', package: `@sauravpanda/flare@${version}`, date: new Date().toISOString().slice(0, 10),
  model: modelPath.split('/').pop(), runtime: `Node ${process.version}`, cpu: cpus()[0].model,
  load_avg_start: loadStart, load_avg_end: loadavg(), generated_tokens: GENERATE, cases,
}, null, 1) + '\n');
