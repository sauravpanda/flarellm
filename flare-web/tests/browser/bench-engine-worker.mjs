// Engine-level browser timings on the installed WASM bindings (CPU), without a
// tokenizer, for bench.mjs: load, ppN+tgM TTFT/prefill/decode, and one-pass vs
// chunked prefill (`ppN-chunked`). Chunk sizing and the yield between chunks
// copy flare-web/js/worker.ts (PREFILL_SLICE_MS), so the chunked TTFT is what
// the SDK pays for cooperative cancellation. Prompt IDs use the same seeded
// sequence for every run.
import init, { FlareEngine } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';

const SLICE_MS = 100;
const now = () => performance.now();
const yieldToEventLoop = () => new Promise(resolve => {
  const channel = new MessageChannel();
  channel.port1.onmessage = () => { channel.port1.close(); resolve(); };
  channel.port2.postMessage(null);
});
const prompt = (length, vocab) => {
  let state = 0x5eedf1a2;
  return Uint32Array.from({ length }, () => {
    state ^= state << 13; state ^= state >>> 17; state ^= state << 5; state >>>= 0;
    return 16 + state % (vocab - 16);
  });
};
// max_tokens, temperature 0, top_p 1, top_k 0, repeat penalty 1, min_p 0
const greedy = maxTokens => [maxTokens, 0, 1, 0, 1, 0];

function onePass(engine, ids, decode) {
  engine.reset();
  const start = now();
  engine.begin_stream_with_params(ids, ...greedy(decode + 1));
  const first = engine.next_token();
  const ttftMs = now() - start;
  const arrivals = [now()];
  while (arrivals.length <= decode && engine.next_token() !== undefined) arrivals.push(now());
  const decodeTokens = arrivals.length - 1;
  const decodeMs = arrivals.at(-1) - arrivals[0];
  return { first, ttftMs, prefillTokensPerSecond: ids.length / (ttftMs / 1000), decodeTokens, decodeMs,
    decodeTokensPerSecond: decodeTokens ? decodeTokens / (decodeMs / 1000) : null,
    itlMs: arrivals.slice(1).map((t, i) => t - arrivals[i]) };
}

async function chunked(engine, ids) {
  engine.reset();
  const start = now();
  engine.begin_stream_chunked(ids, ...greedy(1));
  let chunk = 16, chunks = 0;
  for (;;) {
    const stepStart = now();
    chunks++;
    if (engine.prefill_step(chunk)) break;
    chunk = Math.min(512, Math.max(4, Math.round(chunk * SLICE_MS / Math.max(1, now() - stepStart))));
    await yieldToEventLoop();
  }
  await yieldToEventLoop();
  const first = engine.next_token();
  const ttftMs = now() - start;
  return { first, ttftMs, prefillTokensPerSecond: ids.length / (ttftMs / 1000), chunks };
}

self.onmessage = async ({ data: { modelUrl, contextLength, promptLengths, genTokens, reps, warmup, chunkedPrompt } }) => {
  try {
    await init();
    const bytes = new Uint8Array(await (await fetch(modelUrl)).arrayBuffer());
    const start = now();
    const engine = FlareEngine.load_with_context(bytes, contextLength);
    const report = { loadMs: now() - start, tests: [] };
    const vocab = engine.vocab_size;
    for (let i = 0; i < warmup; i++) onePass(engine, prompt(16, vocab), 4);
    for (const n of promptLengths) {
      if (n + genTokens > contextLength) { report.tests.push({ test: `pp${n}+tg${genTokens}`, skipped: `exceeds context ${contextLength}` }); continue; }
      const ids = prompt(n, vocab);
      const runs = Array.from({ length: reps }, () => onePass(engine, ids, genTokens));
      report.tests.push({ test: `pp${n}+tg${genTokens}`, promptTokens: n, genTokens, runs });
    }
    if (chunkedPrompt) {
      const n = Math.min(chunkedPrompt, contextLength - 1);
      const ids = prompt(n, vocab);
      const single = [], split = [];
      // Alternate the two modes so drift in machine load affects both alike.
      for (let r = 0; r < reps; r++) { single.push(onePass(engine, ids, 0)); split.push(await chunked(engine, ids)); }
      report.tests.push({ test: `pp${n}`, promptTokens: n, runs: single });
      report.tests.push({ test: `pp${n}-chunked`, promptTokens: n, runs: split,
        sameFirstToken: single.every((run, i) => run.first === split[i].first) });
    }
    engine.free();
    self.postMessage(report);
  } catch (error) { self.postMessage({ error: String(error?.stack ?? error) }); }
};
