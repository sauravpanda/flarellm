// Low-level engine timings on the installed WASM bindings, without a tokenizer:
// load, short-prompt TTFT/prefill, decode tokens/s, and one-pass vs chunked
// prefill on a long prompt. Chunk sizing and the yield between chunks copy
// flare-web/js/worker.ts (PREFILL_SLICE_MS), so the chunked TTFT is what the
// SDK pays for cooperative cancellation.
import init, { FlareEngine } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';

const SLICE_MS = 100;
const now = () => performance.now();
const yieldToEventLoop = () => new Promise(resolve => {
  const channel = new MessageChannel();
  channel.port1.onmessage = () => { channel.port1.close(); resolve(); };
  channel.port2.postMessage(null);
});
// Same synthetic prompt IDs as flare-server/examples/release_bench.rs.
const prompt = (length, vocab) => Uint32Array.from({ length }, (_, i) => 1000 + (i * 7919) % (vocab - 1000));
// max_tokens, temperature 0, top_p 1, top_k 0, repeat penalty 1, min_p 0
const greedy = maxTokens => [maxTokens, 0, 1, 0, 1, 0];

function onePass(engine, ids, decode) {
  engine.reset();
  const start = now();
  engine.begin_stream_with_params(ids, ...greedy(decode + 1));
  const first = engine.next_token();
  const ttftMs = now() - start;
  const decodeStart = now();
  let decoded = 0;
  while (decoded < decode && engine.next_token() !== undefined) decoded++;
  const decodeMs = now() - decodeStart;
  return { first, ttftMs, decodeMs, decodeTokens: decoded,
    decodeTokensPerSecond: decoded ? decoded / (decodeMs / 1000) : null };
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
  return { first, ttftMs: now() - start, chunks };
}

self.onmessage = async ({ data: { modelUrl, contextLength, promptTokens, decode, longTokens } }) => {
  try {
    await init();
    const bytes = new Uint8Array(await (await fetch(modelUrl)).arrayBuffer());
    let start = now();
    const engine = FlareEngine.load_with_context(bytes, contextLength);
    const loadMs = now() - start;
    const vocab = engine.vocab_size;
    onePass(engine, prompt(16, vocab), 4); // warm-up
    const short = onePass(engine, prompt(promptTokens, vocab), decode);
    const report = { loadMs, promptTokens, ttftMs: short.ttftMs,
      prefillTokensPerSecond: promptTokens / (short.ttftMs / 1000),
      decodeTokens: short.decodeTokens, decodeMs: short.decodeMs, decodeTokensPerSecond: short.decodeTokensPerSecond };
    if (longTokens) {
      const ids = prompt(longTokens, vocab);
      const single = onePass(engine, ids, 0);
      const split = await chunked(engine, ids);
      report.long = { promptTokens: longTokens, singleTtftMs: single.ttftMs, chunkedTtftMs: split.ttftMs, chunks: split.chunks,
        chunkedOverheadPct: (split.ttftMs / single.ttftMs - 1) * 100, sameFirstToken: single.first === split.first };
    }
    engine.free();
    self.postMessage(report);
  } catch (error) { self.postMessage({ error: String(error?.stack ?? error) }); }
};
