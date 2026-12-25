// LFM3 on WASM CPU against llama.cpp, in a disposable worker. The fixture has
// its own reference layout: see flare-loader/tests/fixtures/lfm3/README.md.
import { Flare } from './node_modules/@sauravpanda/flare/dist/index.js';
import init, { FlareEngine, FlareProgressiveLoader, FlareTokenizer } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';

const assert = (value, message) => { if (!value) throw new Error(message); };
// As in flare-loader/tests/lfm3.rs.
const bounds = { 'f32.gguf': 5e-5, 'q8_0.gguf': 0.3 };

async function load(path, url, bytes) {
  if (path === 'bulk') return FlareEngine.load(bytes);
  if (path === 'progressive') {
    const loader = new FlareProgressiveLoader(url);
    try { return await loader.load(() => {}); } finally { loader.free(); }
  }
  const loader = FlareEngine.begin_load(bytes);
  for (let i = 0; i < loader.total_tensors; i++) {
    const start = Number(loader.tensor_byte_offset(i));
    loader.load_tensor(i, bytes.subarray(start, start + Number(loader.tensor_byte_length(i))));
  }
  return loader.finalize();
}

/** Largest logit error of a greedy run whose prompt is fed in pieces of `chunk`. */
function run(engine, { prompt, steps }, chunk, label) {
  let worst = 0;
  engine.reset();
  engine.begin_stream_chunked(new Uint32Array(prompt), steps.length, 0, 1, 0, 1, 0);
  while (!engine.prefill_step(chunk)) { /* next chunk */ }
  steps.forEach((expected, step) => {
    const token = engine.next_token(), logits = engine.last_logits;
    assert(token === expected.token, `${label} step ${step}: token ${token} != ${expected.token}`);
    assert(logits.length === expected.logits.length, `${label}: vocabulary size`);
    expected.logits.forEach((value, i) => { worst = Math.max(worst, Math.abs(logits[i] - value)); });
  });
  return worst;
}

self.onmessage = async ({ data: { gpu } }) => {
  const result = { passed: false, paths: [] };
  try {
    await init();
    const { cases } = await (await fetch('/lfm3-reference/reference.json')).json();
    for (const [model, bound] of Object.entries(bounds)) {
      const url = `/lfm3-reference/${model}`;
      const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
      const own = cases.filter(c => c.model === model);
      assert(own.length === 4, `${model}: reference cases`);
      for (const path of ['bulk', 'chunked', 'progressive']) {
        const engine = await load(path, url, bytes);
        try {
          if (gpu) assert(!await engine.init_gpu(), 'LFM3 must refuse WebGPU');
          let maxAbsoluteError = 0;
          for (const reference of own) {
            for (const chunk of [512, 7, 1]) {
              const label = `${model}, ${path}, prompt ${reference.prompt.length}, chunk ${chunk}`;
              const error = run(engine, reference, chunk, label);
              assert(error <= bound, `${label}: logit error ${error} (bound ${bound})`);
              maxAbsoluteError = Math.max(maxAbsoluteError, error);
            }
          }
          result.paths.push({ model, path, maxAbsoluteError });
        } finally { engine.free(); }
      }
    }
    // The public SDK: preflight, a CPU load tensor by tensor in its worker with
    // the same tokens as above, and a clear refusal of WebGPU.
    const tokenizer = FlareTokenizer.from_json(await (await fetch('/tokenizer.json')).text());
    const promptIds = tokenizer.encode('Hel');
    tokenizer.free();
    const engine = FlareEngine.load(new Uint8Array(await (await fetch('/lfm3-reference/q8_0.gguf')).arrayBuffer()));
    engine.begin_stream_with_params(promptIds, 6, 0, 1, 0, 1, 0);
    const expected = Array.from({ length: 6 }, () => engine.next_token());
    engine.free();
    const flare = await Flare.init({ backend: 'cpu', tokenizerUrl: '/tokenizer.json', cache: false });
    try {
      const { compatibility } = await flare.inspectModel('/lfm3-reference/q8_0.gguf');
      assert(compatibility.cpu.status === 'experimental' && compatibility.webgpu.status === 'unsupported',
        `Preflight ${JSON.stringify(compatibility)}`);
      const { contextLength } = await flare.loadModel('/lfm3-reference/q8_0.gguf');
      assert(contextLength === 256, `Context ${contextLength}`);
      const { tokenIds } = await flare.generate({ prompt: 'Hel', maxTokens: 6, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1 });
      assert(tokenIds.length && JSON.stringify(tokenIds) === JSON.stringify(expected), `SDK tokens ${tokenIds} != ${expected}`);
    } finally { flare.dispose(); }
    if (gpu) {
      // Refused by preflight before the download, and by the worker without it.
      for (const preflight of [true, false]) {
        const wanted = await Flare.init({ backend: 'webgpu', cache: false, preflight });
        let message = 'loaded';
        try { await wanted.loadModel('/lfm3-reference/q8_0.gguf'); } catch (error) { message = `${error.code}: ${error.message}`; } finally { wanted.dispose(); }
        assert(/^LOAD.*LFM3 WebGPU execution is unsupported; select backend: cpu/i.test(message), `WebGPU request, preflight ${preflight}: ${message}`);
        assert(preflight === message.includes('on webgpu'), `Refused by ${preflight ? 'the worker' : 'preflight'}: ${message}`);
      }
      result.sdkGpuRejection = 'passed';
    }
    result.passed = true;
  } catch (error) { result.failure = String(error); }
  postMessage(result);
};
