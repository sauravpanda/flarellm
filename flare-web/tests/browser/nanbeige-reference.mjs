// Nanbeige on WASM CPU against llama.cpp, in a disposable worker. The fixtures
// are described in flare-loader/tests/fixtures/nanbeige/README.md.
import { Flare } from './node_modules/@sauravpanda/flare/dist/index.js';
import init, { FlareEngine, FlareProgressiveLoader, FlareTokenizer } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';

const assert = (value, message) => { if (!value) throw new Error(message); };
const models = ['gqa', 'q4km'];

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

/** Largest logit error of a greedy run whose prompt is fed in pieces of `chunk`.
 * Every token must match, and every recorded logit must be within the bound. */
function run(engine, { promptIds, steps }, { absolute, relative }, chunk, label) {
  let worst = 0;
  engine.reset();
  engine.begin_stream_chunked(new Uint32Array(promptIds), steps.length, 0, 1, 0, 1, 0);
  while (!engine.prefill_step(chunk)) { /* next chunk */ }
  steps.forEach((expected, step) => {
    const token = engine.next_token(), logits = engine.last_logits;
    assert(token === expected.token, `${label} step ${step}: token ${token} != ${expected.token}`);
    expected.logits?.forEach((value, i) => {
      const error = Math.abs(logits[i] - value);
      assert(error <= absolute + relative * Math.abs(value), `${label} step ${step}: logit ${i} is off by ${error}`);
      worst = Math.max(worst, error);
    });
  });
  return worst;
}

self.onmessage = async ({ data: { gpu } }) => {
  const result = { passed: false, paths: [] };
  try {
    await init();
    for (const model of models) {
      const url = `/nanbeige-reference/${model}.gguf`;
      const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
      const reference = await (await fetch(`/nanbeige-reference/${model}.json`)).json();
      // The other cases change the loop settings in the file; Rust tests cover them.
      const own = reference.cases.filter(c => c.numLoops === 2 && !c.skipLoopFinalNorm);
      assert(own.length === 2 && own.every(c => c.steps[0].logits.length === 128), `${model}: reference cases`);
      for (const path of ['bulk', 'chunked', 'progressive']) {
        const engine = await load(path, url, bytes);
        try {
          if (gpu) assert(!await engine.init_gpu(), 'Nanbeige must refuse WebGPU');
          let maxAbsoluteError = 0;
          for (const item of own) {
            for (const chunk of [512, 7, 1]) {
              const label = `${model}, ${path}, prompt ${item.promptIds.length}, chunk ${chunk}`;
              maxAbsoluteError = Math.max(maxAbsoluteError, run(engine, item, reference.tolerance, chunk, label));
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
    const engine = FlareEngine.load(new Uint8Array(await (await fetch('/nanbeige-reference/q4km.gguf')).arrayBuffer()));
    engine.begin_stream_with_params(promptIds, 6, 0, 1, 0, 1, 0);
    const expected = Array.from({ length: 6 }, () => engine.next_token());
    engine.free();
    const flare = await Flare.init({ backend: 'cpu', tokenizerUrl: '/tokenizer.json', cache: false });
    try {
      const { compatibility } = await flare.inspectModel('/nanbeige-reference/q4km.gguf');
      assert(compatibility.cpu.status === 'experimental' && compatibility.webgpu.status === 'unsupported',
        `Preflight ${JSON.stringify(compatibility)}`);
      const { contextLength } = await flare.loadModel('/nanbeige-reference/q4km.gguf');
      assert(contextLength === 256, `Context ${contextLength}`);
      const { tokenIds } = await flare.generate({ prompt: 'Hel', maxTokens: 6, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1 });
      assert(tokenIds.length && JSON.stringify(tokenIds) === JSON.stringify(expected), `SDK tokens ${tokenIds} != ${expected}`);
    } finally { flare.dispose(); }
    if (gpu) {
      // Refused by preflight before the download, and by the worker without it.
      for (const preflight of [true, false]) {
        const wanted = await Flare.init({ backend: 'webgpu', cache: false, preflight });
        let message = 'loaded';
        try { await wanted.loadModel('/nanbeige-reference/q4km.gguf'); } catch (error) { message = `${error.code}: ${error.message}`; } finally { wanted.dispose(); }
        assert(/^LOAD.*Nanbeige WebGPU execution is unsupported; select backend: cpu/i.test(message), `WebGPU request, preflight ${preflight}: ${message}`);
        assert(preflight === message.includes('on webgpu'), `Refused by ${preflight ? 'the worker' : 'preflight'}: ${message}`);
      }
      result.sdkGpuRejection = 'passed';
    }
    result.passed = true;
  } catch (error) { result.failure = String(error); }
  postMessage(result);
};
