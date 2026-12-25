// Nanbeige on WASM CPU or WebGPU against llama.cpp, in a disposable worker. The
// fixtures are described in flare-loader/tests/fixtures/nanbeige/README.md.
import { Flare } from './node_modules/@sauravpanda/flare/dist/index.js';
import init, { FlareEngine, FlareProgressiveLoader, FlareTokenizer } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';

const assert = (value, message) => { if (!value) throw new Error(message); };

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

/** The same weights with other loop settings, as in export_reference.py. */
function withLoops(bytes, loops, skipNorm) {
  const patched = bytes.slice();
  const text = new TextDecoder('latin1').decode(bytes);
  for (const [key, type, value] of [['nanbeige.num_loops', 4, loops], ['nanbeige.skip_loop_final_norm', 7, +skipNorm]]) {
    const at = text.indexOf(key) + key.length;
    assert(at > key.length && text.indexOf(key, at) < 0 && patched[at] === type, `No single ${key}`);
    patched[at + 4] = value;
  }
  return patched;
}

/** Largest logit error of a greedy run whose prompt is fed in pieces of `chunk`.
 * Every token must match, and every recorded logit must be within the bound. */
async function run(engine, { promptIds, steps }, { absolute, relative }, chunk, label) {
  let worst = 0;
  engine.reset();
  engine.begin_stream_chunked(new Uint32Array(promptIds), steps.length, 0, 1, 0, 1, 0);
  while (!await engine.prefill_step_async(chunk)) { /* next chunk */ }
  for (const [step, expected] of steps.entries()) {
    const token = await engine.next_token_async(), logits = engine.last_logits;
    assert(token === expected.token, `${label} step ${step}: token ${token} != ${expected.token}`);
    expected.logits?.forEach((value, i) => {
      const error = Math.abs(logits[i] - value);
      assert(error <= absolute + relative * Math.abs(value), `${label} step ${step}: logit ${i} is off by ${error}`);
      worst = Math.max(worst, error);
    });
  }
  return worst;
}

self.onmessage = async ({ data: { gpu } }) => {
  const result = { passed: false, paths: [], errors: [] };
  let halfFloats = true, dispatches = 0;
  if (gpu) {
    const requestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (descriptor) {
      if (!halfFloats) descriptor.requiredFeatures = descriptor.requiredFeatures.filter(f => f !== 'shader-f16');
      const device = await requestDevice.call(this, descriptor);
      device.addEventListener('uncapturederror', ({ error }) => result.errors.push(error.message));
      return device;
    };
    const dispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups;
    GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) { dispatches++; return dispatch.apply(this, args); };
  }
  try {
    await init();
    const onBackend = async engine => {
      if (gpu) assert(await engine.init_gpu(), 'Nanbeige must run on WebGPU');
      return engine;
    };
    for (const [model, count] of [['gqa', 5], ['q4km', 2]]) {
      const url = `/nanbeige-reference/${model}.gguf`;
      const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
      // The GPU does not round activations: see the fixture README.
      const reference = await (await fetch(`/nanbeige-reference/${model}${gpu ? '-decoded' : ''}.json`)).json();
      assert(reference.cases.length === count && reference.cases.every(c => c.steps[0].logits.length === 128), `${model}: reference cases`);
      const settings = [...new Set(reference.cases.map(c => JSON.stringify([c.numLoops, c.skipLoopFinalNorm])))].map(s => JSON.parse(s));
      // The GPU gets the same weights from every load path; vary its K/V format instead.
      for (const path of gpu ? ['bulk', 'bulk, f32 state'] : ['bulk', 'chunked', 'progressive']) {
        halfFloats = path !== 'bulk, f32 state';
        // Without f16 support the first run already had f32 state.
        if (!halfFloats && !result.paths.at(-1).shaderF16) continue;
        for (const [loops, skipNorm] of settings) {
          const unchanged = loops === 2 && !skipNorm;
          // Loop settings are changed in memory, so not for the loader that fetches.
          if (path === 'progressive' && !unchanged) continue;
          const file = unchanged ? bytes : withLoops(bytes, loops, skipNorm);
          const engine = await onBackend(await load(gpu ? 'bulk' : path, url, file));
          try {
            const features = JSON.parse(engine.backend_info()).gpu_features;
            let maxAbsoluteError = 0;
            for (const item of reference.cases.filter(c => c.numLoops === loops && c.skipLoopFinalNorm === skipNorm)) {
              for (const chunk of [512, 7, 1]) {
                const label = `${model}, ${path}, ${loops} loops, skip ${skipNorm}, prompt ${item.promptIds.length}, chunk ${chunk}`;
                dispatches = 0;
                maxAbsoluteError = Math.max(maxAbsoluteError, await run(engine, item, reference.tolerance, chunk, label));
                // The first token's logits come from the prompt. Each of the 2 layers
                // takes 17 dispatches per loop.
                const passes = Math.ceil(item.promptIds.length / chunk) + item.steps.length - 1;
                assert(!gpu || dispatches >= 34 * loops * passes, `${label}: only ${dispatches} GPU dispatches`);
              }
            }
            const { backend } = JSON.parse(engine.backend_info());
            assert(backend === (gpu ? 'webgpu' : 'cpu'), `${model}, ${path}: finished on ${backend}`);
            result.paths.push({ model, path, loops, skipNorm, backend, shaderF16: features?.shader_f16 ?? null, maxAbsoluteError });
          } finally { engine.free(); }
        }
      }
    }
    halfFloats = true;
    // The public SDK: preflight, then a load tensor by tensor in its worker, with
    // the same tokens as above.
    const tokenizer = FlareTokenizer.from_json(await (await fetch('/tokenizer.json')).text());
    const promptIds = tokenizer.encode('Hel');
    tokenizer.free();
    const engine = await onBackend(FlareEngine.load(new Uint8Array(await (await fetch('/nanbeige-reference/q4km.gguf')).arrayBuffer())));
    await engine.begin_stream_with_params_async(promptIds, 6, 0, 1, 0, 1, 0);
    const expected = [];
    while (expected.length < 6) expected.push(await engine.next_token_async());
    engine.free();
    const flare = await Flare.init({ backend: gpu ? 'webgpu' : 'cpu', tokenizerUrl: '/tokenizer.json', cache: false });
    try {
      const { compatibility } = await flare.inspectModel('/nanbeige-reference/q4km.gguf');
      assert(compatibility.cpu.status === 'experimental' && (!gpu || compatibility.webgpu.status === 'experimental'),
        `Preflight ${JSON.stringify(compatibility)}`);
      const { contextLength } = await flare.loadModel('/nanbeige-reference/q4km.gguf');
      assert(contextLength === 256, `Context ${contextLength}`);
      const { tokenIds } = await flare.generate({ prompt: 'Hel', maxTokens: 6, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1 });
      assert(tokenIds.length && JSON.stringify(tokenIds) === JSON.stringify(expected), `SDK tokens ${tokenIds} != ${expected}`);
    } finally { flare.dispose(); }
    assert(result.errors.length === 0, 'GPU errors escaped their scopes');
    result.passed = true;
  } catch (error) { result.failure = String(error); }
  postMessage(result);
};
