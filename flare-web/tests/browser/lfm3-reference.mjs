// LFM3 on WASM CPU or WebGPU against llama.cpp, in a disposable worker. The fixture
// has its own reference layout: see flare-loader/tests/fixtures/lfm3/README.md.
import { Flare } from './node_modules/@sauravpanda/flare/dist/index.js';
import init, { FlareEngine, FlareProgressiveLoader, FlareTokenizer } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';

const assert = (value, message) => { if (!value) throw new Error(message); };
// Reference and bound as in flare-loader/tests/lfm3.rs and flare-gpu/tests/lfm3_fixture.rs.
const cpuModels = { 'f32.gguf': ['reference.json', 5e-5], 'q8_0.gguf': ['reference.json', 0.3] };
const gpuModels = { 'f32.gguf': ['reference.json', 5e-3], 'q8_0.gguf': ['reference-decoded.json', 5e-3] };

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
async function run(engine, { prompt, steps }, chunk, label) {
  let worst = 0;
  engine.reset();
  engine.begin_stream_chunked(new Uint32Array(prompt), steps.length, 0, 1, 0, 1, 0);
  while (!await engine.prefill_step_async(chunk)) { /* next chunk */ }
  for (const [step, expected] of steps.entries()) {
    const token = await engine.next_token_async(), logits = engine.last_logits;
    assert(token === expected.token, `${label} step ${step}: token ${token} != ${expected.token}`);
    assert(logits.length === expected.logits.length, `${label}: vocabulary size`);
    expected.logits.forEach((value, i) => { worst = Math.max(worst, Math.abs(logits[i] - value)); });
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
      if (gpu) assert(await engine.init_gpu(), 'LFM3 must run on WebGPU');
      return engine;
    };
    for (const [model, [reference, bound]] of Object.entries(gpu ? gpuModels : cpuModels)) {
      const { cases } = await (await fetch(`/lfm3-reference/${reference}`)).json();
      const url = `/lfm3-reference/${model}`;
      const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
      const own = cases.filter(c => c.model === model);
      assert(own.length === 4, `${model}: reference cases`);
      // The GPU gets the same weights from every load path; vary its K/V format instead.
      for (const path of gpu ? ['bulk', 'bulk, f32 state'] : ['bulk', 'chunked', 'progressive']) {
        halfFloats = path !== 'bulk, f32 state';
        // Without f16 support the first run already had f32 state.
        if (!halfFloats && !result.paths.at(-1).shaderF16) continue;
        const engine = await onBackend(await load(gpu ? 'bulk' : path, url, bytes));
        try {
          const features = JSON.parse(engine.backend_info()).gpu_features;
          let maxAbsoluteError = 0;
          for (const reference of own) {
            for (const chunk of [512, 7, 1]) {
              const label = `${model}, ${path}, prompt ${reference.prompt.length}, chunk ${chunk}`;
              dispatches = 0;
              const error = await run(engine, reference, chunk, label);
              assert(error <= bound, `${label}: logit error ${error} (bound ${bound})`);
              // The first token's logits come from the prompt.
              const passes = Math.ceil(reference.prompt.length / chunk) + reference.steps.length - 1;
              assert(!gpu || dispatches >= 8 * passes, `${label}: only ${dispatches} GPU dispatches`);
              maxAbsoluteError = Math.max(maxAbsoluteError, error);
            }
          }
          const { backend } = JSON.parse(engine.backend_info());
          assert(backend === (gpu ? 'webgpu' : 'cpu'), `${model}, ${path}: finished on ${backend}`);
          result.paths.push({ model, path, backend, shaderF16: features?.shader_f16 ?? null, maxAbsoluteError });
        } finally { engine.free(); }
      }
    }
    halfFloats = true;
    // The public SDK: preflight, then a load tensor by tensor in its worker, with
    // the same tokens as above.
    const tokenizer = FlareTokenizer.from_json(await (await fetch('/tokenizer.json')).text());
    const promptIds = tokenizer.encode('Hel');
    tokenizer.free();
    const engine = await onBackend(FlareEngine.load(new Uint8Array(await (await fetch('/lfm3-reference/q8_0.gguf')).arrayBuffer())));
    await engine.begin_stream_with_params_async(promptIds, 6, 0, 1, 0, 1, 0);
    const expected = [];
    while (expected.length < 6) expected.push(await engine.next_token_async());
    engine.free();
    const flare = await Flare.init({ backend: gpu ? 'webgpu' : 'cpu', tokenizerUrl: '/tokenizer.json', cache: false });
    try {
      const { compatibility } = await flare.inspectModel('/lfm3-reference/q8_0.gguf');
      assert(compatibility.cpu.status === 'experimental' && (!gpu || compatibility.webgpu.status === 'experimental'),
        `Preflight ${JSON.stringify(compatibility)}`);
      const { contextLength } = await flare.loadModel('/lfm3-reference/q8_0.gguf');
      assert(contextLength === 256, `Context ${contextLength}`);
      const { tokenIds } = await flare.generate({ prompt: 'Hel', maxTokens: 6, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1 });
      assert(tokenIds.length && JSON.stringify(tokenIds) === JSON.stringify(expected), `SDK tokens ${tokenIds} != ${expected}`);
    } finally { flare.dispose(); }
    assert(result.errors.length === 0, 'GPU errors escaped their scopes');
    result.passed = true;
  } catch (error) { result.failure = String(error); }
  postMessage(result);
};
