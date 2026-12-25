// Independent llama.cpp numerical reference, executed in a disposable worker.
import { Flare } from './node_modules/@sauravpanda/flare/dist/index.js';
import init, { FlareEngine, FlareProgressiveLoader, FlareTokenizer } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';
const assert = (v, message) => { if (!v) throw new Error(message); };
self.onmessage = async ({ data: { gpu = false, real = false, forceF32 = false, qwen = false, granite = false, qwen2 = false, q4km = false, qwen35 = false } }) => {
  // Qwen2 refuses WebGPU for its biases.
  const refused = qwen2;
  let dispatches = 0;
  const result = { passed: false, gpu, real, forceF32, qwen, granite, qwen2, q4km, qwen35, paths: [], devices: [], errors: [] };
  let engine;
  try {
    if (gpu) {
      assert(typeof GPUAdapter !== 'undefined', 'Required WebGPU API unavailable');
      const request = GPUAdapter.prototype.requestDevice;
      GPUAdapter.prototype.requestDevice = async function (descriptor) {
        if (forceF32) descriptor.requiredFeatures = descriptor.requiredFeatures.filter(f => f !== 'shader-f16');
        const device = await request.call(this, descriptor);
        result.devices.push({ features: [...device.features], adapter: { vendor: this.info?.vendor, architecture: this.info?.architecture, device: this.info?.device, description: this.info?.description } });
        device.addEventListener('uncapturederror', ({ error }) => result.errors.push(error.message));
        return device;
      };
      const dispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups;
      GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) { dispatches++; return dispatch.apply(this, args); };
    }
    const wasm = await init();
    const fixture = qwen ? '/qwen3-reference' : granite ? '/granite-reference' : qwen2 ? '/qwen2-reference' : q4km ? '/q4km-reference' : qwen35 ? '/qwen35-reference' : '/rope-reference';
    const reference = await (await fetch(real ? '/real-reference.json' : `${fixture}/reference.json`)).json();
    // Every load path keeps the Q8_0 weights of Qwen3.5 packed. The GPU does not
    // round activations: it must match the run on the same weights as F32, within
    // the bound of flare-gpu/tests/qwen35_fixture.rs.
    if (qwen35) Object.assign(reference, reference.q8_0, gpu && { steps: reference.f32.steps, tolerance: { absolute: 5e-3, relative: 0 } });
    const model = qwen35 ? `${fixture}/hybrid.gguf` : `${fixture}/gqa.gguf`;
    const url = real ? '/real.gguf' : model;
    const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
    const hash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), b => b.toString(16).padStart(2,'0')).join('');
    assert(hash === reference.modelSha256, 'Reference model checksum');
    if (real) {
      const tokenizer = FlareTokenizer.from_json(await (await fetch('/original-tokenizer.json')).text());
      assert(JSON.stringify(Array.from(tokenizer.encode(reference.prompt))) === JSON.stringify(reference.promptIds), 'Original tokenizer prompt IDs');
      tokenizer.free();
    }
    // Each GPU engine compiles its shaders again, which takes many seconds on a
    // software adapter. The CPU jobs cover the other load paths of these models.
    const paths = gpu && (q4km || granite || qwen35) ? ['bulk'] : real ? (qwen ? ['bulk', 'chunked'] : ['bulk']) : qwen35 ? ['bulk', 'chunked', 'f32'] : ['bulk', 'chunked', 'f32', 'attached'];
    for (const path of paths) {
      const loadStart = performance.now();
      if (path === 'bulk') engine = FlareEngine.load(bytes);
      else if (path === 'chunked') {
        const loader = FlareEngine.begin_load(bytes);
        for (let i = 0; i < loader.total_tensors; i++) {
          const start = Number(loader.tensor_byte_offset(i)), length = Number(loader.tensor_byte_length(i));
          loader.load_tensor(i, bytes.subarray(start, start + length));
        }
        engine = loader.finalize();
      } else {
        const loader = new FlareProgressiveLoader(url);
        engine = await loader.load(() => {});
        loader.free();
        if (path === 'attached') assert(engine.load_raw_weights(bytes), 'Separate raw attachment failed');
      }
      // GPU requires raw weights; the f32-only route is compared on CPU.
      const onGpu = gpu && path !== 'f32';
      if (onGpu) {
        const enabled = await engine.init_gpu();
        assert(refused ? !enabled : enabled, refused ? 'This model must explicitly refuse incomplete GPU math' : 'Required WebGPU adapter unavailable');
      }
      // Q4_K_M: the dequantized path has its own, tighter llama.cpp F32 run.
      const exact = q4km && path === 'f32';
      const expectedSteps = exact ? reference.f32Steps : reference.steps;
      const tolerance = exact ? reference.f32Tolerance : reference.tolerance;
      if (qwen || qwen35) assert(engine.max_seq_len <= 512, 'Qwen browser context cap');
      const start = performance.now();
      const loadMs = performance.now() - loadStart;
      engine.reset();
      await engine.begin_stream_with_params_async(new Uint32Array(reference.promptIds), expectedSteps.length, 0, 1, 0, 1, 0);
      const steps = [];
      const prefillMs = performance.now() - start;
      const decodeStart = performance.now();
      for (let s = 0; s < expectedSteps.length; s++) {
        const expected = expectedSteps[s];
        const token = await engine.next_token_async();
        // The public stream consumes EOS without emitting it; still compare its logits.
        assert(token === expected.token || (token === undefined && expected.token === reference.eosTokenId), `${path} step ${s} token ${token} != ${expected.token}`);
        const logits = engine.last_logits;
        assert(logits.length === (reference.vocabSize ?? expected.logits.length), 'Reference vocabulary size');
        let maxAbsoluteError = 0;
        for (let i = 0; i < expected.logits.length; i++) {
          const index = expected.logitIndices?.[i] ?? i;
          const delta = Math.abs(logits[index] - expected.logits[i]);
          const bound = tolerance.absolute + tolerance.relative * Math.abs(expected.logits[i]);
          assert(Number.isFinite(logits[index]) && delta <= bound, `${path} step ${s} logit ${i}: ${logits[index]} vs ${expected.logits[i]} (bound ${bound})`);
          maxAbsoluteError = Math.max(maxAbsoluteError, delta);
        }
        steps.push({ token: expected.token, maxAbsoluteError });
      }
      result.paths.push({ path, backend: onGpu && !refused ? 'async WebGPU decode; CPU prefill' : 'CPU/WASM', gpuRejected: onGpu && refused, loadMs, prefillMs, decodeMs: performance.now() - decodeStart, wasmMemoryBytes: wasm.memory.buffer.byteLength, steps });
      if (onGpu && qwen35) {
        // The recurrent state goes from one piece of the prompt to the next.
        for (const chunk of [5, 1]) {
          engine.reset();
          dispatches = 0;
          engine.begin_stream_chunked(new Uint32Array(reference.promptIds), 4, 0, 1, 0, 1, 0);
          while (!await engine.prefill_step_async(chunk)) { /* next piece */ }
          for (const [s, expected] of reference.steps.slice(0, 4).entries()) {
            const token = await engine.next_token_async(), logits = engine.last_logits;
            assert(token === expected.token, `chunk ${chunk} step ${s} token ${token} != ${expected.token}`);
            expected.logits.forEach((value, i) => assert(Math.abs(logits[i] - value) <= tolerance.absolute, `chunk ${chunk} step ${s} logit ${i}: ${logits[i]} vs ${value}`));
          }
          // The first token's logits come from the prompt.
          const passes = Math.ceil(reference.promptIds.length / chunk) + 3;
          assert(dispatches >= 40 * passes, `chunk ${chunk}: only ${dispatches} GPU dispatches`);
        }
        const { backend } = JSON.parse(engine.backend_info());
        assert(backend === 'webgpu', `Qwen3.5 finished on ${backend}`);
        result.promptChunks = 'passed';
      }
      engine.free(); engine = undefined;
    }
    if (refused) {
      const requestedGpu = await Flare.init({ backend: 'webgpu', cache: false });
      let message = 'loaded';
      try { await requestedGpu.loadModel(model); }
      catch (error) { message = `${error.code}: ${error.message}`; }
      finally { requestedGpu.dispose(); }
      assert(/^LOAD.*Qwen2 WebGPU execution is unsupported/.test(message), `Explicit SDK Qwen2 GPU request must reject with a CPU diagnostic: ${message}`);
      result.sdkGpuRejection = 'passed';
    }
    if (qwen35 && !forceF32) {
      // The SDK loads tensor by tensor in its worker; same tokens as the engine.
      const tokenizer = FlareTokenizer.from_json(await (await fetch('/tokenizer.json')).text());
      const promptIds = tokenizer.encode('Hel');
      tokenizer.free();
      engine = FlareEngine.load(bytes);
      if (gpu) assert(await engine.init_gpu(), 'Qwen3.5 must run on WebGPU');
      await engine.begin_stream_with_params_async(promptIds, 6, 0, 1, 0, 1, 0);
      const expected = [];
      while (expected.length < 6) expected.push(await engine.next_token_async());
      engine.free(); engine = undefined;
      const flare = await Flare.init({ backend: gpu ? 'webgpu' : 'cpu', tokenizerUrl: '/tokenizer.json', cache: false });
      try {
        const { compatibility } = await flare.inspectModel(model);
        assert(compatibility.cpu.status === 'experimental' && (!gpu || compatibility.webgpu.status === 'experimental'), `Preflight ${JSON.stringify(compatibility)}`);
        await flare.loadModel(model);
        const { tokenIds } = await flare.generate({ prompt: 'Hel', maxTokens: 6, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1 });
        assert(tokenIds.length && JSON.stringify(tokenIds) === JSON.stringify(expected), `SDK Qwen3.5 tokens ${tokenIds} != ${expected}`);
        result.sdkGeneration = tokenIds;
      } finally { flare.dispose(); }
    }
    if (q4km && !gpu) {
      // The public worker-backed SDK: preflight, load and generation. The
      // synthetic CI tokenizer encodes "Hel" as the reference prompt IDs.
      const flare = await Flare.init({ backend: 'cpu', tokenizerUrl: '/tokenizer.json', cache: false });
      try {
        const inspection = await flare.inspectModel(`${fixture}/gqa.gguf`);
        assert(!JSON.stringify(inspection).includes('not covered by browser tests'), `Q4_K_M preflight ${JSON.stringify(inspection)}`);
        await flare.loadModel(`${fixture}/gqa.gguf`);
        const generated = await flare.generate({ prompt: 'Hel', maxTokens: 6, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1 });
        assert(JSON.stringify(generated.tokenIds) === JSON.stringify(reference.steps.slice(0, 6).map(s => s.token)), `SDK Q4_K_M tokens ${generated.tokenIds}`);
        result.sdkGeneration = generated.tokenIds;
      } finally { flare.dispose(); }
    }
    if (real && qwen) {
      // Exercise the public worker-backed SDK with the original tokenizer and
      // official chat template, including EOS consumption and a second request.
      const flare = await Flare.init({ backend: 'cpu', tokenizerUrl: '/original-tokenizer.json', cache: false });
      try {
        const loadStart = performance.now();
        await flare.loadModel('/real.gguf');
        result.sdk = { loadMs: performance.now() - loadStart, requests: [] };
        for (let request = 0; request < 2; request++) {
          const start = performance.now();
          const times = [];
          let streamed = '';
          const generated = await flare.chat({ messages: reference.messages,
            maxTokens: 32, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1,
            onToken: (text, id) => { streamed += text; if (id >= 0) times.push(performance.now()); } });
          const expected = reference.steps.map(s => s.token).filter(t => t !== reference.eosTokenId);
          assert(JSON.stringify(generated.tokenIds) === JSON.stringify(expected), 'SDK original-tokenizer chat tokens');
          assert(generated.stopReason === 'eos' && generated.text === streamed, 'SDK EOS and streamed assistant text');
          assert(!generated.text.includes('<think>') && !generated.text.includes('<|im_end|>'), 'Assistant output contains template tokens');
          result.sdk.requests.push({ ...generated, ttftMs: times[0] - start,
            decodeTokensPerSecond: 1000 * (times.length - 1) / (times.at(-1) - times[0]) });
          await flare.reset();
        }
      } finally { flare.dispose(); }
    }
    assert(result.errors.length === 0, 'GPU errors escaped scopes');
    result.passed = true;
  } catch (error) { result.failure = String(error); }
  finally { engine?.free(); postMessage(result); }
};
