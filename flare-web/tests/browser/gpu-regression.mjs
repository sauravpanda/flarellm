// Run only in a dedicated module worker. Fault injection stays inside this worker.
import init, { FlareEngine, FlareTokenizer } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';
const assert = (value, message) => { if (!value) throw new Error(message); };
self.onmessage = async ({ data: { mode = 'normal', synthetic = false } }) => {
  const result = { mode, errors: [], devices: [] };
  let engine, tokenizer;
  try {
    const requestAdapter = GPU.prototype.requestAdapter;
    GPU.prototype.requestAdapter = async function (...args) {
      const adapter = await requestAdapter.apply(this, args);
      if (adapter && mode === 'adapter16') {
        const limits = adapter.limits;
        Object.defineProperty(adapter, 'limits', { value: new Proxy(limits, {
          get(target, key) { return key === 'maxComputeWorkgroupStorageSize' ? 16384 : Reflect.get(target, key, target); },
        }) });
      }
      return adapter;
    };
    const requestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (descriptor) {
      if (mode.endsWith('f32')) descriptor.requiredFeatures = descriptor.requiredFeatures.filter(f => f !== 'shader-f16');
      if (mode === 'device16') descriptor.requiredLimits.maxComputeWorkgroupStorageSize = 16384;
      const device = await requestDevice.call(this, descriptor);
      result.devices.push({ adapterStorage: this.limits.maxComputeWorkgroupStorageSize,
        requestedStorage: descriptor.requiredLimits.maxComputeWorkgroupStorageSize,
        features: [...device.features], deviceStorage: device.limits.maxComputeWorkgroupStorageSize });
      device.addEventListener('uncapturederror', ({ error }) => result.errors.push(error.message));
      return device;
    };
    let injected = false;
    const pipeline = GPUDevice.prototype.createComputePipeline;
    GPUDevice.prototype.createComputePipeline = function (descriptor) {
      if (mode === 'pipeline' && descriptor.label?.startsWith('prefill_attention')) {
        descriptor.compute.entryPoint = 'injected_missing_entry_point';
        injected = true;
      }
      return pipeline.call(this, descriptor);
    };
    const dispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups;
    // `pipeline` and `dispatch` fail the first GPU prefill, `dispatch-decode` the first decode step.
    let dispatches = 0, decoding = false;
    GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) {
      dispatches++;
      if (!injected && (mode === 'dispatch' || (mode === 'dispatch-decode' && decoding))) { args[0] = 65536; injected = true; }
      return dispatch.apply(this, args);
    };
    await init();
    if (mode === 'fixture' || mode === 'fixture-f32') {
      engine = FlareEngine.load(new Uint8Array(await (await fetch('/fixture.gguf')).arrayBuffer()));
      const steps = async chunk => {
        engine.reset();
        const prompt = new Uint32Array([2, 4, 7]);
        dispatches = 0;
        if (chunk) {
          engine.begin_stream_chunked(prompt, 5, 0, 1, 0, 1, 0);
          while (!await engine.prefill_step_async(chunk)) { /* next chunk */ }
        } else await engine.begin_stream_with_params_async(prompt, 5, 0, 1, 0, 1, 0);
        const usesGpu = JSON.parse(engine.backend_info()).backend === 'webgpu';
        assert(dispatches > 0 === usesGpu, `Prefill made ${dispatches} GPU dispatches, WebGPU active: ${usesGpu}`);
        const output = [];
        while (!engine.stream_done) {
          const token = await engine.next_token_async();
          assert(token !== undefined, 'Fixture must generate all steps');
          output.push({ token, logits: engine.last_logits });
        }
        return output;
      };
      const cpu = await steps();
      assert(await engine.init_gpu(), 'Fixture GPU initialization failed');
      const compare = gpu => cpu.map((reference, index) => {
        const actual = gpu[index];
        assert(cpu.length === 5 && gpu.length === 5, 'Compare multiple decode steps');
        assert(reference.logits.length === 128 && actual.logits.length === 128, 'Compare the entire vocabulary');
        assert(reference.token === actual.token, 'Fixture context diverged');
        assert(actual.logits.some(v => Math.abs(v) > 0.01), 'Fixture output must be nonzero');
        let maxAbsoluteError = 0;
        for (let i = 0; i < reference.logits.length; i++) {
          const a = actual.logits[i], b = reference.logits[i];
          const delta = Math.abs(a - b);
          assert(Number.isFinite(a) && Number.isFinite(b), 'Fixture logits must be finite');
          assert(delta <= 0.002 + 0.002 * Math.abs(b), `Fixture step ${index}, logit ${i}: ${a} vs ${b}`);
          maxAbsoluteError = Math.max(maxAbsoluteError, delta);
        }
        return { token: actual.token, maxAbsoluteError };
      });
      result.steps = compare(await steps());
      result.chunkedSteps = compare(await steps(2));
      assert(result.errors.length === 0, 'Fixture GPU errors escaped scopes');
      result.passed = true;
      return;
    }
    engine = FlareEngine.load(new Uint8Array(await (await fetch('/model.gguf')).arrayBuffer()));
    tokenizer = FlareTokenizer.from_json(await (await fetch('/tokenizer.json')).text());
    const generate = async () => {
      engine.reset();
      decoding = false;
      await engine.begin_stream_with_params_async(tokenizer.encode(synthetic ? 'Hel' : 'Hello'), synthetic ? 5 : 8, 0, 1, 0, 1, 0);
      decoding = true;
      const run = { ids: [], logits: [] };
      try {
        while (!engine.stream_done) {
          const token = await engine.next_token_async();
          if (token === undefined) break;
          run.ids.push(token);
          const logits = engine.last_logits;
          run.logits.push({ finite: logits.every(Number.isFinite), nonzero: logits.filter(x => x !== 0).length,
            min: Math.min(...logits), max: Math.max(...logits) });
        }
      } catch (error) { run.error = String(error); }
      run.text = tokenizer.decode(new Uint32Array(run.ids));
      return run;
    };
    result.cpu = await generate();
    assert(!result.cpu.error && result.cpu.ids.length === (synthetic ? 5 : 8), 'CPU baseline failed');
    result.initialized = await engine.init_gpu();
    if (mode === 'adapter16') {
      assert(!result.initialized && result.devices.length === 0, 'Insufficient adapter must fail before requesting a device');
    } else {
      assert(result.initialized, 'GPU initialization failed');
      // Which optional WebGPU features (shader-f16, subgroups) the device uses.
      result.backendInfo = JSON.parse(engine.backend_info());
      assert(result.backendInfo.backend === 'webgpu' && typeof result.backendInfo.gpu_features === 'object'
        && result.backendInfo.gpu_features !== null, 'backend_info must report gpu_features on WebGPU');
      result.gpu = await generate();
      if (mode === 'normal') {
        assert(!result.gpu.error && result.gpu.ids.length === (synthetic ? 5 : 8), 'Multiple GPU decode steps must succeed');
        assert(result.gpu.logits.every(x => x.finite && x.nonzero > 0), 'Meaningful model logits must be finite and nonzero');
      } else if (mode === 'device16') {
        // The kernels need no more workgroup storage than WebGPU guarantees.
        assert(!result.gpu.error && JSON.stringify(result.gpu.ids) === JSON.stringify(result.cpu.ids),
          'A device with default workgroup storage must decode');
        assert(JSON.parse(engine.backend_info()).backend === 'webgpu', 'The GPU must stay active');
      } else if (mode === 'pipeline' || mode === 'dispatch') {
        assert(injected, 'The fault must be injected');
        assert(!result.gpu.error && JSON.stringify(result.gpu.ids) === JSON.stringify(result.cpu.ids),
          'A failed GPU prefill must continue on the CPU');
        assert(JSON.parse(engine.backend_info()).backend === 'cpu', 'Failed GPU context must be discarded');
      } else {
        assert(result.gpu.ids.length === 1 && result.gpu.error, 'Failure must reject after the prefill token, without emitting a failed token');
        assert(engine.stream_done && engine.stream_stop_reason === 'error', 'Failed stream must stop');
        assert(engine.last_logits.length === 0, 'Failed stream must clear stale logits');
        assert(JSON.parse(engine.backend_info()).backend === 'cpu', 'Failed GPU context must be discarded');
        result.recovery = await generate();
        assert(JSON.stringify(result.recovery.ids) === JSON.stringify(result.cpu.ids), 'CPU recovery must restart with a fresh context');
      }
    }
    assert(result.errors.length === 0, 'GPU errors escaped their scopes');
    result.passed = true;
  } catch (error) { result.failure = String(error); }
  finally { engine?.free(); tokenizer?.free(); postMessage(result); }
};
