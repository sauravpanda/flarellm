// Gemma 4 on WASM CPU or WebGPU against llama.cpp, in a disposable worker. The fixtures
// are described in flare-loader/tests/fixtures/gemma4/README.md. The per-layer
// table is never loaded: the engine reads its rows from the file.
import { Flare, ModelManager } from './node_modules/@sauravpanda/flare/dist/index.js';
import init, { FlareEngine, FlareProgressiveLoader, FlareTokenizer } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';

const assert = (value, message) => { if (!value) throw new Error(message); };
const url = '/gemma4-reference/e2b-q4_0.gguf';
const BOUND = 1; // The README explains it.
const failure = async run => {
  try { await run(); } catch (error) { return `${error.code ?? ''} ${error.message}`.trim(); }
  return 'no error';
};

function begin(bytes) {
  const loader = FlareEngine.begin_load(bytes);
  const table = loader.file_backed_tensor;
  assert(loader.tensor_name(table) === 'per_layer_token_embd.weight', `Tensor ${table} stays in the file`);
  for (let i = 0; i < loader.total_tensors; i++) {
    if (i === table) continue;
    const start = loader.tensor_byte_offset(i);
    loader.load_tensor(i, bytes.subarray(start, start + loader.tensor_byte_length(i)));
  }
  return loader;
}

let dispatches = 0;

/** Largest logit error when every step continues the reference's own tokens. */
async function compare(engine, { promptIds, steps }, chunk, gpu) {
  let worst = 0;
  const ids = [...promptIds];
  engine.reset();
  for (const [step, { token, logits: expected }] of steps.entries()) {
    engine.reset_stream();
    dispatches = 0;
    const reused = engine.begin_stream_reusing(new Uint32Array(ids), 1, 0, 1, 0, 1, 0);
    assert(reused === (step ? ids.length - 1 : 0), `step ${step}: reused ${reused} tokens`);
    if (gpu) {
      while (!await engine.prefill_step_async(chunk)) { /* next chunk */ }
      await engine.next_token_async();
      assert(dispatches >= 8, `step ${step}: only ${dispatches} GPU dispatches`);
    } else {
      while (!engine.prefill_step(chunk)) { /* next chunk */ }
      engine.next_token();
    }
    const logits = engine.last_logits;
    assert(logits.length === expected.length, `step ${step}: ${logits.length} logits`);
    expected.forEach((value, i) => {
      const error = Math.abs(logits[i] - value);
      assert(error <= BOUND, `prompt ${promptIds.length}, chunk ${chunk}, step ${step}: logit ${i} is off by ${error}`);
      worst = Math.max(worst, error);
    });
    ids.push(token);
  }
  return worst;
}

const opfs = () => new Promise(resolve => {
  const worker = new Worker('./opfs-probe.mjs', { type: 'module' });
  worker.onmessage = ({ data }) => { worker.terminate(); resolve(data); };
  worker.onerror = event => { worker.terminate(); resolve({ usable: false, reason: event.message }); };
});

self.onmessage = async ({ data: { gpu } }) => {
  const result = { passed: false, errors: [] };
  if (gpu) {
    const requestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (descriptor) {
      const device = await requestDevice.call(this, descriptor);
      device.addEventListener('uncapturederror', ({ error }) => result.errors.push(error.message));
      return device;
    };
    const dispatch = GPUComputePassEncoder.prototype.dispatchWorkgroups;
    GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...args) { dispatches++; return dispatch.apply(this, args); };
  }
  try {
    await init();
    const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
    const reference = await (await fetch('/gemma4-reference/e2b-q4_0.json')).json();
    let reads = 0, broken = false;
    const engine = begin(bytes).finalize_with_file((offset, length) => {
      reads++;
      if (broken) throw new Error('the file is gone');
      return bytes.slice(offset, offset + length);
    });
    const tokenizer = FlareTokenizer.from_json(await (await fetch('/tokenizer.json')).text());
    const promptIds = tokenizer.encode('Hel');
    tokenizer.free();
    let expected;
    try {
      if (gpu) assert(await engine.init_gpu(), 'Gemma 4 must run on WebGPU');
      result.maxAbsoluteError = 0;
      for (const item of reference.cases) {
        for (const chunk of [512, 7]) result.maxAbsoluteError = Math.max(result.maxAbsoluteError, await compare(engine, item, chunk, gpu));
      }
      assert(reads > 0, 'The table was not read from the file');

      // A failed read is an error, never a token, and leaves a usable engine.
      const start = () => { engine.reset(); engine.begin_stream_chunked(promptIds, 6, 0, 1, 0, 1, 0); };
      start();
      broken = true;
      assert(/the file is gone/.test(await failure(() => engine.prefill_step_async(16))), 'Prefill must report the failed read');
      assert(engine.stream_done && engine.stream_stop_reason === 'error', `Stop reason ${engine.stream_stop_reason}`);
      broken = false;
      start();
      while (!await engine.prefill_step_async(16)) { /* next chunk */ }
      await engine.next_token_async();
      broken = true;
      assert(/the file is gone/.test(await failure(() => engine.next_token_async())), 'Decoding must report the failed read');
      if (!gpu) assert(/the file is gone/.test(await failure(() => engine.generate_tokens(promptIds, 3))), 'Generation must report the failed read');
      broken = false;
      start();
      while (!await engine.prefill_step_async(16)) { /* next chunk */ }
      expected = [];
      while (expected.length < 6) expected.push(await engine.next_token_async());
      const { backend } = JSON.parse(engine.backend_info());
      assert(backend === (gpu ? 'webgpu' : 'cpu'), `Finished on ${backend}`);
    } finally { engine.free(); }

    // Ways to load that would copy the whole file.
    assert(/too large for WASM memory/.test(await failure(() => FlareEngine.load(bytes))), 'load() must refuse');
    assert(/stored file/.test(await failure(() => begin(bytes).finalize())), 'finalize() must refuse');
    const progressive = new FlareProgressiveLoader(url);
    assert(/stored file/.test(await failure(() => progressive.load(() => {}))), 'The progressive loader must refuse');
    progressive.free();
    const other = new Uint8Array(await (await fetch('/gemma4-reference/e2b-f32.gguf')).arrayBuffer());
    assert(/official E2B Q4_0/.test(await failure(() => FlareEngine.begin_load(other))), 'Other formats must be refused');

    // The public SDK, which reads the table from the origin-private file system.
    const storage = await opfs();
    const load = async (config, run) => {
      let downloaded = false;
      const flare = await Flare.init({ backend: gpu ? 'webgpu' : 'cpu', tokenizerUrl: '/tokenizer.json', cache: true, ...config,
        onProgress: (_loaded, _total, { asset }) => { downloaded ||= asset === 'model'; } });
      try { await run(flare, () => downloaded); } finally { flare.dispose(); }
    };
    await load({ cache: false }, async (flare, downloaded) => {
      const report = await flare.inspectModel(url);
      const { cpu, webgpu } = report.compatibility;
      assert(cpu.status === 'experimental' && (!gpu || webgpu.status === 'experimental') && report.requiresStoredFile,
        `Preflight ${JSON.stringify(report.compatibility)}`);
      const message = await failure(() => flare.loadModel(url));
      assert(/^LOAD.*set cache: true/.test(message) && !downloaded(), `Without cache: ${message}`);
      const refused = await failure(() => flare.loadModel('/gemma4-reference/e2b-f32.gguf'));
      assert(/^LOAD.*official E2B Q4_0/.test(refused) && !downloaded(), `Other formats: ${refused}`);
    });
    if (storage.usable) {
      await load({}, async flare => {
        const { contextLength } = await flare.loadModel(url);
        assert(contextLength === 512, `Context ${contextLength}`);
        const request = { prompt: 'Hel', maxTokens: 6, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1, reuseContext: false };
        const { tokenIds } = await flare.generate(request);
        assert(tokenIds.length && JSON.stringify(tokenIds) === JSON.stringify(expected), `SDK tokens ${tokenIds} != ${expected}`);
        await new ModelManager().delete(new URL(url, location.href).href);
        // Browsers may keep an open file readable; if not, the read is an error.
        const outcome = await failure(async () => {
          const again = await flare.generate(request);
          assert(JSON.stringify(again.tokenIds) === JSON.stringify(expected), `wrong tokens ${again.tokenIds}`);
        });
        assert(/^(no error|GENERATE cannot read model weights)/.test(outcome), `After deleting the file: ${outcome}`);
        assert(!outcome.includes('JsValue'), `Unreadable message: ${outcome}`);
        result.afterDeletingTheFile = outcome;
      });
      result.sdk = 'passed';
    } else {
      await load({}, async (flare, downloaded) => {
        const message = await failure(() => flare.loadModel(url));
        assert(/^LOAD.*not available here/.test(message) && !downloaded(), `Without OPFS: ${message}`);
      });
      result.sdk = `refused before the download: ${storage.reason}`;
    }
    if (storage.usable) {
      // Later checks start from empty storage.
      const root = await navigator.storage.getDirectory();
      for await (const name of root.keys()) await root.removeEntry(name, { recursive: true });
    }
    assert(!result.errors.length, `GPU errors: ${result.errors}`);
    result.passed = true;
  } catch (error) { result.failure = String(error); }
  postMessage(result);
};
