// Layer formats without their own fixture, in a disposable worker: the
// llama.cpp-checked rope fixture (Q8_0 layers) is re-encoded in the page, so no
// further binaries are committed. On the CPU the browser loader runs F16 as f32,
// converts Q5_0 to Q8_0 and keeps Q4_0 packed. The GPU run covers Q4_0 only.
import { Flare } from './node_modules/@sauravpanda/flare/dist/index.js';
import init, { FlareEngine } from './node_modules/@sauravpanda/flare/pkg/flare_web.js';

const assert = (value, message) => { if (!value) throw new Error(message); };
const F32 = 0, F16 = 1, Q4_0 = 2, Q5_0 = 6, Q8_0 = 8;
const isLayerMatrix = name => /^blk\.\d+\.(attn|ffn)_(?!norm)/.test(name);

function halfBits(value) {
  const bits = new Uint32Array(new Float32Array([value]).buffer)[0];
  const sign = (bits >>> 16) & 0x8000, exponent = ((bits >>> 23) & 0xff) - 112;
  if (exponent <= 0) return sign; // tiny weights become zero
  assert(exponent < 31, `${value} is out of range for F16`);
  return sign | ((exponent << 10) + (((bits & 0x7fffff) + 0x1000) >>> 13));
}
function halfValue(bits) {
  const exponent = (bits >>> 10) & 31, fraction = bits & 1023;
  const magnitude = exponent ? 2 ** (exponent - 15) * (1 + fraction / 1024) : fraction * 2 ** -24;
  return bits & 0x8000 ? -magnitude : magnitude;
}

// ggml Q8_0: f16 scale, 32 i8.
function decodeQ8(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length), out = new Float32Array(bytes.length / 34 * 32);
  for (let b = 0; b < bytes.length / 34; b++) {
    const scale = halfValue(view.getUint16(b * 34, true));
    for (let j = 0; j < 32; j++) out[b * 32 + j] = scale * view.getInt8(b * 34 + 2 + j);
  }
  return out;
}
function encodeF16(weights) {
  const view = new DataView(new ArrayBuffer(weights.length * 2));
  weights.forEach((w, i) => view.setUint16(i * 2, halfBits(w), true));
  return new Uint8Array(view.buffer);
}
// ggml Q4_0: f16 scale, then the nibbles of weights j and j + 16 in byte j. Also
// returns the values it stands for.
function encodeQ4(weights) {
  const view = new DataView(new ArrayBuffer(weights.length / 32 * 18)), values = new Float32Array(weights.length);
  for (let b = 0; b < weights.length / 32; b++) {
    const block = weights.subarray(b * 32, b * 32 + 32), at = b * 18;
    const max = block.reduce((m, w) => Math.abs(w) > Math.abs(m) ? w : m, 0);
    const bits = halfBits(max / -8), scale = halfValue(bits);
    const q = Array.from(block, w => Math.min(15, Math.max(0, Math.floor((scale ? w / scale : 0) + 8.5))));
    view.setUint16(at, bits, true);
    for (let j = 0; j < 16; j++) view.setUint8(at + 2 + j, q[j] | q[j + 16] << 4);
    q.forEach((v, j) => { values[b * 32 + j] = scale * (v - 8); });
  }
  return { bytes: new Uint8Array(view.buffer), values };
}
// ggml Q5_0: f16 scale, 32 high bits, then the low nibbles of weights j and
// j + 16 in byte j. Also returns the values it stands for.
function encodeQ5(weights) {
  const view = new DataView(new ArrayBuffer(weights.length / 32 * 22)), values = new Float32Array(weights.length);
  for (let b = 0; b < weights.length / 32; b++) {
    const block = weights.subarray(b * 32, b * 32 + 32), at = b * 22;
    const max = block.reduce((m, w) => Math.abs(w) > Math.abs(m) ? w : m, 0);
    const bits = halfBits(max / -16), scale = halfValue(bits);
    const q = Array.from(block, w => Math.min(31, Math.max(0, Math.floor((scale ? w / scale : 0) + 16.5))));
    view.setUint16(at, bits, true);
    view.setUint32(at + 2, q.reduce((high, v, j) => high + (v >> 4) * 2 ** j, 0), true);
    for (let j = 0; j < 16; j++) view.setUint8(at + 6 + j, (q[j] & 15) | (q[j + 16] & 15) << 4);
    q.forEach((v, j) => { values[b * 32 + j] = scale * (v - 16); });
  }
  return { bytes: new Uint8Array(view.buffer), values };
}

function parse(file) {
  const view = new DataView(file.buffer, file.byteOffset, file.length);
  let at = 8;
  const u32 = () => { at += 4; return view.getUint32(at - 4, true); };
  const u64 = () => { at += 8; return Number(view.getBigUint64(at - 8, true)); };
  const string = () => { const length = u64(); at += length; return new TextDecoder().decode(file.subarray(at - length, at)); };
  const sizes = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8];
  const skip = type => {
    if (type === 8) string();
    else if (type === 9) { const item = u32(), count = u64(); for (let i = 0; i < count; i++) skip(item); }
    else at += sizes[type];
  };
  const tensorCount = u64(), metadataCount = u64();
  for (let i = 0; i < metadataCount; i++) { string(); skip(u32()); }
  const table = at, tensors = [];
  for (let i = 0; i < tensorCount; i++) {
    const start = at, name = string(), dimensions = Array.from({ length: u32() }, u64), typeAt = at, type = u32(), offset = u64();
    const elements = dimensions.reduce((a, b) => a * b, 1);
    assert(type === F32 || type === Q8_0, `Unexpected fixture type ${type}`);
    tensors.push({ name, entry: file.slice(start, typeAt), type, offset, length: type === F32 ? elements * 4 : elements / 32 * 34 });
  }
  const data = Math.ceil(at / 32) * 32;
  for (const t of tensors) t.bytes = file.slice(data + t.offset, data + t.offset + t.length);
  return { header: file.slice(0, table), tensors };
}

/** The fixture with each tensor replaced by `convert(tensor)` ({ type, bytes }) where that returns one. */
function transcode({ header, tensors }, convert) {
  const parts = [header], data = [];
  let size = header.length, offset = 0;
  for (const tensor of tensors) {
    const { type, bytes } = convert(tensor) ?? tensor;
    const tail = new DataView(new ArrayBuffer(12));
    tail.setUint32(0, type, true); tail.setBigUint64(4, BigInt(offset), true);
    parts.push(tensor.entry, new Uint8Array(tail.buffer));
    size += tensor.entry.length + 12;
    const padded = new Uint8Array(Math.ceil(bytes.length / 32) * 32); padded.set(bytes);
    data.push(padded); offset += padded.length;
  }
  parts.push(new Uint8Array(Math.ceil(size / 32) * 32 - size), ...data);
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) { out.set(part, at); at += part.length; }
  return out;
}

function load(path, bytes) {
  if (path === 'bulk') return FlareEngine.load(bytes);
  const loader = FlareEngine.begin_load(bytes);
  for (let i = 0; i < loader.total_tensors; i++) {
    const start = Number(loader.tensor_byte_offset(i));
    loader.load_tensor(i, bytes.subarray(start, start + Number(loader.tensor_byte_length(i))));
  }
  return loader.finalize();
}
async function run(path, bytes, promptIds, count, gpu = false) {
  const engine = load(path, bytes);
  try {
    if (gpu) assert(await engine.init_gpu(), 'Required WebGPU adapter unavailable');
    await engine.begin_stream_with_params_async(new Uint32Array(promptIds), count, 0, 1, 0, 1, 0);
    const steps = [];
    while (steps.length < count) steps.push({ token: await engine.next_token_async(), logits: Array.from(engine.last_logits) });
    if (gpu) assert(JSON.parse(engine.backend_info()).backend === 'webgpu', 'The run must finish on WebGPU');
    return steps;
  } finally { engine.free(); }
}

self.onmessage = async ({ data: { gpu = false } }) => {
  const result = { passed: false, gpu, cases: [], errors: [] };
  try {
    if (gpu) {
      const request = GPUAdapter.prototype.requestDevice;
      GPUAdapter.prototype.requestDevice = async function (descriptor) {
        const device = await request.call(this, descriptor);
        device.addEventListener('uncapturederror', ({ error }) => result.errors.push(error.message));
        return device;
      };
    }
    await init();
    const reference = await (await fetch('/rope-reference/reference.json')).json();
    const fixture = parse(new Uint8Array(await (await fetch('/rope-reference/gqa.gguf')).arrayBuffer()));
    const encoders = { [Q4_0]: encodeQ4, [Q5_0]: encodeQ5 };
    const as = (type, matches) => tensor => {
      if (!matches(tensor.name)) return undefined;
      const weights = decodeQ8(tensor.bytes);
      return { type, bytes: type === F16 ? encodeF16(weights) : encoders[type](weights).bytes };
    };
    // Q4_0 and Q5_0 change the weights, so their reference is the same values as
    // f32 on the CPU, decoded here rather than by Flare.
    const asValues = (type, matches) => tensor => matches(tensor.name)
      ? { type: F32, bytes: new Uint8Array(encoders[type](decodeQ8(tensor.bytes)).values.buffer) } : undefined;
    const one = name => name === 'blk.1.ffn_down.weight';
    const steps = reference.steps.length;
    const f32 = (type, matches) => run('bulk', transcode(fixture, asValues(type, matches)), reference.promptIds, steps);
    const cases = [
      ['Q4_0 layers', Q4_0, isLayerMatrix],
    ];
    if (!gpu) cases.push(
      ['one Q4_0 layer matrix among Q8_0', Q4_0, one],
      ['F16 layers', F16, isLayerMatrix],
      ['one F16 layer matrix among Q8_0', F16, one],
      ['Q5_0 layers', Q5_0, isLayerMatrix],
      ['one Q5_0 layer matrix among Q8_0', Q5_0, one],
    );
    const backend = gpu ? 'webgpu' : 'cpu';
    const flare = await Flare.init({ backend, tokenizerUrl: '/tokenizer.json', cache: false });
    try {
      for (const [name, type, matches] of cases) {
        const bytes = transcode(fixture, as(type, matches));
        const expected = type === F16 ? reference.steps : await f32(type, matches);
        // As in flare-loader/tests/layer_formats.rs: the packed CPU kernels round
        // activations. The GPU does not.
        const tolerance = type === F16 ? reference.tolerance : { absolute: gpu ? 5e-3 : 0.08, relative: 0 };
        let maxAbsoluteError = 0, stepsCompared = steps;
        // Each GPU engine compiles its shaders again, slow on a software adapter.
        for (const path of gpu ? ['bulk'] : ['bulk', 'chunked']) {
          const actual = await run(path, bytes, reference.promptIds, steps, gpu);
          let compared = 0;
          for (const { token, logits } of actual) {
            const want = expected[compared], where = `${name}, ${path}: step ${compared++}`;
            assert(logits.length === want.logits.length, 'Vocabulary size');
            logits.forEach((logit, i) => {
              const delta = Math.abs(logit - want.logits[i]);
              const bound = tolerance.absolute + tolerance.relative * Math.abs(want.logits[i]);
              assert(delta <= bound, `${where} logit ${i}: ${logit} vs ${want.logits[i]} (bound ${bound})`);
              maxAbsoluteError = Math.max(maxAbsoluteError, delta);
            });
            if (token === want.token) continue;
            // Rounding may flip a near-tie of the CPU runs; the contexts
            // differ from there on. The llama.cpp tokens must all match.
            const lead = want.logits[want.token] - want.logits[token];
            assert(!gpu && type !== F16 && lead <= 2 * tolerance.absolute, `${where} token ${token} != ${want.token} (lead ${lead})`);
            break;
          }
          assert(compared > 6, `${name}, ${path}: only ${compared} steps compared`);
          stepsCompared = Math.min(stepsCompared, compared);
        }
        // The public worker SDK; "Hel" encodes to the reference prompt IDs.
        const url = URL.createObjectURL(new Blob([bytes]));
        try {
          const report = await flare.inspectModel(url);
          assert(report.compatibility[backend].status === 'supported', `${name}: preflight ${JSON.stringify(report.compatibility)}`);
          await flare.loadModel(url);
          const { tokenIds } = await flare.generate({ prompt: 'Hel', maxTokens: 6, temperature: 0, topP: 1, topK: 0, repeatPenalty: 1 });
          assert(JSON.stringify(tokenIds) === JSON.stringify(expected.slice(0, 6).map(s => s.token)), `${name}: SDK tokens ${tokenIds}`);
        } finally { URL.revokeObjectURL(url); }
        result.cases.push({ name, reference: type === F16 ? 'llama.cpp' : 'same values as f32', stepsCompared, maxAbsoluteError });
      }
    } finally { flare.dispose(); }
    assert(result.errors.length === 0, `GPU errors: ${result.errors}`);
    result.passed = true;
  } catch (error) { result.failure = String(error); }
  postMessage(result);
};
