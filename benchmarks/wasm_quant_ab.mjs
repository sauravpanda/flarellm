// Compare two GGUF files on the packaged WASM engine, in alternating rounds.
//
//   node benchmarks/wasm_quant_ab.mjs PACKAGE_DIR A.gguf B.gguf OUT.json [rounds] [prompt] [generate] [PACKAGE_B]
//
// PACKAGE_B runs side B on another build of the engine, to compare two builds.
// Each model lives in its own worker thread and WASM memory; only one runs at a
// time. The prompt is a fixed pseudo-random token sequence. Process CPU time is
// recorded next to wall time because background load barely affects it, and the
// engine is single-threaded.
import { createHash } from 'node:crypto';
import { readFile, writeFile } from 'node:fs/promises';
import { cpus, loadavg } from 'node:os';
import { resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';

if (!isMainThread) {
  const { packageDir, model, prompt, generate } = workerData;
  const pkg = resolve(packageDir, 'pkg');
  const wasm = await import(pathToFileURL(`${pkg}/flare_web.js`));
  const binary = await readFile(`${pkg}/flare_web_bg.wasm`);
  const wasm_sha256 = createHash('sha256').update(binary).digest('hex');
  const { memory } = await wasm.default({ module_or_path: binary });
  const engine = wasm.FlareEngine.load_with_context(new Uint8Array(await readFile(model)), prompt + generate + 8);
  let seed = 1;
  const ids = Uint32Array.from({ length: prompt }, () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    return 100 + seed % 5000;
  });
  const clock = work => {
    const cpu = process.cpuUsage(), start = performance.now();
    work();
    const used = process.cpuUsage(cpu);
    return { wall_ms: performance.now() - start, cpu_ms: (used.user + used.system) / 1000 };
  };
  parentPort.on('message', () => {
    engine.reset();
    engine.begin_stream_chunked(ids, generate + 1, 0, 1, 0, 1, 0);
    const prefill = clock(() => { while (!engine.prefill_step(64)); });
    engine.next_token();
    const tokens = [];
    const decode = clock(() => {
      for (let token; tokens.length < generate && (token = engine.next_token()) !== undefined;) tokens.push(token);
    });
    parentPort.postMessage({ prefill, decode, decoded: tokens.length, tokens });
  });
  parentPort.postMessage({ ready: true, wasm_sha256, wasm_heap_bytes: memory.buffer.byteLength });
} else {
  const [packageDir, a, b, out, rounds = 10, prompt = 64, generate = 16, packageB = packageDir] = process.argv.slice(2);
  if (!out) throw new Error('usage: wasm_quant_ab.mjs PACKAGE_DIR A.gguf B.gguf OUT [rounds] [prompt] [generate] [PACKAGE_B]');
  const answer = worker => new Promise((done, fail) => {
    const settle = (finish, value) => { worker.off('message', ok); worker.off('error', bad); finish(value); };
    const ok = value => settle(done, value), bad = error => settle(fail, error);
    worker.on('message', ok); worker.on('error', bad);
  });
  const models = {};
  for (const [name, model, dir] of [['a', a, packageDir], ['b', b, packageB]]) {
    const worker = new Worker(fileURLToPath(import.meta.url),
      { workerData: { packageDir: dir, model, prompt: Number(prompt), generate: Number(generate) } });
    models[name] = { worker, file: model.split('/').pop(), ...await answer(worker) };
  }
  const run = name => { const reply = answer(models[name].worker); models[name].worker.postMessage(null); return reply; };
  const loadStart = loadavg(), samples = [];
  await run('a'); await run('b'); // warm-up, dropped
  for (let round = 1; round <= Number(rounds); round++) {
    const sample = { round };
    for (const name of round % 2 ? ['a', 'b'] : ['b', 'a']) sample[name] = await run(name);
    samples.push(sample);
    console.log(round, ...['prefill', 'decode'].map(k => `${k} b/a speed ${(sample.a[k].cpu_ms / sample.b[k].cpu_ms).toFixed(2)}`),
      `a ${sample.a.prefill.cpu_ms.toFixed(0)}+${sample.a.decode.cpu_ms.toFixed(0)} ms`);
  }
  const { version } = JSON.parse(await readFile(resolve(packageDir, 'package.json')));
  await writeFile(out, JSON.stringify({ schema: 1, tool: 'wasm_quant_ab', package: `@sauravpanda/flare@${version}`,
    date: new Date().toISOString().slice(0, 10), runtime: `Node ${process.version}`, cpu: cpus()[0].model,
    load_avg_start: loadStart, load_avg_end: loadavg(), prompt_tokens: Number(prompt), generated_tokens: Number(generate),
    a: { file: models.a.file, wasm_sha256: models.a.wasm_sha256, wasm_heap_bytes: models.a.wasm_heap_bytes },
    b: { file: models.b.file, wasm_sha256: models.b.wasm_sha256, wasm_heap_bytes: models.b.wasm_heap_bytes }, rounds: samples }, null, 1) + '\n');
  await Promise.all(Object.values(models).map(m => m.worker.terminate()));
}
