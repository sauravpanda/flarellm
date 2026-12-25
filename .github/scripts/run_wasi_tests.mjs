// Runs a wasm32-wasip1 test binary under Node, as a Cargo target runner:
//
//   CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings $PWD/.github/scripts/run_wasi_tests.mjs"
//
// Used to run flare-core's kernel tests inside WASM, where the SIMD128 kernels
// are compiled; `cargo test` on the host only covers the native ones.
import { readFile } from 'node:fs/promises';
import { WASI } from 'node:wasi';

const args = process.argv.slice(2);
const wasi = new WASI({ version: 'preview1', args });
const module = await WebAssembly.compile(await readFile(args[0]));
process.exitCode = wasi.start(await WebAssembly.instantiate(module, wasi.getImportObject()));
