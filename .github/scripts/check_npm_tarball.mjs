// Check what `npm publish` would upload for @sauravpanda/flare.
// Usage: node .github/scripts/check_npm_tarball.mjs flare-web [--require-unpublished]
// Run after the WASM build and `npm run build:sdk`. Read-only: it packs with
// --dry-run and, with --require-unpublished, queries the registry.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const directory = resolve(process.argv[2] || 'flare-web');
const manifest = JSON.parse(readFileSync(resolve(directory, 'package.json'), 'utf8'));
const [packed] = JSON.parse(execFileSync('npm', ['pack', '--dry-run', '--json', '--ignore-scripts'],
  { cwd: directory, encoding: 'utf8' }));
const files = new Set(packed.files.map(file => file.path));

// Every export target and the files the SDK loads at run time must ship.
const exportTargets = Object.values(manifest.exports)
  .flatMap(entry => typeof entry === 'string' ? [entry] : Object.values(entry))
  .map(path => path.replace(/^\.\//, ''));
const required = [...exportTargets, manifest.types, manifest.main,
  'pkg/flare_web_bg.wasm', 'pkg/flare_web_manifest.js', 'dist/models.js', 'dist/errors.js', 'dist/sha256.js',
  'README.md', 'LICENSE'];
for (const path of required) assert(files.has(path), `Missing from tarball: ${path}`);

// Nothing from the source tree, tests or build caches.
const forbidden = /(^|\/)(src|js|tests|node_modules|target|scripts)\/|\.rs$|\.tsbuildinfo$|\.gguf$|\.map$/;
const unexpected = [...files].filter(path => forbidden.test(path));
assert.deepEqual(unexpected, [], `Unexpected files in tarball: ${unexpected.join(', ')}`);

// The WASM manifest must describe the WASM that ships (the SDK verifies it at run time).
const wasm = packed.files.find(file => file.path === 'pkg/flare_web_bg.wasm');
const wasmManifest = readFileSync(resolve(directory, 'pkg/flare_web_manifest.js'), 'utf8');
assert(wasmManifest.includes(String(wasm.size)), 'pkg/flare_web_manifest.js does not match the packed WASM size; rerun npm run build:sdk');

// Size guard: the release-mode WASM is ~2.3 MB; a much larger tarball means debug
// symbols or stray files.
assert(packed.size < 4 * 1024 * 1024, `Tarball is ${packed.size} bytes (limit 4 MiB)`);

if (process.argv.includes('--require-unpublished')) {
  let published = [];
  try {
    published = JSON.parse(execFileSync('npm', ['view', manifest.name, 'versions', '--json'], { encoding: 'utf8' }));
  } catch (error) {
    if (!/E404/.test(String(error.stderr ?? error))) throw error;
  }
  assert(!published.includes(manifest.version), `${manifest.name}@${manifest.version} is already published`);
}

console.log(`${packed.name}@${packed.version}: ${packed.entryCount} files, ${packed.size} bytes packed, ${packed.unpackedSize} unpacked`);
for (const file of packed.files) console.log(`  ${String(file.size).padStart(9)}  ${file.path}`);
