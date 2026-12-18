// Pack this repository's flare-web (after `wasm-pack build flare-web --target web`
// and `npm run build:sdk --prefix flare-web`) and install the tarball, so the
// example consumes exactly what `npm install @sauravpanda/flare` would ship.
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const example = fileURLToPath(new URL('..', import.meta.url));
const sdk = fileURLToPath(new URL('../../../flare-web/', import.meta.url));
for (const file of ['pkg/flare_web_bg.wasm', 'dist/index.js', 'dist/worker.js']) {
  if (!existsSync(join(sdk, file))) {
    throw new Error(`flare-web/${file} is missing. Run "wasm-pack build flare-web --target web" and "npm ci --prefix flare-web && npm run build:sdk --prefix flare-web" from the repository root first.`);
  }
}
const vendor = join(example, 'vendor');
await mkdir(vendor, { recursive: true });
const [packed] = JSON.parse(execFileSync('npm', ['pack', '--json', '--pack-destination', vendor], { cwd: sdk, encoding: 'utf8' }));
execFileSync('npm', ['install', '--no-save', '--no-audit', '--no-fund', join(vendor, packed.filename)], { cwd: example, stdio: 'inherit' });
console.log(`Installed ${packed.name}@${packed.version} from ${packed.filename}`);
