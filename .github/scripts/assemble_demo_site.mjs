// Assemble the GitHub Pages demo site from a built flare-web.
// Usage: node .github/scripts/assemble_demo_site.mjs OUT
// The pages move from demo/ to the site root, so ../dist becomes ./dist.
import assert from 'node:assert/strict';
import { cpSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const out = process.argv[2];
assert(out, 'usage: assemble_demo_site.mjs OUT');
const web = fileURLToPath(new URL('../../flare-web', import.meta.url));
const site = resolve(out);
mkdirSync(join(site, 'pkg'), { recursive: true });
for (const page of ['index.html', 'routing.html']) {
  const html = readFileSync(join(web, 'demo', page), 'utf8');
  assert(html.includes('../dist/index.js'), `${page} no longer imports ../dist/index.js`);
  writeFileSync(join(site, page), html.replaceAll('../dist/', './dist/').replaceAll('../pkg/', './pkg/'));
}
// Deep links show the demo instead of the GitHub Pages 404 page.
cpSync(join(site, 'index.html'), join(site, '404.html'));
cpSync(join(web, 'dist'), join(site, 'dist'), { recursive: true });
for (const file of ['flare_web.js', 'flare_web.d.ts', 'flare_web_bg.wasm', 'flare_web_bg.wasm.d.ts',
  'flare_web_manifest.js', 'package.json']) cpSync(join(web, 'pkg', file), join(site, 'pkg', file));
console.log(`Demo site written to ${site}`);
