// Place the pinned model and tokenizer in ./models and verify their SHA-256.
//   node scripts/fetch-model.mjs                       download from the pinned revisions
//   node scripts/fetch-model.mjs --gguf a.gguf --tokenizer tokenizer.json   link existing files
//   node scripts/fetch-model.mjs --model smollm2-135m                     another pinned model (src/config.js)
import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, rename, rm, stat, symlink } from 'node:fs/promises';
import { resolve } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';
import { MODEL as DEFAULT, MODELS } from '../src/config.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const args = process.argv.slice(2);
const option = name => { const i = args.indexOf(name); return i >= 0 ? resolve(args[i + 1]) : undefined; };
const local = { gguf: option('--gguf'), tokenizer: option('--tokenizer') };
const modelId = args.includes('--model') ? args[args.indexOf('--model') + 1] : undefined;
const MODEL = modelId ? MODELS[modelId] : DEFAULT;
if (!MODEL) throw new Error(`Unknown --model ${modelId}; one of ${Object.keys(MODELS).join(', ')}`);

async function sha256(path) {
  const hash = createHash('sha256');
  await pipeline(createReadStream(path), hash);
  return hash.digest('hex');
}

await mkdir(resolve(root, 'models'), { recursive: true });
for (const key of ['gguf', 'tokenizer']) {
  const spec = MODEL[key];
  const target = resolve(root, spec.path);
  const existing = await stat(target).catch(() => undefined);
  if (existing && await sha256(target) === spec.sha256) { console.log(`ok   ${spec.path}`); continue; }
  await rm(target, { force: true });
  if (local[key]) {
    if (await sha256(local[key]) !== spec.sha256) throw new Error(`${local[key]} does not match pinned SHA-256 ${spec.sha256}`);
    await symlink(local[key], target);
    console.log(`link ${spec.path} -> ${local[key]}`);
    continue;
  }
  console.log(`get  ${spec.remote} (${(spec.bytes / 1048576).toFixed(1)} MB)`);
  const response = await fetch(spec.remote);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${spec.remote}`);
  const partial = `${target}.partial`;
  await pipeline(Readable.fromWeb(response.body), createWriteStream(partial));
  const digest = await sha256(partial);
  if (digest !== spec.sha256) { await rm(partial); throw new Error(`Checksum mismatch for ${spec.path}: ${digest}`); }
  await rename(partial, target);
  console.log(`ok   ${spec.path}`);
}
