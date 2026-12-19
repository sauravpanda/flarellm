// Minimal static server for the example. GET/HEAD only; every request is logged
// (method, path, size) so you can check that the app never sends text anywhere.
//   node scripts/serve.mjs [--port 8531] [--log requests.log]
import { createServer } from 'node:http';
import { createReadStream, createWriteStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { extname, join, normalize, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));
const args = process.argv.slice(2);
const option = (name, fallback) => { const i = args.indexOf(name); return i >= 0 ? args[i + 1] : fallback; };
const port = Number(option('--port', process.env.PORT || 8531));
const logFile = option('--log');
const log = logFile ? createWriteStream(logFile, { flags: 'a' }) : undefined;

const WORKER_CSP = "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; connect-src 'self'";
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json; charset=utf-8', '.jsonl': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm', '.gguf': 'application/octet-stream', '.csv': 'text/csv; charset=utf-8', '.md': 'text/markdown; charset=utf-8',
};

createServer(async (request, response) => {
  const line = `${new Date().toISOString()} ${request.method} ${request.url} content-length=${request.headers['content-length'] || 0}`;
  console.log(line); log?.write(`${line}\n`);
  if (request.method !== 'GET' && request.method !== 'HEAD') {
    response.writeHead(405, { Allow: 'GET, HEAD' }).end();
    return;
  }
  let path = decodeURIComponent(new URL(request.url, 'http://localhost').pathname);
  if (path.endsWith('/')) path += 'index.html';
  const file = normalize(join(root, path));
  if (file !== root && !file.startsWith(root + sep)) { response.writeHead(403).end(); return; }
  try {
    const info = await stat(file); // follows symlinks, so models/ may link to an existing download
    if (!info.isFile()) throw new Error('not a file');
    response.writeHead(200, {
      'Content-Type': TYPES[extname(file)] || 'application/octet-stream',
      'Content-Length': info.size,
      'Cache-Control': 'no-cache',
      // Module workers take their CSP from their own response, not the page's <meta>;
      // this keeps the inference worker unable to send data to other origins too.
      ...(extname(file) === '.js' ? { 'Content-Security-Policy': WORKER_CSP } : {}),
    });
    if (request.method === 'HEAD') { response.end(); return; }
    createReadStream(file).on('error', () => response.destroy()).pipe(response);
  } catch {
    response.writeHead(404, { 'Content-Type': 'text/plain' }).end('Not found');
  }
}).listen(port, '127.0.0.1', () => console.log(`Text assistant: http://127.0.0.1:${port}/`));
