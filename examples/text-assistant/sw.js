// Offline cache for the application shell, SDK, WASM and tokenizer.
// The ~145 MB GGUF is NOT stored here: the SDK caches it itself (OPFS, verified
// against the pinned size and SHA-256), so the service worker passes model
// requests straight through instead of duplicating them.
const VERSION = 'text-assistant-v2';
const SHELL = [
  './',
  './index.html',
  './styles.css',
  './src/app.js',
  './src/config.js',
  './src/tasks.js',
  './node_modules/@sauravpanda/flare/dist/index.js',
  './node_modules/@sauravpanda/flare/dist/worker.js',
  './node_modules/@sauravpanda/flare/dist/protocol.js',
  './node_modules/@sauravpanda/flare/dist/errors.js',
  './node_modules/@sauravpanda/flare/dist/models.js',
  './node_modules/@sauravpanda/flare/dist/sha256.js',
  './node_modules/@sauravpanda/flare/pkg/flare_web.js',
  './node_modules/@sauravpanda/flare/pkg/flare_web_bg.wasm',
  './models/smollm2-135m-instruct-tokenizer.json',
];

self.addEventListener('install', event => {
  event.waitUntil(caches.open(VERSION).then(cache => cache.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) {
      if (key.startsWith('text-assistant-') && key !== VERSION) await caches.delete(key);
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  // Only same-origin GETs are handled; the page's CSP forbids other origins anyway.
  if (event.request.method !== 'GET' || url.origin !== location.origin) return;
  if (url.pathname.endsWith('.gguf')) return;
  // Network first so edits show up during development; cache when offline or the server is down.
  event.respondWith((async () => {
    const cache = await caches.open(VERSION);
    try {
      const response = await fetch(event.request);
      if (response.ok && url.pathname.match(/\.(html|css|js|json|wasm)$|\/$/)) cache.put(event.request, response.clone());
      return response;
    } catch (error) {
      const cached = await cache.match(event.request, { ignoreSearch: true });
      if (cached) return cached;
      throw error;
    }
  })());
});
