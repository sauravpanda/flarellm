// App-shell service worker for the offline-start check. It serves only what
// the page precached: the page, its script, the fixture and the SDK modules
// (Flare.assetUrls().modules). The WASM binary, tokenizer and model are
// deliberately absent: the SDK must read them from its own OPFS cache.
const CACHE = 'flare-offline-shell-v1';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', event => event.waitUntil(self.clients.claim()));
self.addEventListener('fetch', event => {
  if (event.request.method !== 'GET') return;
  event.respondWith(caches.open(CACHE)
    .then(cache => cache.match(event.request, { ignoreSearch: true }))
    .then(hit => hit ?? fetch(event.request)));
});
