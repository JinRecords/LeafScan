// A basic service worker that allows the app to be installable as a PWA
self.addEventListener('install', (event) => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  clients.claim();
});

self.addEventListener('fetch', (event) => {
  // We can just let the browser handle all networking by default,
  // but having a fetch listener is required for Chrome's "Add to Home Screen" prompt.
  event.respondWith(fetch(event.request).catch(() => new Response("Offline")));
});
