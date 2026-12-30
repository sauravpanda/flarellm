# Browser SDK demo

```sh
cd flare-web
npm ci
npm run build
python3 -m http.server 8000
```

Open `http://localhost:8000/demo/` and pick a model. Each one is pinned to a
revision and SHA-256, downloaded once and kept in the browser. To use your own
model, open "Use your own GGUF model" and enter a same-origin or CORS-enabled URL,
with its original tokenizer JSON if it needs one. Loading, parsing and generation
run in the SDK worker. Cancelling a reply keeps the model loaded.

See [the SDK guide](../README.md) for model compatibility limits and supported
options. `advanced.html` preserves the previous experimental low-level demo.

All listed models are Apache-2.0. Qwen3.5 0.8B and Granite 4.2 3B run on the GPU when
the browser has WebGPU; everything else runs on the CPU. Granite is a 2.2 GB download and
is slow without a GPU. See
[Qwen3 support](../../QWEN3.md) for its memory needs and measured results.

`.github/scripts/assemble_demo_site.mjs` builds the GitHub Pages site, and
`tests/browser/demo.mjs` tests that site in CI. Run the test with a real model:

```sh
node .github/scripts/assemble_demo_site.mjs /tmp/flare-site
DEMO_MODEL_DIR=/path/to/models node flare-web/tests/browser/demo.mjs /tmp/flare-site
```

`DEMO_MODEL_DIR` holds `SmolLM2-135M-Instruct-Q8_0.gguf` and
`smollm2-135m-instruct-tokenizer.json`, the pinned files. `DEMO_GPU_MODEL_DIR` runs the
two GPU models and the device test on this machine; it holds the pinned GGUF files of
SmolLM2 135M, Qwen3.5 and Granite plus `smollm2-tokenizer.json`, `qwen-tokenizer.json`
and `granite-tokenizer.json`.

"Test my device" runs SmolLM2 135M with a fixed prompt, five times on the CPU and then on
the GPU if there is one, and shows the medians and every run as text to copy. It sends
nothing. Only compare results with the same test version.
