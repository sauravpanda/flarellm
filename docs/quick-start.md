# Quick start: a chat page from the npm package

You need Node.js 18 or later, Python 3 (as a small web server) and a current
browser. There is no build step.

**1. Install the package in an empty folder.**

```bash
mkdir flare-hello && cd flare-hello
npm init -y
npm install @sauravpanda/flare
```

**2. Save this as `index.html` in that folder.**

```html
<!doctype html>
<meta charset="utf-8">
<title>Flare quick start</title>
<form id="form">
  <input id="message" value="What is the capital of France?" size="50">
  <button id="send" disabled>Send</button>
</form>
<p id="status">Starting…</p>
<pre id="output" style="white-space: pre-wrap"></pre>

<script type="importmap">
  { "imports": { "@sauravpanda/flare": "./node_modules/@sauravpanda/flare/dist/index.js" } }
</script>
<script type="module">
  import { Flare } from '@sauravpanda/flare';

  const huggingFace = 'https://huggingface.co';
  const modelUrl = `${huggingFace}/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf`;
  const tokenizerUrl = `${huggingFace}/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json`;

  const element = id => document.getElementById(id);
  const status = text => { element('status').textContent = text; };

  try {
    const flare = await Flare.init({
      backend: 'cpu', // 'webgpu' uses the GPU, where the browser supports it
      cache: true,    // keep the model in the browser for the next visit
      tokenizerUrl,
      onProgress: (loaded, total, { asset }) => {
        if (asset === 'model' && total) status(`Loading the model: ${Math.floor(100 * loaded / total)}%`);
      },
    });
    await flare.loadModel(modelUrl);
    status('Ready');
    element('send').disabled = false;

    element('form').addEventListener('submit', async event => {
      event.preventDefault();
      element('send').disabled = true;
      element('output').textContent = '';
      status('Writing…');
      try {
        await flare.chat({
          message: element('message').value,
          maxTokens: 100,
          onToken: text => { element('output').textContent += text; },
        });
        status('Ready');
      } catch (error) {
        status(`Error: ${error.message}`);
      }
      element('send').disabled = false;
    });
  } catch (error) {
    status(`Error: ${error.message}`);
  }
</script>
```

**3. Start a web server in the folder.** Opening the file directly doesn't work,
because browsers block modules and workers there.

```bash
python3 -m http.server 8000
```

**4. Open <http://localhost:8000>.** The first visit downloads the model
(145 MB). When the page says "Ready", press **Send**. The answer appears word by
word. Nothing you type leaves your computer.

## Good to know

- SmolLM2-135M is tiny, so its answers are often wrong. It's here to show that
  everything works. [QWEN3.md](../QWEN3.md) has a better model.
- The model runs in a worker, so the page stays responsive.
- With a bundler, drop the import map. The bundler must support
  module workers created with `new URL('./worker.js', import.meta.url)`.
- On a public site, use HTTPS: the cache and WebGPU need it.

Next: the [browser SDK guide](../flare-web/README.md) covers conversations,
cancelling, offline use, JSON output and tools.
