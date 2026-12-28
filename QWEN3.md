# Qwen3

Flare supports the official **Qwen/Qwen3-0.6B Q8_0 GGUF with its original
JSON tokenizer** on native CPU and browser WASM CPU. Browser chat defaults to
non-thinking mode. Use the packaged demo's **Use Qwen3-0.6B Q8_0** button, or:

```js
import { Flare } from '@sauravpanda/flare';

const flare = await Flare.init({
  backend: 'cpu',
  tokenizerUrl: 'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json',
  cache: false,
});
await flare.loadModel('https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf');
const answer = await flare.chat({
  message: 'What is the capital of France?',
  maxTokens: 32,
  temperature: 0, topP: 1, topK: 0, repeatPenalty: 1,
  onToken: text => console.log(text),
});
console.log(answer.text);
flare.dispose();
```

This needs `@sauravpanda/flare` 0.4.0 or later; 0.2.21 does not include it. See [SDK setup](flare-web/README.md) for module workers,
import maps/bundlers, CORS and serving `dist/` and `pkg/`. The sample uses greedy
sampling to reproduce the recorded reference, not as a universal sampling
recommendation. No model weights are included in the package or repository.

## 4-bit and 1.7B models (native CPU)

On native CPU, `NativeEngine` (crate `flarellm-native`) also runs **Q4_0** and
**Q4_K_M** files, and models up to **Qwen3-1.7B**. Weights stay packed and
memory-mapped. Measured on an M1 Max with 64 generated tokens; the last column
compares 32 greedy tokens on one prompt with llama.cpp (#568):

| File | Decode | Peak RSS | Against llama.cpp |
|---|---:|---:|---|
| Qwen3-0.6B Q8_0 | 33.7 tok/s | 740 MB | identical |
| Qwen3-0.6B Q4_0 | 32.3 tok/s | 493 MB | identical |
| Qwen3-0.6B Q4_K_M | 39.4 tok/s | 509 MB | first 21 words identical, then a near-tie flips |
| Qwen3-1.7B Q4_K_M | 22.5 tok/s | 1,185 MB | identical |

The real files are an opt-in test (`flare-native/tests/q4.rs`); CI runs a small
synthetic 4-bit model. In Chromium a Q4_0 Qwen3-0.6B matches llama.cpp on WebGPU for all 200
tokens compared; on the CPU one near-tie differs
([experiment 21](docs/experiments.md#21-q4_0-files-of-other-models-in-the-browser)). The browser CPU
reads Q4_0 prompts 2.1× faster since [experiment 22](docs/experiments.md#22-faster-q4_0-prompts-on-the-cpu).

## Scope and memory (0.6B Q8_0)

- Dense Qwen3-0.6B: 28 layers, hidden size 1,024, FFN 3,072, 16 Q heads and 8 KV
  heads, **head_dim 128** (Q projection width 2,048), vocabulary 151,936.
- Head-shared Q/K RMSNorm precedes full split-half RoPE. Epsilon is 1e-6;
  RoPE base is 1,000,000 with no scaling. No attention biases. SiLU is computed
  without the existing native ARM approximation. Embedding/output storage is
  shared with copy-on-write mutation semantics. In the browser and the native
  engine the logits projection reads the file's packed Q8_0 embedding (~165 MB)
  instead of a 622 MB f32 matrix.
- The browser caps total context at **512 tokens** by default, including prompt
  and output. Reserve output space and use short histories. An explicit SDK
  `contextLength` (or `FlareEngine.load_with_context`) replaces this default,
  up to the model's context; each extra token costs 224 KiB of f32 KV cache.
  The [text assistant](examples/text-assistant/) uses 1,024. The source config's 40,960
  positions and model card's 32,768 context are not browser memory guarantees.
  Native callers should also override `max_seq_len` before constructing a model;
  validation uses 256. A 512-position f32 KV cache alone is 112 MiB.
- The model download is **639,446,688 bytes** (639 MB / 610 MiB), plus the
  tokenizer. Measured WASM linear memory after loading is 1,084,948,480 bytes
  (1.01 GiB); it was 2.19 GiB up to 0.5.0. That excludes JS buffers and browser
  overhead and is not a peak process-memory measurement. Without `cache: true`
  the SDK also holds the downloaded file in memory while loading.
  Cache Storage is optional and needs additional disk space. Mobile devices
  and low-memory tabs have not been validated.
- WebGPU execution is **experimental**; ask for it with `backend: 'webgpu'`. The
  fixture matches the pinned llama.cpp reference on software adapters in CI and on
  an Apple M1 Max, where Qwen3-0.6B Q8_0 was also compared with the CPU. Other
  physical GPUs are untested. Greedy replies can differ from the CPU's where two
  tokens are nearly tied. `Flare.decide()` needs the CPU backend.
- The supported tokenizer implements the exact official NFC and Split→ByteLevel
  sequence, including array-form merges and added thinking tokens. Other
  explicit pipelines are rejected. Encoding inserts no BOS. The official GGUF
  disables automatic BOS, and EOS `<|im_end|>` (151645) or `<|endoftext|>` (151643) is consumed
  by the SDK, not emitted.
- Chat supports text system/user/assistant messages with `enable_thinking=false`.
  It appends the official empty thinking block and strips historical reasoning
  as the official text-only template does. Tool calling uses the official template's
  `<tool_call>` format ([TOOLS.md](TOOLS.md)). It does not execute arbitrary Jinja
  or provide a thinking-mode API/reasoning parser. Raw prompt
  generation is available, but thinking-mode behavior is not certified.
- F32, Q8_0, Q4_0, Q4_1, Q4_K and Q6_K layer tensors are accepted for this
  architecture; other formats are rejected. Qwen3 SafeTensors
  auto-inference is rejected because config semantics cannot be inferred from
  shapes. MoE, multimodal models and custom classifier heads remain unsupported. Qwen3.5 is a
  [separate architecture](docs/model-survey.md). An
  experimental CPU [bounded-decision API](DECISIONS.md) is available separately.

## Reference results

Pinned llama.cpp CPU is the independent logit/token oracle. The exact same
Q8_0 file, original-tokenizer IDs and greedy sampling are used by Flare.

| Prompt | Reference and Flare output | Decisions including EOS | Browser max logit error |
|---|---|---:|---:|
| What is the capital of France? | The capital of France is **Paris**. | 10 | 0.6910 |
| Reply with exactly the word hello. | Hello! | 3 | 0.6173 |
| What is 2 + 2? | 2 + 2 = 4. | 9 | 0.5846 |

All 22 decisions match in native ARM CPU and the installed npm package in
Playwright Chromium **145.0.7632.6**, macOS. The instruction prompt demonstrates
reference parity but fails the requested exact wording in both engines. These
three prompts are not a broad instruction-following or factuality evaluation.

Browser checks compare all 151,936 logits at each step, with the documented
`0.8 + 0.02 * abs(reference)` bound. Native committed real-model checks compare
selected logits. The small redistributable two-layer fixture compares every
logit over 16 decisions with a tighter bound, separate from this coarse
real-model smoke test. Normal, chunked, f32 and raw-attachment routes are tested
on the fixture. Actual Q8_0 normal/chunked loads and two SDK chat requests with
reset pass for all three prompts. Existing Llama layout/tokenizer/GPU tests
retain their previous tolerances.

Observed localhost SDK load was 1.26–1.41 seconds, TTFT 4.49–4.81 seconds, and
decode 3.11–3.18 tokens/second with the original f32-activation kernels. These
are single-host observations from short prompts, excluding internet download
time. No stable performance threshold is claimed.

CPU decode and prefill now use the same kernels as the other Q8_0 models:
activations are quantized to Q8_0 per 32-element block (as llama.cpp's CPU
`vec_dot_q8_0_q8_0` does) and multiplied by the packed weights with NEON SDOT
or WASM SIMD128, and the output head is Q8_0. Against the same pinned
llama.cpp references the largest observed logit error is 0.598 natively
(0.618 before) and 0.42–0.68 in Chromium across the three prompts, inside the
unchanged `0.8 + 0.02 * abs(reference)` bound, with every greedy token
matching. The typed-decision reference in `evaluations/decision` also stays
inside its bounds: maximum candidate-logit error 0.77 and score error 0.09
(previously 0.18 / 0.02), with 31 of 32 native winners and 32 of 32 browser
winners matching llama.cpp; the native miss is a near-tie. The
memory-mapped native engine (`NativeEngine`, FlareKit) runs the same kernels
on the mapped bytes, but multiplies Q/K/V and gate/up as separate matvecs
instead of building fused copies, which keeps peak RSS near 1.2x the file
size at some decode-speed cost. On the same loaded host, back to back, the
browser reference runner
decoded 4.5–7.9 steps/s versus 0.7–1.1 before, and prefill of the 19-token
prompt fell from 14–23 s to 1.5–4.6 s. Local Chrome through browser-harness
was not used; the browser actually executed was the isolated automated Chromium
runner. See the validation record for software GPU fallback checks.

## Provenance and reproduction

The model and tokenizer are published by Qwen under **Apache-2.0**. See the
[official model](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
and [official quantization](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/23749fefcc72300e3a2ad315e1317431b06b590a).
Their revisions/checksums, converter audit, Transformers source pin, reference
client and regeneration commands are in
[the numerical fixture README](flare-loader/tests/fixtures/qwen3/README.md) and
[the tokenizer fixture README](flare-core/tests/fixtures/qwen3/README.md).
The upstream GGUF does not identify its original converter commit; that gap is
explicitly recorded rather than attributed to the audit converter.

After building WASM/SDK, install the actual package and run the existing harness:

```sh
node .github/scripts/check_wasm_package.mjs /tmp/flare-consumer
python3 flare-web/tests/browser/make_ci_fixture.py /tmp/flare-consumer
REFERENCE_ARCHITECTURE=qwen3 \
REFERENCE_MODEL_GGUF=/path/to/Qwen3-0.6B-Q8_0.gguf \
REFERENCE_LOGITS_JSON=/path/to/Qwen3-0.6B-Q8_0.0.reference.json \
ORIGINAL_TOKENIZER_JSON=/path/to/tokenizer.json \
BROWSER_ARTIFACTS=/tmp/qwen-browser \
node flare-web/tests/browser/run.mjs /tmp/flare-consumer
```

Repeat with `.1.reference.json` and `.2.reference.json`; `--gpu` exercises
SwiftShader regressions plus Qwen3's deliberate CPU fallback. Ordinary CI runs
only the committed small fixtures, with no model download. The actual model
checks are opt-in. The **CPU non-thinking typed-decision baseline** is documented in
[DECISIONS.md](DECISIONS.md); NanoJev evaluation remains separate.
