# Granite 4.2

Flare runs the official **ibm-granite/granite-4.2-3b Q8_0 GGUF on native CPU**,
using its original `tokenizer.json`. Greedy output matches a pinned llama.cpp
reference. WASM and WebGPU run the same architecture code, verified on a small
fixture. The 3B model itself has not been run in a browser (see below).

```rust
use flare_core::{chat::{ChatMessage, ChatTemplate, Role}, model::Model, tokenizer::{BpeTokenizer, Tokenizer}};
use flare_loader::{mmap::open_gguf, weights::load_model_weights_zero_copy};

let (gguf, source) = open_gguf("granite-4.2-3b-Q8_0.gguf")?;
let mut config = gguf.to_model_config()?;   // Architecture::Granite
config.max_seq_len = 4096;                  // the trained 131,072 would preallocate a 21 GB f32 KV cache
let loaded = load_model_weights_zero_copy(&gguf, source)?;
let mut model = Model::new(config, loaded.weights);
model.set_raw_weights(loaded.raw_layers.ok_or("no packed layers")?);
if let Some(e) = loaded.token_embedding { model.set_quantized_token_embedding(e)?; }
if let Some(o) = loaded.output { model.set_quantized_output_weight(o)?; }

let tokenizer = BpeTokenizer::from_json(&std::fs::read_to_string("tokenizer.json")?)?;
let prompt = ChatTemplate::Granite.apply(&[ChatMessage { role: Role::User, content: "What is the capital of France?".into() }]);
let ids = tokenizer.encode(&prompt)?;       // no BOS; EOS is <|im_end|> (100257)
let logits = model.forward_prefill(&ids);
```

Pinned files:

- Model: `ibm-granite/granite-4.2-3b-GGUF` revision
  `c40945d71cd90f249a56985e8155551a9188dc30`, `granite-4.2-3b-Q8_0.gguf`,
  3,892,651,552 bytes, SHA-256
  `fbe986738041418e26de9e123ba740cb654931f85bf572a71bd01f9e6b85e53d`.
- Tokenizer and chat template: `ibm-granite/granite-4.2-3b` revision
  `4e9c275e232f10211ec88644d106a1f6a1b60e06`. `tokenizer.json` SHA-256
  `883975314d58743726347caaf2c32ac89afd5ad57222cffbc4f052f2ab27b2d7`.

Granite 4.2 is Apache-2.0. No weights are in this repository or package.

## Scope

- **Supported:** dense `general.architecture = granite` GGUF, the Llama graph
  (GQA, SwiGLU, RMSNorm, NORM/adjacent-pair RoPE over the whole head) with
  `granite.attention.scale` replacing `1/sqrt(head_dim)`. Granite 4.2 3B uses
  1/64 with head_dim 64. The loader restores Q/K rows exactly as for Llama.
  Queries are multiplied by `attention_scale * sqrt(head_dim)` before the
  shared attention kernels. RoPE is linear, so this is exact on every CPU
  path.
- **Rejected at load** (instead of silently wrong): non-unit
  `embedding_scale`/`residual_scale`/`logit_scale` (Granite 3.x), MoE and
  shared experts, attention/FFN biases, `rope_freqs`, RoPE scaling, partial
  RoPE, NoPE (`rope.scaling.finetuned = false`). Granite 4.0 hybrid Mamba
  (`granitehybrid`) is a different architecture and is unsupported.
- **Tokenizer:** the original `tokenizer.json` with a lone GPT-2 ByteLevel
  pre-tokenizer. Every added token, including the non-special `<think>`, is
  matched whole, as Hugging Face does. The GGUF-embedded vocabulary is not
  used: llama.cpp's `granite-docling` regex differs from the HF one at trailing
  whitespace.
- **Chat:** `ChatTemplate::Granite` is the official template's text-only
  subset with `enable_thinking=false`. That means an always-present (possibly
  empty) system turn, trimmed assistant turns, reasoning stripped from turns
  before the last user message, and `<|im_start|>assistant\n<think></think>`
  as the generation prompt. Tools, documents, `reasoning_effort` and thinking
  mode are not implemented.
- **Native CPU:** uses exact SiLU. The native ARM fast SiLU used at the time
  compounded over 40 layers and changed the first greedy token. Set
  `max_seq_len` yourself, as with Qwen3.
- **WebGPU:** experimental; ask for it with `backend: 'webgpu'`. Prompts and
  generation both run on the GPU. The fixture matches llama.cpp in browser CI
  and on an Apple M1 Max.
- **Browser:** the browser context is capped at 512 tokens, as for Qwen3.
  Q4_K_M needs about 2.6 GB of WASM memory, below the 4 GiB ceiling, so the SDK
  accepts it. **The real 3B model has not been run in a browser yet.** Memory and
  speed were measured in Chromium with a stand-in file that has the real header
  and tensor sizes but filler weights, on a busy M1 Max:

  | 128-token prompt, then 24 tokens | CPU | WebGPU |
  |---|---:|---:|
  | First token | 15.2 s | 1.0 s |
  | Tokens per second after that | 3.3 | 33 |
  | WASM memory | 2.61 GB | 2.79 GB |

  These are single sessions of four runs each, without a statistical test. The
  first GPU run took 1.7 s to the first token, because shaders are compiled then.
  The GPU also holds its own copy of the layers. `memory.fits` stays false,
  because it compares with a cautious 2 GiB budget.

## Reference results

The reference is pinned llama.cpp `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`:
CPU, 4 threads, f16 KV, 256-token context. Flare uses the same file, the
original-tokenizer IDs and greedy sampling. Prompts were rendered by the
official Jinja template (transformers settings `trim_blocks`/`lstrip_blocks`,
`enable_thinking=false`).

| Prompt | Reference and Flare output | Decisions incl. EOS | Native max logit error |
|---|---|---:|---:|
| What is the capital of France? | The capital of France is Paris. | 8 | 0.5223 |
| Reply with exactly the word hello. | hello | 2 | 0.6546 |
| (system: You are a concise assistant.) What is 2 + 2? | 2 + 2 = 4. | 9 | 0.8117 |

Both the memory-mapped zero-copy loader and the copying loader match all 19
decisions. The bound is `0.8 + 0.02 * |reference|` on every 384th logit plus
each step's reference top ten. This is a coarse cross-kernel check, not a
precision claim. Tokenizer IDs match Hugging Face `tokenizers` 0.22.2 exactly
for the three prompts and eight edge-case strings.

Reproduce: see [flare-loader/tests/fixtures/granite/README.md](flare-loader/tests/fixtures/granite/README.md).
