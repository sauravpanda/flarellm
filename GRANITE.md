# Granite 4.2

Flare runs the official **ibm-granite/granite-4.2-3b** GGUF files: Q8_0 on native
CPU, and Q4_K_M in Chromium on the CPU and WebGPU. Both use the original
`tokenizer.json`. Greedy output matches llama.cpp, except for one near-tie on
WebGPU (see [Reference results](#reference-results)).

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
- Browser model: `granite-4.2-3b-Q4_K_M.gguf` from the same repository, 2,244,011,552
  bytes, SHA-256 `e0406663965846ae22a403456eb826ccce5f450840491f71952f18a7cb78e7d5`.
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
  accepts it. The official file was run in Chromium 145 on a busy M1 Max, ten rounds
  with the CPU and GPU taking turns:

  | 128-token prompt, then 12 tokens | CPU | WebGPU | WebGPU against CPU (95% CI) |
  |---|---:|---:|---:|
  | First token | 15.5 s | 1.0 s | 13.6× sooner (10.9–17.0) |
  | Tokens per second after that | 3.1 | 33.2 | 10.7× faster (10.5–10.9) |
  | WASM memory | 2.61 GB | 2.79 GB | |

  The GPU also holds its own copy of the layers, about 1.9 GB. Through the SDK, a
  second start loaded the model from the browser's storage (OPFS) in 6 to 9 seconds
  without fetching it again. `memory.fits` stays false, because it compares with a
  cautious 2 GiB budget. Other browsers and GPUs have not been tried with this file.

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

### Q4_K_M in Chromium

The reference is llama.cpp b8680 on CPU, with the three prompts above and two longer
answers of 64 tokens each.

| Backend | Greedy tokens that match | First difference |
|---|---|---|
| WASM CPU | 147 of 147 | None |
| WebGPU | 133 of the 134 compared | "our" instead of "when" at token 51 of one answer, which was not compared further |

llama.cpp's own log-probabilities for those two words differ by only 0.035. Rounding
decides such a tie: on the CPU, reading the same prompt in two pieces also changes the
word. For tokens the reference gives at least 5%, log-probabilities differ by at most
0.93 (CPU) and 0.72 (WebGPU). llama.cpp uses different kernels, so this is a coarse check.

Reproduce with [`benchmarks/granite_browser.mjs`](benchmarks/granite_browser.mjs).
For the native results, see [flare-loader/tests/fixtures/granite/README.md](flare-loader/tests/fixtures/granite/README.md).
