# Liquid LFM3 (text)

Flare runs the LFM3 text architecture (`general.architecture = lfm3`) on CPU and
WebGPU, natively and in the browser. Its output matches llama.cpp on small random
models and, in Chromium, on the official 1.7B weights (Q4_K_M). They have run on one
Mac only, so preflight reports both as experimental.

## License of the weights

The official LFM3 weights are not open source in the usual sense. They are
under Liquid AI's **LFM Open License v1.0**. It does not license commercial use
by legal entities with annual revenue of 10 million US dollars or more. This is
a summary, not legal advice: read the
[license](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/f72dfe953f534820b0cbbbff63b003fd2d43ced5/LICENSE)
before you use them. This repository and its packages contain no LFM3 weights
and no Liquid AI code, and the demo does not offer the model.

## What was checked

| Check | Where | Result |
|---|---|---|
| Logits and 16 greedy tokens after prompts of 3, 8, 9 and 70 tokens (window: 8) against llama.cpp, F32 and Q8_0 | CI: native, and WASM in the packaged browser tests | All tokens equal; bounds in the [fixture README](flare-loader/tests/fixtures/lfm3/README.md) |
| Whole prompts, chunks and single tokens give the same result | CI, same tests | Same tokens, same bounds |
| Context reuse continues exactly or starts over; a full context drops its oldest tokens | CI, native | Passed |
| Damaged and unsupported files give an error, never a panic | CI, native | Passed |
| Headers of the official Q4_K_M, Q8_0 and QAD-Q4_0 files load; the embedded and the original tokenizer give the Hugging Face IDs of 11 texts | Run by hand, opt-in tests | Passed |
| Chat template: 7 conversations rendered by the official template | CI, native | Equal |
| Official 1.7B Q4_K_M in Chromium, CPU and WebGPU: greedy answers to 6 prompts, up to 64 tokens each, against llama.cpp on Metal | Run by hand | 276 of 277 compared tokens equal on both; the other is a near-tie (0.013) |

Against llama.cpp on the CPU, which rounds activations, 156 of 159 compared tokens are
equal. The other three are near-ties too, with gaps of at most 0.12 between the two best
log-probabilities. An answer is not compared after its first difference.

Speed on a busy M1 Max with a 128-token prompt, ten rounds
([experiment 19](docs/experiments.md#19-four-more-released-models-in-the-browser)):

| | CPU | WebGPU |
|---|---:|---:|
| First token | 7.2 s | 0.43 s |
| Writing | 6.3 tokens/s | 54 tokens/s |
| WASM memory | 1.20 GB | 1.42 GB |

Not checked:

- The official weights natively, or as Q8_0 or Q4_0. The opt-in test
  `real_lfm3_reference` is ready for it.
- Computers other than one Apple M1 Max, and browsers other than Chromium.

llama.cpp's own LFM3 log-probabilities differ from transformers on long prompts
([ggml-org/llama.cpp#33977](https://github.com/ggml-org/llama.cpp/issues/33977),
open in December 2026). Flare is compared with llama.cpp, so it would share such
a difference.

## Scope

- **Layers:** short convolutions, full attention and sliding-window attention
  with separate rotary bases, partial rotation (`rope_freqs`), Q/K norms, output
  gates and optional sandwich norms.
- **Rejected at load:** decision models (`d1`, non-causal), RoPE scaling,
  mixture-of-experts, Hadamard-folded weights, images and audio, and any tensor
  or shape this version does not know.
- **Weights:** quantized matrices, the embedding included, stay packed. F32, F16
  and BF16 run as f32.
- **Context:** the state only moves forward. A prompt that extends the whole
  previous context continues it. Any other prompt starts over, so editing an
  earlier message costs a full prefill. Speculative decoding is off.
- **Tokenizer:** the original `tokenizer.json` (required in the browser) or, in
  native hosts, the vocabulary in the GGUF.
- **Chat:** `ChatTemplate::Lfm3` is the official template's text subset without
  thinking. Tools and thinking mode are not implemented.
- **Browser:** the context is 512 tokens unless `contextLength` asks for more.
  For the official Q4_K_M file at 512 tokens, preflight estimates a WASM peak of
  1.2 GiB, and 2.0 GiB for Q8_0, below the 4 GiB limit. With the copy that the page
  holds while loading, both exceed the default 2 GiB budget, so `memory.fits` is
  false. The Q4_K_M file was loaded in Chromium; Q8_0 was not.
- **WebGPU:** prompts and generation run on the GPU with one readback per step,
  and the context stays there. Keys and values are f16 where the device allows.
  Logits differ slightly from the CPU for quantized files, because the CPU rounds
  activations and the GPU does not. If a weight or the context does not fit the
  device's buffer limits, `init_gpu()` returns false and the CPU is used.
- **Native:** the server and CLI load it. The iOS/macOS engine still accepts
  Qwen3 only.

## Use from Rust

```rust
use flare_core::{chat::{ChatMessage, ChatTemplate, Role}, model::Model, tokenizer::{BpeTokenizer, Tokenizer}};
use flare_loader::{mmap::open_gguf, weights::load_model_weights_zero_copy};

let (gguf, source) = open_gguf("LFM3-1.7B-Q4_K_M.gguf")?;
let mut config = gguf.to_model_config()?;   // Architecture::Lfm3
config.max_seq_len = 4096;                  // memory grows with use, up to this
let mut model = Model::new(config, load_model_weights_zero_copy(&gguf, source)?.weights);

let tokenizer = BpeTokenizer::from_json(&std::fs::read_to_string("tokenizer.json")?)?;
let prompt = ChatTemplate::Lfm3.apply(&[ChatMessage { role: Role::User, content: "What is the capital of France?".into() }]);
let logits = model.forward_prefill(&tokenizer.encode(&prompt)?);
```
