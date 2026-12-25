# Small open-weight model survey (December 2026)

Which recently released small models (about 4B parameters or fewer) Flare
should support, and what each one needs. Surveyed on 2026-12-20.

## Method

- **Candidates.** Hugging Face Hub metadata (`/api/models`: creation date,
  license, `config.json`, file lists), trending and 30-day-likes listings for
  `text-generation`, vendor organisations, and web search for release news.
  The window is roughly March–December 2026. A few older models stay in the
  table because they are common baselines or are tracked in #448.
- **Repository check.** A 24 MiB prefix of each official or reference GGUF was
  downloaded with an HTTP Range request. It went through the repository's
  preflight inspector (`flare-loader/src/inspect.rs`, the code behind
  `Flare.inspectModel`) with the new
  `cargo run -p flarellm-loader --example inspect_gguf -- PREFIX SIZE [browser|native]`.
  Then the GGUF keys were compared with the pinned llama.cpp graph
  (`f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`) for each architecture.
- **Classes.** *Works now*: preflight accepts it and the forward pass matches
  the architecture. *Small changes*: the Llama/Qwen graph plus scalars, flags
  or a tokenizer/template. *New ops*: needs operators Flare lacks (linear
  attention, state-space or convolution layers, per-layer embeddings, sliding
  windows, MoE routing).

Flare at survey time ran Llama-style models (SmolLM2), Qwen3 dense (#540),
GPT-2 BPE tokenizers (#549) and BitNet. Qwen2, Mistral, Phi-3 and Gemma 2 had
code but no reference tests.

## Candidates

| Model (official GGUF) | Released | Sizes ≤4B | License | GGUF `general.architecture` | Differences from what Flare ran | Preflight before this work | Class |
|---|---|---|---|---|---|---|---|
| **IBM Granite 4.2** (`ibm-granite/granite-4.2-3b-GGUF`, official) | 2026-08 | 3B (40 layers, 2560 wide, GQA 40/8, head 64) | Apache-2.0 | `granite` | Llama graph plus `attention.scale` = 1/head_dim (not 1/√head_dim). Embedding, residual and logit multipliers are all 1.0. RoPE base 1e7, untied head, ChatML tokens with an empty `<think></think>` generation prompt, lone GPT-2 ByteLevel tokenizer | Unsupported architecture | **Small changes (done, see below)** |
| Qwen3.5 (`unsloth/Qwen3.5-0.8B-GGUF`; no official GGUF) | 2026-02/03 | 0.8B, 2B, 4B | Apache-2.0 | `qwen35` | Hybrid Gated DeltaNet (3 linear-attention : 1 gated full-attention), conv1d, output-gated attention, partial interleaved M-RoPE, MTP layer, multimodal wrapper | Unsupported architecture | New ops |
| Gemma 4 E2B / E4B (`ggml-org/gemma-4-E2B-it-GGUF`) | 2026-03/04 | E2B (~5 GB Q8_0), E4B | Apache-2.0 | `gemma4` | Per-layer embeddings (an extra projection table), 4:1 sliding-window/global attention, cross-layer KV sharing, partial RoPE on global layers, QK-norm, soft-capping, 262k vocabulary, audio/vision | Unsupported (also tensor type 30, BF16, which Flare has decoded since #578) | New ops (**E2B text on native CPU done, real weights unverified, see below**) |
| NVIDIA Nemotron 3.5 Bolt E2B (`…-E2B-2GB`, GGUF only) | 2026-11 | E2B | OpenMDW-1.1 | `gemma4` | Gemma 4 derivative, same as above | Unsupported | New ops |
| Liquid LFM3 (`LiquidAI/LFM3-1.7B-GGUF`) | 2026-10 | 1.7B | LFM Open License (revenue threshold) | `lfm3` | Short-convolution layers interleaved with full and sliding attention, partial RoPE, sandwich norm | Unsupported | New ops, restrictive license |
| Nanbeige 4.3 (`Nanbeige/Nanbeige4.3-3B-GGUF`) | 2026-12 | 3B (22 layers looped twice) | Apache-2.0 | `nanbeige` | Looped transformer (`num_loops` = 2 reuses every layer), 166k SentencePiece vocabulary, RoPE base 1.2e8 | Unsupported | Moderate: layer looping plus a second KV set per loop |
| Microsoft Aion 1.0 Instruct (no official GGUF) | 2026-11 | 2.3B | MIT | (custom `aion_instruct`) | Mixed sliding (2048) and full attention, YaRN on global layers only, 200k vocabulary | Not inspected (no GGUF) | New ops (sliding window, YaRN) |
| AllenAI olmicro (base only) | 2026-11 | 2.7B | Apache-2.0 | (custom `olmicro`) | Linear-attention layers 4:1, embedding norm | Not inspected (no GGUF) | New ops |
| SmolLM3 (`ggml-org/SmolLM3-3B-GGUF`) | 2025-07 (baseline) | 3B | Apache-2.0 | `smollm3` | Llama graph with NoPE every fourth layer, `/think` template | Unsupported | Small changes |
| Qwen2.5 Instruct (`Qwen/Qwen2.5-*-Instruct-GGUF`, official) | 2024-09 (#448) | 0.5B, 1.5B, 3B | Apache-2.0 (3B: Qwen research) | `qwen2` | Q/K/V biases, split-half RoPE, ChatML, Qwen2 pre-tokenizer | Accepted; WebGPU now reported unsupported | CPU verified (fixture and 0.5B); GPU needs bias support |
| Phi-3 mini 4k (`microsoft/Phi-3-mini-4k-instruct-gguf`, official) | 2024-04 (#448) | 3.8B | MIT | `phi3` | Fused QKV and gate/up tensors in GGUF, 32k SentencePiece, `<\|end\|>` turns | Accepted (browser Q4_K_M experimental: Q6_K) | Works now, unverified |
| Granite 4.0 Nano (`ibm-granite/granite-4.0-1b-GGUF`) | 2025-10 | 350M, 1B | Apache-2.0 | (`GraniteMoeHybrid`) | Mamba-2 hybrid | Not inspected | New ops |
| Ministral 3 3B | 2025-10 | 3B | Apache-2.0 | (`Mistral3ForConditionalGeneration`) | Multimodal wrapper, YaRN | Not inspected | Small to moderate |

Older models (Llama 3.2, Gemma 3, Phi-4-mini) fall outside the window. Gemma 3
also requires accepting Google's terms on the Hub. A newer Qwen4 family exists
as of December 2026, but only as a 35B-A3B MoE, so no small dense Qwen4 was
available to evaluate.

## Recommendation

1. **Granite 4.2 3B: implemented.** It is the only recent ≤4B model with an
   official GGUF, a permissive license and no new operators. The work was
   one scalar (the attention multiplier), a tokenizer variant and a chat
   template. Strict validation rejects the Granite variants Flare cannot run
   (non-unit multipliers as in Granite 3.x, MoE, biases, NoPE, RoPE scaling).
   Its 3B size means it is a **native** model. Preflight estimates a 7.9 GB
   browser peak even at Q4_K_M, beyond the 4 GiB WASM limit. See
   [GRANITE.md](../GRANITE.md).
2. **Qwen2.5 0.5B/1.5B (#448): verified on CPU.** It is older but
   browser-sized and Apache-2.0. Reference tests now cover the fixture and
   Qwen2.5-0.5B on native and WASM CPU. Verification found that the GPU paths
   drop the Q/K/V biases, so WebGPU is refused until they are implemented. Phi-3 mini is MIT and loads, but at 3.8B it is
   native-only. It belongs in the same #448 verification.
3. **Qwen3.5 0.8B/2B: the best next new architecture for the browser.** It is
   small, Apache-2.0 and strong. It needs Gated DeltaNet (a recurrent state per
   layer), short convolutions, output gating and partial M-RoPE. This is a
   significant CPU and WGSL project. Track it as its own issue.
4. **Gemma 4 E2B: native CPU, text only.** Checked against llama.cpp on small
   untrained fixtures; no released weights have been run. The browser refuses it
   ([below](#gemma-4-e2b-in-the-browser)).
5. **Defer:** Gemma 4 E4B (untested), LFM3 (convolution layers and a revenue-limited license),
   Nanbeige 4.3 (layer looping is feasible, but 3B with a 166k vocabulary is
   native-only), Aion and olmicro (no GGUF yet).

## Findings while implementing Granite

- Flare's native ARM fast SiLU (`silu_mul_into`) is not accurate enough for
  40-layer Granite. Errors compound: first-step logits were off by up to 42 and
  the greedy token was wrong. Granite now uses exact SiLU, as Qwen3 already
  did. This approximation also affects the Llama family on native ARM: the
  SmolLM2 reference notes its tolerance. (Fixed for all models with #441.)
- Chat templates must be rendered with `trim_blocks`/`lstrip_blocks`, as
  transformers does. Otherwise Granite's official template produces a leading
  newline.
- llama.cpp's `granite-docling` GGUF pre-tokenizer regex drops the final
  `\s+` alternative of the Hugging Face ByteLevel regex. Flare therefore
  requires the original `tokenizer.json` for Granite, which preflight already
  reports.

## Gemma 4 E2B in the browser

Tensor sizes come from the headers (first 24 MiB) of the published files. No
weights were downloaded.

| File | Tensor bytes | Token embedding | Per-layer table | Layers |
|---|---|---|---|---|
| `ggml-org` Q4_0 | 2,825,664,652 (2.63 GiB) | Q8_0, 427,819,008 | Q4_0, 1,321,205,760 | Q4_0, 1,047,969,792 |
| `ggml-org` Q8_0 | 4,951,677,068 (4.61 GiB) | Q8_0, 427,819,008 | Q8_0, 2,495,610,880 | Q8_0, 1,999,552,512 |
| `unsloth` Q4_0 | 3,025,557,644 (2.82 GiB) | Q4_K, 226,492,416 | Q5_K, 1,614,807,040 | Q4_0 and Q4_1, 1,045,463,040 |
| `unsloth` Q4_K_M | 3,090,917,516 (2.88 GiB) | Q4_K, 226,492,416 | Q5_K, 1,614,807,040 | Q4_K and Q6_K, 1,110,822,912 |
| `unsloth` Q4_K_S | 3,028,113,548 (2.82 GiB) | Q4_K, 226,492,416 | Q5_K, 1,614,807,040 | Q4_K and Q5_K, 1,048,018,944 |
| NVIDIA Bolt Q4_K_M | 4,078,430,348 (3.80 GiB) | Q8_0, 427,819,008 | Q8_0, 2,495,610,880 | Q4_K and Q6_K, 1,126,305,792 |

The rest of each file is a BF16 projection (27,525,120 bytes, 55 MB as f32),
norms, and in the `unsloth` files 111 MB of F32 matrices.

- **The weights of every 4-bit file fit 4 GiB on paper.** The official Q4_0 needs
  2.63 GiB, plus 75.5 MB of keys and values at 4096 tokens.
- **The current browser loader cannot load any of them.** It holds the whole file in
  WASM memory together with the weights: preflight estimates 5.4 GiB for
  the official Q4_0, 5.8–5.9 GiB for the `unsloth` files. Preflight therefore refuses Gemma 4 before the download.
- **A browser version is possible with a different loader.** Streaming each tensor
  directly into place removes the second copy. Keeping the per-layer table
  outside WASM (it is read one row per token, for example from OPFS) would leave
  about 1.4 GiB. Neither is implemented.

## Sources

- Hub model API and configs: [ibm-granite/granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b),
  [granite-4.2-3b-GGUF](https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF),
  [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B),
  [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it),
  [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B),
  [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B),
  [microsoft/Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B),
  [allenai/olmicro-2.7b-base](https://huggingface.co/allenai/olmicro-2.7b-base),
  [nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB),
  [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B).
- [Gemma 4 launch post](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/),
  [Gemma 4 E2B architecture notes](https://sebastianraschka.com/llm-architecture-gallery/models/gemma-4-e2b.md),
  [Hugging Face Qwen 4 post](https://huggingface.co/blog/qwen4).
