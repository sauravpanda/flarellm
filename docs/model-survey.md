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
| Qwen3.5 (`unsloth/Qwen3.5-0.8B-GGUF`; no official GGUF) | 2026-02/03 | 0.8B, 2B, 4B | Apache-2.0 | `qwen35` | Hybrid Gated DeltaNet (3 linear-attention : 1 gated full-attention), conv1d, output-gated attention, partial interleaved M-RoPE, MTP layer, multimodal wrapper | Unsupported architecture | **New ops: text on CPU and WebGPU done, see below** |
| Gemma 4 E2B / E4B (`ggml-org/gemma-4-E2B-it-GGUF`) | 2026-03/04 | E2B (~5 GB Q8_0), E4B | Apache-2.0 | `gemma4` | Per-layer embeddings (an extra projection table), 4:1 sliding-window/global attention, cross-layer KV sharing, partial RoPE on global layers, QK-norm, soft-capping, 262k vocabulary, audio/vision | Unsupported (also tensor type 30, BF16, which Flare has decoded since #578) | New ops (**E2B text on CPU done, see below**) |
| NVIDIA Nemotron 3.5 Bolt E2B (`…-E2B-2GB`, GGUF only) | 2026-11 | E2B | OpenMDW-1.1 | `gemma4` | Gemma 4 derivative, same as above | Unsupported | New ops |
| Liquid LFM3 (`LiquidAI/LFM3-1.7B-GGUF`) | 2026-10 | 1.7B | LFM Open License (revenue threshold) | `lfm3` | Short-convolution layers interleaved with full and sliding attention, partial RoPE, sandwich norm | Unsupported | Verified on CPU and WebGPU, with the official weights in Chromium; restrictive license |
| Nanbeige 4.3 (`Nanbeige/Nanbeige4.3-3B-GGUF`) | 2026-12 | 3B (22 layers looped twice) | Apache-2.0 | `nanbeige` | Looped transformer (`num_loops` = 2 reuses every layer), 166k SentencePiece vocabulary, RoPE base 1.2e8 | Unsupported | Moderate: layer looping plus a second KV set per loop. **Verified on CPU and WebGPU, with the official weights in Chromium** |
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
   Its 3B size means it is a **native** model. At the time of
   the survey its Q4_K_M needed more than the 4 GiB WASM limit; since then the
   browser loader needs about 2.6 GB for it. See
   [GRANITE.md](../GRANITE.md).
2. **Qwen2.5 0.5B/1.5B (#448): verified on CPU.** It is older but
   browser-sized and Apache-2.0. Reference tests now cover the fixture and
   Qwen2.5-0.5B on native and WASM CPU. Verification found that the GPU paths
   drop the Q/K/V biases, so WebGPU is refused until they are implemented. Phi-3 mini is MIT and loads, but at 3.8B it is
   native-only. It belongs in the same #448 verification.
3. **Qwen3.5 0.8B/2B: the best next new architecture for the browser.** It is
   small, Apache-2.0 and strong. It needs Gated DeltaNet (a recurrent state per
   layer), short convolutions, output gating and partial M-RoPE. **Text
   is implemented** on CPU and WebGPU; see
   [what was verified](#qwen35-what-was-verified).
4. **Defer:** Gemma 4 E4B (untested), Aion and olmicro (no GGUF yet).
5. **LFM3 1.7B: implemented on CPU and WebGPU, official Q4_K_M verified in
   Chromium.**
   Random F32 and Q8_0 fixtures match llama.cpp natively and in the browser, and
   the official file headers and tokenizer were checked. The
   weights are under the LFM Open License v1.0, whose commercial use is limited
   by revenue, so the demo does not offer the model. See [LFM3.md](../LFM3.md).
6. **Nanbeige 4.3 3B: implemented on CPU and WebGPU, official Q4_K_M verified in
   Chromium.** See below.
7. **Gemma 4 E2B: implemented on CPU and WebGPU, text only, official Q4_0 verified in
   Chromium.** Also checked against llama.cpp on small untrained fixtures. The browser accepts
   only the official Q4_0 layout ([below](#gemma-4-e2b-in-the-browser)).

## Nanbeige 4.3: what was verified

Nanbeige 4.3 3B is implemented for CPU and WebGPU, native and browser
(`flare-core/src/arch/nanbeige.rs`).
The 22 stored layers run twice with the same weights and separate keys and
values, and the output norm is applied after each loop.

Verified:

- Logits and greedy tokens match the pinned llama.cpp on two small untrained
  models, one with Q8_0 layers and one with the official Q4_K_M type mix. This
  covers one, two and three loops and `skip_loop_final_norm`, on native CPU, on
  Metal, and in packaged Chromium on WASM CPU and WebGPU.
- On the GPU all loops use one copy of each matrix, and every (loop, layer) pair
  has its own keys and values.
- Whole, chunked and one-token prompts agree, and a reused context equals a
  fresh one.
- Token IDs match Hugging Face for 24 texts, including non-ASCII ones, and for
  5 chat prompts. The real header and full vocabulary were checked locally.
- The official Q4_K_M file in Chromium on an M1 Max: on WebGPU 259 of 260 compared
  tokens match llama.cpp on Metal, and on the CPU 281 of 282 match llama.cpp's CPU.
  Both differences are near-ties (gaps of 0.03 and 0.05). It writes 16 tokens per second
  on the GPU and 1.7 on the CPU, where the first word takes 30 seconds, so it needs the
  GPU in practice ([experiment 19](experiments.md#19-four-more-released-models-in-the-browser)).

Not verified:

- The real weights natively. An opt-in test compares them with llama.cpp
  ([instructions](../flare-loader/tests/fixtures/nanbeige/README.md)).
- Thinking mode and tool calls.

Memory for the official Q4_K_M file (2,793,675,360 bytes), estimated by
preflight from its real header:

| | Size |
|---|---|
| Weights in memory (Q5_K layers become Q8_0) | 2.87 GB |
| Keys and values, both loops | 352 KiB per token: 185 MB at 512 tokens, 1.48 GB at 4,096 |
| Largest part of the file in WASM memory while loading | 0.42 GB |
| Browser WASM peak at 512 tokens | 3.48 GB (3.2 GiB) |
| Weights in GPU memory, one copy for both loops | 2.45 GB, plus the keys and values |

The browser loads one tensor at a time, so this is under the 4 GiB WASM limit.
The SDK accepts contexts up to 2048 tokens and rejects longer ones with
`MODEL_TOO_LARGE` before the download. The estimate leaves out allocator
overhead, and the download needs another 2.8 GB outside WASM. In Chromium with a
1,024-token context the model used 3.29 GB of WASM memory on the CPU and 3.69 GB with
WebGPU, which is close to the 4 GiB limit. With WebGPU the weights are also
in GPU memory, while the copy in WASM memory stays.

The trained context is 524,288 tokens, which would need 189 GB for keys and
values. A GPU buffer cannot hold that, so a native host that asks for it gets the
CPU. The native CLI and server have no context option yet: they
reserve address space for all of it, and use memory as tokens arrive.

The pinned llama.cpp ignores `tokenizer.ggml.metaspace.prepend_scheme` and gives
other token IDs for chat prompts than the original tokenizer. Flare follows the
original.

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

The official Q4_0 file runs in Chromium on an M1 Max: 215 of 217 compared tokens match
llama.cpp's CPU, and the other two are near-ties (gaps of 0.04 or less). It used 1.70 GB of
WASM memory with a 1,024-token context, reloads from its stored file, and writes 5.3 tokens per
second on the CPU, with 6.7 seconds to the first word of a 128-token prompt
([experiment 19](experiments.md#19-four-more-released-models-in-the-browser)).

On WebGPU all 267 compared tokens match llama.cpp's Metal backend. It used 1.97 GB of WASM
memory, because the weights pass through it on the way to the GPU. It writes 34.9 tokens per
second, 6.5× the CPU, with 0.23 seconds to the first word of a 128-token prompt
([experiment 20](experiments.md#20-gemma-4-on-the-gpu-in-the-browser)).
Only the per-layer table is not uploaded: its rows are read on the CPU and sent with each token.

Tensor sizes below come from the headers (first 24 MiB) of the published files.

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

Browser loading reads one tensor at a time, so the file is never whole in WASM
memory. With every tensor in WASM memory, the estimated peak at 4096 tokens would
be the weights as loaded, the keys and values (75.5 MB, rounded up to 84 MB), and
the largest tensor once more:

| File | WASM peak | Note |
|---|---|---|
| `ggml-org` Q4_0 | 3.99 GiB | Under the 4 GiB limit by 11 MB, before allocator overhead |
| `unsloth` Q4_0, Q4_K_S, Q4_K_M | 5.3 GiB | The Q5_K per-layer table would become 2.5 GB of Q8_0 |
| NVIDIA Bolt Q4_K_M | 6.3 GiB | The per-layer table is Q8_0 |
| `ggml-org` Q8_0 | 7.1 GiB | |

So the per-layer table stays outside WASM memory:

- **The browser reads one row (5,040 bytes) per token** from the file that the SDK
  stored in OPFS. For the official Q4_0 file preflight then estimates a WASM peak of
  1.9 GiB, at 512 and at 4096 tokens. The estimate leaves out the 262,144-token vocabulary with its 514,906 merge rules.
- **It needs `cache: true` and OPFS.** Without them the SDK refuses before the
  download. A row that cannot be read, for example because the stored file was
  deleted, rejects the request and never produces a token.
- **Only the tensor formats of the official Q4_0 file are accepted**, because only
  they are tested in browsers. The other files above are refused at preflight. A
  WASM allocation cannot exceed 2 GiB, so a Q8_0 per-layer table (2.5 GB) could not
  be held in one piece in any case.
- **Checked with a small untrained fixture**, against the same llama.cpp logits as
  the native test, in Chromium, Firefox and WebKit. The official weights were run
  in Chromium only.

## Qwen3.5: what was verified

Formulas and tensor names follow llama.cpp
`f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`.

| Checked | How | Result |
|---|---|---|
| Logits and greedy tokens, Q8_0 and F32 | Synthetic 4-layer model against pinned llama.cpp, 16 steps. Both on native CPU, Q8_0 also on WASM CPU | Within the documented bounds, same tokens ([fixture](../flare-loader/tests/fixtures/qwen35/README.md)) |
| The same on WebGPU | Natively and in Chromium, on an Apple GPU and software adapters, against the llama.cpp run with F32 weights: the GPU does not round activations | Within 0.005, same tokens. Wrong recurrent or convolution state fails by a wide margin |
| Long contexts on WebGPU | 1,100-token prompt split in four ways, then 500 decoded tokens, against the CPU on the fixture; heads of 128 and 256 with random weights | Within 0.005 at every token, no growth over the run |
| Prompt splitting and context reuse | Whole prompt, chunks and single tokens; exact prefix extended, anything else starts over | Same result up to rounding |
| Tokenizer and chat template | 99 texts and 6 conversations against Hugging Face tokenizers and Jinja2 | Identical IDs ([fixture](../flare-core/tests/fixtures/qwen35/README.md)) |
| Preflight and embedded tokenizer | Headers of `unsloth/Qwen3.5-0.8B-GGUF` Q8_0 and Q4_K_M, without weights | Accepted as experimental |
| Malformed files | Wrong metadata, shapes, formats, truncation and random header damage | Errors, no panics |

The released 0.8B model (`unsloth` Q8_0) was run in Chromium on an M1 Max. On WebGPU all
255 tokens match llama.cpp on Metal. On the CPU 141 of 144 compared tokens match
llama.cpp's CPU, and the other three are near-ties (gaps of 0.05 or less). It writes 71
tokens per second on the GPU and 18 on the CPU
([experiment 19](experiments.md#19-four-more-released-models-in-the-browser)).

**Not verified:** the released weights natively, or as Q4_K_M. The 2B size was checked only by reading its configuration,
which differs from 0.8B in width. The 4B size and larger ones were not looked at.

Notes for later work:

- For text, interleaved M-RoPE is ordinary RoPE: the time, height and width
  positions are equal, and the sections `[11, 11, 10, 0]` never reach the fourth,
  which is always 0. The loader refuses layouts where that is not so.
- Only every fourth layer stores keys and values. In 0.8B that is 24 KiB for each
  token as F32, plus about 20 MB of recurrent state whatever the length.
- The recurrent state cannot go back, so speculative decoding is off, and a
  prompt that changes earlier text is processed from the start. A follow-up chat
  message does change it: the template drops the empty `<think>` block of earlier
  replies.
- On the GPU the recurrent state is always f32; only keys and values are f16 where
  the device allows. A batch that starts at position 0 takes the state as zero.
- Tool calls use Flare's generic format. Qwen3.5's own template has a different
  one, which is not implemented.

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
