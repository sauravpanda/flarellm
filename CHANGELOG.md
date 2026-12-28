# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [@sauravpanda/flare 0.8.0]

Q4_0 files of the Llama family and Qwen3 now load in browsers, and the CPU reads Q4_0
prompts at least twice as fast. SDK calls are unchanged.

### Added
- Browsers now load Q4_0 files of the Llama family and Qwen3, on the CPU and WebGPU. Preflight
  used to refuse them ([#529](https://github.com/sauravpanda/flarellm/issues/529)). Four models
  give llama.cpp's answers on WebGPU for all 913 tokens compared. WebGPU is much faster than the CPU for them
  ([experiment 21](docs/experiments.md#21-q4_0-files-of-other-models-in-the-browser)). Q4_0 files of
  LFM3, Nanbeige and Qwen3.5 are marked experimental.

### Changed
- The CPU reads Q4_0 prompts faster: 2.0× to 2.3× in the browser engine, Gemma 4 included, and
  6.0× natively, for 128-token prompts on an M1 Max
  ([experiment 22](docs/experiments.md#22-faster-q4_0-prompts-on-the-cpu)). Results change
  within rounding, so a near-tie may pick another token than in 0.7.0.

## [@sauravpanda/flare 0.7.0]

Gemma 4 E2B now runs on the GPU in the browser, where it writes 6.5× faster than on the
CPU. SDK calls are unchanged.

### Added
- Gemma 4 E2B on WebGPU, prompts and generation, native and browser (experimental). The
  official Q4_0 file gives llama.cpp's answers in Chromium on an M1 Max, for all 267 tokens
  compared. It writes 35 tokens per second there, against 5.4 on the CPU, and the first word
  of a 128-token prompt takes 0.23 s instead of 6.5
  ([experiment 20](docs/experiments.md#20-gemma-4-on-the-gpu-in-the-browser)). In browsers it still
  needs `cache: true` and OPFS, because the per-layer table stays in the stored file. A failed read rejects the request, as on the CPU.
- `GpuOp::GeluMul`, `GpuOp::AddScaled` and `GpuGraph::last_token`, operations that run only
  for the last token of a prompt.

### Changed
- `ArchGraph::gpu_input` returns a `Result`, because reading weights can fail.

## [@sauravpanda/flare 0.6.1]

Gemma 4 E2B writes about 4.4× faster in the browser. SDK calls are unchanged.

### Changed
- Gemma 4 E2B is about 4.4× faster in the browser: Q4_0 weights now have a WASM SIMD
  kernel. On an M1 Max it writes 5.3 tokens per second, and the first word of a 128-token
  prompt takes 6.7 s instead of 32.
- The released Qwen3.5 0.8B, LFM3 1.7B, Nanbeige 4.3 3B and Gemma 4 E2B weights were run in
  Chromium. They match llama.cpp except for near-ties, and preflight messages say so
  ([experiment 19](docs/experiments.md#19-four-more-released-models-in-the-browser)).

## [@sauravpanda/flare 0.6.0]

IBM's Granite 4.2 3B now runs in the browser, and loading a model takes less than half
the WASM memory. Four more model families are included as experiments: they match
llama.cpp on small test models, but their released weights have not been run. The
existing SDK calls are unchanged. Speeds below were measured on one busy M1 Max.

### Added
- Gemma 4 E2B text models (`gemma4` GGUF) on the native CPU, in `flare-cli` and
  `flare-server` (experimental). Output matches llama.cpp on small test models;
  released weights have not been run.
- Gemma 4 E2B on WASM CPU (experimental), for the tensor formats of the official
  Q4_0 file. Its 1.3 GB per-layer table stays in the stored file and is read while the
  model runs, so the SDK needs `cache: true` and a browser with OPFS; otherwise it
  refuses before the download. A failed read rejects the request. New:
  `requiresStoredFile` in model reports, `FlareLoader.file_backed_tensor` and
  `finalize_with_file`, `FlareEngine.read_error`, `ModelError::WeightRead` and
  `Model::take_error`. `ModelConfig::secondary_eos_token` is now
  `secondary_eos_tokens`, a list, and `GgufVocab` gains a `gemma4` entry.
- Liquid LFM3 text models (`lfm3` GGUF) on CPU and WebGPU, native and browser, experimental: `Architecture::Lfm3`, `ChatTemplate::Lfm3` and its tokenizer. Output matches llama.cpp on small random models; the official weights were not run. The weights have a revenue-limited license: see [LFM3.md](LFM3.md).
- A model with its own graph can run on the GPU: `ArchGraph::gpu_graph` describes its weights, state and operations, and `ComputeBackend::upload_graph` and `forward_graph_gpu` run them.
- Preflight reports `memory.gpuStateBytes`, the keys, values and other state in GPU buffers. A GPU budget now has to hold them as well as the weights.
- Nanbeige 4.x (`nanbeige` GGUF) on CPU and WebGPU, native and browser, experimental, with its tokenizer and non-thinking chat prompt. Output matches llama.cpp and Hugging Face on fixtures; the official 3B weights were not run. Preflight counts the keys and values of every loop: the 2.8 GB Q4_K_M file needs an estimated 3.2 GiB of WASM memory at 512 tokens. On the GPU all loops share one copy of the weights. `ChatTemplate`, `Architecture` and `GgufVocab` each gain a `Nanbeige`/`nanbeige` entry.
- Qwen3.5 text models (`qwen35` GGUF, 0.8B and 2B layout) on CPU and WebGPU, native and browser, experimental: Gated DeltaNet layers with recurrent state, gated full attention, the Qwen3.5 tokenizer and its non-thinking chat template. Output matches llama.cpp on a small fixture; no trained model has been compared yet.
- Granite 4.2 runs on WebGPU (experimental), prompts and generation. The released 3B
  Q4_K_M model writes about 33 tokens per second in Chromium on an M1 Max, against 3.1 on
  the CPU, and its answers match llama.cpp except for one near-tie ([GRANITE.md](GRANITE.md)).

### Changed
- Loading a model in the browser takes less than half the WASM memory: Qwen3-0.6B Q8_0
  goes from 2,353 to 1,085 MB, its Q4_K_M from 1,596 to 696 MB and SmolLM2-135M from
  506 to 248 MB. The SDK reads one tensor at a time instead of copying the whole file
  into WASM, and the token embedding and output layer stay packed. Replies are the same.
  A tied Q4_K embedding is now used as the output layer directly instead of being
  rounded to Q8_0. The preflight estimate follows, so larger models pass.
- `FlareEngine.load` also keeps these tables packed. New: `begin_load_with_context`.

### Fixed
- `flare-cli` prints emoji and other characters that are split across tokens, instead of
  replacement characters, and `GgufVocab::decode` joins SentencePiece byte tokens into
  characters. New: `Utf8Stream`, `Tokenizer::decode_bytes`, `GgufVocab::decode_bytes`.
- Preflight no longer applies the 4 GiB WebAssembly limit to native targets.
- The native memory estimate of LFM3, Nanbeige, Qwen3.5 and Gemma 4 counts matrices that
  are converted to Q8_0 while loading (such as Q5_K) at their converted size.
- A GGUF tensor that claims to be larger than the file is an error before any memory is allocated for it.

## [@sauravpanda/flare 0.5.0]

Prompts and Qwen3 now run on the GPU, 4-bit models are faster in WASM, and
generation on the GPU is faster. The existing SDK calls are unchanged. When
upgrading from 0.4.0, note that `Flare.load` now rejects with `MODEL_TOO_LARGE`
before downloading a model it estimates will not fit in WASM memory;
`preflight: false` skips that check. Speeds below were measured on one busy M1 Max.

### Added
- Prompts run on the GPU (#510). With WebGPU active, the SDK, `begin_stream_with_params_async` and the new `prefill_step_async` keep the whole prompt on the GPU and read back only the final logits; browsers used to process prompts on the CPU. This covers the models that decode on the GPU, in every weight format, with faster kernels for Q8_0, Q4_K and Q6_K. If the GPU fails during a prompt, the prompt is processed again on the CPU. Provisional times are in [BENCHMARKS.md](BENCHMARKS.md). `ComputeBackend` gains `forward_prefill_gpu` and `forward_prefill_gpu_async`, `Model` gains `forward_prefill_chunk_async`, and `ModelError` gains `GpuContextLost`.
- The SDK refuses a model before downloading it when its estimated memory at the chosen `contextLength` exceeds the 4 GiB WASM limit (`MODEL_TOO_LARGE`), and names a context length that fits. Before, loading trapped after the whole download. `preflight: false` skips the check.

### Changed
- `Model::forward_prefill` and `forward_prefill_async` share one implementation (#507).
- Q4_K_M models are faster in WASM: about 1.9× in prefill and 2.5× in decode (Qwen3-0.6B), with new SIMD128 kernels for Q6_K and Q4_K tensors.
- Qwen3 runs on WebGPU (`backend: 'webgpu'`, experimental). `Flare.decide()` still
  needs the CPU backend.
- Generation on the GPU uses the prompt kernels, which are much faster than the
  old one-token path, and works on devices with 16 KiB of workgroup storage.
- Generation on the GPU is faster again with kernels made for one token: 1.43× for
  SmolLM2-135M, 1.34× for Qwen3-0.6B at 8 bits and 1.56× at 4 bits (Chromium, M1 Max).
  Keeping the bind groups between tokens adds 1.21× for SmolLM2 and 1.13× for Qwen3.
- The GPU keeps a packed output layer when the model has one, and no longer holds
  an unused copy of the token embeddings.
- With `cache: true`, a model or tokenizer that the browser has no room to store is
  loaded from memory instead of failing with `QUOTA`. `LoadResult.cacheError` says
  why it was not stored. `ModelManager.download()` still fails.
- On the CPU, the SDK's replies at temperature 0 no longer depend on timing. The size
  of a prompt chunk, which the SDK chooses by speed, used to change the rounding.
- Fixed wrong output after the prompt for models without packed weights on GPUs
  that store the context as f16.

## [@sauravpanda/flare 0.4.0]

The first npm release with the worker-backed SDK (#447). It includes everything
under 0.3.0 below, which was tagged but never reached npm. Upgrading from 0.2.21:

- New: the worker-backed SDK (`import { Flare } from '@sauravpanda/flare'`) and
  the `./worker` entry. 0.2.x shipped only the low-level WASM bindings.
- The package root still exports the low-level bindings (including the default
  `init`), now alongside the SDK; `@sauravpanda/flare/wasm` exports only the
  bindings.
- Browser WebGPU decoding must use the async API (`next_token_async`).
- Browser Q4_0 models are refused at preflight (#529).

The entries below also cover the Rust crates, which are versioned separately.

### Added
- The native engine and FlareKit accept contexts up to 4,096 tokens (was 512). The default stays 512, now `DEFAULT_CONTEXT`; `MAX_CONTEXT` is 4,096. With a 3,736-token prompt, Qwen3-0.6B Q8_0 and Qwen3-1.7B Q4_K_M reproduce llama.cpp's 24 greedy tokens (opt-in test). New: `count_tokens` for a prompt or templated chat, `prefill_step` so that long prompts can be cancelled between 256-token steps (`generate` and FlareKit do this), and `kv_bytes_per_token`. The C ABI gains `flare_native_count_tokens` and `flare_native_prefill_step`, FlareKit `countTokens`.
- Follow-up messages start faster (#525). The browser SDK keeps the processed context between requests and processes only what a new prompt adds; `reset()` drops it and `reuseContext: false` turns it off. `timings` gains `promptTokens` and `reusedTokens`, and `prefillTokens` now counts only the tokens a request processed. A cancelled request keeps the part of the prompt already processed. `flare-server --reuse-context` does the same for one conversation at a time and reports `usage.prompt_tokens_details.cached_tokens`; it is off by default because response times then reveal whether a prompt starts like the previous client's. The WASM engine gains `reset_stream` and `begin_stream_reusing`.
- Q4_K_M (Q4_K + Q6_K) Llama models are checked against llama.cpp (#441): a small fixture runs in CI on every native load path, in the packaged browser runner and on the software GPU, and Llama-3.2-1B-Instruct Q4_K_M and Q8_0 are opt-in tests in which every greedy token matches. SDK preflight now reports Q6_K as supported. `scripts/download_q4k_model.sh` pins the revision, verifies the checksum and also offers Q8_0; the new `compare_quants` example compares two quantizations on short texts. Speed and quality are in [BENCHMARKS.md](BENCHMARKS.md).
- Llama 3 tokenizers load, from `tokenizer.json` and (natively) from GGUF metadata. Before, neither path accepted them, so these models could not take text prompts.
- Context reuse between conversation turns in the core engine: `Generator::prefill_reusing` processes only the part of a prompt that follows what the model has already seen, and `Model::retain_kv_prefix` finds that part by comparing processed tokens. Edited history, a full context, `reset` and changed weights or backends fall back to processing what is needed. (#525).
- `EdgeEngine::chat_completion_stream_with` passes each SSE event to a callback as it is generated, and stops when the callback returns `false` (#519).
- 4-bit native CPU decoding: `flarellm-native` loads dense Qwen3 up to 1.7B with Q4_0 (plus the Q4_1 tensors those files keep) and Q4_K_M (Q4_K + Q6_K) weights. Weights stay packed and memory-mapped; new Q4_0, Q4_1 and Q6_K × Q8_0 kernels (NEON on aarch64) join the Q4_K one, and the embedding and output projection stay packed in any of these formats. On an M1 Max, Qwen3-1.7B Q4_K_M decodes at 22 tok/s with a 125 MB footprint and matches llama.cpp's 32 greedy tokens (opt-in `QWEN3_Q4_GGUF` test).
- Tool calling ([TOOLS.md](TOOLS.md)): OpenAI-shaped `tools`, `toolChoice` (`auto`/`none`/`required`/named) and `toolCalls` in the SDK `chat`, `tools`/`tool_choice`/`tool_calls` on the server, and `flare_core::tools` natively. Qwen3 and Llama 3.x prompts match their official templates byte for byte (pinned fixtures); other templates use a generic Hermes format. Tool names and every call's arguments are constrained to the declared schemas by `JsonConstraint::for_tools`, including the switch from free text to a call in `auto`. Invalid tools reject with `INVALID_TOOLS` (recoverable) or HTTP 400 before inference. A 20-case Qwen3-0.6B eval is recorded in TOOLS.md.

### Fixed
- Browser loading no longer traps on models with F16, BF16, Q5_0 or other layer weights without a packed CPU kernel, including Q4_K_M files that fall back to Q5_0 for some layers. Quantized formats are converted to Q8_0 while loading, F16 and BF16 layers run as f32, and the chunked `begin_load` path accepts both. Preflight counts the real memory for them and refuses formats without a decoder (such as Q5_1) before the download.
- Models that mix Q8_0 with other formats inside a layer gave wrong prefill output: the fused Q/K/V and gate/up weights were built from differently encoded parts. They are now fused only when every part is Q8_0.
- Llama-family models on native ARM CPUs use an accurate SiLU. The old fast approximation was wrong away from zero and moved Llama-3.2-1B logits by up to 13; the worst error against llama.cpp in the opt-in test is now 0.70 (Q4_K_M) and 0.44 (Q8_0).
- Llama 3.1/3.2 GGUFs apply their `rope_freqs.weight` RoPE scaling on the CPU and GPU; it was ignored. `ModelWeights` gains a public `rope_factors` field. Llama 3 SafeTensors files still run without the scaling.
- Native GPU prefill matched query heads to the wrong key/value heads in models with grouped-query attention and more than one key/value head.
- Decoding past a full context window works again. Every decode path counted one position too many once the KV ring buffer was full, so attention was skipped in release builds (earlier ARM builds read past the end of the cache) and replies turned to garbage. This hit any reply that reached the context limit and every prompt truncated to fit it.
- `flare-server` sends SSE tokens while it generates them; it used to send the whole reply at the end (#519). Inference runs on a blocking thread, so `/health` and other requests are answered meanwhile. A bounded channel makes generation wait for a slow client, and a client that disconnects or stops reading for 30 seconds cancels its request and frees the model, including during prefill (`Generator::prefill_chunked`). Errors after streaming starts arrive as an `error` event.
- `finish_reason` in the server and `flare-edge` is `length` only when the token budget cut the reply off. The edge engine always reported `stop`, and the server reported `length` for a reply that ended exactly on its last allowed token.
- Q4_K, Q4_0, Q4_1 and IQ4_NL CPU dequantization now follow ggml's block layouts. Q4_K put sub-blocks in the wrong order and decoded the upper scales wrongly; the 4-bit-per-32 formats interleaved the two nibbles instead of splitting them into halves.
- The WebGPU shaders for Q4_K, Q4_0, Q4_1 and IQ4_NL now use the same ggml block layouts. They still had the old ones, so most weights of a 4-bit matrix run on the GPU were decoded into the wrong position or with the wrong scale. GPU and CPU decoding are now checked weight by weight against vectors generated by ggml, and the software-Vulkan GPU tests run on every pull request that touches `flare-gpu`.
- Q2_K, Q3_K and Q5_K now decode in ggml's block layouts on the CPU and in the WebGPU shaders; before, most weights got the wrong value. Q2_K read the scales from the wrong end of the block and four consecutive weights per byte instead of weights 32 apart, Q3_K used 8 sub-block scales instead of 16, and Q5_K had the sub-block, scale and high-bit order that Q4_K had.
- The IQ1_S and IQ2_S WebGPU shaders now read blocks at their packed size (50 and 82 bytes). They assumed padded blocks, so every block after the first in a tensor was decoded from the wrong bytes.
- GGUF tensor type IDs now match ggml. BF16 (30), IQ3_S (21), IQ2_S (22) and IQ4_XS (23) had the wrong IDs, so files in these formats were refused or, for IQ3_S and IQ2_S, decoded as another format, and I32 and removed Q4_0_4_8 tensors were read as IQ3_S and BF16. Types that ggml removed or Flare cannot decode are now refused by name before their data is read, and inspection no longer reports such files as truncated.
- `flarellm-core` builds for Intel Macs (`x86_64-apple-darwin`). `matvec` compiled both its Accelerate and AVX2 branches there and failed to type-check.
- The ggml reference vectors now cover every GGUF block format that has a decoder here except Q8_1, which ggml cannot dequantize.

### Changed
- Q4_K_M prompts are processed about 3.7 times faster on ARM CPUs (#441): Llama-3.2-1B-Instruct on an M1 Max goes from 116 to 427 tok/s for 128 tokens (busy machine, see [BENCHMARKS.md](BENCHMARKS.md)). Q4_K and Q6_K prefill unpack each panel of weight rows once and reuse it for up to 128 tokens; other CPUs and WASM use the same path. Q8_0 prefill now also picks SDOT at run time, for builds such as iOS that are compiled without it. `gemm::gemm_rows` is replaced by `gemm_q4k` and `gemm_q6k`.
- Faster multi-threaded CPU decode, most of all on iOS. ARM kernels now pick SDOT at run time, so `aarch64-apple-ios` builds (compiled for CPUs without it) use it on A13 and later. Matvecs are split by thread count, projections that share an input (Q/K/V, gate and up) run as one parallel region, long-context attention is split by head, and the native engine runs inside its rayon pool. Tokens are bit-identical at every thread count. New `decode_bench` example in `flarellm-native` reports prefill and decode tok/s and cores used.
- npm publish workflow authenticates with npm Trusted Publishing (GitHub OIDC) instead of an `NPM_TOKEN` secret, and installs npm 11.5.1 or later for it.
- One benchmark harness (#557 and #556 merged): `flare-bench` gains `--chunked` (`ppN-chunked`, the TTFT cost of the SDK's cancellable prefill) and peak RSS / macOS footprint per model; the browser bench (`run.mjs --bench`) adds cold vs cached load, memory (process-tree RSS, WASM heap, `measureUserAgentSpecificMemory`) and engine-level rows for tokenizer-free models and one-pass vs chunked prefill. CI's `perf` job runs both on a synthetic fixture, and `benchmarks/check.mjs` gates on a variance-derived `ci` baseline once one is recorded (report-only until then). `benchmarks/run.mjs` and the `release_bench` example are removed.

## [@sauravpanda/flare 0.3.0] - tagged, never published to npm

The publish of tag `flare-web-v0.3.0` failed; 0.4.0 replaces it.

The entries below also cover the Rust crates, which are versioned separately.

### Added
- Qwen2.5 verification (#448): a Qwen2-convention fixture (Q/K/V biases, tied output) and the official Qwen2.5-0.5B-Instruct Q8_0 match pinned llama.cpp references on native CPU (27 greedy decisions, opt-in `QWEN25_GGUF` test), with Hugging Face tokenizer IDs and the fixture in WASM. `ChatTemplate::Qwen2` renders the official template's default system prompt (detected from the GGUF template). Preflight reports Qwen2 WebGPU as unsupported ([fixture README](flare-loader/tests/fixtures/qwen2/README.md))
- Granite 4.2 (dense `granite` GGUF): `Architecture::Granite` with `ModelConfig::attention_scale` (Granite's `attention_multiplier`, applied to queries before the shared attention kernels), Llama Q/K row restoration, the lone GPT-2 ByteLevel `tokenizer.json` pipeline (all added tokens matched whole, EOS `<|im_end|>`) and `ChatTemplate::Granite` (official non-thinking text subset). Granite variants Flare cannot run (non-unit embedding/residual/logit multipliers, MoE, biases, RoPE factors/scaling, NoPE) are rejected at load. The official granite-4.2-3b Q8_0 matches a pinned llama.cpp reference on native CPU (19 greedy decisions, opt-in `GRANITE_GGUF` test). A Granite-convention fixture runs in CI natively and in WASM. Browser WebGPU is refused for Granite (`init_gpu()` returns false, the SDK rejects `backend: 'webgpu'`), preflight reports it unsupported and caps browser context at 512 ([GRANITE.md](GRANITE.md))
- `docs/model-survey.md`: survey of small open-weight models released in 2026, with the preflight result and needed work for each; `flare-loader` example `inspect_gguf` runs preflight on a downloaded GGUF prefix
- Lower native memory: `flarellm-native` memory-maps the GGUF and uses packed weights in place (`flare_loader::mmap`, `load_model_weights_zero_copy`, `WeightBytes`), keeps a Q8_0 token embedding and output projection packed (`Model::set_quantized_token_embedding` / `set_quantized_output_weight`, bit-identical to the f32 tables), stops building unused fused copies for Qwen3, and clears only the used part of the KV cache. Qwen3-0.6B Q8_0 peak RSS drops from 2.8x to 1.25x the file size with identical greedy tokens; `flare-native/examples/peak_rss.rs` measures it
- Constrained JSON generation: a bounded JSON Schema subset compiled to a byte-level matcher that masks logits before sampling, in `flare_core::json_constraint` / `Generator::set_json_constraint`, the browser SDK (`jsonSchema`, `jsonComplete`, `json`) and the server (`response_format: json_schema`). Schema and vocabulary errors are recoverable (the model stays loaded); truncated output is never marked complete ([JSON.md](JSON.md), #524, #552)
- Browser SDK cooperative cancellation (#520): generation prefills in ~100 ms chunks (`FlareEngine.begin_stream_chunked` / `prefill_step`, backed by `Model::forward_prefill_chunk`) and yields between chunks and decode steps, so `cancel()` stops without terminating the worker and the model stays loaded (#551). Termination remains a fallback after `cancelTimeoutMs` (default 2000 ms) and for cancelling a load. `cancel()` now returns a promise that resolves when the instance accepts a new request.
- Fully offline start (#532): with `cache: true` the SDK keeps the WASM binary (verified against its build-time SHA-256 in `pkg/flare_web_manifest.js`) and the tokenizer (re-hashed on every read, optional `tokenizerSha256`) in OPFS next to the model; `offline: true` never uses the network and fails with reason `OFFLINE` for a missing file; `Flare.assetUrls()` lists the SDK modules for an app's service worker. Browser CI now stops the server, takes the browser offline and runs init → load → generate (#551).
- `flare.countTokens(text | { prompt } | { message, system } | { messages })` counts in the worker, including the chat template and BOS for requests; `flare.contextLength` and `flare.modelLoaded` getters; `loadModel` resolves to `{ contextLength, loadMs, source }` (#551).
- Text assistant example: Qwen3-0.6B Q8_0 is the pinned default, chosen by evaluation: 9/19 held-out generated cases accepted, against 3/19 for SmolLM2-135M. SmolLM2-360M and 135M remain pinned options (`?model=`). Prompts delimit the pasted text as data, and action items use schema-constrained JSON (#531).
- Constrained JSON generation: a bounded JSON Schema subset compiled to a byte-level matcher that masks logits before sampling, in `flare_core::json_constraint` / `Generator::set_json_constraint`, the browser SDK (`jsonSchema`, `jsonComplete`, `json`) and the server (`response_format: json_schema`). Schema and vocabulary errors are recoverable (the model stays loaded); truncated output is never marked complete ([JSON.md](JSON.md), #524)
- Browser SDK cooperative cancellation (#520): generation prefills in ~100 ms chunks (`FlareEngine.begin_stream_chunked` / `prefill_step`, backed by `Model::forward_prefill_chunk`) and yields between chunks and decode steps, so `cancel()` stops without terminating the worker and the model stays loaded. Termination remains a fallback after `cancelTimeoutMs` (default 2000 ms) and for cancelling a load. `cancel()` now returns a promise that resolves when the instance accepts a new request.
- Fully offline start (#532): with `cache: true` the SDK keeps the WASM binary (verified against its build-time SHA-256 in `pkg/flare_web_manifest.js`) and the tokenizer (re-hashed on every read, optional `tokenizerSha256`) in OPFS next to the model; `offline: true` never uses the network and fails with reason `OFFLINE` for a missing file; `Flare.assetUrls()` lists the SDK modules for an app's service worker. Browser CI now stops the server, takes the browser offline and runs init → load → generate.
- `flare.countTokens(text | { prompt } | { message, system } | { messages })` counts in the worker, including the chat template and BOS for requests; `flare.contextLength` and `flare.modelLoaded` getters; `loadModel` resolves to `{ contextLength, loadMs, source }`.
- `GenerationResult.timings`: load, TTFT, prefill and decode tokens per second, and total time.
- `onProgress(loaded, total, { asset, source })` names the file (`wasm`, `tokenizer`, `model`) and whether it came from the cache or the network.
- GGUF preflight: `Flare.inspectModel(url)` reads only the GGUF header (HTTP Range, or a cancelled stream without Range) and reports architecture, quantization, context, tokenizer, CPU/WebGPU compatibility and a peak-memory estimate with recommendations; `load` refuses unsupported models (e.g. browser Q4_0, #529) before downloading (#523, #547)
- `ModelManager` download/cache: resumable downloads (Range + ETag/Last-Modified), manifest size/SHA-256 verification, atomic publish, quota checks, LRU eviction and delete controls; `contextLength`, `manifest`, `evict` and `preflight` SDK options; `FlareEngine.load_with_context` (#523, #547)
- Worker-backed browser SDK in `@sauravpanda/flare`: `Flare.init`, `loadModel`, `generate`, `chat`, `reset`, `cancel`, `dispose`, structured `FlareError` codes, and `./wasm` and `./worker` package entry points (#535). Not yet in a published npm release (#447).
- Packaged-browser CI: real worker inference in Chromium on the installed tarball, plus a weekly SwiftShader WebGPU job and a Mesa software-Vulkan GPU job (#537).
- Qwen3-0.6B Q8_0 inference on native and WASM CPU, with pinned llama.cpp and tokenizer parity tests (#540). Experimental bounded-decision API (#541–#543).
- FlareKit: iOS/macOS Swift package with verified model caching and native Qwen3 CPU generation (#544).
- ARM NEON f32-activation projections for Qwen3 (#545).
- README support matrix (architecture × quantization × backend, plus browsers) based on the repository's tests and CI (#522, #546).
- Typed public Rust API on `NativeEngine` (`flarellm-native`): `load`, `begin` / `prefill` / `next` with UTF-8-safe text steps, `reset`, and `EngineError` (#550). README documents it with the GGUF tokenizers, JSON output and the text-assistant example (#553).
- Native hosts build a GPT-2 byte-level BPE tokenizer from the tokens and merges embedded in a GGUF when no `tokenizer.json` is given (SmolLM2, Qwen); unsupported tokenizer types fail with an error (#549).
- `examples/text-assistant`: a private, no-bundler browser app (summarize, rewrite, action items) on the worker SDK with a pinned, SHA-256-verified SmolLM2-135M model and task evaluations (#548).
- Native benchmark harness `flare-bench` (median/p90 over N runs, raw samples, per-op decode profile), `scripts/bench_vs_llamacpp.sh`, browser `run.mjs --bench`, and `scripts/record_baseline.sh`, which records run conditions and refuses a busy machine (#557).
- `docs/release-status.md`: audit of the #520 and #532 acceptance criteria.
- `@aspect/flare` npm package: automated publishing workflow triggered on GitHub releases; `npm pack --dry-run` validation added to WASM CI job (#52)
- `FlareProgressiveLoader` WASM export: fetch a GGUF model from a URL with streaming byte-level download progress (#50)
- `load_model_weights_with_progress` in `flare-loader` for layer-by-layer parse callbacks (#50)
- Browser demo tabbed UI with URL-based progressive loading and live progress bar (#50)
- Browser quickstart section in README with `@aspect/flare` npm install example (#52)
- ARM NEON SIMD matvec with 4-way accumulator unrolling (#59)
- x86_64 AVX2+FMA SIMD matvec with runtime feature detection (#74)
- Rayon parallelism for matvec on large matrices (5M+ FMAs threshold) (#72)
- GPU pipeline cache to avoid per-call shader recompilation (#67)
- WebGPU compute backend wired into forward pass via `ComputeBackend` trait (#58)
- WASM compilation verified and added to CI (#48, #69)
- API server with real model loading and inference (#53, #61)
- Benchmark history log via `e2e_bench --log` (#65)
- `simple_chat` example for the umbrella crate (#78)
- Re-exports and feature flags for the `flarellm` umbrella crate (#73)
- NEON SIMD RMSNorm (#76)
- RoPE cos/sin table caching (#77)
- Optimized top_k/top_p sampling with partition selection — 5x faster (#75)
- ARM NEON SIMD matvec implementation (#59)
- End-to-end benchmark example (#64)
- Q4_K_M, Q6_K, Q5_K dequantization support (#12, #45, #60)

### Changed
- Native engine memory-maps GGUF weights and keeps the embedding and `lm_head` packed instead of materializing f32 copies, lowering peak memory for Qwen3-0.6B Q8_0 (#554).
- Release benchmark harness (`benchmarks/run.mjs`, `release_bench` example, #556): native CPU, browser WASM CPU and WebGPU load/TTFT/prefill/decode, single-pass vs chunked prefill on a long prompt, and peak memory (process-tree RSS, WASM heap, `measureUserAgentSpecificMemory`). CI runs it on a synthetic fixture (`perf` job, report-only until a variance-derived baseline is recorded).
- npm publish workflow: tag/version check, tarball content check, and `npm publish --dry-run` on pull requests and manual runs; real publishes only from a `flare-web-v<version>` release (#556).
- Browser CI runs the packaged SDK checks in Firefox and WebKit as well as Chromium (`run.mjs --browser=`); `--gpu-system` uses full Chromium so macOS exposes the Metal adapter. On Linux WebKit, which has no usable worker OPFS, model-cache reuse is a reported skip (#556).
- Native CPU Granite uses exact SiLU: the ARM fast-SiLU approximation compounded over Granite's 40 layers and changed the first greedy token (the same exemption Qwen3 already had).
- Browser Qwen3 and Granite: an explicit `contextLength` now replaces the default 512-token cap instead of only lowering it (#531).
- Browser SDK: invalid sampling options and prompts that exceed the context fail with reasons `INVALID_OPTIONS` / `CONTEXT_OVERFLOW` and keep the worker and model loaded instead of discarding them.
- The text-assistant example counts tokens with `countTokens` instead of a second main-thread tokenizer, and Stop no longer reloads the model.
- README roadmap and features now report delivered scope: LoRA is merge-only (no hot-swap), WebNN is detection-only, P2P provides `embed_token`/`output_projection` primitives without orchestration, OPFS helpers are low-level (the SDK uses Cache Storage), subgroup shaders are unvalidated, and `flare-edge` streaming is buffered (#522).
- README performance section separates measured results (with hardware, commit and date) from estimates. Unrecorded browser estimates and the llama.cpp comparison were removed (#522).
- README quick start uses the SDK built from source, the low-level example uses `@sauravpanda/flare/wasm` with async decode, and native examples use `-p flarellm-server` (#522). Earlier entries below mention `@aspect/flare`; the package is published as `@sauravpanda/flare`.
- Original SmolLM2 tokenizer JSON now honors ordered Digits/ByteLevel boundaries (#530). Unsupported explicit pre-tokenizer pipelines return a load error instead of being silently ignored; missing/null retains legacy behavior. Exact IDs are checked against pinned Hugging Face fixtures in Rust and packaged browser WASM.
- Renamed workspace crates to `flarellm-*` namespace for crates.io (#66)
- Bumped `flarellm` umbrella crate to 0.1.0
- `Model` now uses `Box<dyn ComputeBackend>` for pluggable CPU/GPU compute (#58)
- `ComputeBackend: Send + Sync` so models can be shared across threads (#61)

### Removed
- The `eval` import from the generated WASM bindings: layer-load logging used `js_sys::eval` and now calls `console.debug` through `web-sys`.

### Fixed
- Qwen2/Qwen2.5 on GPU produced wrong logits: the GPU forward paths never add Q/K/V biases. `Model::set_backend` now keeps the CPU backend for models with attention biases (`Model::has_attention_biases`), browser `init_gpu()` returns false and the SDK rejects `backend: 'webgpu'` for them.
- Native CPU Qwen2 uses exact SiLU, like Qwen3 and Granite: the ARM fast-SiLU approximation moved Qwen2.5-0.5B logits beyond the reference bound.
- Single-submit GPU decode reused one pooled uniform buffer for several dispatches, so they read the last-written parameters; on Metal native decode returned non-finite logits. Each dispatch now has its own uniform (#555).
- `e2e_bench` never fell back to the tied `token_embd.weight` output head, so SmolLM2 numbers used the f32 path (#557).
- Final prompt token processed twice during generation (#533).
- Generated WASM JavaScript syntax from nested rustdoc comments (#534).
- WebGPU attention exceeding workgroup storage limits; failed GPU decode now falls back to CPU instead of sampling zero logits (#536).
- SmolLM2 tokenizer pre-tokenizer boundaries (#538) and Llama GGUF Q/K rotary row layout (#539).
- Q4_K_M / Q5_K / Q6_K dequantization: use `div_ceil` for block count, fixing
  zeroed partial blocks that produced incoherent output (#46, #60)
- WASM `usize` overflow in `MemoryBudget::native()` for 32-bit pointer width (#48)
- Qwen2 attention bias support for correct inference (#57)
- GGUF magic number byte order (#34)
- BPE tokenizer GPT-2 byte-to-unicode mapping (#36)
- Chat template auto-detection from GGUF metadata (#43)

### Security
- GGUF header parsing caps preallocation from untrusted counts, bounds metadata array elements and tensor dimensions, rejects element-count overflow, and honours `general.alignment` (#523)

## Performance journey

| Commit | Optimization | SmolLM-135M decode |
|---|---|---|
| Initial | Naive scalar matvec | ~19 tok/s |
| `8aff56f` | 4-wide manual unrolling | ~29 tok/s |
| `58eb62b` | ARM NEON SIMD | ~95 tok/s |
| `1339021` | Rayon parallelism | ~100 tok/s |
| `fbc386e` | Sampling optimization | ~100 tok/s (greedy unchanged) |
| Current | All optimizations | ~120 tok/s |

See [`BENCHMARK_HISTORY.md`](BENCHMARK_HISTORY.md) for detailed timing data.
