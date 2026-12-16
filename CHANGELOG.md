# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GGUF preflight: `Flare.inspectModel(url)` reads only the GGUF header (HTTP Range, or a cancelled stream without Range) and reports architecture, quantization, context, tokenizer, CPU/WebGPU compatibility and a peak-memory estimate with recommendations; `load` refuses unsupported models (e.g. browser Q4_0, #529) before downloading (#523)
- `ModelManager` download/cache: resumable downloads (Range + ETag/Last-Modified), manifest size/SHA-256 verification, atomic publish, quota checks, LRU eviction and delete controls; `contextLength`, `manifest`, `evict` and `preflight` SDK options; `FlareEngine.load_with_context` (#523)
- Worker-backed browser SDK in `@sauravpanda/flare`: `Flare.init`, `loadModel`, `generate`, `chat`, `reset`, `cancel`, `dispose`, structured `FlareError` codes, and `./wasm` and `./worker` package entry points (#535). Not yet in a published npm release (#447).
- Packaged-browser CI: real worker inference in Chromium on the installed tarball, plus a weekly SwiftShader WebGPU job and a Mesa software-Vulkan GPU job (#537).
- Qwen3-0.6B Q8_0 inference on native and WASM CPU, with pinned llama.cpp and tokenizer parity tests (#540). Experimental bounded-decision API (#541–#543).
- FlareKit: iOS/macOS Swift package with verified model caching and native Qwen3 CPU generation (#544).
- ARM NEON f32-activation projections for Qwen3 (#545).
- README support matrix (architecture × quantization × backend, plus browsers) based on the repository's tests and CI (#522).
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
- README roadmap and features now report delivered scope: LoRA is merge-only (no hot-swap), WebNN is detection-only, P2P provides `embed_token`/`output_projection` primitives without orchestration, OPFS helpers are low-level (the SDK uses Cache Storage), subgroup shaders are unvalidated, and `flare-edge` streaming is buffered (#522).
- README performance section separates measured results (with hardware, commit and date) from estimates. Unrecorded browser estimates and the llama.cpp comparison were removed (#522).
- README quick start uses the SDK built from source, the low-level example uses `@sauravpanda/flare/wasm` with async decode, and native examples use `-p flarellm-server` (#522). Earlier entries below mention `@aspect/flare`; the package is published as `@sauravpanda/flare`.
- Original SmolLM2 tokenizer JSON now honors ordered Digits/ByteLevel boundaries (#530). Unsupported explicit pre-tokenizer pipelines return a load error instead of being silently ignored; missing/null retains legacy behavior. Exact IDs are checked against pinned Hugging Face fixtures in Rust and packaged browser WASM.
- Renamed workspace crates to `flarellm-*` namespace for crates.io (#66)
- Bumped `flarellm` umbrella crate to 0.1.0
- `Model` now uses `Box<dyn ComputeBackend>` for pluggable CPU/GPU compute (#58)
- `ComputeBackend: Send + Sync` so models can be shared across threads (#61)

### Fixed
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
