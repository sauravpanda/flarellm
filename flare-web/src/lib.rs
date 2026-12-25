//! Browser integration for Flare LLM.
//!
//! Provides WASM-bindgen exports for loading GGUF models from JS, running
//! inference, and detecting WebGPU. Designed to be built with `wasm-pack`.
//!
//! # Quick start (JS)
//!
//! ```javascript
//! import init, { FlareEngine, webgpu_available } from './pkg/flare_web.js';
//!
//! await init();
//! console.log('WebGPU:', webgpu_available());
//!
//! // Load model from a fetched ArrayBuffer
//! const response = await fetch('model.gguf');
//! const bytes = new Uint8Array(await response.arrayBuffer());
//! const engine = FlareEngine.load(bytes);
//!
//! // Apply chat template then generate
//! const prompt = engine.apply_chat_template('What is Rust?', '');
//! const ids = tokenizer.encode(prompt);
//! const tokens = engine.generate_tokens(ids, 50);
//! ```

mod file_reader;

use std::collections::HashMap;
use std::io::Cursor;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{SystemTime, UNIX_EPOCH};

use flare_core::arch::gemma4::Gemma4Tokenizer;
use flare_core::chat::{ChatMessage, ChatTemplate, Role};
use flare_core::error::ModelError;
use flare_core::generate::Generator;
use flare_core::json_constraint::{ConstraintError, JsonConstraint, JsonSchema, TokenBytes};
use flare_core::model::{ComputeError, Model};
use flare_core::sampling::{self, SamplingParams};
use flare_core::tensor::Tensor;
use flare_core::tokenizer::{BpeTokenizer, Tokenizer, TokenizerError};
use flare_gpu::WebGpuBackend;
use flare_loader::gguf::{GgufFile, MetadataValue};
use flare_loader::tokenizer::GgufVocab;
use flare_loader::weights::{
    assemble_file_backed_weights, assemble_packed_weights, file_backed_tensor,
    load_model_weights_with_progress, matmul_skip_set, packed_tensor_set,
};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

/// Set up better panic messages in the browser console.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Initialize the rayon thread pool for multi-threaded WASM inference.
///
/// Call this once after WASM init with the desired number of threads
/// (typically `navigator.hardwareConcurrency`). Requires the page to be served
/// with COOP/COEP headers for SharedArrayBuffer access.
///
/// Only available when built with `--features wasm_threads`.
#[cfg(feature = "wasm_threads")]
#[wasm_bindgen]
pub fn init_thread_pool(num_threads: usize) -> Result<(), JsValue> {
    wasm_bindgen_rayon::init_thread_pool(num_threads);
    Ok(())
}

/// Check if WebGPU is available in the current browser.
///
/// Works on both the main thread (reads `window.navigator`) and inside a
/// dedicated Web Worker (reads `self.navigator` via `WorkerGlobalScope`).
/// Returning `true` means `WebGpuBackend::new()` has a chance of succeeding;
/// it does not guarantee an adapter or device will actually be granted.
#[wasm_bindgen]
pub fn webgpu_available() -> bool {
    // Try main-thread navigator first.
    if let Some(nav) = web_sys::window().map(|w| JsValue::from(w.navigator())) {
        if js_sys::Reflect::get(&nav, &JsValue::from_str("gpu"))
            .map(|v| !v.is_undefined() && !v.is_null())
            .unwrap_or(false)
        {
            return true;
        }
    }
    // Worker context: `window` is undefined but the worker's global scope
    // has its own navigator with `.gpu` in Chrome 113+, Safari 17.4+, etc.
    if let Ok(scope) = js_sys::global().dyn_into::<web_sys::WorkerGlobalScope>() {
        let nav: JsValue = scope.navigator().into();
        return js_sys::Reflect::get(&nav, &JsValue::from_str("gpu"))
            .map(|v| !v.is_undefined() && !v.is_null())
            .unwrap_or(false);
    }
    false
}

/// Check if WebNN is available in the current browser.
///
/// WebNN (`navigator.ml`) exposes neural-network acceleration through
/// platform NPUs/DSPs. This is a foundation check so JS code can decide
/// whether to build a WebNN graph from exported weights.
#[wasm_bindgen]
pub fn supports_webnn() -> bool {
    js_sys::Reflect::get(&js_sys::global(), &"navigator".into())
        .ok()
        .and_then(|n| js_sys::Reflect::get(&n, &"ml".into()).ok())
        .is_some_and(|ml| !ml.is_undefined() && !ml.is_null())
}

/// Check if the browser exposes the Web Speech API for speech recognition.
///
/// This probes `window.SpeechRecognition` and the WebKit-prefixed
/// `window.webkitSpeechRecognition`. Returning `true` means the demo voice
/// mode can capture microphone input and produce transcripts through the
/// platform speech engine. This is a foundation for the voice pipeline
/// (issue #395); a fully offline path will eventually run Whisper in WASM.
#[wasm_bindgen]
pub fn supports_speech_recognition() -> bool {
    web_sys::window()
        .and_then(|w| {
            js_sys::Reflect::get(&w, &"SpeechRecognition".into())
                .or_else(|_| js_sys::Reflect::get(&w, &"webkitSpeechRecognition".into()))
                .ok()
        })
        .is_some_and(|sr| !sr.is_undefined() && !sr.is_null())
}

/// Check if the browser exposes the Web Speech API for speech synthesis.
///
/// Returns `true` when `window.speechSynthesis` is available, enabling the
/// demo voice mode to speak model responses. A fully offline path will
/// eventually run a neural TTS model in WASM.
#[wasm_bindgen]
pub fn supports_speech_synthesis() -> bool {
    web_sys::window()
        .and_then(|w| js_sys::Reflect::get(&w, &"speechSynthesis".into()).ok())
        .is_some_and(|ss| !ss.is_undefined() && !ss.is_null())
}

/// Check if WebTransport is available in the current browser.
///
/// WebTransport (`window.WebTransport`) is a modern transport API built on
/// HTTP/3 QUIC streams. It allows opening multiple parallel bidirectional
/// streams to the same origin with lower head-of-line blocking than fetch().
/// Useful for progressive model loading where different byte ranges of the
/// GGUF file can be downloaded concurrently.
///
/// Note: actually using WebTransport for parallel range downloads requires
/// server-side support (HTTP/3 endpoint that accepts byte-range requests
/// on streams). This check only reports browser capability — the JS loader
/// will fall back to `fetch()` when the server does not cooperate.
#[wasm_bindgen]
pub fn supports_webtransport() -> bool {
    js_sys::Reflect::get(&js_sys::global(), &"WebTransport".into())
        .ok()
        .is_some_and(|wt| !wt.is_undefined() && !wt.is_null())
}

/// Check if this WASM build was compiled with relaxed SIMD support.
///
/// Relaxed SIMD provides hardware-specific faster operations like fused
/// multiply-add (`f32x4_relaxed_madd`) that map directly to ARM NEON and
/// x86 SSE/AVX FMA instructions. When enabled, matvec operations use FMA
/// for ~15-30% speedup.
///
/// This is a compile-time feature: the WASM binary either includes relaxed
/// SIMD instructions or it does not. The browser validates them at module
/// load time, so if this module loaded successfully and returns `true`,
/// relaxed SIMD is active.
#[wasm_bindgen]
pub fn supports_relaxed_simd() -> bool {
    cfg!(feature = "relaxed_simd")
}

/// Get basic device info as a JSON string.
#[wasm_bindgen]
pub fn device_info() -> String {
    let ua = js_sys::Reflect::get(&js_sys::global(), &"navigator".into())
        .and_then(|n| js_sys::Reflect::get(&n, &"userAgent".into()))
        .ok()
        .and_then(|v| v.as_string())
        .unwrap_or_default();

    format!(
        r#"{{"webgpu": {}, "userAgent": "{}"}}"#,
        webgpu_available(),
        ua.replace('"', r#"\""#)
    )
}

/// Detect chat template from GGUF metadata.
/// Prefers the `tokenizer.chat_template` Jinja string when present; falls back
/// to architecture-based detection.
fn detect_chat_template(gguf: &GgufFile) -> ChatTemplate {
    let arch = gguf.architecture().unwrap_or("unknown");
    if let Some(tmpl_str) = gguf
        .metadata
        .get("tokenizer.chat_template")
        .and_then(|v| v.as_str())
    {
        ChatTemplate::from_gguf_template(tmpl_str, arch)
    } else {
        ChatTemplate::from_architecture(arch)
    }
}

/// Bare `fn` pointer wrapper around [`now_ms`] for `Model::enable_prefill_profiling`,
/// which requires a `fn() -> f64` (not a closure or method).
fn now_ms_f64() -> f64 {
    now_ms()
}

/// Return the current wall-clock time in milliseconds.
///
/// In WASM, tries `window.performance.now()` on the main thread first, then
/// `self.performance.now()` when running inside a Web Worker (where `window`
/// is undefined), finally falling back to `Date.now()` if neither is available.
/// Sub-millisecond when `performance` is reachable, millisecond otherwise.
/// In native builds uses `SystemTime` for coarser but portable timing.
fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        if let Some(perf) = web_sys::window().and_then(|w| w.performance()) {
            return perf.now();
        }
        // Worker context: `window` is undefined but the worker's global scope
        // has its own `performance` object.  Reach it via `js_sys::global()`
        // cast to `WorkerGlobalScope`.
        if let Ok(scope) = js_sys::global().dyn_into::<web_sys::WorkerGlobalScope>() {
            if let Some(perf) = scope.performance() {
                return perf.now();
            }
        }
        // Last resort — Date.now has only 1ms resolution but always works.
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }
}

/// Serialise a single GGUF metadata value to a JSON fragment.
///
/// Returns `None` for large arrays (> 64 entries) or arrays whose elements
/// cannot be serialised, so those keys are silently omitted from the output.
fn metadata_value_to_json(val: &MetadataValue) -> Option<String> {
    match val {
        MetadataValue::Uint8(v) => Some(v.to_string()),
        MetadataValue::Int8(v) => Some(v.to_string()),
        MetadataValue::Uint16(v) => Some(v.to_string()),
        MetadataValue::Int16(v) => Some(v.to_string()),
        MetadataValue::Uint32(v) => Some(v.to_string()),
        MetadataValue::Int32(v) => Some(v.to_string()),
        MetadataValue::Uint64(v) => Some(v.to_string()),
        MetadataValue::Int64(v) => Some(v.to_string()),
        MetadataValue::Float32(v) => {
            if v.is_nan() || v.is_infinite() {
                Some("null".to_string())
            } else {
                Some(v.to_string())
            }
        }
        MetadataValue::Float64(v) => {
            if v.is_nan() || v.is_infinite() {
                Some("null".to_string())
            } else {
                Some(v.to_string())
            }
        }
        MetadataValue::Bool(v) => Some(if *v { "true" } else { "false" }.to_string()),
        MetadataValue::String(s) => {
            let escaped = s
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\n")
                .replace('\r', "\\r")
                .replace('\t', "\\t");
            Some(format!("\"{}\"", escaped))
        }
        MetadataValue::Array(items) => {
            // Skip large arrays to keep the JSON payload small.
            if items.len() > 64 {
                return None;
            }
            let parts: Vec<String> = items.iter().filter_map(metadata_value_to_json).collect();
            if parts.len() == items.len() {
                Some(format!("[{}]", parts.join(",")))
            } else {
                None
            }
        }
    }
}

/// Build a JSON object string from GGUF metadata.
///
/// Keys containing `"tokens"`, `"merges"`, `"scores"`, or `"added_tokens"` are
/// skipped because they hold large vocabulary arrays that would make the payload
/// impractical.  The remaining scalar and small-array values are serialised
/// in sorted key order for stable output.
fn build_metadata_json(gguf: &GgufFile) -> String {
    const SKIP: &[&str] = &["tokens", "merges", "scores", "added_tokens"];

    let mut keys: Vec<&String> = gguf.metadata.keys().collect();
    keys.sort();

    let mut pairs: Vec<String> = Vec::new();
    for key in keys {
        if SKIP.iter().any(|p| key.contains(p)) {
            continue;
        }
        let val = &gguf.metadata[key];
        if let Some(json_val) = metadata_value_to_json(val) {
            let escaped_key = key.replace('\\', "\\\\").replace('"', "\\\"");
            pairs.push(format!("\"{}\":{}", escaped_key, json_val));
        }
    }

    format!("{{{}}}", pairs.join(","))
}

/// Compute top-N log-probabilities from a raw logit vector.
///
/// Returns an interleaved `Vec<f32>` with `n * 2` elements laid out as
/// `[token_id_0 as f32, log_prob_0, token_id_1 as f32, log_prob_1, ...]`
/// sorted by descending log-probability.  If `n == 0` or `logits` is empty,
/// returns an empty vector.
fn compute_top_logprobs(logits: &[f32], n: usize) -> Vec<f32> {
    if n == 0 || logits.is_empty() {
        return Vec::new();
    }
    // Numerically-stable softmax.
    let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - max_l).exp()).collect();
    let sum: f32 = exps.iter().sum();
    // log(softmax(x_i)) = x_i - max - log(sum(exp(x_j - max)))
    let log_sum = sum.ln();
    let mut candidates: Vec<(u32, f32)> = exps
        .iter()
        .enumerate()
        .map(|(i, &e)| (i as u32, e.ln() - log_sum))
        .collect();
    // Sort descending by log-prob.
    candidates.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    candidates.truncate(n);
    let mut out = Vec::with_capacity(n * 2);
    for (id, lp) in candidates {
        out.push(id as f32);
        out.push(lp);
    }
    out
}

/// Flare LLM inference engine, exported to JS.
///
/// Holds a loaded model and runs greedy/sampled token generation.
/// The detected chat template is available via `chat_template_name` and
/// `apply_chat_template` so the browser demo can format prompts correctly
/// for instruction-tuned models.
/// Prompt state for chunked (cancellable) prefill.
struct PendingPrefill {
    tokens: Vec<u32>,
    offset: usize,
    max_tokens: u32,
    elapsed_ms: f64,
}

/// Tokens the CPU prompt kernels process together. Leftover tokens take other
/// kernels, which round differently.
const CPU_PREFILL_GROUP: usize = 4;

/// Tokens in the next prompt chunk, at most `max` of the `remaining` ones.
///
/// On the CPU, chunks are whole groups and the 1 to 3 leftover tokens of a
/// prompt come last, on their own. The logits then don't depend on `max`, which
/// callers choose by timing, as long as it is at least [`CPU_PREFILL_GROUP`].
fn prefill_chunk_len(remaining: usize, max: usize, on_cpu: bool) -> usize {
    let len = remaining.min(max.max(1));
    if on_cpu && len > CPU_PREFILL_GROUP {
        len - len % CPU_PREFILL_GROUP
    } else {
        len
    }
}

/// Models whose browser WebGPU path is not implemented: `init_gpu` returns
/// false and inference stays on WASM CPU.
fn browser_gpu_refusal(model: &Model) -> Option<&'static str> {
    if model.has_attention_biases() {
        return Some("Q/K/V-bias models (Qwen2) use WASM CPU: WebGPU does not apply the biases");
    }
    (!model.graph_supports_gpu())
        .then_some("this architecture uses WASM CPU: its graph has no WebGPU version")
}

#[wasm_bindgen]
pub struct FlareEngine {
    model: Model,
    /// JSON of the optional GPU features negotiated by the last successful
    /// `init_gpu*` (see [`flare_gpu::GpuFeatures`]); reported by `backend_info`.
    gpu_features: Option<String>,
    chat_template: ChatTemplate,
    /// GGUF vocabulary for token counting (optional: absent for non-GGUF models).
    gguf_vocab: Option<GgufVocab>,
    /// EOS token ID from GGUF metadata; generation stops when this token is produced.
    eos_token_id: Option<u32>,
    /// BOS (beginning of sequence) token ID from GGUF metadata.
    bos_token_id: Option<u32>,
    /// Whether to automatically prepend the BOS token before generation.
    /// Sourced from `tokenizer.ggml.add_bos_token` in GGUF metadata.
    add_bos_token: bool,
    /// Raw Jinja2 chat template string from `tokenizer.chat_template` in GGUF metadata.
    /// `None` if the GGUF file did not include a chat template.
    raw_chat_template: Option<String>,
    /// Architecture name from `general.architecture` in GGUF metadata (e.g. `"llama"`).
    architecture: String,
    /// Model display name from `general.name` in GGUF metadata, or empty string if absent.
    model_name: String,
    /// Number of tokens forwarded in the current KV-cache session.
    /// Updated after every generation call; reset to 0 by `engine.reset()`.
    kv_pos: usize,
    // --- Token-by-token streaming state ---
    /// Sampling parameters for the current stream (set by begin_stream_with_params).
    stream_params: SamplingParams,
    /// LCG RNG state for streaming sampling; reset on each begin_stream call.
    stream_rng_state: u32,
    /// Last sampled token, forwarded on the next decode call after prefill.
    stream_last_token: u32,
    /// Prefill logits waiting for the first decode call.
    stream_pending_logits: Option<Vec<f32>>,
    /// Rolling window of recent token IDs for repetition penalty.
    /// Seeded from the tail of the prompt and extended with each generated token.
    stream_recent_tokens: Vec<u32>,
    /// Maximum number of recent tokens tracked for repetition penalty.
    /// 0 disables repetition penalty entirely. Default: 64.
    repeat_last_n: usize,
    /// Position of the next token to forward; sampling prefill logits does not advance it.
    stream_pos: usize,
    /// Remaining budget of tokens to generate in the current stream.
    stream_remaining: usize,
    /// Whether the current stream has finished (EOS reached, budget exhausted, or stopped).
    stream_done: bool,
    /// Why the most-recent stream stopped. One of `"eos"`, `"length"`,
    /// `"stop_sequence"`, `"user"`, or `""` (stream still running / not started).
    stream_stop_reason: String,
    // --- Per-call performance metrics ---
    /// Milliseconds spent in the prefill phase of the most recent generation call.
    /// For batch generation (`generate_tokens`/`generate_text`) this covers the
    /// full call duration since prefill and decode are not separated internally.
    /// For the streaming API it covers only `begin_stream()`.
    last_prefill_ms: f64,
    /// Milliseconds spent in decode steps of the most recent generation call.
    /// For batch generation this is 0 (the cost is in `last_prefill_ms`).
    /// For the streaming API it accumulates across all `next_token()` calls.
    last_decode_ms: f64,
    /// Number of tokens generated by the most recent generation call
    /// (excludes prompt tokens; excludes the EOS token itself).
    last_tokens_generated: u32,
    // --- Streaming timing accumulator ---
    /// Timestamp (ms) of the start of the current streaming decode phase.
    stream_decode_start_ms: f64,
    // --- Stop sequences ---
    /// Strings that halt generation when they appear in the decoded output.
    stop_sequences: Vec<String>,
    /// Decoded text accumulated during the current streaming session, used to
    /// match against `stop_sequences`.  Cleared at each `begin_stream` call.
    stream_text_accum: String,
    /// Prompt being prefilled in chunks by `prefill_step`, if any.
    stream_prefill: Option<PendingPrefill>,
    // --- RNG seed ---
    /// User-configurable LCG seed applied to the next generation call.
    /// Defaults to `0x12345678`; reset to default by `reset()`.
    rng_seed: u32,
    // --- GGUF metadata ---
    /// Pre-built JSON string of scalar GGUF metadata (large vocabulary arrays excluded).
    /// Empty string `"{}"` for non-GGUF models.
    metadata_json: String,
    // --- Last-step logits ---
    /// Raw pre-temperature logits from the most recent forward pass.
    /// Populated by `next_token()` and the batch `generate_*` methods.
    /// Empty before any inference; cleared by `reset()`.
    last_logits: Vec<f32>,
    // --- Top-N logprobs ---
    /// How many top log-probability entries to capture after each forward pass.
    /// 0 = disabled (default).
    top_logprobs_n: u32,
    /// Interleaved `[token_id_as_f32, log_prob, ...]` for the last token.
    /// Length is `top_logprobs_n * 2`. Empty when disabled or before inference.
    top_logprobs_data: Vec<f32>,
    // --- UTF-8 streaming accumulator ---
    /// Accumulates raw bytes from consecutive `<0xXX>` byte-level tokens so that
    /// multi-byte UTF-8 sequences (e.g. CJK, emoji) are reassembled correctly
    /// before being returned to the caller.  Cleared by `reset()`.
    utf8_byte_buf: Vec<u8>,
    // --- Constrained JSON decoding ---
    /// JSON-schema constraint for the next streams; cleared by `reset()`.
    json_constraint: Option<JsonConstraint>,
    /// Why constrained decoding stopped, if it failed.
    json_error: Option<String>,
    /// Token bytes from the GGUF vocabulary, built on first use.
    json_vocab: Option<std::sync::Arc<TokenBytes>>,
    /// See [`FlareEngine::read_error`].
    read_error: Option<String>,
}

// ---------------------------------------------------------------------------
// Chunked load API — state machine for UI-responsive GGUF parse
// ---------------------------------------------------------------------------

/// In-progress GGUF load.  Breaks the monolithic [`FlareEngine::load`] into
/// per-tensor steps so JS can `await Promise.resolve()` between them and keep
/// the main thread responsive.  JS owns the source `Uint8Array` and hands
/// WASM a per-tensor slice each step — the loader itself stores no copy of
/// the bulk data, so peak memory stays at one model's worth.
///
/// ```javascript
/// const loader = FlareEngine.begin_load(gguf_bytes);       // parses header only
/// const total = loader.total_tensors;
/// for (let i = 0; i < total; i++) {
///   const off = loader.tensor_byte_offset(i);
///   const len = loader.tensor_byte_length(i);
///   loader.load_tensor(i, gguf_bytes.subarray(off, off + len));
///   if (i % 10 === 0) await new Promise(r => setTimeout(r, 0)); // yield
/// }
/// const engine = loader.finalize();
/// ```
///
/// Per-tensor work is a single memcpy + optional dequant.  The yields let GC
/// run and keep Chrome from declaring the page unresponsive.
#[wasm_bindgen]
pub struct FlareLoader {
    gguf: GgufFile,
    skip_names: std::collections::HashSet<String>,
    tensor_map: HashMap<String, Tensor>,
    raw_map: HashMap<String, flare_core::model::RawWeight>,
    loaded: usize,
    // Cached metadata so `finalize` doesn't re-parse.
    chat_template: ChatTemplate,
    eos_token_id: Option<u32>,
    bos_token_id: Option<u32>,
    add_bos_token: bool,
    raw_chat_template: Option<String>,
    architecture: String,
    model_name: String,
    metadata_json: String,
    config: flare_core::config::ModelConfig,
}

#[wasm_bindgen]
impl FlareLoader {
    /// Total number of tensors in the GGUF file.
    #[wasm_bindgen(getter)]
    pub fn total_tensors(&self) -> u32 {
        self.gguf.tensors.len() as u32
    }

    /// Number of tensors loaded so far (via successful `load_tensor` calls).
    #[wasm_bindgen(getter)]
    pub fn loaded_tensors(&self) -> u32 {
        self.loaded as u32
    }

    /// Byte offset (within the original GGUF file) where tensor `i`'s data
    /// starts.  JS uses this to slice its `Uint8Array` and hand WASM just the
    /// bytes for that tensor.  f64 return because tensor offsets in large
    /// GGUFs can exceed `u32::MAX`.
    #[wasm_bindgen]
    pub fn tensor_byte_offset(&self, i: u32) -> f64 {
        let info = &self.gguf.tensors[i as usize];
        (self.gguf.tensor_data_offset + info.offset) as f64
    }

    /// Byte length of tensor `i`'s data in the original GGUF file.
    #[wasm_bindgen]
    pub fn tensor_byte_length(&self, i: u32) -> f64 {
        self.gguf.tensors[i as usize].byte_size() as f64
    }

    /// Tensor name — useful for progress UIs.
    #[wasm_bindgen]
    pub fn tensor_name(&self, i: u32) -> String {
        self.gguf.tensors[i as usize].name.clone()
    }

    /// The tensor that must stay in the file because it is too large for WASM
    /// memory, if the model has one (Gemma 4). Do not load it; finish with
    /// [`Self::finalize_with_file`].
    #[wasm_bindgen(getter)]
    pub fn file_backed_tensor(&self) -> Option<u32> {
        let name = &file_backed_tensor(&self.gguf)?.name;
        let index = self.gguf.tensors.iter().position(|t| t.name == *name)?;
        Some(index as u32)
    }

    /// Load tensor `i` from the caller-provided byte slice, which must be
    /// exactly `tensor_byte_length(i)` bytes and positioned at
    /// `tensor_byte_offset(i)` within the original GGUF.
    #[wasm_bindgen]
    pub fn load_tensor(&mut self, i: u32, tensor_bytes: Vec<u8>) -> Result<(), JsError> {
        let idx = i as usize;
        if idx >= self.gguf.tensors.len() {
            return Err(JsError::new(&format!(
                "tensor index {idx} out of range (total {})",
                self.gguf.tensors.len()
            )));
        }
        let info = &self.gguf.tensors[idx];
        if self.file_backed_tensor() == Some(i) {
            return Err(JsError::new(&format!(
                "{} stays in the file; finish with finalize_with_file",
                info.name
            )));
        }
        let expected = info.byte_size() as usize;
        if tensor_bytes.len() != expected {
            return Err(JsError::new(&format!(
                "Weight load error: tensor {} byte length mismatch: got {}, expected {}",
                info.name,
                tensor_bytes.len(),
                expected
            )));
        }
        let skip = self.skip_names.contains(&info.name);
        let (tensor, maybe_raw) =
            GgufFile::decode_tensor_from_bytes(info, tensor_bytes, skip, skip)
                .map_err(|e| JsError::new(&format!("Weight load error: {}: {e}", info.name)))?;
        if let Some(raw) = maybe_raw {
            self.raw_map.insert(info.name.clone(), raw);
        }
        self.tensor_map.insert(info.name.clone(), tensor);
        self.loaded += 1;
        Ok(())
    }

    /// Finalise the load: assemble `ModelWeights`, build the `Model`, run
    /// warmup, and return a ready-to-use `FlareEngine`.  Consumes the loader.
    ///
    /// Models with F32, F16 or BF16 layer matrices run on f32 weights; all
    /// others keep them packed.
    #[wasm_bindgen]
    pub fn finalize(self) -> Result<FlareEngine, JsError> {
        self.finalize_inner(None)
    }

    /// [`Self::finalize`] for a model with a [`Self::file_backed_tensor`].
    ///
    /// `read(offset, length)` returns that part of the GGUF file as a
    /// `Uint8Array`, synchronously, for as long as the engine lives: in a
    /// worker, `FileReaderSync` can read a file of the origin-private file
    /// system. If it throws, the engine call that needed the bytes fails.
    #[wasm_bindgen]
    pub fn finalize_with_file(self, read: js_sys::Function) -> Result<FlareEngine, JsError> {
        self.finalize_inner(Some(read))
    }

    fn finalize_inner(self, read: Option<js_sys::Function>) -> Result<FlareEngine, JsError> {
        let read = read.filter(|_| self.file_backed_tensor().is_some());
        let FlareLoader {
            gguf,
            skip_names: _,
            tensor_map,
            raw_map,
            loaded: _,
            chat_template,
            eos_token_id,
            bos_token_id,
            add_bos_token,
            raw_chat_template,
            architecture,
            model_name,
            metadata_json,
            config,
        } = self;

        let weights = match read {
            Some(read) => {
                assemble_file_backed_weights(&gguf, tensor_map, raw_map, file_reader::from_js(read))
            }
            None => assemble_packed_weights(&gguf, tensor_map, raw_map),
        }
        .map_err(|e| JsError::new(&format!("Weight load error: {e}")))?;
        if weights.raw_layers.is_none() && weights.weights.graph.is_none() {
            web_sys::console::log_1(
                &"flare: raw quantized weights not available, using f32 path".into(),
            );
        }
        let mut model = weights
            .into_model(&gguf, config)
            .map_err(|e| JsError::new(&format!("Weight load error: {e}")))?;
        // Runs the decode kernels once, so the first real tokens are not slowed
        // down by cold code (without this, SmolLM2's first replies ran at about
        // half speed).
        model.warmup();
        if let Some(error) = model.take_error() {
            return Err(JsError::new(&error.to_string()));
        }

        let gguf_vocab = GgufVocab::from_gguf(&gguf).ok();
        Ok(FlareEngine {
            gpu_features: None,
            model,
            chat_template,
            gguf_vocab,
            eos_token_id,
            bos_token_id,
            add_bos_token,
            raw_chat_template,
            architecture,
            model_name,
            kv_pos: 0,
            stream_params: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            stream_rng_state: 0x12345678,
            stream_last_token: 0,
            stream_pending_logits: None,
            stream_recent_tokens: Vec::new(),
            repeat_last_n: 64,
            stream_pos: 0,
            stream_remaining: 0,
            stream_done: true,
            stream_stop_reason: String::new(),
            last_prefill_ms: 0.0,
            last_decode_ms: 0.0,
            last_tokens_generated: 0,
            stream_decode_start_ms: 0.0,
            stop_sequences: Vec::new(),
            stream_text_accum: String::new(),
            stream_prefill: None,
            rng_seed: 0x12345678,
            metadata_json,
            last_logits: Vec::new(),
            top_logprobs_n: 0,
            top_logprobs_data: Vec::new(),
            utf8_byte_buf: Vec::new(),
            json_constraint: None,
            json_error: None,
            json_vocab: None,
            read_error: None,
        })
    }
}

#[wasm_bindgen]
impl FlareEngine {
    /// Start a chunked GGUF load.  The passed bytes only need to span the
    /// GGUF header (typically < 1 MB) — after header parsing WASM retains no
    /// copy of the bulk tensor data.  Follow with `tensor_byte_offset` /
    /// `load_tensor` per tensor, yielding between calls so the UI stays
    /// responsive.
    ///
    /// Prefer this over [`FlareEngine::load`] in the browser — the sync
    /// `load` method does ~2-3 s of uninterrupted work which Chrome flags
    /// as "not responding" on memory-pressured tabs.
    #[wasm_bindgen]
    pub fn begin_load(gguf_bytes: &[u8]) -> Result<FlareLoader, JsError> {
        Self::begin_load_inner(gguf_bytes, None)
    }

    /// Like [`FlareEngine::begin_load`], with the context limit of
    /// [`FlareEngine::load_with_context`].
    #[wasm_bindgen]
    pub fn begin_load_with_context(
        gguf_bytes: &[u8],
        max_context: u32,
    ) -> Result<FlareLoader, JsError> {
        if max_context == 0 {
            return Err(JsError::new("max_context must be at least 1"));
        }
        Self::begin_load_inner(gguf_bytes, Some(max_context as usize))
    }

    fn begin_load_inner(
        gguf_bytes: &[u8],
        max_context: Option<usize>,
    ) -> Result<FlareLoader, JsError> {
        let mut reader = Cursor::new(gguf_bytes);
        let gguf = GgufFile::parse_header(&mut reader)
            .map_err(|e| JsError::new(&format!("GGUF parse error: {e}")))?;
        let chat_template = detect_chat_template(&gguf);
        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32());
        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32());
        let add_bos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let raw_chat_template = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let architecture = gguf.architecture().unwrap_or("unknown").to_string();
        let model_name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let metadata_json = build_metadata_json(&gguf);
        let mut config = gguf
            .to_model_config()
            .map_err(|e| JsError::new(&format!("Model config error: {e}")))?;
        // An explicit context length replaces the browser default cap (it may
        // be larger than 512 for Qwen3, at the caller's memory cost).
        match max_context {
            Some(limit) => config.max_seq_len = config.max_seq_len.min(limit),
            None => limit_browser_context(&mut config),
        }
        let skip_names =
            packed_tensor_set(&gguf).map_err(|e| JsError::new(&format!("Skip set error: {e}")))?;

        Ok(FlareLoader {
            gguf,
            skip_names,
            tensor_map: HashMap::new(),
            raw_map: HashMap::new(),
            loaded: 0,
            chat_template,
            eos_token_id,
            bos_token_id,
            add_bos_token,
            raw_chat_template,
            architecture,
            model_name,
            metadata_json,
            config,
        })
    }

    /// Load a GGUF model from a Uint8Array of bytes (e.g. from `fetch`).
    #[wasm_bindgen]
    pub fn load(gguf_bytes: &[u8]) -> Result<FlareEngine, JsError> {
        Self::load_inner(gguf_bytes, None)
    }

    /// Like [`FlareEngine::load`], but allocate the KV cache for at most
    /// `max_context` tokens. Use the context recommended by
    /// `inspect_gguf_header` when the default does not fit the memory budget.
    /// Values above the model's own limit are ignored.
    #[wasm_bindgen]
    pub fn load_with_context(gguf_bytes: &[u8], max_context: u32) -> Result<FlareEngine, JsError> {
        if max_context == 0 {
            return Err(JsError::new("max_context must be at least 1"));
        }
        Self::load_inner(gguf_bytes, Some(max_context as usize))
    }

    fn load_inner(gguf_bytes: &[u8], max_context: Option<usize>) -> Result<FlareEngine, JsError> {
        let mut loader = Self::begin_load_inner(gguf_bytes, max_context)?;
        if loader.file_backed_tensor().is_some() {
            return Err(JsError::new(
                "this model is too large for WASM memory: use begin_load and finalize_with_file",
            ));
        }
        for i in 0..loader.gguf.tensors.len() {
            let info = &loader.gguf.tensors[i];
            let bytes = loader
                .gguf
                .tensor_data_offset
                .checked_add(info.offset)
                .and_then(|start| Some((start, start.checked_add(info.byte_size())?)))
                .filter(|&(_, end)| end <= gguf_bytes.len() as u64)
                .map(|(start, end)| gguf_bytes[start as usize..end as usize].to_vec())
                .ok_or_else(|| {
                    JsError::new(&format!(
                        "Weight load error: tensor {} lies outside the file",
                        info.name
                    ))
                })?;
            loader.load_tensor(i as u32, bytes)?;
        }
        loader.finalize()
    }

    /// Try to initialise the WebGPU compute backend.
    ///
    /// Call this after `load()` to enable GPU-accelerated matrix operations
    /// (matvec, matmul, silu_mul). Falls back silently to CPU if WebGPU is
    /// unavailable or adapter request fails.
    ///
    /// Returns `true` if a GPU backend was successfully initialised.
    ///
    /// ```javascript
    /// const engine = FlareEngine.load(bytes);
    /// const gpuEnabled = await engine.init_gpu();
    /// console.log('GPU:', gpuEnabled);
    /// ```
    #[wasm_bindgen]
    pub async fn init_gpu(&mut self) -> bool {
        if let Some(reason) = browser_gpu_refusal(&self.model) {
            web_sys::console::warn_1(&JsValue::from_str(reason));
            return false;
        }
        if !webgpu_available() {
            return false;
        }
        match WebGpuBackend::new().await {
            Ok(gpu) => {
                self.gpu_features = Some(gpu.features().to_json());
                self.model.set_backend(Box::new(gpu));
                // Upload the raw quantized weights (populated in `load`) to
                // GPU buffers so forward() takes the fused single-encoder
                // path instead of falling back to CPU SIMD.  Without this,
                // the GPU backend is active but `has_gpu_weights() == false`
                // and every matmul still runs on the CPU — silently wasting
                // the WebGPU init.  No-ops if raw weights aren't present or
                // the backend doesn't support GPU forward.
                self.model.upload_weights_to_gpu();
                // The model may have refused, e.g. a context beyond the limits.
                self.model.backend().supports_gpu_forward()
            }
            Err(_) => false,
        }
    }

    /// Initialise the WebGPU backend using previously serialised pipeline cache
    /// bytes (from `engine.pipeline_cache_data()`).
    ///
    /// On backends that support driver-managed pipeline caches (Vulkan native),
    /// this allows the driver to reuse compiled GPU machine code from a previous
    /// run, eliminating cold-start shader recompilation (typically 100ms–2s).
    ///
    /// On unsupported backends (WebGPU, Metal, DX12) this behaves identically to
    /// `init_gpu()` — the cache bytes are silently ignored.
    ///
    /// ```javascript
    /// const cached = localStorage.getItem('flare-pipeline-cache');
    /// const cacheBytes = cached ? new Uint8Array(JSON.parse(cached)) : new Uint8Array();
    /// await engine.init_gpu_with_cache(cacheBytes);
    /// // After inference, persist the cache:
    /// const data = engine.pipeline_cache_data();
    /// if (data.length > 0) {
    ///   localStorage.setItem('flare-pipeline-cache', JSON.stringify(Array.from(data)));
    /// }
    /// ```
    #[wasm_bindgen]
    pub async fn init_gpu_with_cache(&mut self, cache_data: &[u8]) -> bool {
        if let Some(reason) = browser_gpu_refusal(&self.model) {
            web_sys::console::warn_1(&JsValue::from_str(reason));
            return false;
        }
        if !webgpu_available() {
            return false;
        }
        let result = if cache_data.is_empty() {
            WebGpuBackend::new().await
        } else {
            WebGpuBackend::new_with_cache(cache_data).await
        };
        match result {
            Ok(gpu) => {
                self.gpu_features = Some(gpu.features().to_json());
                self.model.set_backend(Box::new(gpu));
                // See `init_gpu` — upload raw quantized weights to GPU buffers
                // so forward() takes the fused single-encoder path.
                self.model.upload_weights_to_gpu();
                // The model may have refused, e.g. a context beyond the limits.
                self.model.backend().supports_gpu_forward()
            }
            Err(_) => false,
        }
    }

    /// Serialise the driver-managed GPU pipeline cache to bytes.
    ///
    /// Returns an opaque blob that can be passed to `init_gpu_with_cache()` on
    /// the next startup to skip shader recompilation.  Store it in
    /// `localStorage` or `IndexedDB` between page loads.
    ///
    /// Returns an empty `Uint8Array` if no GPU is active, or if the current
    /// backend does not support pipeline caching (WebGPU, Metal, DX12).
    #[wasm_bindgen(getter)]
    pub fn pipeline_cache_data(&self) -> Vec<u8> {
        self.model.backend().pipeline_cache_data()
    }

    /// Diagnostic snapshot of the current compute backend as a JSON string.
    ///
    /// Returns an object with:
    /// - `backend` — backend identifier (`"cpu"` or `"webgpu"`).
    /// - `has_gpu_weights` — `true` once weights have been uploaded to GPU buffers.
    /// - `has_gpu_kv_cache` — `true` once GPU-resident KV storage is initialised.
    /// - `has_raw_weights` — `true` once raw quantized weights are held on the CPU side.
    /// - `gpu_features` — on the WebGPU backend, the optional features in use:
    ///   `shader_f16` (f16 KV cache + attention), `subgroups` (subgroup
    ///   attention / matvec shaders), `pipeline_cache`, the adapter's
    ///   `subgroup_min_size` / `subgroup_max_size`, `wgpu_backend` and
    ///   `adapter`.  `null` on the CPU backend.
    ///
    /// Benchmarks can call this after `init_gpu()` to confirm WebGPU is
    /// actually driving inference instead of silently falling back to CPU.
    ///
    /// ```javascript
    /// await engine.init_gpu();
    /// console.log(JSON.parse(engine.backend_info()));
    /// // { backend: "webgpu", has_gpu_weights: true, has_gpu_kv_cache: true, has_raw_weights: true,
    /// //   gpu_features: { shader_f16: true, subgroups: true, ... } }
    /// ```
    #[wasm_bindgen]
    pub fn backend_info(&self) -> String {
        let backend = self.model.backend();
        // A failed GPU context falls back to the CPU backend; report features
        // only while the GPU backend is the active one.
        let gpu_features = match &self.gpu_features {
            Some(json) if backend.name() == "webgpu" => json.as_str(),
            _ => "null",
        };
        format!(
            "{{\"backend\":\"{}\",\"has_gpu_weights\":{},\"has_gpu_kv_cache\":{},\"has_raw_weights\":{},\"gpu_features\":{}}}",
            backend.name(),
            backend.has_gpu_weights(),
            backend.has_gpu_kv_cache(),
            self.model.has_raw_weights(),
            gpu_features
        )
    }

    /// Turn on per-phase wall-clock profiling of `forward_prefill`.
    ///
    /// After calling this, the next `begin_stream*` / `forward_prefill` that runs
    /// over more than one token records a breakdown of where time is spent
    /// (embed, attention, FFN, KV writes, LM head, etc.).  Retrieve the JSON
    /// snapshot via [`FlareEngine::prefill_profile_json`].
    ///
    /// Overhead when enabled: one `performance.now()` call per phase boundary
    /// (~15 per layer).  Turn off via [`FlareEngine::disable_prefill_profiling`]
    /// before production inference.
    #[wasm_bindgen]
    pub fn enable_prefill_profiling(&mut self) {
        self.model.enable_prefill_profiling(now_ms_f64);
    }

    /// Turn off prefill profiling.  Subsequent prefill calls run with zero
    /// timing overhead.
    #[wasm_bindgen]
    pub fn disable_prefill_profiling(&mut self) {
        self.model.disable_prefill_profiling();
    }

    /// JSON snapshot of the most recent prefill profile, or `"null"` if
    /// profiling is disabled or no prefill has run since it was enabled.
    ///
    /// All `*_ms` fields are wall-clock milliseconds, summed across all
    /// transformer layers where applicable.  `seq_len` is the number of
    /// prompt tokens processed; `num_layers` is the transformer depth.
    #[wasm_bindgen]
    pub fn prefill_profile_json(&mut self) -> String {
        match self.model.take_prefill_profile() {
            None => "null".to_string(),
            Some(p) => format!(
                "{{\"seq_len\":{},\"num_layers\":{},\
                 \"embed_ms\":{:.3},\"attn_norm_ms\":{:.3},\"qkv_proj_ms\":{:.3},\
                 \"rope_ms\":{:.3},\"attention_ms\":{:.3},\"attn_out_proj_ms\":{:.3},\
                 \"ffn_norm_ms\":{:.3},\"gate_up_ms\":{:.3},\"silu_mul_ms\":{:.3},\
                 \"down_ms\":{:.3},\"residual_ms\":{:.3},\"kv_write_ms\":{:.3},\
                 \"final_norm_ms\":{:.3},\"lm_head_ms\":{:.3},\"total_ms\":{:.3}}}",
                p.seq_len,
                p.num_layers,
                p.embed_ms,
                p.attn_norm_ms,
                p.qkv_proj_ms,
                p.rope_ms,
                p.attention_ms,
                p.attn_out_proj_ms,
                p.ffn_norm_ms,
                p.gate_up_ms,
                p.silu_mul_ms,
                p.down_ms,
                p.residual_ms,
                p.kv_write_ms,
                p.final_norm_ms,
                p.lm_head_ms,
                p.total_ms,
            ),
        }
    }

    /// Run a single dummy forward pass to pre-compile WebGPU shader pipelines.
    ///
    /// WebGPU (and wgpu on native) compiles shader pipelines lazily on the
    /// first dispatch.  This causes a noticeable latency spike — often 100ms
    /// to several seconds — when the user makes their first inference request.
    ///
    /// Call `warmup()` once after `init_gpu()` completes to trigger all shader
    /// compilations in the background so the first real request feels fast.
    /// The KV cache is reset after the warmup so the engine is in a clean state.
    ///
    /// Returns `true` if the warmup forward pass ran without error, `false` if
    /// the model has not been loaded or [`Self::read_error`] is set.
    ///
    /// # JS example
    /// ```javascript
    /// const engine = FlareEngine.load(bytes);
    /// await engine.init_gpu();
    /// engine.warmup(); // trigger shader compilation
    /// // First real inference is now fast
    /// engine.begin_stream(promptIds, 128);
    /// ```
    #[wasm_bindgen]
    pub fn warmup(&mut self) -> bool {
        // A single forward pass at position 0 with token 0 is enough to
        // compile all pipelines the model will use during inference.
        let _logits = self.model.forward(0, 0);
        if self.take_read_error().is_err() {
            return false;
        }
        // Restore clean KV state so the engine is ready for real inference.
        self.model.reset();
        self.stream_pending_logits = None;
        self.stream_prefill = None;
        self.stream_done = true;
        self.stream_remaining = 0;
        self.kv_pos = 0;
        self.stream_stop_reason.clear();
        true
    }

    /// Load raw quantized weights from GGUF bytes so the GPU fused
    /// dequant+matvec kernels can be used during inference.
    ///
    /// Call this **after** `init_gpu()` so the backend is set before the raw
    /// weights are attached.  The method is a no-op (returns `false`) if a
    /// layer's weights are in an unsupported quantization format — the engine
    /// continues to work using the f32 path loaded at `FlareEngine.load()`.
    ///
    /// Returns `true` if all layers were loaded successfully, `false` if any
    /// layer fell back to the f32 path.
    ///
    /// ```javascript
    /// const engine = FlareEngine.load(bytes);
    /// await engine.init_gpu();
    /// const ok = engine.load_raw_weights(bytes);
    /// console.log('Raw weights loaded:', ok);
    /// ```
    #[wasm_bindgen]
    pub fn load_raw_weights(&mut self, gguf_bytes: &[u8]) -> bool {
        let mut reader = Cursor::new(gguf_bytes);
        let gguf = match GgufFile::parse_header(&mut reader) {
            Ok(g) => g,
            Err(_) => return false,
        };
        let source = match gguf.to_model_config() {
            Ok(config) => config,
            Err(_) => return false,
        };
        let target = self.model.config();
        if source.architecture != target.architecture
            || source.num_layers != target.num_layers
            || source.hidden_dim != target.hidden_dim
            || source.num_heads != target.num_heads
            || source.num_kv_heads != target.num_kv_heads
            || source.head_dim != target.head_dim
        {
            return false;
        }
        let num_layers = target.num_layers;
        // Without f32 copies (see `load`), every matrix must stay in a format
        // the CPU can run: prefill always does, also with a GPU attached.
        let packed = matmul_skip_set(&gguf).is_ok_and(|skip| !skip.is_empty());
        let mut raw_layers = Vec::with_capacity(num_layers);
        let mut all_ok = true;

        for layer_idx in 0..num_layers {
            let layer = if packed {
                flare_loader::weights::load_packed_layer_weights(&gguf, &mut reader, layer_idx)
            } else {
                flare_loader::weights::load_raw_layer_weights(&gguf, &mut reader, layer_idx)
            };
            match layer {
                Ok(Some(rw)) => raw_layers.push(rw),
                _ => {
                    all_ok = false;
                    // Stop trying — partial raw weights are not supported.
                    break;
                }
            }
        }

        if raw_layers.len() == num_layers {
            self.model.set_raw_weights(raw_layers);
            if let Err(e) = flare_loader::weights::attach_quantized_output_weight(
                &gguf,
                &mut reader,
                &mut self.model,
            ) {
                web_sys::console::warn_1(&format!("flare: f32 logits head ({e})").into());
            }
            // Upload weights to persistent GPU buffers for single-encoder forward
            self.model.upload_weights_to_gpu();
        }

        all_ok
    }

    /// Clear any previously loaded raw quantized weights.
    ///
    /// After calling this the engine uses the f32 dequantized path for all
    /// matrix operations until `load_raw_weights` is called again.
    #[wasm_bindgen]
    pub fn clear_raw_weights(&mut self) {
        self.model.clear_raw_weights();
    }

    /// Returns `true` if raw quantized weights are currently loaded.
    #[wasm_bindgen(getter)]
    pub fn has_raw_weights(&self) -> bool {
        self.model.has_raw_weights()
    }

    /// Reset the KV cache (start a new conversation).
    ///
    /// Also clears stop sequences, the internal text accumulator, and
    /// restores the RNG seed to the default `0x12345678`.
    #[wasm_bindgen]
    pub fn reset(&mut self) {
        self.model.reset();
        self.kv_pos = 0;
        self.reset_stream();
    }

    /// Like [`Self::reset`], but keep the processed context for
    /// [`Self::begin_stream_reusing`]. Everything else about the previous
    /// request (stop sequences, seed, constraint, output state) is cleared.
    #[wasm_bindgen]
    pub fn reset_stream(&mut self) {
        self.stream_pending_logits = None;
        self.stream_prefill = None;
        self.stream_done = true;
        self.stream_remaining = 0;
        self.stream_recent_tokens.clear();
        self.stop_sequences.clear();
        self.stream_text_accum.clear();
        self.rng_seed = 0x12345678;
        self.last_logits.clear();
        self.top_logprobs_data.clear();
        self.stream_stop_reason.clear();
        self.utf8_byte_buf.clear();
        self.json_constraint = None;
        self.json_error = None;
        self.read_error = None;
    }

    /// Experimental text-only bounded decision. Runs exactly one CPU prefill,
    /// returns candidate logits/scores and reproduction metadata as JSON.
    /// Clears all generation state before and after, including on input errors.
    #[wasm_bindgen]
    pub fn decide(
        &mut self,
        tokenizer: &FlareTokenizer,
        request_json: &str,
    ) -> Result<String, JsError> {
        self.reset();
        let result = (|| {
            let request = serde_json::from_str(request_json)
                .map_err(|e| JsError::new(&format!("invalid decision input: {e}")))?;
            let JsonTokenizer::Bpe(tokenizer) = &tokenizer.inner else {
                return Err(JsError::new("decisions need a Qwen3 tokenizer"));
            };
            let result = flare_core::decision::decide(&mut self.model, tokenizer, &request)
                .map_err(|e| JsError::new(&e.to_string()))?;
            serde_json::to_string(&result).map_err(|e| JsError::new(&e.to_string()))
        })();
        self.reset();
        result
    }

    /// Constrain the following streams (`begin_stream*` + `next_token*`) to
    /// one JSON value matching `schema_json`, using the GGUF vocabulary.
    /// Models with byte-level BPE should use
    /// [`Self::set_json_schema_with_tokenizer`]. See `flare_core::json_constraint`
    /// for the supported schema subset; unsupported or unsatisfiable schemas
    /// throw. Speculative paths are not used by the streaming API. The
    /// constraint stays until `clear_json_schema()` or `reset()`.
    #[wasm_bindgen]
    pub fn set_json_schema(&mut self, schema_json: &str) -> Result<(), JsError> {
        let vocab = self.gguf_json_vocab()?;
        self.install_json_schema(vocab, schema_json)
    }

    /// Render an OpenAI-shaped tool conversation with the model's chat
    /// template. `request_json` is `{"messages": [...], "tools": [...],
    /// "toolChoice": "auto" | "none" | "required" | {"name": ...},
    /// "parallelToolCalls": bool}`; messages may hold assistant `tool_calls`
    /// and `role: "tool"` results. Qwen3 and Llama 3 use their official tool
    /// formats; other templates use a generic Hermes-style format. Throws on
    /// invalid tools, choices, messages or unsupported parameter schemas.
    /// See `flare_core::tools`.
    #[wasm_bindgen]
    pub fn apply_tool_chat(&self, request_json: &str) -> Result<String, JsError> {
        Ok(tool_request(request_json, self.chat_template)?.prompt)
    }

    /// Constrain the following streams to the reply grammar of
    /// `request_json` (as for [`Self::apply_tool_chat`]): tool calls whose
    /// names are declared and whose arguments match each tool's schema. With
    /// `toolChoice: "none"` (or no tools) no constraint is installed. Uses
    /// the GGUF vocabulary; byte-level BPE models should use
    /// [`Self::set_tools_with_tokenizer`]. Cleared by `clear_json_schema()`
    /// and `reset()`.
    #[wasm_bindgen]
    pub fn set_tools(&mut self, request_json: &str) -> Result<(), JsError> {
        let prepared = tool_request(request_json, self.chat_template)?;
        let Some(grammar) = prepared.grammar else {
            self.clear_json_schema();
            return Ok(());
        };
        let vocab = self.gguf_json_vocab()?;
        let markers = flare_core::tools::marker_tokens(grammar.style(), |m| {
            self.gguf_vocab
                .as_ref()
                .and_then(|v| v.token_to_id.get(m).copied())
        });
        self.install_tools(grammar, vocab, markers)
    }

    /// Like [`Self::set_tools`], with token bytes and marker tokens from a
    /// HuggingFace tokenizer (required for Qwen3).
    #[wasm_bindgen]
    pub fn set_tools_with_tokenizer(
        &mut self,
        tokenizer: &FlareTokenizer,
        request_json: &str,
    ) -> Result<(), JsError> {
        let prepared = tool_request(request_json, self.chat_template)?;
        let Some(grammar) = prepared.grammar else {
            self.clear_json_schema();
            return Ok(());
        };
        let vocab = tokenizer.json_vocab(self.model.config().vocab_size);
        let markers = flare_core::tools::marker_tokens(grammar.style(), |m| {
            tokenizer
                .inner
                .common()
                .encode(m)
                .ok()
                .filter(|ids| ids.len() == 1)
                .map(|ids| ids[0])
        });
        self.install_tools(grammar, vocab, markers)
    }

    /// The reply of a tool-constrained stream as JSON:
    /// `{"content": string, "toolCalls": [{"id", "name", "arguments"}],
    /// "done": bool}`. `arguments` is the parsed object. `done` is false when
    /// the token budget ran out first; a call cut off that way is not listed.
    /// `undefined` without a tool constraint.
    #[wasm_bindgen]
    pub fn tool_reply(&self) -> Option<String> {
        let constraint = self.json_constraint.as_ref()?;
        let style = constraint.tool_style()?;
        let text = String::from_utf8_lossy(constraint.output());
        let reply = flare_core::tools::parse_reply(style, &text);
        let calls: Vec<serde_json::Value> = reply
            .tool_calls
            .iter()
            .map(|c| {
                // `arguments` keeps key order as JSON text; the worker parses it.
                serde_json::json!({ "id": c.id, "name": c.name, "arguments": c.arguments_json() })
            })
            .collect();
        Some(
            serde_json::json!({
                "content": reply.content,
                "toolCalls": calls,
                "done": constraint.must_end(),
            })
            .to_string(),
        )
    }
}

/// Parse a worker tool request and render it with `template`.
fn tool_request(
    request_json: &str,
    template: ChatTemplate,
) -> Result<flare_core::tools::Prepared, JsError> {
    use flare_core::tools::{self, OrderedJson, RenderOptions, ToolChoice};
    let err = |e: &dyn std::fmt::Display| JsError::new(&e.to_string());
    let request = OrderedJson::parse(request_json).map_err(|e| err(&e))?;
    let messages = tools::parse_messages(
        request
            .get("messages")
            .ok_or_else(|| JsError::new("tool requests need messages"))?,
    )
    .map_err(|e| err(&e))?;
    let tool_list = match request.get("tools") {
        None | Some(OrderedJson::Null) => Vec::new(),
        Some(value) => tools::parse_tools(value).map_err(|e| err(&e))?,
    };
    let choice = match request
        .get("toolChoice")
        .or_else(|| request.get("tool_choice"))
    {
        None => ToolChoice::Auto,
        Some(value) => ToolChoice::from_json(value).map_err(|e| err(&e))?,
    };
    let parallel = !matches!(
        request.get("parallelToolCalls"),
        Some(OrderedJson::Bool(false))
    );
    tools::prepare(
        template,
        &messages,
        &tool_list,
        &choice,
        parallel,
        &RenderOptions::default(),
    )
    .map_err(|e| err(&e))
}

impl FlareEngine {
    fn install_tools(
        &mut self,
        grammar: flare_core::json_constraint::ToolGrammar,
        vocab: std::sync::Arc<TokenBytes>,
        markers: Vec<(u32, Vec<u8>)>,
    ) -> Result<(), JsError> {
        let constraint = JsonConstraint::for_tools(
            std::sync::Arc::new(grammar),
            vocab,
            markers,
            self.json_eos_tokens(),
        )
        .map_err(|e| JsError::new(&e.to_string()))?;
        self.json_constraint = Some(constraint);
        self.json_error = None;
        Ok(())
    }

    /// Token bytes from the GGUF vocabulary, built once.
    fn gguf_json_vocab(&mut self) -> Result<std::sync::Arc<TokenBytes>, JsError> {
        Ok(match &self.json_vocab {
            Some(vocab) => vocab.clone(),
            None => {
                let gguf = self
                    .gguf_vocab
                    .as_ref()
                    .ok_or_else(|| JsError::new("JSON constraints need a tokenizer vocabulary"))?;
                if let Some(tokenizer) = &gguf.gemma4 {
                    let table = tokenizer.token_bytes_table(self.model.config().vocab_size);
                    let vocab = std::sync::Arc::new(TokenBytes::new(table));
                    self.json_vocab = Some(vocab.clone());
                    return Ok(vocab);
                }
                let byte_level = serde_json::from_str::<serde_json::Value>(&self.metadata_json)
                    .ok()
                    .and_then(|m| {
                        m.get("tokenizer.ggml.model")
                            .and_then(|v| v.as_str())
                            .map(|v| v == "gpt2")
                    })
                    .unwrap_or(false);
                let skip: Vec<bool> = gguf
                    .token_types
                    .iter()
                    .map(|t| {
                        matches!(
                            t,
                            flare_loader::tokenizer::TokenType::Control
                                | flare_loader::tokenizer::TokenType::Unknown
                                | flare_loader::tokenizer::TokenType::Unused
                        )
                    })
                    .collect();
                let table = flare_core::tokenizer::token_bytes_from_strings(
                    &gguf.id_to_token,
                    &skip,
                    byte_level,
                    self.model.config().vocab_size,
                );
                let vocab = std::sync::Arc::new(TokenBytes::new(table));
                self.json_vocab = Some(vocab.clone());
                vocab
            }
        })
    }
}

#[wasm_bindgen]
impl FlareEngine {
    /// Like [`Self::set_json_schema`], with token bytes from a HuggingFace
    /// tokenizer (required for byte-level BPE models such as Qwen3/SmolLM2).
    #[wasm_bindgen]
    pub fn set_json_schema_with_tokenizer(
        &mut self,
        tokenizer: &FlareTokenizer,
        schema_json: &str,
    ) -> Result<(), JsError> {
        let vocab = tokenizer.json_vocab(self.model.config().vocab_size);
        self.install_json_schema(vocab, schema_json)
    }

    /// Remove the JSON constraint.
    #[wasm_bindgen]
    pub fn clear_json_schema(&mut self) {
        self.json_constraint = None;
        self.json_error = None;
    }

    /// Whether the current stream has produced one complete JSON value that
    /// satisfies the schema. False without a constraint, while the value is
    /// still open, and when the token budget ran out first.
    #[wasm_bindgen(getter)]
    pub fn json_complete(&self) -> bool {
        self.json_constraint
            .as_ref()
            .is_some_and(|c| c.is_complete())
    }

    /// Why the last operation failed to read weights that stay in the model
    /// file, if it did. The context is then empty and `stream_stop_reason` is
    /// `"error"`. Methods that can throw also throw this.
    #[wasm_bindgen(getter)]
    pub fn read_error(&self) -> Option<String> {
        self.read_error.clone()
    }

    /// The error that stopped constrained decoding, if any.
    #[wasm_bindgen(getter)]
    pub fn json_error(&self) -> Option<String> {
        self.json_error.clone()
    }

    /// Get the vocabulary size of the loaded model.
    #[wasm_bindgen(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.model.config().vocab_size as u32
    }

    /// Get the number of layers.
    #[wasm_bindgen(getter)]
    pub fn num_layers(&self) -> u32 {
        self.model.config().num_layers as u32
    }

    /// Get the hidden dimension.
    #[wasm_bindgen(getter)]
    pub fn hidden_dim(&self) -> u32 {
        self.model.config().hidden_dim as u32
    }

    /// Get the number of attention heads.
    #[wasm_bindgen(getter)]
    pub fn num_heads(&self) -> u32 {
        self.model.config().num_heads as u32
    }

    /// Name of the auto-detected chat template (e.g. `"ChatML"`, `"Llama3"`,
    /// `"Alpaca"`, `"Raw"`).  Use this to display the template in the UI and
    /// decide whether to call `apply_chat_template` before encoding.
    #[wasm_bindgen(getter)]
    pub fn chat_template_name(&self) -> String {
        match self.chat_template {
            ChatTemplate::Llama3 => "Llama3".to_string(),
            ChatTemplate::ChatML => "ChatML".to_string(),
            ChatTemplate::Qwen2 => "Qwen2.5".to_string(),
            ChatTemplate::Qwen3 => "Qwen3 (non-thinking)".to_string(),
            ChatTemplate::Qwen35 => "Qwen3.5 (non-thinking)".to_string(),
            ChatTemplate::Phi3 => "Phi3".to_string(),
            ChatTemplate::Gemma => "Gemma".to_string(),
            ChatTemplate::Gemma4 => "Gemma 4 (non-thinking)".to_string(),
            ChatTemplate::Granite => "Granite (non-thinking)".to_string(),
            ChatTemplate::Lfm3 => "LFM3 (non-thinking)".to_string(),
            ChatTemplate::Nanbeige => "Nanbeige (non-thinking)".to_string(),
            ChatTemplate::Alpaca => "Alpaca".to_string(),
            ChatTemplate::Raw => "Raw".to_string(),
        }
    }

    /// Format a user message (and optional system prompt) using the model's
    /// auto-detected chat template.  Returns the formatted prompt string ready
    /// to be passed to `FlareTokenizer.encode()`.
    ///
    /// Pass an empty string for `system_message` to omit the system turn.
    ///
    /// # JS example
    /// ```javascript
    /// const prompt = engine.apply_chat_template(
    ///   'Explain quantum computing in simple terms.',
    ///   'You are a helpful assistant.'
    /// );
    /// const ids = tokenizer.encode(prompt);
    /// const output = engine.generate_tokens(ids, 128);
    /// ```
    #[wasm_bindgen]
    pub fn apply_chat_template(&self, user_message: &str, system_message: &str) -> String {
        let mut messages = Vec::new();
        if !system_message.is_empty() {
            messages.push(ChatMessage {
                role: Role::System,
                content: system_message.to_string(),
            });
        }
        messages.push(ChatMessage {
            role: Role::User,
            content: user_message.to_string(),
        });
        self.chat_template.apply(&messages)
    }

    /// Format a JSON array of role/content messages using the detected template.
    #[wasm_bindgen]
    pub fn apply_chat_messages(&self, messages_json: &str) -> Result<String, JsError> {
        let messages: Vec<ChatMessage> = serde_json::from_str(messages_json)
            .map_err(|e| JsError::new(&format!("invalid chat messages: {e}")))?;
        if messages.is_empty() {
            return Err(JsError::new("chat messages must not be empty"));
        }
        Ok(self.chat_template.apply(&messages))
    }

    /// EOS (end of sequence) token ID from the GGUF model metadata, if present.
    /// Generation stops automatically when this token is produced.
    #[wasm_bindgen(getter)]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    /// BOS (beginning of sequence) token ID from the GGUF model metadata, if present.
    /// Some models require this to be prepended to the input token sequence.
    #[wasm_bindgen(getter)]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    /// Whether the model requests automatic BOS token prepending.
    ///
    /// Sourced from `tokenizer.ggml.add_bos_token` in the GGUF metadata.
    /// When `true`, all generation methods (`generate_tokens`, `begin_stream`,
    /// `generate_text`, `generate_stream`) automatically prepend the BOS token
    /// to the input token sequence unless it is already the first token.
    #[wasm_bindgen(getter)]
    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    /// Raw Jinja2 chat template string from the GGUF model metadata, if present.
    ///
    /// This is the `tokenizer.chat_template` field embedded by the model author.
    /// Use this with a JavaScript Jinja2 renderer (e.g. `nunjucks`) for accurate
    /// prompt formatting across all model families, rather than relying on the
    /// simplified built-in `apply_chat_template`.
    ///
    /// Returns `undefined` if the GGUF file did not include a chat template.
    #[wasm_bindgen(getter)]
    pub fn raw_chat_template(&self) -> Option<String> {
        self.raw_chat_template.clone()
    }

    /// Model architecture name from `general.architecture` in the GGUF metadata.
    ///
    /// Returns a lowercase string such as `"llama"`, `"mistral"`, `"gemma2"`,
    /// `"phi3"`, or `"qwen2"`. Returns `"unknown"` if the field is absent.
    #[wasm_bindgen(getter)]
    pub fn architecture(&self) -> String {
        self.architecture.clone()
    }

    /// Model display name from `general.name` in the GGUF metadata.
    ///
    /// Returns the human-readable name embedded by the model author (e.g.
    /// `"Llama 3.2 1B Instruct"`). Returns an empty string if the field is absent.
    #[wasm_bindgen(getter)]
    pub fn model_name(&self) -> String {
        self.model_name.clone()
    }

    /// All GGUF model metadata as a JSON string.
    ///
    /// Returns a JSON object mapping each metadata key to its value.
    /// Large vocabulary arrays (`tokenizer.ggml.tokens`, `.merges`, `.scores`,
    /// `.added_tokens`) are omitted to keep the payload practical.
    /// Small arrays (≤ 64 entries) are included as JSON arrays.
    ///
    /// Returns `"{}"` if the model was not loaded from a GGUF file.
    ///
    /// ```javascript
    /// const meta = JSON.parse(engine.metadata_json);
    /// console.log(meta["llama.context_length"]); // e.g. 4096
    /// ```
    #[wasm_bindgen(getter)]
    pub fn metadata_json(&self) -> String {
        self.metadata_json.clone()
    }

    /// Maximum sequence length (context window size) of the loaded model.
    ///
    /// Use this to warn users when their prompt is approaching the limit.
    #[wasm_bindgen(getter)]
    pub fn max_seq_len(&self) -> u32 {
        self.model.config().max_seq_len as u32
    }

    /// Number of tokens currently consumed in the KV-cache session (prompt + generated).
    ///
    /// Updated after every generation call; reset to 0 by `engine.reset()`.
    /// Use with `max_seq_len` to build a context-usage progress bar.
    #[wasm_bindgen(getter)]
    pub fn tokens_used(&self) -> u32 {
        self.kv_pos as u32
    }

    /// How many tokens of context space remain before the window is full.
    ///
    /// Equivalent to `max_seq_len - tokens_used`. Returns 0 when the context is
    /// already full or `max_seq_len` is 0.
    ///
    /// # JS example
    /// ```javascript
    /// if (engine.tokens_remaining < 64) {
    ///   console.warn("Context window almost full — consider resetting.");
    /// }
    /// ```
    #[wasm_bindgen(getter)]
    pub fn tokens_remaining(&self) -> u32 {
        let cap = self.model.config().max_seq_len;
        cap.saturating_sub(self.kv_pos) as u32
    }

    /// Fraction of the context window consumed (0.0 = empty, 1.0 = full).
    ///
    /// Equivalent to `tokens_used / max_seq_len`. Returns 0.0 if `max_seq_len` is 0.
    #[wasm_bindgen(getter)]
    pub fn context_window_pct(&self) -> f32 {
        let cap = self.model.config().max_seq_len;
        if cap == 0 {
            return 0.0;
        }
        (self.kv_pos as f32) / (cap as f32)
    }

    /// Count the number of tokens in `text` using the model's embedded GGUF vocabulary.
    ///
    /// Returns 0 if the model was not loaded from a GGUF file (e.g. SafeTensors only).
    ///
    /// # JS example
    /// ```javascript
    /// const n = engine.count_tokens(textarea.value);
    /// counter.textContent = `${n} / ${engine.max_seq_len} tokens`;
    /// ```
    #[wasm_bindgen]
    pub fn count_tokens(&self, text: &str) -> u32 {
        match &self.gguf_vocab {
            Some(vocab) => vocab.encode(text).len() as u32,
            None => 0,
        }
    }

    /// Encode `text` to token IDs using the embedded GGUF vocabulary.
    ///
    /// Returns an empty array if no GGUF vocab is available.
    ///
    /// Prepend the BOS token to `tokens` if `add_bos_token` is set and the
    /// sequence does not already start with the BOS token ID.
    fn with_bos<'a>(&self, tokens: &'a [u32]) -> std::borrow::Cow<'a, [u32]> {
        if let (true, Some(bos)) = (self.add_bos_token, self.bos_token_id) {
            if tokens.first() != Some(&bos) {
                let mut v = Vec::with_capacity(tokens.len() + 1);
                v.push(bos);
                v.extend_from_slice(tokens);
                return std::borrow::Cow::Owned(v);
            }
        }
        std::borrow::Cow::Borrowed(tokens)
    }

    /// # JS example
    /// ```javascript
    /// const ids = engine.encode_text("Hello, world!");
    /// const output = engine.generate_tokens(ids, 64);
    /// ```
    #[wasm_bindgen]
    pub fn encode_text(&self, text: &str) -> Vec<u32> {
        match &self.gguf_vocab {
            Some(vocab) => vocab.encode(text),
            None => Vec::new(),
        }
    }

    /// Decode token IDs to text using the embedded GGUF vocabulary.
    ///
    /// Returns an empty string if no GGUF vocab is available.
    ///
    /// # JS example
    /// ```javascript
    /// const text = engine.decode_ids(generatedIds);
    /// ```
    #[wasm_bindgen]
    pub fn decode_ids(&self, ids: &[u32]) -> String {
        match &self.gguf_vocab {
            Some(vocab) => vocab.decode(ids),
            None => String::new(),
        }
    }

    /// Decode a single token ID to its text piece.
    ///
    /// Convenience wrapper around `decode_ids` for use directly inside a
    /// `next_token()` loop so callers don't need a separate `FlareTokenizer`.
    ///
    /// Returns an empty string if no GGUF vocab is loaded.
    ///
    /// # JS example
    /// ```javascript
    /// engine.begin_stream(promptIds, 128);
    /// requestAnimationFrame(function tick() {
    ///   const id = engine.next_token();
    ///   if (id !== undefined) output.textContent += engine.decode_token(id);
    ///   if (!engine.stream_done) requestAnimationFrame(tick);
    /// });
    /// ```
    #[wasm_bindgen]
    pub fn decode_token(&self, id: u32) -> String {
        match &self.gguf_vocab {
            Some(vocab) => vocab.decode(&[id]),
            None => String::new(),
        }
    }

    /// Decode a single token ID, correctly handling multi-byte UTF-8 sequences.
    ///
    /// SentencePiece tokenizers encode non-ASCII characters as consecutive
    /// byte-level tokens such as `<0xE4>`, `<0xB8>`, `<0xAD>` (the UTF-8
    /// encoding of `中`).  The basic `decode_token` function returns incorrect
    /// Latin-1 characters in these cases because it treats each byte as an
    /// independent Unicode scalar.
    ///
    /// `decode_token_chunk` accumulates bytes in an internal buffer until a
    /// complete, valid UTF-8 sequence is assembled, then returns it as a
    /// `String`.  While the sequence is incomplete it returns an empty string,
    /// and when a regular (non-byte) token is encountered it flushes any
    /// buffered bytes (replacing invalid sequences with U+FFFD) before
    /// returning the decoded text.
    ///
    /// **Use this instead of `decode_token` whenever you are streaming tokens
    /// that may include non-Latin characters.**
    ///
    /// ```javascript
    /// engine.begin_stream(prompt, 256);
    /// function tick() {
    ///   const id = engine.next_token();
    ///   if (id !== undefined) output.textContent += engine.decode_token_chunk(id);
    ///   if (!engine.stream_done) requestAnimationFrame(tick);
    /// }
    /// requestAnimationFrame(tick);
    /// ```
    #[wasm_bindgen]
    pub fn decode_token_chunk(&mut self, id: u32) -> String {
        let vocab = match &self.gguf_vocab {
            Some(v) => v,
            None => return String::new(),
        };

        if let Some(token) = vocab.decode_token(id) {
            // Detect SentencePiece byte-level tokens: exactly "<0xXX>" (6 chars)
            if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
                if let Ok(byte) = u8::from_str_radix(&token[3..5], 16) {
                    self.utf8_byte_buf.push(byte);
                    return match std::str::from_utf8(&self.utf8_byte_buf) {
                        Ok(s) => {
                            let out = s.to_owned();
                            self.utf8_byte_buf.clear();
                            out
                        }
                        // Incomplete multi-byte sequence — keep buffering.
                        Err(_) => String::new(),
                    };
                }
            }
        }

        // Regular (non-byte) token: flush any pending bytes first, then decode.
        let prefix = if self.utf8_byte_buf.is_empty() {
            String::new()
        } else {
            let flushed = String::from_utf8_lossy(&self.utf8_byte_buf).into_owned();
            self.utf8_byte_buf.clear();
            flushed
        };
        let decoded = vocab.decode(&[id]);
        if prefix.is_empty() {
            decoded
        } else {
            prefix + &decoded
        }
    }

    /// Flush an incomplete UTF-8 suffix at the end of generation.
    #[wasm_bindgen]
    pub fn flush_decode(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.utf8_byte_buf).into_owned();
        self.utf8_byte_buf.clear();
        text
    }

    /// Truncate `text` so that it fits within `budget` tokens when encoded.
    ///
    /// Encodes `text` with the embedded GGUF vocabulary, keeps the **last**
    /// `budget` tokens (tail of the text is preferred, so recent context is
    /// preserved), and decodes them back to a string.  Returns `text` unchanged
    /// if it already fits or if no vocab is available.
    ///
    /// A typical call reserves space for the system prompt + generated output:
    ///
    /// ```javascript
    /// // Keep only the tail of the conversation that fits in the context
    /// const budget = engine.max_seq_len - 256; // leave 256 tokens for output
    /// const trimmed = engine.truncate_to_context(conversationText, budget);
    /// ```
    #[wasm_bindgen]
    pub fn truncate_to_context(&self, text: &str, budget: u32) -> String {
        let vocab = match &self.gguf_vocab {
            Some(v) => v,
            None => return text.to_string(),
        };
        let tokens = vocab.encode(text);
        let n = budget as usize;
        if tokens.len() <= n {
            return text.to_string();
        }
        // Keep the last `n` tokens (most recent context).
        vocab.decode(&tokens[tokens.len() - n..])
    }

    /// Full text-in / text-out generation using the embedded GGUF vocabulary.
    ///
    /// Encodes `prompt` with the embedded vocab, runs greedy generation for up
    /// to `max_tokens` steps, then decodes the output back to text. Stops
    /// automatically at EOS.
    ///
    /// Returns an empty string if no GGUF vocab is available.
    ///
    /// # JS example
    /// ```javascript
    /// engine.reset();
    /// const response = engine.generate_text("What is Rust?", 128);
    /// output.textContent = response;
    /// ```
    #[wasm_bindgen]
    pub fn generate_text(&mut self, prompt: &str, max_tokens: u32) -> Result<String, JsError> {
        let raw_tokens = match &self.gguf_vocab {
            Some(vocab) => vocab.encode(prompt),
            None => return Ok(String::new()),
        };
        let prompt_tokens = self.with_bos(&raw_tokens);
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let eos = self.eos_token_id;
        let stop_seqs = &self.stop_sequences;
        let vocab_ref = &self.gguf_vocab;
        let mut text_accum = String::new();
        let t0 = now_ms();
        let mut gen = Generator::new(&mut self.model, params);
        let generated = gen.generate(
            &prompt_tokens,
            max_tokens as usize,
            eos,
            || 0.5,
            |token_id, _pos| {
                if !stop_seqs.is_empty() {
                    if let Some(v) = vocab_ref {
                        let piece = v.decode(&[token_id]);
                        text_accum.push_str(&piece);
                        for seq in stop_seqs.iter() {
                            if text_accum.ends_with(seq.as_str()) {
                                return false;
                            }
                        }
                    }
                }
                true
            },
        );
        self.last_prefill_ms = now_ms() - t0;
        self.last_decode_ms = 0.0;
        self.last_tokens_generated = generated.len() as u32;
        self.kv_pos = gen.position();
        self.take_read_error().map_err(|e| JsError::new(&e))?;
        Ok(match &self.gguf_vocab {
            Some(vocab) => vocab.decode(&generated),
            None => String::new(),
        })
    }

    /// Full text-in / text-out generation with explicit sampling parameters.
    ///
    /// Like `generate_text` but with the full set of sampling controls:
    ///
    /// - `temperature`: 0 = greedy, higher = more diverse
    /// - `top_p`: nucleus sampling (1.0 = disabled)
    /// - `top_k`: top-k sampling, applied when `top_p` is 1.0 and `min_p` is 0.0 (0 = disabled)
    /// - `repeat_penalty`: repetition penalty (1.0 = disabled)
    /// - `min_p`: min-p threshold (0.0 = disabled)
    ///
    /// Returns the decoded generated text. Returns an empty string if no GGUF vocab is available.
    /// Respects stop sequences registered via `add_stop_sequence`.
    ///
    /// # JS example
    /// ```javascript
    /// engine.reset();
    /// const response = engine.generate_text_with_params(
    ///   "What is Rust?", 128, 0.8, 0.95, 40, 1.1, 0.0
    /// );
    /// output.textContent = response;
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen]
    pub fn generate_text_with_params(
        &mut self,
        prompt: &str,
        max_tokens: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repeat_penalty: f32,
        min_p: f32,
    ) -> Result<String, JsError> {
        let raw_tokens = match &self.gguf_vocab {
            Some(vocab) => vocab.encode(prompt),
            None => return Ok(String::new()),
        };
        let token_ids = self.generate_with_params(
            &raw_tokens,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repeat_penalty,
            min_p,
        )?;
        Ok(match &self.gguf_vocab {
            Some(vocab) => vocab.decode(&token_ids),
            None => String::new(),
        })
    }

    /// Streaming text-in / text-out generation with a per-token JS callback.
    ///
    /// Encodes `prompt` with the embedded GGUF vocabulary, generates up to
    /// `max_tokens` tokens, and calls `on_token(token_str)` with the decoded
    /// text for each token as it is produced.  Returns the number of tokens
    /// generated (excluding any EOS token).
    ///
    /// Returns 0 if no GGUF vocab is available.
    ///
    /// # Note on browser streaming
    /// `on_token` is called synchronously inside WASM, so the browser will
    /// not visually update between tokens.  For visible character-by-character
    /// output, use `begin_stream` + `next_token` with `requestAnimationFrame`.
    ///
    /// # JS example
    /// ```javascript
    /// engine.reset();
    /// let out = '';
    /// const count = engine.generate_stream("What is Rust?", 128, (token) => {
    ///   out += token;
    /// });
    /// output.textContent = out;
    /// ```
    #[wasm_bindgen]
    pub fn generate_stream(
        &mut self,
        prompt: &str,
        max_tokens: u32,
        on_token: &js_sys::Function,
    ) -> Result<u32, JsError> {
        // Encode and generate first, then decode per-token for callbacks.
        let raw_tokens = match &self.gguf_vocab {
            Some(vocab) => vocab.encode(prompt),
            None => return Ok(0),
        };
        let prompt_tokens = self.with_bos(&raw_tokens);
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let eos = self.eos_token_id;
        // Generate all tokens — vocab and model are different fields so this
        // is safe to split-borrow after the encode above.
        let generated = {
            let mut gen = Generator::new(&mut self.model, params);
            let result = gen.generate(
                &prompt_tokens,
                max_tokens as usize,
                eos,
                || 0.5,
                |_, _| true,
            );
            self.kv_pos = gen.position();
            result
        };
        self.take_read_error().map_err(|e| JsError::new(&e))?;
        let mut count = 0u32;
        if let Some(vocab) = &self.gguf_vocab {
            for id in &generated {
                let token_str = vocab.decode(&[*id]);
                let _ = on_token.call1(&JsValue::NULL, &JsValue::from_str(&token_str));
                count += 1;
            }
        }
        Ok(count)
    }

    /// Streaming text-in / text-out with explicit sampling parameters.
    ///
    /// Like `generate_stream` but with the full set of sampling controls:
    ///
    /// - `temperature`: 0 = greedy, higher = more diverse
    /// - `top_p`: nucleus sampling (1.0 = disabled)
    /// - `top_k`: top-k sampling, applied when `top_p` is 1.0 and `min_p` is 0.0 (0 = disabled)
    /// - `repeat_penalty`: repetition penalty (1.0 = disabled, 1.1–1.3 = typical)
    /// - `min_p`: min-p threshold (0.0 = disabled)
    ///
    /// Encodes `prompt` with the embedded GGUF vocabulary, generates up to
    /// `max_tokens` tokens, and calls `on_token(token_str)` with the decoded
    /// text for each token.  Respects stop sequences registered via
    /// `add_stop_sequence`.  Returns the number of tokens generated.
    ///
    /// Returns 0 if no GGUF vocab is available.
    ///
    /// # JS example
    /// ```javascript
    /// engine.add_stop_sequence("<|im_end|>");
    /// engine.reset();
    /// let out = '';
    /// const count = engine.generate_stream_with_params(
    ///   prompt, 200, 0.8, 0.95, 40, 1.1, 0.0,
    ///   (token) => { out += token; }
    /// );
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen]
    pub fn generate_stream_with_params(
        &mut self,
        prompt: &str,
        max_tokens: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repeat_penalty: f32,
        min_p: f32,
        on_token: &js_sys::Function,
    ) -> Result<u32, JsError> {
        let raw_tokens = match &self.gguf_vocab {
            Some(vocab) => vocab.encode(prompt),
            None => return Ok(0),
        };
        self.begin_stream_with_params(
            &raw_tokens,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repeat_penalty,
            min_p,
        );
        let mut count = 0u32;
        while let Some(token_id) = self.next_token() {
            if let Some(vocab) = &self.gguf_vocab {
                let token_str = vocab.decode(&[token_id]);
                let _ = on_token.call1(&JsValue::NULL, &JsValue::from_str(&token_str));
            }
            count += 1;
        }
        match &self.read_error {
            Some(error) => Err(JsError::new(error)),
            None => Ok(count),
        }
    }

    // -----------------------------------------------------------------------
    // Token-by-token streaming API
    // -----------------------------------------------------------------------

    /// Prepare for token-by-token streaming.
    ///
    /// Runs the prefill pass on `prompt_tokens`, then initialises internal
    /// state so that subsequent calls to `next_token()` each produce one
    /// output token. The first call samples prefill logits without advancing
    /// the KV cache. With no prompt or BOS, token 0 seeds the first forward pass.
    /// A zero token budget still prefills the prompt but produces no output.
    /// Call `engine.reset()` before `begin_stream()` to start
    /// a fresh conversation.
    ///
    /// # JS example
    /// ```javascript
    /// engine.reset();
    /// engine.begin_stream(promptIds, 128);
    /// function tick() {
    ///   const id = engine.next_token();
    ///   if (id === undefined) { return; }
    ///   output.textContent += tokenizer.decode_one(id);
    ///   requestAnimationFrame(tick);   // yield to browser, then continue
    /// }
    /// requestAnimationFrame(tick);
    /// ```
    #[wasm_bindgen]
    pub fn begin_stream(&mut self, prompt_tokens: &[u32], max_tokens: u32) {
        // Greedy (temperature=0) — reset params so any previous begin_stream_with_params
        // settings don't bleed into this stream.
        self.stream_params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        self.stream_rng_state = self.rng_seed;
        self.begin_stream_impl(prompt_tokens, max_tokens);
    }

    /// Like `begin_stream` but with temperature / top-p sampling.
    ///
    /// `temperature`: 0.0 = greedy, 0.7–1.0 = typical creative range.
    /// `top_p`: nucleus sampling threshold (0.0–1.0); 0.9 is a good default.
    ///
    /// # JS example
    /// ```javascript
    /// engine.reset();
    /// engine.begin_stream_with_params(promptIds, 128, 0.8, 0.9);
    /// function tick() {
    ///   const id = engine.next_token();
    ///   if (id === undefined) return;
    ///   output.textContent += tokenizer.decode_one(id);
    ///   requestAnimationFrame(tick);
    /// }
    /// requestAnimationFrame(tick);
    /// ```
    /// Begin a token-by-token stream with sampling parameters including top-k.
    ///
    /// - `temperature`: controls randomness (0 = greedy, higher = more random)
    /// - `top_p`: nucleus sampling — keep the smallest token set whose cumulative
    ///   probability ≥ `top_p` (1.0 = disabled; applied when < 1.0)
    /// - `top_k`: keep only the `top_k` highest-probability tokens before sampling
    ///   (0 = disabled; applied when `top_p` is 1.0 and `top_k` > 0)
    /// - `repeat_penalty`: penalty applied to logits of recently-seen tokens to
    ///   reduce repetition (1.0 = disabled, 1.1–1.3 = typical range)
    ///
    /// ```javascript
    /// engine.begin_stream_with_params(promptIds, 200, 0.8, 0.95, 40, 1.1, 0.0);
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen]
    pub fn begin_stream_with_params(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repeat_penalty: f32,
        min_p: f32,
    ) {
        self.stream_params = SamplingParams {
            temperature,
            top_p,
            top_k: top_k as usize,
            repeat_penalty,
            min_p,
            ..Default::default()
        };
        self.stream_rng_state = self.rng_seed;
        self.begin_stream_impl(prompt_tokens, max_tokens);
    }

    /// Async variant of [`Self::begin_stream_with_params`].  JS callers
    /// `await` the returned Promise before entering the `next_token_async`
    /// decode loop.
    ///
    /// With WebGPU active this runs the prompt on the GPU, reading back only
    /// the final logits. The sync variants always prefill on the CPU in a
    /// browser, because a GPU readback needs the event loop. If the GPU fails,
    /// the prompt is processed again on the CPU and the backend becomes CPU.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen]
    pub async fn begin_stream_with_params_async(
        &mut self,
        prompt_tokens: Vec<u32>,
        max_tokens: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repeat_penalty: f32,
        min_p: f32,
    ) {
        self.stream_params = SamplingParams {
            temperature,
            top_p,
            top_k: top_k as usize,
            repeat_penalty,
            min_p,
            ..Default::default()
        };
        self.stream_rng_state = self.rng_seed;
        self.begin_stream_async_impl(&prompt_tokens, max_tokens)
            .await;
    }

    /// Start a stream whose prompt is prefilled in chunks.
    ///
    /// Takes the same sampling arguments as
    /// [`Self::begin_stream_with_params`] but runs no model work. Call
    /// [`Self::prefill_step_async`] (or, for CPU-only prefill,
    /// [`Self::prefill_step`]) until it returns `true`, then decode with
    /// `next_token_async`. Between steps the caller can return to the event
    /// loop (for example to handle a cancel message in a Web Worker) and
    /// abandon the stream with `reset()`. The KV cache and logits equal those
    /// of a single batched prefill.
    ///
    /// ```javascript
    /// engine.reset();
    /// engine.begin_stream_chunked(ids, 128, 0.7, 0.9, 0, 1.1, 0);
    /// while (!await engine.prefill_step_async(64)) {
    ///   await new Promise(r => setTimeout(r));   // let messages run
    ///   if (cancelled) { engine.reset(); return; }
    /// }
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen]
    pub fn begin_stream_chunked(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repeat_penalty: f32,
        min_p: f32,
    ) {
        self.stream_params = SamplingParams {
            temperature,
            top_p,
            top_k: top_k as usize,
            repeat_penalty,
            min_p,
            ..Default::default()
        };
        self.stream_rng_state = self.rng_seed;
        let tokens = self.with_bos(prompt_tokens).into_owned();
        self.stream_prefill = None;
        self.stream_pending_logits = None;
        if tokens.is_empty() {
            self.finish_stream_setup(&tokens, max_tokens, None, 0.0);
            return;
        }
        // Not decodable until the last prefill step completes.
        self.stream_done = true;
        self.stream_remaining = 0;
        self.stream_stop_reason.clear();
        self.stream_prefill = Some(PendingPrefill {
            tokens,
            offset: 0,
            max_tokens,
            elapsed_ms: 0.0,
        });
    }

    /// Like [`Self::begin_stream_chunked`] for the next turn of a conversation:
    /// the part of the prompt that the KV cache already holds is not processed
    /// again. Pass the whole prompt, and call [`Self::reset_stream`] instead of
    /// `reset()` before it.
    ///
    /// Returns the number of reused prompt tokens. It is 0 after `reset()` or
    /// when the context cannot be reused; edited history reuses only the part
    /// before the edit. At least one token is always processed.
    ///
    /// Rounding depends on how many tokens are processed together, so a
    /// near-tie may resolve differently than after a full prefill.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen]
    pub fn begin_stream_reusing(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repeat_penalty: f32,
        min_p: f32,
    ) -> u32 {
        self.begin_stream_chunked(
            prompt_tokens,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repeat_penalty,
            min_p,
        );
        let Some(pending) = &mut self.stream_prefill else {
            return 0;
        };
        pending.offset = self.model.retain_kv_prefix(&pending.tokens);
        pending.offset as u32
    }

    /// Prefill up to `max_chunk_tokens` more prompt tokens of a stream started
    /// with [`Self::begin_stream_chunked`]. Returns `true` once the whole
    /// prompt is prefilled and decoding can start (also when no chunked
    /// prefill is pending). `last_prefill_ms` then holds the summed time of
    /// all steps.
    ///
    /// On the CPU, a step takes a multiple of four tokens, and the last one to
    /// three tokens of a prompt get their own step. For `max_chunk_tokens` of 4
    /// or more, the logits are therefore the same for every chunk size.
    #[wasm_bindgen]
    pub fn prefill_step(&mut self, max_chunk_tokens: u32) -> Result<bool, JsError> {
        let Some(state) = self.stream_prefill.take() else {
            return Ok(true);
        };
        let end = self.next_prefill_end(&state, max_chunk_tokens);
        let t0 = now_ms();
        let chunk = &state.tokens[state.offset..end];
        let logits = if state.offset == 0 {
            let logits = self.model.forward_prefill(chunk);
            self.model.take_error().map_or(Ok(logits), Err)
        } else {
            self.model.forward_prefill_chunk(chunk)
        };
        self.finish_prefill_step(state, end, logits, now_ms() - t0)
    }

    /// Async variant of [`Self::prefill_step`]. In a browser with WebGPU active
    /// this is the one that runs the prompt on the GPU.
    ///
    /// If the GPU fails, the backend becomes CPU and the following steps
    /// process the prompt again from its start.
    #[wasm_bindgen]
    pub async fn prefill_step_async(&mut self, max_chunk_tokens: u32) -> Result<bool, JsError> {
        let Some(state) = self.stream_prefill.take() else {
            return Ok(true);
        };
        let end = self.next_prefill_end(&state, max_chunk_tokens);
        let t0 = now_ms();
        let chunk = &state.tokens[state.offset..end];
        let logits = if state.offset == 0 {
            let logits = self.model.forward_prefill_async(chunk).await;
            self.model.take_error().map_or(Ok(logits), Err)
        } else {
            self.model.forward_prefill_chunk_async(chunk).await
        };
        self.finish_prefill_step(state, end, logits, now_ms() - t0)
    }

    /// Prompt tokens still waiting for [`Self::prefill_step`] (0 when none).
    #[wasm_bindgen(getter)]
    pub fn prefill_remaining(&self) -> u32 {
        self.stream_prefill
            .as_ref()
            .map_or(0, |p| (p.tokens.len() - p.offset) as u32)
    }

    /// Compatibility alias for `begin_stream`.
    ///
    /// Both APIs sample the first output from prefill logits, processing every
    /// prompt token exactly once. This does not perform partial-token healing.
    ///
    /// # JS example
    /// ```javascript
    /// engine.reset();
    /// const ids = engine.encode_text(engine.apply_chat_template(userMsg, sysMsg));
    /// engine.begin_stream_healed(ids, 256);
    /// requestAnimationFrame(function tick() {
    ///   const id = engine.next_token();
    ///   if (id !== undefined) output.textContent += tokenizer.decode_one(id);
    ///   if (!engine.stream_done) requestAnimationFrame(tick);
    /// });
    /// ```
    #[wasm_bindgen]
    pub fn begin_stream_healed(&mut self, prompt_tokens: &[u32], max_tokens: u32) {
        self.stream_params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        self.stream_rng_state = self.rng_seed;
        self.begin_stream_healed_impl(prompt_tokens, max_tokens);
    }

    /// Like `begin_stream_healed` but with full sampling parameters.
    ///
    /// Combines position-consistent prefill (see `begin_stream_healed`) with
    /// the same temperature / top-p / top-k / repeat-penalty / min-p controls
    /// available in `begin_stream_with_params`.
    ///
    /// # JS example
    /// ```javascript
    /// engine.reset();
    /// const ids = engine.encode_text(engine.apply_chat_template(userMsg, sysMsg));
    /// engine.begin_stream_healed_with_params(ids, 256, 0.8, 0.95, 40, 1.1, 0.0);
    /// requestAnimationFrame(function tick() {
    ///   const id = engine.next_token();
    ///   if (id !== undefined) output.textContent += tokenizer.decode_one(id);
    ///   if (!engine.stream_done) requestAnimationFrame(tick);
    /// });
    /// ```
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen]
    pub fn begin_stream_healed_with_params(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repeat_penalty: f32,
        min_p: f32,
    ) {
        self.stream_params = SamplingParams {
            temperature,
            top_p,
            top_k: top_k as usize,
            repeat_penalty,
            min_p,
            ..Default::default()
        };
        self.stream_rng_state = self.rng_seed;
        self.begin_stream_healed_impl(prompt_tokens, max_tokens);
    }

    /// Internal prefill + state initialisation shared by both begin_stream variants.
    fn begin_stream_impl(&mut self, prompt_tokens: &[u32], max_tokens: u32) {
        self.stream_prefill = None;
        let effective = self.with_bos(prompt_tokens).into_owned();
        let t0 = now_ms();
        let logits = if effective.is_empty() {
            None
        } else {
            Some(self.model.forward_prefill(&effective).data().to_vec())
        };
        if self.take_read_error().is_err() {
            return;
        }
        self.finish_stream_setup(&effective, max_tokens, logits, now_ms() - t0);
    }

    /// End of the next chunk of at most `max_chunk_tokens` tokens.
    fn next_prefill_end(&self, state: &PendingPrefill, max_chunk_tokens: u32) -> usize {
        let remaining = state.tokens.len() - state.offset;
        let on_cpu = !self.model.backend().has_gpu_weights();
        state.offset + prefill_chunk_len(remaining, max_chunk_tokens as usize, on_cpu)
    }

    /// Shared tail of the prefill steps: records progress, and sets up decoding
    /// after the last chunk. Returns `true` once the prompt is prefilled.
    fn finish_prefill_step(
        &mut self,
        mut state: PendingPrefill,
        end: usize,
        logits: Result<Tensor, ModelError>,
        elapsed_ms: f64,
    ) -> Result<bool, JsError> {
        state.elapsed_ms += elapsed_ms;
        let logits = match logits {
            Ok(logits) => logits,
            Err(ModelError::GpuContextLost(_)) => {
                // The cache is empty again: restart in chunks, so that the
                // caller can still cancel between them.
                state.offset = 0;
                self.stream_prefill = Some(state);
                return Ok(false);
            }
            Err(error) => {
                let message = error.to_string();
                if matches!(error, ModelError::WeightRead(_)) {
                    self.fail_read(message.clone());
                }
                return Err(JsError::new(&message));
            }
        };
        state.offset = end;
        if end < state.tokens.len() {
            self.stream_prefill = Some(state);
            return Ok(false);
        }
        self.finish_stream_setup(
            &state.tokens,
            state.max_tokens,
            Some(logits.data().to_vec()),
            state.elapsed_ms,
        );
        Ok(true)
    }

    /// Shared tail of every stream start: records prefill results and resets
    /// per-stream decode state.
    fn finish_stream_setup(
        &mut self,
        effective: &[u32],
        max_tokens: u32,
        logits: Option<Vec<f32>>,
        prefill_ms: f64,
    ) {
        self.stream_pending_logits = logits;
        let pos = self.model.kv_cache().position();
        self.last_prefill_ms = prefill_ms;
        self.last_decode_ms = 0.0;
        self.last_tokens_generated = 0;
        self.stream_decode_start_ms = 0.0;
        self.stream_pos = pos;
        self.kv_pos = pos;
        self.stream_last_token = *effective.last().unwrap_or(&0);
        self.stream_remaining = max_tokens as usize;
        self.stream_done = false;
        self.stream_stop_reason.clear();
        // Seed the repetition-penalty window with the tail of the prompt.
        let window = self.repeat_last_n;
        let n = if window == 0 {
            0
        } else {
            effective.len().min(window)
        };
        self.stream_recent_tokens.clear();
        if n > 0 {
            self.stream_recent_tokens
                .extend_from_slice(&effective[effective.len() - n..]);
        }
        // Reset stop-sequence accumulator for this stream.
        self.stream_text_accum.clear();
        if let Some(constraint) = self.json_constraint.as_mut() {
            constraint.reset();
        }
        self.json_error = None;
        self.read_error = None;
    }

    /// Choose the next streaming token from raw logits: repetition penalty,
    /// temperature, optional JSON-schema mask, then sampling.
    fn select_stream_token(&mut self, raw_logits: &[f32]) -> Result<u32, ConstraintError> {
        let params = self.stream_params.clone();
        let plain_greedy = params.temperature == 0.0 && params.repeat_penalty == 1.0;
        if plain_greedy && self.json_constraint.is_none() {
            return Ok(sampling::sample_greedy(raw_logits));
        }
        let mut logits = raw_logits.to_vec();
        let mut rng_val = 0.0;
        if !plain_greedy {
            // Apply repetition penalty before temperature so penalty operates on
            // raw logits (consistent with Generator::step and the llama.cpp convention).
            sampling::apply_repeat_penalty(
                &mut logits,
                &self.stream_recent_tokens,
                params.repeat_penalty,
            );
            sampling::apply_temperature(&mut logits, params.temperature);
            self.stream_rng_state = self
                .stream_rng_state
                .wrapping_mul(1664525)
                .wrapping_add(1013904223);
            rng_val = (self.stream_rng_state as f32) / (u32::MAX as f32);
        }
        match self.json_constraint.as_mut() {
            None => Ok(sampling::sample_with_params(&logits, &params, rng_val)),
            Some(constraint) => {
                let id = if params.temperature == 0.0 {
                    constraint.select_greedy(&logits)?
                } else {
                    constraint.apply_mask(&mut logits)?;
                    sampling::sample_with_params(&logits, &params, rng_val)
                };
                constraint.advance(id)?;
                Ok(id)
            }
        }
    }

    /// End the stream if the model could not read its file, and say why.
    fn take_read_error(&mut self) -> Result<(), String> {
        let Some(error) = self.model.take_error() else {
            return Ok(());
        };
        let message = error.to_string();
        self.fail_read(message.clone());
        Err(message)
    }

    fn fail_read(&mut self, message: String) {
        self.reset();
        self.stream_stop_reason = "error".into();
        self.read_error = Some(message);
    }

    fn json_eos_tokens(&self) -> Vec<u32> {
        let mut eos: Vec<u32> = self.eos_token_id.into_iter().collect();
        for &id in self.model.config().secondary_eos_tokens() {
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
        eos
    }

    fn install_json_schema(
        &mut self,
        vocab: std::sync::Arc<TokenBytes>,
        schema_json: &str,
    ) -> Result<(), JsError> {
        let schema = JsonSchema::parse(schema_json).map_err(|e| JsError::new(&e.to_string()))?;
        let constraint =
            JsonConstraint::new(std::sync::Arc::new(schema), vocab, self.json_eos_tokens())
                .map_err(|e| JsError::new(&e.to_string()))?;
        self.json_constraint = Some(constraint);
        self.json_error = None;
        Ok(())
    }

    /// Async variant of [`Self::begin_stream_impl`], which can prefill on the
    /// GPU in a browser.
    async fn begin_stream_async_impl(&mut self, prompt_tokens: &[u32], max_tokens: u32) {
        self.stream_prefill = None;
        let effective = self.with_bos(prompt_tokens).into_owned();
        let t0 = now_ms();
        let logits = if effective.is_empty() {
            None
        } else {
            let logits = self.model.forward_prefill_async(&effective).await;
            Some(logits.data().to_vec())
        };
        if self.take_read_error().is_err() {
            return;
        }
        self.finish_stream_setup(&effective, max_tokens, logits, now_ms() - t0);
    }

    /// Compatibility alias: ordinary streaming also processes each prompt token once.
    fn begin_stream_healed_impl(&mut self, prompt_tokens: &[u32], max_tokens: u32) {
        self.begin_stream_impl(prompt_tokens, max_tokens);
    }

    /// Generate and return the next token ID, or `undefined` when the stream
    /// is complete (EOS reached, `max_tokens` exhausted, or `stop_stream()`
    /// was called).
    ///
    /// Sampling parameters are those set by the most recent `begin_stream` or
    /// `begin_stream_with_params` call.  Call this inside
    /// `requestAnimationFrame` so the browser can update the DOM between
    /// tokens and the page remains responsive.
    #[wasm_bindgen]
    pub fn next_token(&mut self) -> Option<u32> {
        if self.stream_done || self.stream_remaining == 0 {
            if !self.stream_done {
                self.stream_done = true;
                self.stream_stop_reason = "length".to_string();
            }
            return None;
        }

        // Start the decode timer on the first call after begin_stream.
        if self.stream_decode_start_ms == 0.0 {
            self.stream_decode_start_ms = now_ms();
        }

        let raw_logits = if let Some(logits) = self.stream_pending_logits.take() {
            logits
        } else {
            let output = self.model.forward(self.stream_last_token, self.stream_pos);
            if self.take_read_error().is_err() {
                return None;
            }
            self.stream_pos += 1;
            output.data().to_vec()
        };
        // Capture raw pre-temperature logits for last_logits() getter.
        self.last_logits = raw_logits.clone();
        // Compute top-N log-probabilities if requested.
        if self.top_logprobs_n > 0 {
            self.top_logprobs_data =
                compute_top_logprobs(&self.last_logits, self.top_logprobs_n as usize);
        }
        let token_id = match self.select_stream_token(&raw_logits) {
            Ok(id) => id,
            Err(error) => {
                self.stream_pending_logits = Some(raw_logits);
                self.stream_done = true;
                self.stream_stop_reason = "error".to_string();
                self.json_error = Some(error.to_string());
                return None;
            }
        };

        self.stream_last_token = token_id;
        self.kv_pos = self.stream_pos;
        // Update rolling repetition-penalty window.
        if self.repeat_last_n > 0 {
            if self.stream_recent_tokens.len() >= self.repeat_last_n {
                self.stream_recent_tokens.remove(0);
            }
            self.stream_recent_tokens.push(token_id);
        }
        self.stream_remaining -= 1;

        if self
            .model
            .config()
            .is_eos_token(token_id, self.eos_token_id)
        {
            self.last_decode_ms = now_ms() - self.stream_decode_start_ms;
            self.stream_done = true;
            self.stream_stop_reason = "eos".to_string();
            return None;
        }

        // Check stop sequences by decoding the current token and appending it to
        // the accumulated text.  When a match is found the token is withheld (not
        // returned) so stop-sequence text never reaches the caller.
        if !self.stop_sequences.is_empty() {
            if let Some(vocab) = &self.gguf_vocab {
                let piece = vocab.decode(&[token_id]);
                self.stream_text_accum.push_str(&piece);
                for seq in &self.stop_sequences {
                    if self.stream_text_accum.ends_with(seq.as_str()) {
                        self.last_decode_ms = now_ms() - self.stream_decode_start_ms;
                        self.stream_done = true;
                        self.stream_stop_reason = "stop_sequence".to_string();
                        return None;
                    }
                }
            }
        }

        if self.json_constraint.as_ref().is_some_and(|c| c.must_end()) {
            // The JSON value is closed; only EOS could follow.
            self.stream_done = true;
            self.stream_stop_reason = "eos".to_string();
        } else if self.stream_remaining == 0 {
            self.stream_done = true;
            self.stream_stop_reason = "length".to_string();
        }

        self.last_tokens_generated += 1;
        self.last_decode_ms = now_ms() - self.stream_decode_start_ms;

        Some(token_id)
    }

    /// Async variant of [`Self::next_token`].  Required on wasm32 browsers
    /// when WebGPU is the active backend — the sync `forward` path deadlocks
    /// on the final `map_async` + `recv()` readback because the WebGPU
    /// mapping callback is serviced by JS microtasks that can't run during
    /// a sync WASM call, and `device.poll(Wait)` is a no-op on wasm32.
    ///
    /// Returns a Promise that resolves to the generated token id (or
    /// `undefined` on stream end).  Identical sampling + stop-sequence +
    /// EOS handling as `next_token`.  Safe to use on CPU backends too —
    /// the async path falls through to the sync fast path there.
    ///
    /// Rejects if weights cannot be read from the model file ([`Self::read_error`]),
    /// and on GPU execution/readback failure, without sampling invalid logits.
    /// The failed stream and KV context are cleared; after a GPU failure the
    /// backend becomes CPU;
    /// start a new generation (which prefills the prompt) before continuing.
    #[wasm_bindgen]
    pub async fn next_token_async(&mut self) -> Result<Option<u32>, JsValue> {
        if self.stream_done || self.stream_remaining == 0 {
            if !self.stream_done {
                self.stream_done = true;
                self.stream_stop_reason = "length".to_string();
            }
            return Ok(None);
        }

        if self.stream_decode_start_ms == 0.0 {
            self.stream_decode_start_ms = now_ms();
        }

        let raw_logits = if let Some(logits) = self.stream_pending_logits.take() {
            logits
        } else {
            let output = self
                .model
                .try_forward_async(self.stream_last_token, self.stream_pos)
                .await;
            let output = match output {
                Ok(output) => output,
                Err(ComputeError::WeightRead(message)) => {
                    self.fail_read(message.clone());
                    return Err(js_sys::Error::new(&message).into());
                }
                Err(error) => {
                    self.reset();
                    self.stream_stop_reason = "error".into();
                    return Err(js_sys::Error::new(&format!(
                        "{error}; context cleared and backend switched to CPU"
                    ))
                    .into());
                }
            };
            self.stream_pos += 1;
            output.data().to_vec()
        };
        self.last_logits = raw_logits.clone();
        if self.top_logprobs_n > 0 {
            self.top_logprobs_data =
                compute_top_logprobs(&self.last_logits, self.top_logprobs_n as usize);
        }
        let token_id = match self.select_stream_token(&raw_logits) {
            Ok(id) => id,
            Err(error) => {
                self.stream_pending_logits = Some(raw_logits);
                self.stream_done = true;
                self.stream_stop_reason = "error".to_string();
                self.json_error = Some(error.to_string());
                return Err(js_sys::Error::new(&error.to_string()).into());
            }
        };

        self.stream_last_token = token_id;
        self.kv_pos = self.stream_pos;
        if self.repeat_last_n > 0 {
            if self.stream_recent_tokens.len() >= self.repeat_last_n {
                self.stream_recent_tokens.remove(0);
            }
            self.stream_recent_tokens.push(token_id);
        }
        self.stream_remaining -= 1;

        if self
            .model
            .config()
            .is_eos_token(token_id, self.eos_token_id)
        {
            self.last_decode_ms = now_ms() - self.stream_decode_start_ms;
            self.stream_done = true;
            self.stream_stop_reason = "eos".to_string();
            return Ok(None);
        }

        if !self.stop_sequences.is_empty() {
            if let Some(vocab) = &self.gguf_vocab {
                let piece = vocab.decode(&[token_id]);
                self.stream_text_accum.push_str(&piece);
                for seq in &self.stop_sequences {
                    if self.stream_text_accum.ends_with(seq.as_str()) {
                        self.last_decode_ms = now_ms() - self.stream_decode_start_ms;
                        self.stream_done = true;
                        self.stream_stop_reason = "stop_sequence".to_string();
                        return Ok(None);
                    }
                }
            }
        }

        if self.json_constraint.as_ref().is_some_and(|c| c.must_end()) {
            // The JSON value is closed; only EOS could follow.
            self.stream_done = true;
            self.stream_stop_reason = "eos".to_string();
        } else if self.stream_remaining == 0 {
            self.stream_done = true;
            self.stream_stop_reason = "length".to_string();
        }

        self.last_tokens_generated += 1;
        self.last_decode_ms = now_ms() - self.stream_decode_start_ms;
        Ok(Some(token_id))
    }

    /// Signal the current stream to stop after the next `next_token()` call.
    /// The JS Stop button should call this, then wait for `next_token()` to
    /// return `undefined` before updating the UI.
    #[wasm_bindgen]
    pub fn stop_stream(&mut self) {
        if !self.stream_done {
            self.stream_stop_reason = "user".to_string();
        }
        self.stream_done = true;
    }

    /// Whether the current stream has finished.
    #[wasm_bindgen(getter)]
    pub fn stream_done(&self) -> bool {
        self.stream_done
    }

    /// Why the most-recent stream stopped.
    ///
    /// Returns one of:
    /// - `"eos"` — the model emitted the EOS token
    /// - `"length"` — `max_tokens` budget was exhausted
    /// - `"stop_sequence"` — a registered stop sequence was matched
    /// - `"user"` — `stop_stream()` was called
    /// - `""` (empty) — stream not yet started or still running
    ///
    /// # JS example
    /// ```javascript
    /// while (!engine.stream_done) engine.next_token();
    /// console.log("Stopped because:", engine.stream_stop_reason);
    /// ```
    #[wasm_bindgen(getter)]
    pub fn stream_stop_reason(&self) -> String {
        self.stream_stop_reason.clone()
    }

    /// Register a stop sequence.
    ///
    /// Generation halts (without emitting the matched tokens) as soon as the
    /// decoded output ends with `sequence`.  Call once per stop string before
    /// `begin_stream` or `generate_with_params`.
    ///
    /// Stop sequences are cleared by `reset()` or `clear_stop_sequences()`.
    ///
    /// ```javascript
    /// engine.add_stop_sequence("<|im_end|>");
    /// engine.add_stop_sequence("</s>");
    /// engine.begin_stream_with_params(promptIds, 200, 0.8, 0.95, 40, 1.1);
    /// ```
    #[wasm_bindgen]
    pub fn add_stop_sequence(&mut self, sequence: &str) {
        if !sequence.is_empty() {
            self.stop_sequences.push(sequence.to_string());
        }
    }

    /// Remove all registered stop sequences.
    #[wasm_bindgen]
    pub fn clear_stop_sequences(&mut self) {
        self.stop_sequences.clear();
    }

    /// Set the LCG RNG seed used for the next sampled generation call.
    ///
    /// Controls the random state passed to `begin_stream_with_params` and
    /// `generate_with_params`, enabling reproducible outputs.  The seed is
    /// applied on the next call and then *not* automatically reset, so the
    /// same seed will be reused on subsequent calls unless `set_rng_seed` or
    /// `reset()` is called again.
    ///
    /// `reset()` restores the seed to the default `0x12345678`.
    ///
    /// ```javascript
    /// engine.set_rng_seed(42);
    /// const out1 = engine.generate_text("Hello", 50);
    /// engine.set_rng_seed(42);
    /// const out2 = engine.generate_text("Hello", 50);
    /// // out1 === out2
    /// ```
    #[wasm_bindgen]
    pub fn set_rng_seed(&mut self, seed: u32) {
        self.rng_seed = seed;
    }

    /// Set the repetition-penalty look-back window (number of recent tokens to
    /// penalise).  Use `0` to disable repetition penalty entirely.  Default: 64.
    ///
    /// Takes effect on the next `begin_stream*` call.
    ///
    /// # JS example
    /// ```javascript
    /// engine.set_repeat_last_n(128); // wider window for creative writing
    /// engine.set_repeat_last_n(0);   // disable repeat penalty
    /// ```
    #[wasm_bindgen]
    pub fn set_repeat_last_n(&mut self, n: u32) {
        self.repeat_last_n = n as usize;
    }

    /// Current repetition-penalty window size (0 = disabled).
    #[wasm_bindgen(getter)]
    pub fn repeat_last_n(&self) -> u32 {
        self.repeat_last_n as u32
    }

    // -----------------------------------------------------------------------
    // Batch generation (returns all tokens at once)
    // -----------------------------------------------------------------------

    /// Generate `max_tokens` tokens starting from `prompt_tokens` (greedy).
    /// Stops early at EOS. Returns a Uint32Array of generated token IDs.
    #[wasm_bindgen]
    pub fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: u32,
    ) -> Result<Vec<u32>, JsError> {
        let effective = self.with_bos(prompt_tokens);
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let stop_seqs = &self.stop_sequences;
        let vocab = &self.gguf_vocab;
        let mut text_accum = String::new();
        let t0 = now_ms();
        let mut gen = Generator::new(&mut self.model, params);
        let result = gen.generate(
            &effective,
            max_tokens as usize,
            self.eos_token_id,
            || 0.5,
            |token_id, _pos| {
                if !stop_seqs.is_empty() {
                    if let Some(v) = vocab {
                        let piece = v.decode(&[token_id]);
                        text_accum.push_str(&piece);
                        for seq in stop_seqs.iter() {
                            if text_accum.ends_with(seq.as_str()) {
                                return false;
                            }
                        }
                    }
                }
                true
            },
        );
        self.last_prefill_ms = now_ms() - t0;
        self.last_decode_ms = 0.0;
        self.last_tokens_generated = result.len() as u32;
        self.kv_pos = gen.position();
        self.take_read_error().map_err(|e| JsError::new(&e))?;
        Ok(result)
    }

    /// Generate a batch of tokens with explicit sampling parameters.
    ///
    /// - `temperature`: 0 = greedy, higher = more diverse
    /// - `top_p`: nucleus sampling (1.0 = disabled)
    /// - `top_k`: top-k sampling, applied when `top_p` is 1.0 and `min_p` is 0.0 (0 = disabled)
    /// - `repeat_penalty`: repetition penalty applied to recently-seen tokens (1.0 = disabled)
    /// - `min_p`: min-p threshold (0.0 = disabled); applied after `top_p`, before `top_k`
    ///
    /// Stops early at EOS. Uses a fixed LCG RNG seed for reproducibility.
    #[allow(clippy::too_many_arguments)]
    #[wasm_bindgen]
    pub fn generate_with_params(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        repeat_penalty: f32,
        min_p: f32,
    ) -> Result<Vec<u32>, JsError> {
        let effective = self.with_bos(prompt_tokens);
        let params = SamplingParams {
            temperature,
            top_p,
            top_k: top_k as usize,
            repeat_penalty,
            min_p,
            ..Default::default()
        };
        let stop_seqs = &self.stop_sequences;
        let vocab = &self.gguf_vocab;
        let mut text_accum = String::new();
        let t0 = now_ms();
        let mut gen = Generator::new(&mut self.model, params);
        // Simple LCG for browser-side RNG (seeded from self.rng_seed)
        let mut state: u32 = self.rng_seed;
        let mut rng = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state as f32) / (u32::MAX as f32)
        };
        let result = gen.generate(
            &effective,
            max_tokens as usize,
            self.eos_token_id,
            &mut rng,
            |token_id, _pos| {
                if !stop_seqs.is_empty() {
                    if let Some(v) = vocab {
                        let piece = v.decode(&[token_id]);
                        text_accum.push_str(&piece);
                        for seq in stop_seqs.iter() {
                            if text_accum.ends_with(seq.as_str()) {
                                return false;
                            }
                        }
                    }
                }
                true
            },
        );
        self.last_prefill_ms = now_ms() - t0;
        self.last_decode_ms = 0.0;
        self.last_tokens_generated = result.len() as u32;
        self.kv_pos = gen.position();
        self.take_read_error().map_err(|e| JsError::new(&e))?;
        Ok(result)
    }

    // -----------------------------------------------------------------------
    // Perplexity API
    // -----------------------------------------------------------------------

    /// Compute the perplexity of `text` under the loaded model.
    ///
    /// Encodes `text` with the embedded GGUF vocabulary, runs one forward pass
    /// per token, and measures the log-probability of each correct next-token
    /// prediction.  Perplexity = exp(−mean(log_probs)).
    ///
    /// The KV cache is reset **before and after** the evaluation so the engine
    /// returns to a clean state.
    ///
    /// Returns `f32::INFINITY` if the text encodes to fewer than 2 tokens or if
    /// no GGUF vocabulary is available.
    ///
    /// # JS example
    /// ```javascript
    /// const ppl = engine.compute_perplexity("The quick brown fox");
    /// console.log("Perplexity:", ppl);
    /// ```
    #[wasm_bindgen]
    pub fn compute_perplexity(&mut self, text: &str) -> Result<f32, JsError> {
        let raw_tokens = match &self.gguf_vocab {
            Some(vocab) => vocab.encode(text),
            None => return Ok(f32::INFINITY),
        };
        let tokens = self.with_bos(&raw_tokens);
        if tokens.len() < 2 {
            return Ok(f32::INFINITY);
        }

        // Reset before evaluation to start from a clean KV state.
        self.model.reset();
        self.stream_pending_logits = None;
        self.stream_done = true;
        self.stream_remaining = 0;

        let n = tokens.len();
        let mut total_log_prob: f64 = 0.0;

        for i in 0..(n - 1) {
            let input_token = tokens[i];
            let target_token = tokens[i + 1] as usize;
            let logits_tensor = self.model.forward(input_token, i);
            self.take_read_error().map_err(|e| JsError::new(&e))?;
            let logits = logits_tensor.data();
            // Numerically-stable log-softmax at target_token.
            let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = logits.iter().map(|&x| (x - max_l).exp()).sum();
            let log_prob = (logits[target_token] - max_l) - sum_exp.ln();
            total_log_prob += log_prob as f64;
        }

        // Reset after evaluation, restoring clean state for subsequent inference.
        self.model.reset();
        self.stream_pending_logits = None;
        self.stream_done = true;
        self.stream_remaining = 0;
        self.kv_pos = 0;
        self.stream_done = true;

        let nll = -total_log_prob / (n - 1) as f64;
        Ok(nll.exp() as f32)
    }

    // -----------------------------------------------------------------------
    // Last-step logits API
    // -----------------------------------------------------------------------

    /// Raw pre-temperature logits from the most recent forward pass.
    ///
    /// Returns the full vocabulary logit vector as a `Float32Array`.  These
    /// are the raw values *before* temperature scaling, repetition penalty,
    /// or any sampling filter — equivalent to the model's raw next-token
    /// distribution.
    ///
    /// Useful for:
    /// - Scoring candidate continuations (classification, ranking)
    /// - Computing perplexity / cross-entropy
    /// - Inspecting the model's "confidence" about the next token
    ///
    /// Returns an empty array before any inference has been run, and is
    /// cleared by `reset()`.
    ///
    /// ```javascript
    /// engine.begin_stream(promptIds, 1); // one token prefill+decode
    /// engine.next_token();
    /// const logits = engine.last_logits; // Float32Array of vocab_size
    /// const topTokenId = logits.indexOf(Math.max(...logits));
    /// ```
    #[wasm_bindgen(getter)]
    pub fn last_logits(&self) -> Vec<f32> {
        self.last_logits.clone()
    }

    // -----------------------------------------------------------------------
    // Top-N log-probabilities API
    // -----------------------------------------------------------------------

    /// Set how many top log-probability entries to capture after each forward
    /// pass.  Pass `0` (the default) to disable and save the computation.
    ///
    /// When enabled, `top_logprobs` is populated after every `next_token()`
    /// call and after every token in `generate_stream_with_params`.
    ///
    /// # JS example
    /// ```javascript
    /// engine.set_top_logprobs(5);
    /// engine.begin_stream(promptIds, 64);
    /// while (!engine.stream_done) {
    ///   engine.next_token();
    ///   const lp = engine.top_logprobs; // Float32Array [id0, lp0, id1, lp1, ...]
    /// }
    /// ```
    #[wasm_bindgen]
    pub fn set_top_logprobs(&mut self, n: u32) {
        self.top_logprobs_n = n;
        self.top_logprobs_data.clear();
    }

    /// Interleaved top-N log-probabilities from the last forward pass.
    ///
    /// Layout: `[token_id_0 as f32, log_prob_0, token_id_1 as f32, log_prob_1, ...]`
    /// sorted by descending log-probability.  Length is `top_logprobs_n * 2`.
    ///
    /// Returns an empty array if `set_top_logprobs(0)` (default) or before
    /// any inference has been run.
    #[wasm_bindgen(getter)]
    pub fn top_logprobs(&self) -> Vec<f32> {
        self.top_logprobs_data.clone()
    }

    // -----------------------------------------------------------------------
    // Performance metrics API
    // -----------------------------------------------------------------------

    /// Milliseconds spent in the last prefill (prompt processing) phase.
    ///
    /// For `generate_tokens` / `generate_text` / `generate_with_params` this
    /// covers the entire call (prefill + decode are not separated internally).
    /// For the streaming API (`begin_stream` + `next_token`) this covers only
    /// the `begin_stream()` call.
    #[wasm_bindgen(getter)]
    pub fn last_prefill_ms(&self) -> f64 {
        self.last_prefill_ms
    }

    /// Milliseconds spent in decode steps of the last generation call.
    ///
    /// For batch generation (`generate_tokens` etc.) this is always 0 — see
    /// `last_prefill_ms` for the total time.  For the streaming API this
    /// accumulates across all `next_token()` calls since the last
    /// `begin_stream()`.
    #[wasm_bindgen(getter)]
    pub fn last_decode_ms(&self) -> f64 {
        self.last_decode_ms
    }

    /// Number of tokens generated by the last generation call (excludes prompt
    /// tokens and the EOS token itself).
    #[wasm_bindgen(getter)]
    pub fn last_tokens_generated(&self) -> u32 {
        self.last_tokens_generated
    }

    /// Decode throughput in tokens per second for the last generation call.
    ///
    /// For the streaming API this is calculated from `last_decode_ms`.
    /// For batch generation this is calculated from `last_prefill_ms`
    /// (the total call duration).
    ///
    /// Returns 0.0 if no generation has been run or if timing data is
    /// unavailable.
    #[wasm_bindgen(getter)]
    pub fn tokens_per_second(&self) -> f64 {
        let ms = if self.last_decode_ms > 0.0 {
            self.last_decode_ms
        } else {
            self.last_prefill_ms
        };
        if ms > 0.0 && self.last_tokens_generated > 0 {
            (self.last_tokens_generated as f64) / (ms / 1000.0)
        } else {
            0.0
        }
    }

    /// Return a JSON string summarising the performance metrics from the last
    /// generation call.
    ///
    /// ```javascript
    /// const perf = JSON.parse(engine.performance_summary());
    /// console.log(`TTFT: ${perf.prefill_ms.toFixed(1)} ms`);
    /// console.log(`Decode: ${perf.tokens_per_second.toFixed(1)} tok/s`);
    /// ```
    #[wasm_bindgen]
    pub fn performance_summary(&self) -> String {
        format!(
            r#"{{"prefill_ms":{:.2},"decode_ms":{:.2},"tokens_generated":{},"tokens_per_second":{:.2}}}"#,
            self.last_prefill_ms,
            self.last_decode_ms,
            self.last_tokens_generated,
            self.tokens_per_second(),
        )
    }

    /// Merge a LoRA adapter (SafeTensors format) into the model weights.
    ///
    /// Pass the raw bytes of a `.safetensors` file containing LoRA A/B matrices.
    /// After merging, the adapter's effect is permanent for this engine instance;
    /// call `FlareEngine.load()` again to restore the base model.
    ///
    /// ```javascript
    /// const resp = await fetch('lora-adapter.safetensors');
    /// const bytes = new Uint8Array(await resp.arrayBuffer());
    /// engine.merge_lora(bytes);
    /// ```
    #[wasm_bindgen]
    pub fn merge_lora(&mut self, adapter_bytes: &[u8]) -> Result<(), JsError> {
        let adapter = flare_loader::load_lora_from_safetensors(adapter_bytes)
            .map_err(|e| JsError::new(&format!("LoRA load error: {e}")))?;
        self.model
            .merge_lora(&adapter)
            .map_err(|e| JsError::new(&format!("LoRA merge error: {e}")))?;
        Ok(())
    }

    /// Merge a LoRA adapter with a custom alpha scaling factor.
    ///
    /// Same as `merge_lora` but overrides the alpha value embedded in the
    /// adapter file.  The effective scaling is `alpha / rank`.
    #[wasm_bindgen]
    pub fn merge_lora_with_alpha(
        &mut self,
        adapter_bytes: &[u8],
        alpha: f32,
    ) -> Result<(), JsError> {
        let mut adapter = flare_loader::load_lora_from_safetensors(adapter_bytes)
            .map_err(|e| JsError::new(&format!("LoRA load error: {e}")))?;
        adapter.alpha = alpha;
        self.model
            .merge_lora(&adapter)
            .map_err(|e| JsError::new(&format!("LoRA merge error: {e}")))?;
        Ok(())
    }

    // --- P2P / collaborative inference primitives (issue #389) ---
    //
    // These primitives expose the "head" and "tail" of a forward pass so
    // that a JavaScript orchestrator (e.g. a WebRTC mesh) can split
    // inference across multiple peers. A coordinator peer calls
    // `embed_token` to get the initial hidden state, ships it through a
    // chain of peers that each run some subset of transformer layers, and
    // finally calls `output_projection` on the returned hidden state to
    // obtain logits.
    //
    // Note: processing an arbitrary individual transformer layer is not
    // exposed here because the KV cache state for that layer lives inside
    // the owning `Model`. Full P2P layer sharding will require additional
    // KV-cache plumbing; these two primitives are sufficient to begin
    // P2P experimentation on top of the existing forward methods.

    /// Look up the token embedding row for `token_id` as a flat `Float32Array`.
    ///
    /// The length of the returned vector is `hidden_dim`. See also
    /// [`FlareEngine::output_projection`] for the inverse tail step.
    #[wasm_bindgen]
    pub fn embed_token(&self, token_id: u32) -> Vec<f32> {
        self.model.embed_token(token_id)
    }

    /// Apply final RMSNorm + output projection to a hidden state and
    /// return logits over the vocabulary.
    ///
    /// `hidden` must have length `hidden_dim`. The returned vector has
    /// length `vocab_size`.
    #[wasm_bindgen]
    pub fn output_projection(&self, hidden: Vec<f32>) -> Vec<f32> {
        self.model.output_projection(&hidden)
    }
}

/// Progressive loader that fetches a GGUF model from a URL with streaming
/// download progress.
///
/// This enables the browser demo to show download progress as the model
/// arrives over the network, then layer-loading progress as the model is
/// parsed. For a 500MB Q4 model the download phase dominates; displaying
/// progress prevents the page from appearing frozen.
///
/// # JS example
///
/// ```javascript
/// const loader = new FlareProgressiveLoader('https://example.com/model.gguf');
/// const engine = await loader.load((loaded, total) => {
///   const pct = total > 0 ? Math.round(loaded / total * 100) : 0;
///   progressBar.value = pct / 100;
///   statusText.textContent = `Downloading… ${pct}%`;
/// });
/// ```
#[wasm_bindgen]
pub struct FlareProgressiveLoader {
    url: String,
}

#[wasm_bindgen]
impl FlareProgressiveLoader {
    /// Create a loader for the given model URL.
    #[wasm_bindgen(constructor)]
    pub fn new(url: &str) -> FlareProgressiveLoader {
        FlareProgressiveLoader {
            url: url.to_string(),
        }
    }

    /// Fetch the model from the URL, calling `on_progress(loaded_bytes, total_bytes)`
    /// as each chunk arrives, then parse and return a `FlareEngine`.
    ///
    /// `total_bytes` is 0 when the server does not send a `Content-Length` header
    /// (e.g. when the response is gzip-compressed or chunked).
    #[wasm_bindgen]
    pub async fn load(&self, on_progress: js_sys::Function) -> Result<FlareEngine, JsError> {
        let global = js_sys::global();
        let fetch: js_sys::Function = js_sys::Reflect::get(&global, &"fetch".into())
            .map_err(|_| JsError::new("fetch unavailable"))?
            .dyn_into()
            .map_err(|_| JsError::new("fetch unavailable"))?;
        let resp_promise: js_sys::Promise = fetch
            .call1(&global, &self.url.clone().into())
            .map_err(|_| JsError::new("fetch failed"))?
            .dyn_into()
            .map_err(|_| JsError::new("fetch did not return a Promise"))?;
        let resp_value = wasm_bindgen_futures::JsFuture::from(resp_promise)
            .await
            .map_err(|e| JsError::new(&format!("fetch failed: {e:?}")))?;

        let resp: web_sys::Response = resp_value
            .dyn_into()
            .map_err(|_| JsError::new("response cast failed"))?;

        if !resp.ok() {
            return Err(JsError::new(&format!(
                "HTTP error {} for {}",
                resp.status(),
                self.url
            )));
        }

        // Content-Length is optional; 0 means unknown
        let total_bytes: u32 = resp
            .headers()
            .get("content-length")
            .unwrap_or(None)
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);

        // Stream the body in chunks so we can report progress
        let body = resp
            .body()
            .ok_or_else(|| JsError::new("response has no body"))?;

        let reader: web_sys::ReadableStreamDefaultReader = body
            .get_reader()
            .dyn_into()
            .map_err(|_| JsError::new("ReadableStreamDefaultReader cast failed"))?;

        let mut bytes: Vec<u8> = if total_bytes > 0 {
            Vec::with_capacity(total_bytes as usize)
        } else {
            Vec::new()
        };

        loop {
            let chunk = wasm_bindgen_futures::JsFuture::from(reader.read())
                .await
                .map_err(|e| JsError::new(&format!("stream read error: {e:?}")))?;

            let done = js_sys::Reflect::get(&chunk, &JsValue::from_str("done"))
                .map_err(|_| JsError::new("missing 'done' in stream result"))?
                .as_bool()
                .unwrap_or(false);

            if done {
                break;
            }

            let value = js_sys::Reflect::get(&chunk, &JsValue::from_str("value"))
                .map_err(|_| JsError::new("missing 'value' in stream result"))?;

            let typed_array = js_sys::Uint8Array::new(&value);
            bytes.extend_from_slice(&typed_array.to_vec());

            // Fire progress callback: (loaded, total)
            let _ = on_progress.call2(
                &JsValue::NULL,
                &JsValue::from(bytes.len() as u32),
                &JsValue::from(total_bytes),
            );
        }

        // Signal download complete (in case total was unknown)
        let final_len = bytes.len() as u32;
        let _ = on_progress.call2(
            &JsValue::NULL,
            &JsValue::from(final_len),
            &JsValue::from(final_len),
        );

        // Parse GGUF and build the model
        let mut cursor = Cursor::new(bytes);
        let gguf = GgufFile::parse_header(&mut cursor)
            .map_err(|e| JsError::new(&format!("GGUF parse error: {e}")))?;
        let chat_template = detect_chat_template(&gguf);
        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32());
        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32());
        let add_bos_token = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let raw_chat_template = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let architecture = gguf.architecture().unwrap_or("unknown").to_string();
        let model_name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let gguf_vocab = GgufVocab::from_gguf(&gguf).ok();
        let metadata_json = build_metadata_json(&gguf);
        let mut config = gguf
            .to_model_config()
            .map_err(|e| JsError::new(&format!("model config error: {e}")))?;
        limit_browser_context(&mut config);

        // Use the progress-aware loader so layer parsing is also trackable in logs
        let weights = load_model_weights_with_progress(&gguf, &mut cursor, |current, total| {
            // Log layer loading progress to browser console (non-blocking)
            web_sys::console::debug_1(&format!("Flare: loading layer {current}/{total}").into());
        })
        .map_err(|e| JsError::new(&format!("weight load error: {e}")))?;

        Ok(FlareEngine {
            gpu_features: None,
            model: Model::new(config, weights),
            chat_template,
            gguf_vocab,
            eos_token_id,
            bos_token_id,
            add_bos_token,
            raw_chat_template,
            architecture,
            model_name,
            kv_pos: 0,
            stream_params: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            stream_rng_state: 0x12345678,
            stream_last_token: 0,
            stream_pending_logits: None,
            stream_recent_tokens: Vec::new(),
            repeat_last_n: 64,
            stream_pos: 0,
            stream_remaining: 0,
            stream_done: true,
            stream_stop_reason: String::new(),
            last_prefill_ms: 0.0,
            last_decode_ms: 0.0,
            last_tokens_generated: 0,
            stream_decode_start_ms: 0.0,
            stop_sequences: Vec::new(),
            stream_text_accum: String::new(),
            stream_prefill: None,
            rng_seed: 0x12345678,
            metadata_json,
            last_logits: Vec::new(),
            top_logprobs_n: 0,
            top_logprobs_data: Vec::new(),
            utf8_byte_buf: Vec::new(),
            json_constraint: None,
            json_error: None,
            json_vocab: None,
            read_error: None,
        })
    }
}

/// The tokenizer a `tokenizer.json` describes.
enum JsonTokenizer {
    Bpe(Box<BpeTokenizer>),
    Gemma4(Box<Gemma4Tokenizer>),
}

impl JsonTokenizer {
    fn from_json(json: &str) -> Result<Self, TokenizerError> {
        // Older Gemma files have the same structure, but not this token.
        if json.contains("\"<|turn>\"") {
            if let Ok(tokenizer) = Gemma4Tokenizer::from_json(json) {
                return Ok(Self::Gemma4(Box::new(tokenizer)));
            }
        }
        BpeTokenizer::from_json(json).map(|tokenizer| Self::Bpe(Box::new(tokenizer)))
    }

    fn common(&self) -> &dyn Tokenizer {
        match self {
            Self::Bpe(tokenizer) => tokenizer.as_ref(),
            Self::Gemma4(tokenizer) => tokenizer.as_ref(),
        }
    }

    fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        match self {
            Self::Bpe(tokenizer) => tokenizer.decode_bytes(tokens),
            Self::Gemma4(tokenizer) => tokenizer.decode_bytes(tokens),
        }
    }

    fn token_bytes_table(&self, len: usize) -> Vec<Option<Vec<u8>>> {
        match self {
            Self::Bpe(tokenizer) => tokenizer.token_bytes_table(len),
            Self::Gemma4(tokenizer) => tokenizer.token_bytes_table(len),
        }
    }
}

/// BPE tokenizer exported to JS for encoding prompts and decoding generated tokens.
///
/// Load from a HuggingFace `tokenizer.json` string, then use `encode` / `decode`
/// in coordination with `FlareEngine` to run full text-in / text-out inference.
///
/// # JS example
///
/// ```javascript
/// const resp = await fetch('tokenizer.json');
/// const json = await resp.text();
/// const tok = FlareTokenizer.from_json(json);
///
/// const ids = tok.encode("Hello, world!");
/// const engine = FlareEngine.load(modelBytes);
/// const out = engine.generate_tokens(ids, 64);
/// console.log(tok.decode(out));
/// ```
#[wasm_bindgen]
pub struct FlareTokenizer {
    inner: JsonTokenizer,
    /// Token bytes for constrained decoding, built on first use.
    json_vocab: std::cell::RefCell<Option<std::sync::Arc<TokenBytes>>>,
}

impl FlareTokenizer {
    fn json_vocab(&self, len: usize) -> std::sync::Arc<TokenBytes> {
        let mut cached = self.json_vocab.borrow_mut();
        if let Some(vocab) = cached.as_ref().filter(|v| v.len() == len) {
            return vocab.clone();
        }
        let vocab = std::sync::Arc::new(TokenBytes::new(self.inner.token_bytes_table(len)));
        *cached = Some(vocab.clone());
        vocab
    }
}

#[wasm_bindgen]
impl FlareTokenizer {
    /// Load a tokenizer from the text of a HuggingFace `tokenizer.json` file.
    #[wasm_bindgen]
    pub fn from_json(json: &str) -> Result<FlareTokenizer, JsError> {
        let inner = JsonTokenizer::from_json(json)
            .map_err(|e| JsError::new(&format!("tokenizer load error: {e}")))?;
        Ok(FlareTokenizer {
            inner,
            json_vocab: Default::default(),
        })
    }

    /// Encode text to a sequence of token IDs.
    #[wasm_bindgen]
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, JsError> {
        self.inner
            .common()
            .encode(text)
            .map_err(|e| JsError::new(&format!("encode error: {e}")))
    }

    /// Decode a sequence of token IDs to text.
    #[wasm_bindgen]
    pub fn decode(&self, tokens: &[u32]) -> Result<String, JsError> {
        self.inner
            .common()
            .decode(tokens)
            .map_err(|e| JsError::new(&format!("decode error: {e}")))
    }

    /// Raw decoded bytes for use with a streaming TextDecoder in JavaScript.
    #[wasm_bindgen]
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, JsError> {
        self.inner
            .decode_bytes(tokens)
            .map_err(|e| JsError::new(&format!("decode error: {e}")))
    }

    /// Decode a single token ID to text (useful for streaming output).
    #[wasm_bindgen]
    pub fn decode_one(&self, token_id: u32) -> Result<String, JsError> {
        self.inner
            .common()
            .decode(&[token_id])
            .map_err(|e| JsError::new(&format!("decode error: {e}")))
    }

    /// BOS (beginning of sequence) token ID, if defined.
    #[wasm_bindgen(getter)]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.inner.common().bos_token_id()
    }

    /// EOS (end of sequence) token ID, if defined.
    #[wasm_bindgen(getter)]
    pub fn eos_token_id(&self) -> Option<u32> {
        self.inner.common().eos_token_id()
    }

    /// Vocabulary size.
    #[wasm_bindgen(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.common().vocab_size() as u32
    }
}

// ---------------------------------------------------------------------------
// Pre-download inspection
// ---------------------------------------------------------------------------

/// Inspect a GGUF model from a prefix of its bytes, before downloading its
/// weights.
///
/// `file_size` is the total file size, or a negative number when unknown.
/// `options_json` is a JSON `InspectOptions` object (`"{}"` for defaults).
/// Returns JSON: `{"status":"need_more_data","minBytes":n}` when the header
/// continues past the prefix, or `{"status":"complete","report":{...}}`.
/// Throws on malformed headers.
#[wasm_bindgen]
pub fn inspect_gguf_header(
    prefix: &[u8],
    file_size: f64,
    options_json: &str,
) -> Result<String, JsError> {
    let file_size = (file_size.is_finite() && file_size >= 0.0).then_some(file_size as u64);
    let options: flare_loader::inspect::InspectOptions = if options_json.trim().is_empty() {
        Default::default()
    } else {
        serde_json::from_str(options_json)
            .map_err(|e| JsError::new(&format!("invalid inspect options: {e}")))?
    };
    let status = flare_loader::inspect::inspect_gguf_prefix(prefix, file_size, &options)
        .map_err(|e| JsError::new(&format!("Malformed GGUF: {e}")))?;
    serde_json::to_string(&status).map_err(|e| JsError::new(&e.to_string()))
}

// ---------------------------------------------------------------------------
// OPFS (Origin Private File System) model caching
// ---------------------------------------------------------------------------

/// Directory name under the OPFS root where cached models are stored.
const OPFS_MODELS_DIR: &str = "flare-models";

fn global_storage() -> Result<web_sys::StorageManager, JsValue> {
    let navigator = js_sys::Reflect::get(&js_sys::global(), &"navigator".into())?;
    js_sys::Reflect::get(&navigator, &"storage".into())?.dyn_into()
}

/// Get the OPFS root directory handle, returning `Err` if unavailable.
async fn opfs_root() -> Result<web_sys::FileSystemDirectoryHandle, JsValue> {
    let storage = global_storage()?;
    let promise = storage.get_directory();
    let root = wasm_bindgen_futures::JsFuture::from(promise).await?;
    Ok(root.unchecked_into())
}

/// Get (or create) the `flare-models` subdirectory inside OPFS.
async fn opfs_models_dir(create: bool) -> Result<web_sys::FileSystemDirectoryHandle, JsValue> {
    let root = opfs_root().await?;
    let opts = web_sys::FileSystemGetDirectoryOptions::new();
    opts.set_create(create);
    let promise = root.get_directory_handle_with_options(OPFS_MODELS_DIR, &opts);
    let dir = wasm_bindgen_futures::JsFuture::from(promise).await?;
    Ok(dir.unchecked_into())
}

/// Check if a model is cached in OPFS by name.
///
/// Returns `false` if OPFS is unavailable or the model is not found.
#[wasm_bindgen]
pub async fn is_model_cached(model_name: &str) -> bool {
    let dir = match opfs_models_dir(false).await {
        Ok(d) => d,
        Err(_) => return false,
    };
    let promise = dir.get_file_handle(model_name);
    wasm_bindgen_futures::JsFuture::from(promise).await.is_ok()
}

/// Save model bytes to OPFS.
///
/// Creates the `flare-models` directory if it does not exist.  Overwrites any
/// existing file with the same name.
#[wasm_bindgen]
pub async fn cache_model(model_name: &str, data: &[u8]) -> Result<(), JsValue> {
    let dir = opfs_models_dir(true).await?;
    let opts = web_sys::FileSystemGetFileOptions::new();
    opts.set_create(true);
    let file_handle: web_sys::FileSystemFileHandle =
        wasm_bindgen_futures::JsFuture::from(dir.get_file_handle_with_options(model_name, &opts))
            .await?
            .unchecked_into();

    let writable: web_sys::FileSystemWritableFileStream =
        wasm_bindgen_futures::JsFuture::from(file_handle.create_writable())
            .await?
            .unchecked_into();

    let write_promise = writable.write_with_u8_array(data)?;
    wasm_bindgen_futures::JsFuture::from(write_promise).await?;
    wasm_bindgen_futures::JsFuture::from(writable.close()).await?;
    Ok(())
}

/// Load model bytes from OPFS.
///
/// Returns `null` (JS) / `None` (Rust) if the model is not cached or OPFS is
/// unavailable.
#[wasm_bindgen]
pub async fn load_cached_model(model_name: &str) -> Result<JsValue, JsValue> {
    let dir = match opfs_models_dir(false).await {
        Ok(d) => d,
        Err(_) => return Ok(JsValue::NULL),
    };
    let file_handle: web_sys::FileSystemFileHandle =
        match wasm_bindgen_futures::JsFuture::from(dir.get_file_handle(model_name)).await {
            Ok(h) => h.unchecked_into(),
            Err(_) => return Ok(JsValue::NULL),
        };

    let file: web_sys::File = wasm_bindgen_futures::JsFuture::from(file_handle.get_file())
        .await?
        .unchecked_into();

    let array_buffer = wasm_bindgen_futures::JsFuture::from(file.array_buffer()).await?;

    let uint8_array = js_sys::Uint8Array::new(&array_buffer);
    Ok(uint8_array.into())
}

/// Delete a cached model from OPFS.
#[wasm_bindgen]
pub async fn delete_cached_model(model_name: &str) -> Result<(), JsValue> {
    let dir = opfs_models_dir(false).await?;
    wasm_bindgen_futures::JsFuture::from(dir.remove_entry(model_name)).await?;
    Ok(())
}

/// List all cached models with their sizes (in bytes).
///
/// Returns a JSON-serialised array of objects: `[{name: string, size: number}, ...]`.
/// Returns `"[]"` if OPFS is unavailable or the models directory does not exist.
#[wasm_bindgen]
pub async fn list_cached_models() -> Result<JsValue, JsValue> {
    let dir = match opfs_models_dir(false).await {
        Ok(d) => d,
        Err(_) => {
            return Ok(JsValue::from_str("[]"));
        }
    };

    let entries_iter = dir.entries();
    let mut models: Vec<String> = Vec::new();

    loop {
        let next = wasm_bindgen_futures::JsFuture::from(entries_iter.next()?).await?;
        let done = js_sys::Reflect::get(&next, &JsValue::from_str("done"))?;
        if done.as_bool().unwrap_or(true) {
            break;
        }
        let value = js_sys::Reflect::get(&next, &JsValue::from_str("value"))?;
        let pair = js_sys::Array::from(&value);
        let name: String = pair.get(0).as_string().unwrap_or_default();
        let handle: web_sys::FileSystemFileHandle = pair.get(1).unchecked_into();
        let file: web_sys::File = wasm_bindgen_futures::JsFuture::from(handle.get_file())
            .await?
            .unchecked_into();
        let size = file.size();
        let escaped_name = name.replace('\\', "\\\\").replace('"', "\\\"");
        models.push(format!(r#"{{"name":"{}","size":{}}}"#, escaped_name, size));
    }

    Ok(JsValue::from_str(&format!("[{}]", models.join(","))))
}

/// Get storage usage and quota estimate.
///
/// Returns a JSON string: `{usage: number, quota: number}`.
/// Returns `"{}"` if the Storage API is unavailable.
#[wasm_bindgen]
pub async fn storage_estimate() -> Result<JsValue, JsValue> {
    let storage = match global_storage() {
        Ok(storage) => storage,
        Err(_) => return Ok(JsValue::from_str("{}")),
    };
    let estimate: web_sys::StorageEstimate = match storage.estimate() {
        Ok(promise) => wasm_bindgen_futures::JsFuture::from(promise)
            .await?
            .unchecked_into(),
        Err(_) => return Ok(JsValue::from_str("{}")),
    };
    let usage = estimate.get_usage().unwrap_or(0.0);
    let quota = estimate.get_quota().unwrap_or(0.0);
    Ok(JsValue::from_str(&format!(
        r#"{{"usage":{},"quota":{}}}"#,
        usage, quota
    )))
}

#[cfg(test)]
mod tests;

// The source context is a positional limit, not a browser allocation budget.
// Applied only when the caller does not pass an explicit context length.
fn limit_browser_context(config: &mut flare_core::config::ModelConfig) {
    if matches!(
        config.architecture,
        flare_core::config::Architecture::Qwen3
            | flare_core::config::Architecture::Qwen35
            | flare_core::config::Architecture::Granite
            | flare_core::config::Architecture::Lfm3
            | flare_core::config::Architecture::Nanbeige
            | flare_core::config::Architecture::Gemma4
    ) {
        config.max_seq_len = config.max_seq_len.min(512);
    }
}
