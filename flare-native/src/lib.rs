//! Serial native CPU inference engine for embedding Flare in-process.
//!
//! There are two ways to drive a [`NativeEngine`]:
//!
//! * **Rust API** (this module): typed inputs and outputs, for Rust hosts such
//!   as a Tauri app that link this crate as an `rlib`.
//! * **C ABI** (`flare_native_*` functions): JSON in, JSON out, for Swift
//!   (FlareKit) and other foreign callers. It is a thin wrapper over the Rust
//!   API and keeps its original JSON shapes and error messages.
//!
//! No networking or agent state lives here.
//!
//! # Call pattern
//!
//! Load once (it is slow and memory-heavy, so do it off the UI thread), then
//! for each request call [`begin`](NativeEngine::begin) →
//! [`prefill`](NativeEngine::prefill) → [`next`](NativeEngine::next) until it
//! returns [`Step::Done`]. [`reset`](NativeEngine::reset) abandons a request and
//! keeps the weights loaded. [`generate`](NativeEngine::generate) runs that whole
//! loop with a cancellation flag and a per-chunk callback.
//!
//! ```no_run
//! use flare_native::{GenerationRequest, LoadOptions, NativeEngine, Step};
//! use std::sync::{Arc, Mutex};
//!
//! # fn main() -> Result<(), flare_native::EngineError> {
//! let options = LoadOptions { context: 2048, threads: std::num::NonZeroUsize::new(2) };
//! let engine = NativeEngine::load("model.gguf", "tokenizer.json", options)?;
//! let engine = Arc::new(Mutex::new(engine));
//!
//! // Per request, e.g. inside `tokio::task::spawn_blocking`:
//! let mut engine = engine.lock().expect("engine mutex poisoned");
//! engine.begin(GenerationRequest::prompt("Hello", 64))?;
//! engine.prefill()?;
//! loop {
//!     match engine.next()? {
//!         Step::Text { text, .. } => print!("{text}"),
//!         Step::Done { text, reason, usage, .. } => {
//!             print!("{text}");
//!             eprintln!("\n{reason:?}: {} tokens", usage.generated_tokens);
//!             break;
//!         }
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Threads and sharing
//!
//! [`NativeEngine`] is `Send` but not meant for concurrent use: every method
//! takes `&mut self`, so share it as `Arc<Mutex<NativeEngine>>` and run each
//! request on one blocking thread. One engine runs one request at a time;
//! [`begin`](NativeEngine::begin) fails while a request is active.
//!
//! Matrix work runs on a rayon thread pool; see [`LoadOptions::threads`].
//!
//! # Cancellation
//!
//! Cancellation is cooperative at token granularity: each [`next`](NativeEngine::next)
//! call decodes exactly one token and returns, so a caller can stop between
//! tokens and call [`reset`](NativeEngine::reset). [`generate`](NativeEngine::generate)
//! does this with an [`AtomicBool`]. A long prompt can take seconds to process:
//! [`prefill`](NativeEngine::prefill) runs all of it, while
//! [`prefill_step`](NativeEngine::prefill_step) runs at most [`PREFILL_STEP`]
//! tokens per call, so a caller can stop in between. `generate` uses the latter.
//!
//! # Context length and memory
//!
//! Weights are memory-mapped; the KV cache is the main cost that grows with the
//! conversation. It takes [`kv_bytes_per_token`](NativeEngine::kv_bytes_per_token)
//! per context token, which most operating systems commit only as tokens are
//! processed, and keep until the engine is dropped. Processing a long prompt
//! needs working memory on top. For a context filled to the end:
//!
//! | context | KV cache, Qwen3-0.6B and 1.7B | measured footprint, 0.6B Q8_0 |
//! |---:|---:|---:|
//! | 512 | 112 MiB | 313 MiB |
//! | 2,048 | 448 MiB | 705 MiB |
//! | 4,096 | 896 MiB | 1,316 MiB |
//!
//! The footprint (macOS, M1 Max, `peak_rss` example) excludes the memory-mapped
//! weights, which the system can drop.
//!
//! Pick a context the device can afford, especially on phones. Use
//! [`count_tokens`](NativeEngine::count_tokens) to check what fits before
//! [`begin`](NativeEngine::begin).
//!
//! # Panics
//!
//! Public methods do not unwind. A panic inside the model is caught, reported as
//! [`EngineError::Panicked`], and marks the engine failed; every later call
//! returns [`EngineError::Poisoned`]. Drop it and load a new one.
use flare_core::{
    chat::ChatTemplate,
    config::Architecture,
    model::Model,
    sampling::sample_greedy,
    tokenizer::{BpeTokenizer, Tokenizer},
};
use flare_loader::{mmap, quantize::QuantFormat, weights::load_model_weights_zero_copy};
use std::{
    num::NonZeroUsize,
    ops::ControlFlow,
    panic::{catch_unwind, AssertUnwindSafe},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        OnceLock,
    },
    time::Instant,
};

pub use flare_core::chat::{ChatMessage, Role};

mod ffi;
pub use ffi::*;

/// Smallest accepted context length, in tokens.
pub const MIN_CONTEXT: usize = 32;
/// Largest accepted context length, in tokens. See the
/// [crate docs](crate#context-length-and-memory) for what it costs.
pub const MAX_CONTEXT: usize = 4096;
/// Context length used by [`LoadOptions::default`].
pub const DEFAULT_CONTEXT: usize = 512;
/// Most prompt tokens one [`NativeEngine::prefill_step`] call processes.
pub const PREFILL_STEP: usize = 256;

/// Errors from the engine. `Display` strings are the messages the C ABI
/// reports, so they are stable.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EngineError {
    #[error("context must be between 32 and 4096 tokens")]
    InvalidContext,
    #[error("thread count must be at least 1")]
    InvalidThreads,
    #[error("{0}")]
    ThreadPool(String),
    /// The model file could not be opened or read.
    #[error(transparent)]
    Io(#[from] std::io::Error),
    /// The GGUF header or weights could not be parsed.
    #[error("{0}")]
    Model(String),
    #[error("native mobile preview supports dense Qwen3 up to 1.7B with Q8_0, Q4_0, Q4_K_M (Q4_K/Q6_K) or F32 tensors")]
    UnsupportedModel,
    #[error("model has no complete packed Q8 projection weights")]
    MissingPackedWeights,
    /// The tokenizer failed to load, encode or decode.
    #[error("{0}")]
    Tokenizer(String),
    #[error("tokenizer vocabulary exceeds model vocabulary")]
    TokenizerVocabMismatch,
    #[error("generation is already active; reset it before starting another")]
    Busy,
    #[error("provide exactly one nonempty prompt or messages array")]
    EmptyInput,
    #[error("prompt plus maxTokens must fit the context; input is never truncated")]
    ContextOverflow,
    #[error("prompt contains a token outside the model vocabulary")]
    TokenOutOfVocabulary,
    #[error("begin must be called first")]
    NotStarted,
    #[error("generation has finished")]
    Finished,
    #[error("prefill must finish before decode, and decode cannot follow completion")]
    NotReady,
    /// The model produced NaN or infinite logits.
    #[error("{0}")]
    NonFinite(&'static str),
    #[error("{0}")]
    Internal(&'static str),
    #[error("engine panic; close and reload it")]
    Panicked,
    #[error("engine failed; close and reload it")]
    Poisoned,
}

pub type Result<T, E = EngineError> = std::result::Result<T, E>;

/// Options for [`NativeEngine::load`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadOptions {
    /// Context length in tokens: prompt plus generated tokens must fit.
    /// Must be within [`MIN_CONTEXT`]`..=`[`MAX_CONTEXT`]. Default [`DEFAULT_CONTEXT`].
    pub context: usize,
    /// Worker threads for matrix work. `None` (the default) keeps the
    /// process-wide rayon pool, which Flare caps at
    /// `min(available_parallelism, 10)` unless `RAYON_NUM_THREADS` is set.
    ///
    /// `Some(n)` gives this engine `n` threads. If no global rayon pool exists
    /// yet, it is created with `n` threads (so later engines with `None` share
    /// that size); otherwise the engine gets a private pool of `n` threads.
    /// Phones usually do best with their performance-core count (about 2 on
    /// iPhone, 4 on Android).
    pub threads: Option<NonZeroUsize>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            context: DEFAULT_CONTEXT,
            threads: None,
        }
    }
}

impl LoadOptions {
    /// Default options with the given context length.
    pub fn with_context(context: usize) -> Self {
        Self {
            context,
            ..Self::default()
        }
    }
}

/// What to generate from.
#[derive(Debug, Clone)]
pub enum Input {
    /// Raw text, tokenized as-is.
    Prompt(String),
    /// Chat messages, rendered with the Qwen3 chat template (which ends with
    /// the assistant turn header). Must not be empty.
    Messages(Vec<ChatMessage>),
}

/// One greedy generation request for [`NativeEngine::begin`].
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    pub input: Input,
    /// Maximum tokens to generate, at least 1. Prompt tokens plus this must
    /// fit the context; input is never truncated.
    pub max_tokens: usize,
}

impl GenerationRequest {
    pub fn prompt(prompt: impl Into<String>, max_tokens: usize) -> Self {
        Self {
            input: Input::Prompt(prompt.into()),
            max_tokens,
        }
    }

    pub fn messages(messages: Vec<ChatMessage>, max_tokens: usize) -> Self {
        Self {
            input: Input::Messages(messages),
            max_tokens,
        }
    }
}

/// Returned by [`NativeEngine::begin`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeginInfo {
    pub prompt_tokens: usize,
}

/// Returned by [`NativeEngine::prefill`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillProgress {
    /// True once the whole prompt is processed and [`NativeEngine::next`] may run.
    pub ready: bool,
    pub processed_tokens: usize,
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model emitted an end-of-sequence token (not included in the output).
    Stop,
    /// `max_tokens` tokens were generated.
    Length,
    /// [`NativeEngine::generate`] was cancelled. [`NativeEngine::next`] never
    /// returns this.
    Cancelled,
}

impl FinishReason {
    /// The wire name used by the C ABI and OpenAI-style APIs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Token counts and timings, measured from [`NativeEngine::begin`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub elapsed_ms: f64,
    /// Time to the first decoded token; `None` before any token.
    pub first_token_ms: Option<f64>,
}

/// One decode step from [`NativeEngine::next`].
///
/// `text` is a UTF-8-safe chunk: bytes of a character split across tokens are
/// held back until complete, so concatenating every chunk equals decoding the
/// whole output. A chunk may be empty.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// A token was generated and more may follow.
    Text {
        text: String,
        token_id: u32,
        usage: Usage,
    },
    /// Generation finished. `text` is the final chunk (possibly empty);
    /// `token_id` is `None` when it ended on end-of-sequence.
    Done {
        text: String,
        token_id: Option<u32>,
        reason: FinishReason,
        usage: Usage,
    },
}

impl Step {
    pub fn text(&self) -> &str {
        match self {
            Self::Text { text, .. } | Self::Done { text, .. } => text,
        }
    }

    pub fn token_id(&self) -> Option<u32> {
        match self {
            Self::Text { token_id, .. } => Some(*token_id),
            Self::Done { token_id, .. } => *token_id,
        }
    }

    pub fn usage(&self) -> &Usage {
        match self {
            Self::Text { usage, .. } | Self::Done { usage, .. } => usage,
        }
    }

    pub fn finish_reason(&self) -> Option<FinishReason> {
        match self {
            Self::Text { .. } => None,
            Self::Done { reason, .. } => Some(*reason),
        }
    }

    pub fn is_done(&self) -> bool {
        matches!(self, Self::Done { .. })
    }
}

/// Result of [`NativeEngine::generate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Completion {
    pub reason: FinishReason,
    pub usage: Usage,
}

struct Run {
    prompt: Vec<u32>,
    cursor: usize,
    pending: Option<Vec<f32>>,
    output: Vec<u32>,
    bytes: Vec<u8>,
    max_tokens: usize,
    started: Instant,
    first_token_ms: Option<f64>,
    done: bool,
}

impl Run {
    fn usage(&self) -> Usage {
        Usage {
            prompt_tokens: self.prompt.len(),
            generated_tokens: self.output.len(),
            elapsed_ms: self.started.elapsed().as_secs_f64() * 1000.,
            first_token_ms: self.first_token_ms,
        }
    }
}

/// Model, tokenizer and request state; everything that runs inside the pool.
struct Core {
    model: Model,
    tokenizer: BpeTokenizer,
    run: Option<Run>,
}

/// A loaded model plus at most one in-flight request.
///
/// See the [crate docs](crate) for the call pattern, threading and
/// cancellation. The C ABI exposes only its address.
pub struct NativeEngine {
    core: Core,
    pool: Option<rayon::ThreadPool>,
    poisoned: bool,
}

// The embedding contract: the engine may move between threads
// (`Arc<Mutex<NativeEngine>>`, `spawn_blocking`).
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<NativeEngine>();
};

/// Thread count this crate installed as rayon's global pool, if it did.
static GLOBAL_THREADS: OnceLock<usize> = OnceLock::new();

fn thread_pool(threads: Option<NonZeroUsize>) -> Result<Option<rayon::ThreadPool>> {
    let Some(threads) = threads.map(NonZeroUsize::get) else {
        return Ok(None);
    };
    let mut installed = false;
    let global = *GLOBAL_THREADS.get_or_init(|| {
        installed = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .is_ok();
        if installed {
            threads
        } else {
            0
        }
    });
    if installed || global == threads {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("flare-native-{i}"))
        .build()
        .map(Some)
        .map_err(|e| EngineError::ThreadPool(e.to_string()))
}

impl NativeEngine {
    /// Load a GGUF model and a `tokenizer.json`.
    ///
    /// This preview path accepts dense Qwen3 models up to 1.7B with Q8_0,
    /// Q4_0/Q4_1, Q4_K, Q6_K or F32 tensors. The model file is memory-mapped and its packed weights
    /// are used in place, so it must not be modified or truncated while the
    /// engine is alive. Weights are paged in on first use, so the first
    /// request is slower; call this off any UI or async executor thread.
    pub fn load(
        model_path: impl AsRef<Path>,
        tokenizer_path: impl AsRef<Path>,
        options: LoadOptions,
    ) -> Result<Self> {
        if !(MIN_CONTEXT..=MAX_CONTEXT).contains(&options.context) {
            return Err(EngineError::InvalidContext);
        }
        let pool = thread_pool(options.threads)?;
        let (model_path, tokenizer_path) = (model_path.as_ref(), tokenizer_path.as_ref());
        let load = || Core::load(model_path, tokenizer_path, options.context);
        let core = match catch_unwind(AssertUnwindSafe(|| match &pool {
            Some(pool) => pool.install(load),
            None => load(),
        })) {
            Ok(core) => core?,
            Err(_) => return Err(EngineError::Panicked),
        };
        Ok(Self {
            core,
            pool,
            poisoned: false,
        })
    }

    /// Context length in tokens this engine was loaded with.
    pub fn context(&self) -> usize {
        self.core.model.config().max_seq_len
    }

    /// KV-cache memory per context token, in bytes. Multiply by
    /// [`context`](Self::context) for the most the cache can use.
    pub fn kv_bytes_per_token(&self) -> usize {
        let config = self.core.model.config();
        2 * config.num_layers * config.num_kv_heads * config.head_dim * size_of::<f32>()
    }

    /// Count the prompt tokens [`begin`](Self::begin) would use for `input`,
    /// including the chat template for [`Input::Messages`]. Works at any time,
    /// also during a request, and changes nothing. A request fits when this
    /// plus its `max_tokens` is at most [`context`](Self::context).
    ///
    /// The count may exceed the context, so a caller can drop old messages
    /// until the rest fit.
    pub fn count_tokens(&mut self, input: &Input) -> Result<usize> {
        self.guarded(|core| core.encode(input).map(|ids| ids.len()))
    }

    /// True while a request has begun and not yet finished.
    pub fn is_generating(&self) -> bool {
        self.core.run.as_ref().is_some_and(|r| !r.done)
    }

    /// Tokenize a request, check it fits the context, and clear the KV cache.
    ///
    /// Fails with [`EngineError::Busy`] while another request is active.
    pub fn begin(&mut self, request: GenerationRequest) -> Result<BeginInfo> {
        self.guarded(|core| core.begin(request))
    }

    /// Process the whole prompt. After it returns `ready`, call
    /// [`next`](Self::next). Not interruptible; see
    /// [`prefill_step`](Self::prefill_step).
    pub fn prefill(&mut self) -> Result<PrefillProgress> {
        self.guarded(|core| loop {
            let progress = core.prefill_step()?;
            if progress.ready {
                return Ok(progress);
            }
        })
    }

    /// Process at most [`PREFILL_STEP`] more prompt tokens. Call until it
    /// returns `ready`; between calls the caller may report progress, or stop
    /// with [`reset`](Self::reset). The result is the same as
    /// [`prefill`](Self::prefill).
    pub fn prefill_step(&mut self) -> Result<PrefillProgress> {
        self.guarded(Core::prefill_step)
    }

    /// Generate one greedy token. Stop calling after [`Step::Done`]; a further
    /// call fails with [`EngineError::NotReady`].
    // Not an `Iterator`: each step is fallible and the name mirrors the C ABI.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<Step> {
        self.guarded(Core::next)
    }

    /// Abandon any request and clear the KV cache, keeping the weights.
    pub fn reset(&mut self) -> Result<()> {
        self.guarded(|core| {
            core.reset();
            Ok(())
        })
    }

    /// Run a whole request: `begin`, `prefill`, then `next` until done.
    ///
    /// `on_text` receives each nonempty text chunk; return
    /// [`ControlFlow::Break`] to stop (for example, when the receiver hung up).
    /// `cancel` is checked before every prefill step and every token. Stopping
    /// either way returns [`FinishReason::Cancelled`]. The engine is reset
    /// after cancellation or an error, so it is ready for the next request.
    pub fn generate(
        &mut self,
        request: GenerationRequest,
        cancel: &AtomicBool,
        mut on_text: impl FnMut(&str) -> ControlFlow<()>,
    ) -> Result<Completion> {
        self.begin(request)?;
        let result = (|| {
            let cancelled = |core: &Core| Completion {
                reason: FinishReason::Cancelled,
                usage: core.run.as_ref().map_or(
                    Usage {
                        prompt_tokens: 0,
                        generated_tokens: 0,
                        elapsed_ms: 0.,
                        first_token_ms: None,
                    },
                    Run::usage,
                ),
            };
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(cancelled(&self.core));
                }
                if self.prefill_step()?.ready {
                    break;
                }
            }
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(cancelled(&self.core));
                }
                let step = self.next()?;
                let flow = match step.text() {
                    "" => ControlFlow::Continue(()),
                    text => on_text(text),
                };
                if let Step::Done { reason, usage, .. } = step {
                    return Ok(Completion { reason, usage });
                }
                if flow.is_break() {
                    return Ok(cancelled(&self.core));
                }
            }
        })();
        if !matches!(
            result,
            Ok(Completion {
                reason: FinishReason::Stop | FinishReason::Length,
                ..
            })
        ) && !self.poisoned
        {
            self.core.reset();
        }
        result
    }

    /// Run `f` on this engine's pool, converting panics into a poisoned engine.
    fn guarded<T: Send>(&mut self, f: impl FnOnce(&mut Core) -> Result<T> + Send) -> Result<T> {
        if self.poisoned {
            return Err(EngineError::Poisoned);
        }
        let core = &mut self.core;
        let pool = &self.pool;
        match catch_unwind(AssertUnwindSafe(move || match pool {
            Some(pool) => pool.install(|| f(core)),
            // Enter the global pool, so each of the ~200 parallel regions per
            // token is a cheap fork instead of a cross-thread hand-off.
            None => rayon::scope(|_| f(core)),
        })) {
            Ok(result) => result,
            Err(_) => {
                self.poisoned = true;
                Err(EngineError::Panicked)
            }
        }
    }
}

/// Largest dense Qwen3 the native engine accepts (Qwen3-1.7B).
const MAX_HIDDEN_DIM: usize = 2048;
const MAX_INTERMEDIATE_DIM: usize = 6144;
const MAX_LAYERS: usize = 28;
const MAX_KV_DIM: usize = 1024;
const MAX_VOCAB: usize = 151_936;

/// Tensor formats with packed CPU kernels (F32 is for norms). Q4_K_M files
/// mix Q4_K and Q6_K tensors; Q4_0 files keep a few Q4_1 tensors.
fn is_supported_tensor_format(format: QuantFormat) -> bool {
    matches!(
        format,
        QuantFormat::F32
            | QuantFormat::Q8_0
            | QuantFormat::Q4_0
            | QuantFormat::Q4_1
            | QuantFormat::Q4K
            | QuantFormat::Q6K
    )
}

impl Core {
    fn load(model_path: &Path, tokenizer_path: &Path, context: usize) -> Result<Self> {
        let model_err = |e: &dyn std::fmt::Display| EngineError::Model(e.to_string());
        let (gguf, source) = mmap::open_gguf(model_path).map_err(|e| match e {
            flare_loader::GgufError::Io(e) => EngineError::Io(e),
            e => model_err(&e),
        })?;
        let mut config = gguf.to_model_config().map_err(|e| model_err(&e))?;
        // The mobile path matches the tested dense Qwen3 CPU implementation, up
        // to Qwen3-1.7B (hidden 2048, FFN 6144, 28 layers, 8 KV heads x 128).
        // Weights stay memory-mapped, so the resident cost is dominated by the
        // KV cache (bounded by `MAX_KV_DIM` x layers x context) and scratch.
        if config.architecture != Architecture::Qwen3
            || config.hidden_dim > MAX_HIDDEN_DIM
            || config.intermediate_dim > MAX_INTERMEDIATE_DIM
            || config.num_layers > MAX_LAYERS
            || config.num_kv_heads * config.head_dim > MAX_KV_DIM
            || config.vocab_size > MAX_VOCAB
            || config.moe
            || gguf
                .tensors
                .iter()
                .any(|t| !is_supported_tensor_format(t.dtype))
        {
            return Err(EngineError::UnsupportedModel);
        }
        config.max_seq_len = context;
        let tokenizer_path = tokenizer_path
            .to_str()
            .ok_or_else(|| EngineError::Tokenizer("tokenizer path is not valid UTF-8".into()))?;
        let tokenizer = BpeTokenizer::from_file(tokenizer_path)
            .map_err(|e| EngineError::Tokenizer(e.to_string()))?;
        if tokenizer.vocab_size() > config.vocab_size {
            return Err(EngineError::TokenizerVocabMismatch);
        }
        // Packed weights borrow from the memory map (zero-copy); only norms
        // are decoded. A packed embedding and output projection stay packed and
        // are dequantized a row at a time (bit-identical to the f32 tables).
        let loaded = load_model_weights_zero_copy(&gguf, source).map_err(|e| model_err(&e))?;
        // Never construct a model with omitted f32 matrices unless all packed
        // matrices are available to the CPU backend.
        let raw = loaded.raw_layers.ok_or(EngineError::MissingPackedWeights)?;
        let mut model = Model::new(config, loaded.weights);
        model.set_raw_weights(raw);
        if let Some(embedding) = loaded.token_embedding {
            model
                .set_quantized_token_embedding(embedding)
                .map_err(|e| model_err(&e))?;
        }
        if let Some(output) = loaded.output {
            model
                .set_quantized_output_weight(output)
                .map_err(|e| model_err(&e))?;
            // Logits on the Q8xQ8 kernels; shares the mapped bytes.
            model.ensure_quantized_output_weight();
        }
        Ok(Self {
            model,
            tokenizer,
            run: None,
        })
    }

    /// Render and tokenize a request's input, as [`Self::begin`] submits it.
    fn encode(&self, input: &Input) -> Result<Vec<u32>> {
        let encoded = match input {
            Input::Prompt(prompt) => self.tokenizer.encode(prompt),
            Input::Messages(messages) if !messages.is_empty() => {
                self.tokenizer.encode(&ChatTemplate::Qwen3.apply(messages))
            }
            Input::Messages(_) => return Err(EngineError::EmptyInput),
        };
        encoded.map_err(|e| EngineError::Tokenizer(e.to_string()))
    }

    fn begin(&mut self, request: GenerationRequest) -> Result<BeginInfo> {
        if self.run.as_ref().is_some_and(|r| !r.done) {
            return Err(EngineError::Busy);
        }
        let prompt = self.encode(&request.input)?;
        let context = self.model.config().max_seq_len;
        if prompt.is_empty()
            || request.max_tokens == 0
            || prompt
                .len()
                .checked_add(request.max_tokens)
                .is_none_or(|n| n > context)
        {
            return Err(EngineError::ContextOverflow);
        }
        if prompt
            .iter()
            .any(|&id| id as usize >= self.model.config().vocab_size)
        {
            return Err(EngineError::TokenOutOfVocabulary);
        }
        self.model.reset();
        let count = prompt.len();
        self.run = Some(Run {
            prompt,
            cursor: 0,
            pending: None,
            output: Vec::new(),
            bytes: Vec::new(),
            max_tokens: request.max_tokens,
            started: Instant::now(),
            first_token_ms: None,
            done: false,
        });
        Ok(BeginInfo {
            prompt_tokens: count,
        })
    }

    fn prefill_step(&mut self) -> Result<PrefillProgress> {
        let run = self.run.as_mut().ok_or(EngineError::NotStarted)?;
        if run.done {
            return Err(EngineError::Finished);
        }
        if run.cursor < run.prompt.len() {
            // `begin` cleared the KV cache, so each chunk continues the last.
            // Chunks also bound the per-layer scratch, which would otherwise
            // hold a second copy of the KV cache for a long prompt.
            let end = run.prompt.len().min(run.cursor + PREFILL_STEP);
            let logits = self
                .model
                .forward_prefill_chunk(&run.prompt[run.cursor..end])
                .map_err(|e| EngineError::Model(e.to_string()))?;
            if !logits.data().iter().all(|x| x.is_finite()) {
                return Err(EngineError::NonFinite("nonfinite prefill logits"));
            }
            run.cursor = end;
            if end == run.prompt.len() {
                run.pending = Some(logits.data().to_vec());
            }
        }
        Ok(PrefillProgress {
            ready: run.cursor == run.prompt.len(),
            processed_tokens: run.cursor,
        })
    }

    fn next(&mut self) -> Result<Step> {
        let run = self.run.as_mut().ok_or(EngineError::NotStarted)?;
        if run.done || run.cursor != run.prompt.len() {
            return Err(EngineError::NotReady);
        }
        let token = if let Some(logits) = run.pending.take() {
            sample_greedy(&logits)
        } else {
            let previous = *run
                .output
                .last()
                .ok_or(EngineError::Internal("missing previous token"))?;
            let (token, logit) = self
                .model
                .forward_greedy(previous, run.prompt.len() + run.output.len() - 1);
            if !logit.is_finite() {
                return Err(EngineError::NonFinite("nonfinite decode logit"));
            }
            token
        };
        let elapsed = run.started.elapsed().as_secs_f64() * 1000.;
        run.first_token_ms.get_or_insert(elapsed);
        let eos =
            Some(token) == self.tokenizer.eos_token_id() || token == 151643 || token == 151645;
        if !eos {
            run.output.push(token);
            run.bytes.extend(
                self.tokenizer
                    .decode_bytes(&[token])
                    .map_err(|e| EngineError::Tokenizer(e.to_string()))?,
            );
        }
        let reason = if eos {
            Some(FinishReason::Stop)
        } else if run.output.len() == run.max_tokens {
            Some(FinishReason::Length)
        } else {
            None
        };
        run.done = reason.is_some();
        let text = take_utf8(&mut run.bytes, run.done);
        let usage = Usage {
            elapsed_ms: elapsed,
            ..run.usage()
        };
        Ok(match reason {
            None => Step::Text {
                text,
                token_id: token,
                usage,
            },
            Some(reason) => Step::Done {
                text,
                token_id: (!eos).then_some(token),
                reason,
                usage,
            },
        })
    }

    fn reset(&mut self) {
        self.run = None;
        self.model.reset();
    }
}

// Retain incomplete UTF-8 across token boundaries, replacing only invalid bytes
// or an incomplete final suffix. Stream concatenation equals final decoding.
fn take_utf8(bytes: &mut Vec<u8>, final_chunk: bool) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(bytes) {
            Ok(text) => {
                out.push_str(text);
                bytes.clear();
                break;
            }
            Err(error) => {
                let valid = error.valid_up_to();
                out.push_str(&String::from_utf8_lossy(&bytes[..valid]));
                bytes.drain(..valid);
                if let Some(length) = error.error_len() {
                    out.push('\u{fffd}');
                    bytes.drain(..length);
                } else {
                    if final_chunk {
                        out.push('\u{fffd}');
                        bytes.clear();
                    }
                    break;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
