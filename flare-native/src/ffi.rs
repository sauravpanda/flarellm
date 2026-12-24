//! C ABI for the Apple SDK: JSON strings over the typed Rust API.
//!
//! The caller owns each engine and must serialize all calls on that engine.
//! Every returned JSON string must be released with `flare_native_string_free`.
use crate::{
    EngineError, GenerationRequest, Input, LoadOptions, NativeEngine, PrefillProgress, Step,
};
use flare_core::chat::ChatMessage;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    ffi::{c_char, CStr, CString},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
    time::Instant,
};

type Result<T> = std::result::Result<T, String>;

/// JSON request body accepted by `flare_native_begin`.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(crate) struct Request {
    pub(crate) prompt: Option<String>,
    pub(crate) messages: Option<Vec<ChatMessage>>,
    pub(crate) max_tokens: usize,
}

/// JSON request body accepted by `flare_native_count_tokens`.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CountRequest {
    prompt: Option<String>,
    messages: Option<Vec<ChatMessage>>,
}

fn input(
    prompt: Option<String>,
    messages: Option<Vec<ChatMessage>>,
) -> std::result::Result<Input, EngineError> {
    match (prompt, messages) {
        (Some(prompt), None) => Ok(Input::Prompt(prompt)),
        (None, Some(messages)) if !messages.is_empty() => Ok(Input::Messages(messages)),
        _ => Err(EngineError::EmptyInput),
    }
}

impl TryFrom<Request> for GenerationRequest {
    type Error = EngineError;

    fn try_from(request: Request) -> std::result::Result<Self, EngineError> {
        Ok(Self {
            input: input(request.prompt, request.messages)?,
            max_tokens: request.max_tokens,
        })
    }
}

fn begin_json(
    engine: &mut NativeEngine,
    request: Request,
) -> std::result::Result<Value, EngineError> {
    // Preserve the original precedence: an active run is reported before a
    // malformed prompt/messages pair.
    let request = match GenerationRequest::try_from(request) {
        Ok(request) => request,
        Err(_) if engine.is_generating() => return Err(EngineError::Busy),
        Err(error) => return Err(error),
    };
    let info = engine.begin(request)?;
    Ok(json!({"promptTokens":info.prompt_tokens}))
}

fn prefill_json(progress: PrefillProgress) -> Value {
    json!({"ready":progress.ready,"processedTokens":progress.processed_tokens})
}

fn step_json(step: &Step) -> Value {
    let usage = step.usage();
    json!({"text":step.text(),"tokenId":step.token_id(),
    "finishReason":step.finish_reason().map(|r| r.as_str()),
    "generatedTokens":usage.generated_tokens,"elapsedMs":usage.elapsed_ms,
    "firstTokenMs":usage.first_token_ms,"promptTokens":usage.prompt_tokens})
}

fn response(result: Result<Value>) -> *mut c_char {
    let value = match result {
        Ok(value) => json!({"value":value}),
        Err(error) => json!({"error":error}),
    };
    // JSON serialization escapes embedded NULs, so CString creation cannot fail
    // for these values; still avoid unwinding across the ABI if it ever does.
    match CString::new(value.to_string()) {
        Ok(text) => text.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

unsafe fn string<'a>(value: *const c_char) -> Result<&'a str> {
    if value.is_null() {
        return Err("null string argument".into());
    }
    // SAFETY: the ABI requires a valid, terminated string for this call.
    unsafe { CStr::from_ptr(value) }
        .to_str()
        .map_err(|e| e.to_string())
}

unsafe fn call(
    engine: *mut NativeEngine,
    f: impl FnOnce(&mut NativeEngine) -> Result<Value>,
) -> *mut c_char {
    // SAFETY: callers serialize operations and hold a live engine until close.
    let Some(engine) = (unsafe { engine.as_mut() }) else {
        return response(Err("null engine".into()));
    };
    // Engine methods already contain model panics; this guards the JSON glue.
    match catch_unwind(AssertUnwindSafe(|| f(engine))) {
        Ok(result) => response(result),
        Err(_) => {
            engine.poisoned = true;
            response(Err(EngineError::Panicked.to_string()))
        }
    }
}

fn text<T>(result: std::result::Result<T, EngineError>) -> Result<T> {
    result.map_err(|e| e.to_string())
}

/// Load an engine; the caller owns the returned handle and status JSON.
///
/// # Safety
/// Paths must be valid terminated UTF-8 strings; status must be writable. Calls
/// on a returned handle must be serial, and it must be closed exactly once.
#[no_mangle]
pub unsafe extern "C" fn flare_native_open(
    model: *const c_char,
    tokenizer: *const c_char,
    context: u32,
    status: *mut *mut c_char,
) -> *mut NativeEngine {
    if status.is_null() {
        return ptr::null_mut();
    }
    let start = Instant::now();
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: string validates null/UTF-8; other validity is the caller contract.
        text(NativeEngine::load(
            unsafe { string(model)? },
            unsafe { string(tokenizer)? },
            LoadOptions::with_context(context as usize),
        ))
    }));
    let (handle, result) = match result {
        Ok(Ok(engine)) => (
            Box::into_raw(Box::new(engine)),
            Ok(json!({"loadMs":start.elapsed().as_secs_f64()*1000.})),
        ),
        Ok(Err(error)) => (ptr::null_mut(), Err(error)),
        Err(_) => (ptr::null_mut(), Err("engine panicked while loading".into())),
    };
    // SAFETY: status points to writable caller-owned storage.
    unsafe {
        *status = response(result);
    }
    handle
}

/// Begin an independent greedy request, using raw prompt or Qwen3 chat messages.
/// # Safety
/// Engine must be live/exclusively accessed; request must be terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn flare_native_begin(
    engine: *mut NativeEngine,
    request: *const c_char,
) -> *mut c_char {
    // SAFETY: forwarded ABI contract; panics are contained by call.
    unsafe {
        call(engine, |e| {
            if e.poisoned {
                return text(Err(EngineError::Poisoned));
            }
            let request = serde_json::from_str(string(request)?).map_err(|e| e.to_string())?;
            text(begin_json(e, request))
        })
    }
}

/// Count the prompt tokens a request would use, chat template included. Takes
/// `{"prompt":...}` or `{"messages":[...]}` and returns `{"promptTokens":n}`.
/// Allowed during a request, which it does not affect.
/// # Safety
/// Engine must be live/exclusively accessed; request must be terminated UTF-8.
#[no_mangle]
pub unsafe extern "C" fn flare_native_count_tokens(
    engine: *mut NativeEngine,
    request: *const c_char,
) -> *mut c_char {
    // SAFETY: forwarded ABI contract; panics are contained by call.
    unsafe {
        call(engine, |e| {
            let request: CountRequest =
                serde_json::from_str(string(request)?).map_err(|e| e.to_string())?;
            let input = text(input(request.prompt, request.messages))?;
            text(e.count_tokens(&input).map(|n| json!({"promptTokens":n})))
        })
    }
}

/// Process at most 256 more prompt tokens. Call until it returns ready=true;
/// stop early with `flare_native_reset`.
/// # Safety
/// Engine must be live and exclusively accessed for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flare_native_prefill_step(engine: *mut NativeEngine) -> *mut c_char {
    unsafe { call(engine, |e| text(e.prefill_step().map(prefill_json))) }
}

/// Process the entire prompt. Returns ready=true after prefill.
/// # Safety
/// Engine must be live and exclusively accessed for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flare_native_prefill(engine: *mut NativeEngine) -> *mut c_char {
    unsafe { call(engine, |e| text(e.prefill().map(prefill_json))) }
}

/// Generate one greedy token, with streaming UTF-8 and timing metadata.
/// # Safety
/// Engine must be live and exclusively accessed for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flare_native_next(engine: *mut NativeEngine) -> *mut c_char {
    unsafe { call(engine, |e| text(e.next().map(|step| step_json(&step)))) }
}

/// Discard the current generation and reset KV state, retaining loaded weights.
/// # Safety
/// Engine must be live and exclusively accessed for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn flare_native_reset(engine: *mut NativeEngine) -> *mut c_char {
    unsafe { call(engine, |e| text(e.reset().map(|()| json!({})))) }
}

/// Release an engine after its last call completes. Null is accepted.
/// # Safety
/// A nonnull handle must come from open, with no concurrent/future use or double close.
#[no_mangle]
pub unsafe extern "C" fn flare_native_close(engine: *mut NativeEngine) {
    if !engine.is_null() {
        // SAFETY: ownership is returned exactly once by the caller.
        unsafe {
            drop(Box::from_raw(engine));
        }
    }
}

/// Release a response returned by this library. Null is accepted.
/// # Safety
/// A nonnull pointer must be a live response from this library, freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn flare_native_string_free(text: *mut c_char) {
    if !text.is_null() {
        // SAFETY: the caller returns a CString allocated by response.
        unsafe {
            drop(CString::from_raw(text));
        }
    }
}
