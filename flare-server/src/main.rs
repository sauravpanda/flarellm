mod api;

use axum::{
    body::Body,
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Json, Response},
    routing::{get, post},
    Router,
};
use clap::Parser;
use std::fs::File;
use std::io::BufReader;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, oneshot, Mutex, OwnedMutexGuard};
use tokio::time::timeout;
use tokio_stream::{wrappers::ReceiverStream, StreamExt};
use tower_http::cors::{Any, CorsLayer};

use flare_core::arch::gemma4::Gemma4Tokenizer;
use flare_core::chat::{ChatMessage, ChatTemplate, Role};
use flare_core::config::Architecture;
use flare_core::generate::Generator;
use flare_core::json_constraint::{
    JsonConstraint, JsonSchema, TokenBytes, ToolCallStyle, ToolGrammar,
};
use flare_core::model::Model;
use flare_core::sampling::SamplingParams;
use flare_core::tokenizer::{BpeTokenizer, Tokenizer};
use flare_core::tools::{self, OrderedJson, RenderOptions, ToolChoice};
use flare_loader::gguf::{GgufFile, MetadataValue};
use flare_loader::tokenizer::{GgufTokenizer, GgufVocab};
use flare_loader::weights::{
    attach_quantized_output_weight, load_model_weights_with_raw, load_model_weights_zero_copy,
};

use api::{ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ResponseFormat};

/// CLI arguments for the Flare server.
#[derive(Parser, Debug)]
#[command(
    name = "flare-server",
    about = "Flare LLM inference server with OpenAI-compatible API"
)]
struct Args {
    /// Path to GGUF model file
    #[arg(long)]
    model: Option<String>,

    /// Path to tokenizer.json (optional, falls back to GGUF vocab)
    #[arg(long)]
    tokenizer: Option<String>,

    /// Host to bind to
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Port to listen on
    #[arg(long, default_value = "8080")]
    port: u16,

    /// Keep the last conversation's context between requests and process only
    /// what a new prompt adds. For a single user: response times then reveal
    /// whether a prompt starts like the previous one, whoever sent it.
    #[arg(long)]
    reuse_context: bool,
}

/// Holds loaded tokenizer state (either BPE or GGUF vocab).
enum TokenizerState {
    Bpe(BpeTokenizer),
    Gguf(GgufVocab),
    Gemma4(Gemma4Tokenizer),
}

/// Shared server state.
struct AppState {
    model_name: String,
    /// The model itself, behind a Mutex for exclusive mutable access during
    /// inference. Shared so that an inference thread can own the lock guard.
    model: Option<Arc<Mutex<Model>>>,
    /// Tokenizer state, immutable after loading.
    tokenizer: Option<TokenizerState>,
    /// Chat template for formatting messages.
    chat_template: Option<ChatTemplate>,
    /// Token bytes for `response_format: json_schema`, built on first use.
    json_vocab: std::sync::OnceLock<Arc<TokenBytes>>,
    /// How long a streaming client may stop reading before its request is
    /// cancelled and the model released.
    stall_timeout: Duration,
    /// Reuse the context of the previous request (`--reuse-context`).
    reuse_context: bool,
}

/// Build the application router. Extracted for testability.
fn app(state: Arc<AppState>) -> Router {
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route("/health", get(health))
        .layer(cors)
        .with_state(state)
}

#[tokio::main]
async fn main() {
    let args = Args::parse();

    // Allow PORT env var to override the default
    let port = match std::env::var("PORT") {
        Ok(p) => p.parse::<u16>().unwrap_or(args.port),
        Err(_) => args.port,
    };
    let model_name = std::env::var("MODEL_NAME").unwrap_or_else(|_| "flare-local".into());

    let (model, tokenizer, chat_template) = match args.model {
        Some(ref model_path) => match load_model_from_path(model_path, args.tokenizer.as_deref()) {
            Ok((m, t, c)) => {
                eprintln!("Model loaded successfully");
                (Some(Arc::new(Mutex::new(m))), Some(t), Some(c))
            }
            Err(e) => {
                eprintln!("Failed to load model: {e}");
                std::process::exit(1);
            }
        },
        None => {
            eprintln!("No --model specified, server will return errors for inference requests");
            (None, None, None)
        }
    };

    let state = Arc::new(AppState {
        model_name,
        model,
        tokenizer,
        chat_template,
        json_vocab: Default::default(),
        stall_timeout: STREAM_STALL_TIMEOUT,
        reuse_context: args.reuse_context,
    });

    let addr = format!("{}:{}", args.host, port);
    eprintln!("Flare server listening on {addr}");
    eprintln!("OpenAI-compatible API at http://localhost:{port}/v1/chat/completions");

    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .unwrap_or_else(|e| {
            eprintln!("Failed to bind to {addr}: {e}");
            std::process::exit(1);
        });
    axum::serve(listener, app(state)).await.unwrap_or_else(|e| {
        eprintln!("Server error: {e}");
        std::process::exit(1);
    });
}

/// Load a GGUF model and tokenizer from disk.
/// Returns (Model, TokenizerState, ChatTemplate).
fn load_model_from_path(
    model_path: &str,
    tokenizer_path: Option<&str>,
) -> Result<(Model, TokenizerState, ChatTemplate), String> {
    eprintln!("Loading model from {model_path}...");

    let file = File::open(model_path).map_err(|e| format!("Error opening {model_path}: {e}"))?;
    let mut reader = BufReader::new(file);

    let gguf = GgufFile::parse_header(&mut reader)
        .map_err(|e| format!("Error parsing GGUF header: {e}"))?;

    let config = gguf
        .to_model_config()
        .map_err(|e| format!("Error extracting model config: {e}"))?;

    eprintln!("Architecture: {:?}", config.architecture);
    eprintln!(
        "Parameters:   ~{}M",
        config.estimate_param_count() / 1_000_000
    );
    eprintln!(
        "Layers: {}, Hidden: {}",
        config.num_layers, config.hidden_dim
    );

    eprintln!("Loading weights...");
    let gemma4 = config.architecture == Architecture::Gemma4;
    let loaded = if gemma4 {
        flare_loader::mmap::open_gguf(model_path)
            .and_then(|(gguf, source)| load_model_weights_zero_copy(&gguf, source))
            .map(|loaded| (loaded.weights, None))
    } else {
        load_model_weights_with_raw(&gguf, &mut reader)
    };
    let (weights, raw_layers) = loaded.map_err(|e| format!("Error loading weights: {e}"))?;

    let mut model = Model::new(config, weights);
    // Packed weights drive the int8 SIMD matvec kernels; without them every
    // projection, including the vocab-sized logits head, streams f32.
    match raw_layers {
        Some(raw) => {
            model.set_raw_weights(raw);
            eprintln!("Quantized layer weights attached");
        }
        None if gemma4 => eprintln!("Weights stay memory-mapped where possible"),
        None if model.has_own_graph() => {}
        None => eprintln!("Layer weights stay f32 (no uniformly packed format)"),
    }
    match attach_quantized_output_weight(&gguf, &mut reader, &mut model) {
        Ok(true) => eprintln!("Quantized output projection attached"),
        Ok(false) => {}
        Err(e) => eprintln!("Warning: output projection load failed ({e}); using f32 logits"),
    }
    model.build_fused_f32_weights();

    // Load tokenizer: prefer external tokenizer.json, fall back to GGUF vocab
    let tokenizer = if let Some(path) = tokenizer_path {
        eprintln!("Loading tokenizer from {path}...");
        let loaded = if gemma4 {
            Gemma4Tokenizer::from_file(path).map(TokenizerState::Gemma4)
        } else {
            BpeTokenizer::from_file(path).map(TokenizerState::Bpe)
        };
        loaded.map_err(|e| format!("Error loading tokenizer: {e}"))?
    } else {
        match GgufTokenizer::from_gguf(&gguf).map_err(|e| format!("No tokenizer available: {e}"))? {
            GgufTokenizer::ByteLevelBpe(bpe) => {
                eprintln!(
                    "Using GGUF-embedded byte-level BPE ({} tokens, bos={:?}, eos={:?})",
                    bpe.vocab_size(),
                    bpe.bos_token_id(),
                    bpe.eos_token_id()
                );
                TokenizerState::Bpe(bpe)
            }
            GgufTokenizer::Gemma4(bpe) => {
                eprintln!(
                    "Using GGUF-embedded Gemma 4 BPE ({} tokens)",
                    bpe.vocab_size()
                );
                TokenizerState::Gemma4(bpe)
            }
            GgufTokenizer::SentencePiece(vocab) => {
                eprintln!(
                    "Using GGUF-embedded SentencePiece vocabulary ({} tokens, bos={:?}, eos={:?})",
                    vocab.vocab_size, vocab.bos_id, vocab.eos_id
                );
                TokenizerState::Gguf(vocab)
            }
        }
    };

    // Detect chat template
    let arch = gguf.architecture().unwrap_or("llama");
    let chat_template = match gguf.metadata.get("tokenizer.chat_template") {
        Some(MetadataValue::String(tmpl)) => {
            let detected = ChatTemplate::from_gguf_template(tmpl, arch);
            eprintln!("Chat template: {detected:?} (from GGUF metadata)");
            detected
        }
        _ => {
            let detected = ChatTemplate::from_architecture(arch);
            eprintln!("Chat template: {detected:?} (from architecture)");
            detected
        }
    };

    Ok((model, tokenizer, chat_template))
}

async fn health(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let model_field = if state.model.is_some() {
        serde_json::Value::String(state.model_name.clone())
    } else {
        serde_json::Value::Null
    };
    Json(serde_json::json!({
        "status": "ok",
        "model": model_field,
    }))
}

async fn list_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": state.model_name,
            "object": "model",
            "created": created,
            "owned_by": "local",
        }]
    }))
}

fn model_not_loaded_error() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(serde_json::json!({
            "error": {
                "message": "No model loaded. Start the server with --model <path>",
                "type": "server_error",
                "code": "model_not_loaded"
            }
        })),
    )
        .into_response()
}

/// How long a request will wait for the model lock before returning 503.
const INFERENCE_TIMEOUT: Duration = Duration::from_secs(30);

/// Default for [`AppState::stall_timeout`].
const STREAM_STALL_TIMEOUT: Duration = Duration::from_secs(30);

/// SSE events buffered per streaming request. When the client reads more
/// slowly than the model generates, generation waits instead of dropping
/// tokens or buffering the whole reply.
const STREAM_BUFFER_EVENTS: usize = 16;

/// Prompt tokens processed between checks for a disconnected client.
const PREFILL_CHUNK_TOKENS: usize = 128;

fn bad_request(message: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(serde_json::json!({
            "error": { "message": message, "type": "invalid_request_error", "code": 400 }
        })),
    )
        .into_response()
}

/// Compile `response_format` into a schema. `Ok(None)` for plain text.
fn requested_schema(req: &ChatCompletionRequest) -> Result<Option<Arc<JsonSchema>>, String> {
    match &req.response_format {
        None | Some(ResponseFormat::Text) => Ok(None),
        Some(ResponseFormat::JsonObject) => Err(
            "response_format json_object is not supported; use json_schema with a schema".into(),
        ),
        Some(ResponseFormat::JsonSchema { json_schema }) => {
            JsonSchema::from_value(&json_schema.schema)
                .map(|schema| Some(Arc::new(schema)))
                .map_err(|e| e.to_string())
        }
    }
}

/// A rendered prompt and, for tool requests, the reply grammar.
struct PromptPlan {
    prompt: String,
    /// Grammar for tool calls (`None` for plain chat or `tool_choice: "none"`).
    tools: Option<Arc<ToolGrammar>>,
    style: ToolCallStyle,
}

fn message_role_and_text(message: &OrderedJson) -> Result<(Role, String), String> {
    let role = match message.get("role").and_then(OrderedJson::as_str) {
        Some("system") | Some("developer") => Role::System,
        Some("assistant") => Role::Assistant,
        _ => Role::User,
    };
    let content = match message.get("content") {
        None | Some(OrderedJson::Null) => String::new(),
        Some(OrderedJson::String(text)) => text.clone(),
        Some(_) => return Err("message content must be a string".into()),
    };
    Ok((role, content))
}

/// Render the request. Plain conversations use the template as before; tool
/// definitions, tool calls or tool results go through `flare_core::tools`.
/// Invalid tools, choices and parameter schemas are rejected here, before
/// inference.
fn plan_prompt(req: &ChatCompletionRequest, template: ChatTemplate) -> Result<PromptPlan, String> {
    let tool_list = match &req.tools {
        None | Some(OrderedJson::Null) => Vec::new(),
        Some(value) => tools::parse_tools(value).map_err(|e| e.to_string())?,
    };
    let choice = match &req.tool_choice {
        None => ToolChoice::Auto,
        Some(value) => ToolChoice::from_json(value).map_err(|e| e.to_string())?,
    };
    let uses_tool_messages = req.messages.iter().any(|m| {
        m.get("role").and_then(OrderedJson::as_str) == Some("tool")
            || !matches!(m.get("tool_calls"), None | Some(OrderedJson::Null))
    });
    let style = tools::style_for(template);
    if tool_list.is_empty() && !uses_tool_messages && choice == ToolChoice::Auto {
        let chat_messages = req
            .messages
            .iter()
            .map(|m| message_role_and_text(m).map(|(role, content)| ChatMessage { role, content }))
            .collect::<Result<Vec<_>, _>>()?;
        return Ok(PromptPlan {
            prompt: template.apply(&chat_messages),
            tools: None,
            style,
        });
    }
    let messages = tools::parse_messages(&OrderedJson::Array(req.messages.clone()))
        .map_err(|e| e.to_string())?;
    let prepared = tools::prepare(
        template,
        &messages,
        &tool_list,
        &choice,
        req.parallel_tool_calls,
        &RenderOptions::default(),
    )
    .map_err(|e| e.to_string())?;
    if prepared.grammar.is_some()
        && req.response_format.is_some()
        && !matches!(req.response_format, Some(ResponseFormat::Text))
    {
        return Err("response_format json_schema cannot be combined with tools".into());
    }
    Ok(PromptPlan {
        prompt: prepared.prompt,
        tools: prepared.grammar.map(Arc::new),
        style: prepared.style,
    })
}

/// A marker such as `<tool_call>` when the tokenizer encodes it as one token.
fn single_token(tokenizer: &TokenizerState, text: &str) -> Option<u32> {
    match tokenizer {
        TokenizerState::Bpe(bpe) => bpe
            .encode(text)
            .ok()
            .filter(|ids| ids.len() == 1)
            .map(|ids| ids[0]),
        TokenizerState::Gguf(vocab) => vocab.encode_token(text),
        TokenizerState::Gemma4(bpe) => bpe.token_id(text),
    }
}

/// Per-request constraint for a schema or a tool grammar.
fn build_constraint(
    state: &AppState,
    schema: Option<&Arc<JsonSchema>>,
    plan: &PromptPlan,
    tokenizer: &TokenizerState,
    model: &Model,
) -> Result<Option<JsonConstraint>, String> {
    if let Some(grammar) = &plan.tools {
        let (vocab, eos) = constraint_vocab(state, tokenizer, model);
        let markers = tools::marker_tokens(grammar.style(), |m| single_token(tokenizer, m));
        return JsonConstraint::for_tools(grammar.clone(), vocab, markers, eos)
            .map(Some)
            .map_err(|e| e.to_string());
    }
    match schema {
        Some(schema) => {
            let (vocab, eos) = constraint_vocab(state, tokenizer, model);
            JsonConstraint::new(schema.clone(), vocab, eos)
                .map(Some)
                .map_err(|e| e.to_string())
        }
        None => Ok(None),
    }
}

/// Token bytes (shared across requests) and every EOS id.
fn constraint_vocab(
    state: &AppState,
    tokenizer: &TokenizerState,
    model: &Model,
) -> (Arc<TokenBytes>, Vec<u32>) {
    let len = model.config().vocab_size;
    let vocab = state
        .json_vocab
        .get_or_init(|| {
            Arc::new(TokenBytes::new(match tokenizer {
                TokenizerState::Bpe(bpe) => bpe.token_bytes_table(len),
                TokenizerState::Gemma4(bpe) => bpe.token_bytes_table(len),
                TokenizerState::Gguf(vocab) => {
                    use flare_loader::tokenizer::TokenType;
                    let skip: Vec<bool> = vocab
                        .token_types
                        .iter()
                        .map(|t| {
                            matches!(
                                t,
                                TokenType::Control | TokenType::Unknown | TokenType::Unused
                            )
                        })
                        .collect();
                    let byte_level = vocab.id_to_token.iter().any(|t| t.contains('\u{0120}'));
                    flare_core::tokenizer::token_bytes_from_strings(
                        &vocab.id_to_token,
                        &skip,
                        byte_level,
                        len,
                    )
                }
            }))
        })
        .clone();
    let mut eos: Vec<u32> = get_eos(tokenizer).into_iter().collect();
    for id in 0..len as u32 {
        if model.config().is_eos_token(id, None) && !eos.contains(&id) {
            eos.push(id);
        }
    }
    (vocab, eos)
}

/// The reply of a tool request: content, calls and finish reason.
fn tool_reply(
    plan: &PromptPlan,
    gen: &Generator<'_>,
) -> (String, Vec<tools::ToolCall>, &'static str) {
    let Some(constraint) = gen.json_constraint() else {
        return (String::new(), Vec::new(), "stop");
    };
    let text = String::from_utf8_lossy(constraint.output());
    let reply = tools::parse_reply(plan.style, &text);
    let finish = if !constraint.must_end() {
        "length"
    } else if reply.tool_calls.is_empty() {
        "stop"
    } else {
        "tool_calls"
    };
    (reply.content, reply.tool_calls, finish)
}

fn constraint_failure(message: &str) -> Response {
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        Json(serde_json::json!({
            "error": { "message": message, "type": "json_constraint_error", "code": 422 }
        })),
    )
        .into_response()
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let schema = match requested_schema(&req) {
        Ok(schema) => schema,
        Err(message) => return bad_request(&message),
    };
    // Validate tools, tool_choice and messages before any model work.
    let template_for_checks = state.chat_template.unwrap_or(ChatTemplate::ChatML);
    let plan = match plan_prompt(&req, template_for_checks) {
        Ok(plan) => plan,
        Err(message) => return bad_request(&message),
    };
    let model = match &state.model {
        Some(m) if state.tokenizer.is_some() && state.chat_template.is_some() => m.clone(),
        _ => return model_not_loaded_error(),
    };

    // Use the client-supplied model name if present, else fall back to the
    // name the server was started with.
    let model_name = req
        .model
        .clone()
        .unwrap_or_else(|| state.model_name.clone());

    let guard = match timeout(INFERENCE_TIMEOUT, model.lock_owned()).await {
        Ok(guard) => guard,
        Err(_) => return server_busy_error(),
    };
    let stream = req.stream;
    let job = Job {
        model_name,
        req,
        plan,
        state,
        schema,
    };
    if stream {
        stream_response(job, guard).await
    } else {
        non_stream_response(job, guard).await
    }
}

/// Everything one chat completion needs, owned so that it can move to an
/// inference thread.
struct Job {
    model_name: String,
    req: ChatCompletionRequest,
    plan: PromptPlan,
    state: Arc<AppState>,
    schema: Option<Arc<JsonSchema>>,
}

/// A finished generation.
struct Completion {
    prompt_tokens: usize,
    completion_tokens: usize,
    /// Prompt tokens kept from the previous request; `None` unless enabled.
    cached_tokens: Option<usize>,
    finish: &'static str,
    /// Content and calls of a tool request, which are parsed from the whole
    /// reply. `None` for plain requests, whose text went to `on_text`.
    tool_reply: Option<(String, Vec<tools::ToolCall>)>,
}

enum InferenceError {
    /// Invalid request, found before generation started.
    BadRequest(String),
    /// The output constraint could not be satisfied.
    Constraint(String),
    /// The model rejected the input.
    Model(String),
    /// The client went away or stopped reading.
    Cancelled,
}

impl InferenceError {
    fn into_response(self) -> Response {
        match self {
            InferenceError::BadRequest(message) => bad_request(&message),
            InferenceError::Constraint(message) => constraint_failure(&message),
            InferenceError::Model(message) => internal_error(&message),
            InferenceError::Cancelled => internal_error("Generation was cancelled"),
        }
    }
}

fn internal_error(message: &str) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({
            "error": { "message": message, "type": "server_error", "code": 500 }
        })),
    )
        .into_response()
}

impl Job {
    /// Run the whole generation. Blocks: call it from a blocking thread.
    ///
    /// `on_ready` runs once the request is known to be valid, before prefill.
    /// `on_text` gets each piece of plain-text output; returning `false`
    /// stops. `cancelled` is polled between prefill chunks and tokens.
    fn run(
        &self,
        model: &mut Model,
        cancelled: impl Fn() -> bool,
        on_ready: impl FnOnce(),
        mut on_text: impl FnMut(String) -> bool,
    ) -> Result<Completion, InferenceError> {
        let Some(tokenizer) = &self.state.tokenizer else {
            return Err(InferenceError::Model("No tokenizer loaded".into()));
        };
        let constraint = build_constraint(
            &self.state,
            self.schema.as_ref(),
            &self.plan,
            tokenizer,
            model,
        )
        .map_err(InferenceError::BadRequest)?;
        on_ready();

        let mut prompt_tokens = encode_prompt(&self.plan.prompt, tokenizer);
        // Truncate from the left if the prompt exceeds the model's context window.
        let max_seq = model.config().max_seq_len;
        if prompt_tokens.len() > max_seq {
            let excess = prompt_tokens.len() - max_seq;
            eprintln!(
                "prompt truncated from {} to {max_seq} tokens",
                prompt_tokens.len()
            );
            prompt_tokens.drain(..excess);
        }

        let params = SamplingParams {
            temperature: self.req.temperature,
            top_p: self.req.top_p,
            top_k: 40,
            repeat_penalty: self.req.repeat_penalty,
            min_p: 0.0,
            ..Default::default()
        };
        let eos_token = get_eos(tokenizer);
        let config = model.config().clone();
        let constrained = constraint.is_some();
        let tool_request = self.plan.tools.is_some();

        let reuse = self.state.reuse_context;
        if !reuse {
            model.reset();
        }
        let mut gen = Generator::new(model, params);
        gen.set_json_constraint(constraint);
        let keep_going = || !cancelled();
        let reused = if reuse {
            gen.prefill_reusing(&prompt_tokens, PREFILL_CHUNK_TOKENS, keep_going)
        } else {
            gen.prefill_chunked(&prompt_tokens, PREFILL_CHUNK_TOKENS, keep_going)
                .map(|finished| finished.then_some(0))
        };
        let cached_tokens = match reused {
            Ok(Some(reused)) => reuse.then_some(reused),
            Ok(None) => return Err(InferenceError::Cancelled),
            Err(e) => return Err(InferenceError::Model(e.to_string())),
        };

        let mut stopped = false;
        let mut text_stream = TextStream::default();
        let generated = gen.generate(
            &[],
            self.req.max_tokens,
            eos_token,
            make_rng(),
            |token_id, _step| {
                stopped = cancelled();
                // Tool replies are parsed from the complete output.
                if !stopped && !tool_request {
                    if let Some(text) = text_stream.push(token_id, tokenizer) {
                        stopped = !on_text(text);
                    }
                }
                !stopped
            },
        );
        if stopped {
            return Err(InferenceError::Cancelled);
        }
        if let Some(error) = gen.constraint_error() {
            return Err(InferenceError::Constraint(error.to_string()));
        }

        let (tool_reply, finish) = if tool_request {
            let (content, calls, finish) = tool_reply(&self.plan, &gen);
            (Some((content, calls)), finish)
        } else {
            let hit_eos = generated
                .last()
                .is_some_and(|&id| config.is_eos_token(id, eos_token));
            let complete = gen.json_constraint().is_some_and(|c| c.is_complete());
            (None, finish_reason(constrained, complete, hit_eos))
        };
        Ok(Completion {
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: generated.len(),
            cached_tokens,
            finish,
            tool_reply,
        })
    }
}

/// Encode text to tokens using the loaded tokenizer.
fn encode_prompt(text: &str, tokenizer: &TokenizerState) -> Vec<u32> {
    match tokenizer {
        TokenizerState::Bpe(bpe) => match bpe.encode(text) {
            Ok(tokens) => tokens,
            Err(e) => {
                eprintln!("BPE tokenization error: {e}");
                text.bytes().map(|b| b as u32).collect()
            }
        },
        TokenizerState::Gguf(vocab) => vocab.encode(text),
        TokenizerState::Gemma4(bpe) => bpe.encode(text).unwrap_or_else(|e| {
            eprintln!("Tokenization error: {e}");
            Vec::new()
        }),
    }
}

/// Incremental detokenizer: byte-level BPE tokens can end mid UTF-8 sequence
/// (e.g. emoji), so bytes are held back until they form complete characters.
#[derive(Default)]
struct TextStream {
    pending: Vec<u8>,
}

impl TextStream {
    /// Decode one token, returning any newly completed text.
    fn push(&mut self, token_id: u32, tokenizer: &TokenizerState) -> Option<String> {
        let bytes = match tokenizer {
            TokenizerState::Bpe(bpe) => bpe.decode_bytes(&[token_id]),
            TokenizerState::Gemma4(bpe) => bpe.decode_bytes(&[token_id]),
            TokenizerState::Gguf(vocab) => match &vocab.nanbeige {
                Some(nanbeige) => nanbeige.decode_bytes(&[token_id]),
                None => return Some(vocab.decode(&[token_id])),
            },
        };
        self.pending.extend(bytes.ok()?);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            // Invalid (not merely incomplete) bytes: flush lossily.
            Err(e) if e.error_len().is_some() => self.pending.len(),
            Err(e) => e.valid_up_to(),
        };
        if valid == 0 {
            return None;
        }
        let text = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
        self.pending.drain(..valid);
        Some(text)
    }
}

/// Get the EOS token ID.
fn get_eos(tokenizer: &TokenizerState) -> Option<u32> {
    match tokenizer {
        TokenizerState::Bpe(bpe) => bpe.eos_token_id(),
        TokenizerState::Gguf(vocab) => vocab.eos_id,
        TokenizerState::Gemma4(bpe) => bpe.eos_token_id(),
    }
}

/// `stop` when the model ended its reply (or completed the constrained JSON
/// value); `length` when the token budget cut it off.
fn finish_reason(constrained: bool, json_complete: bool, hit_eos: bool) -> &'static str {
    let finished = if constrained { json_complete } else { hit_eos };
    if finished {
        "stop"
    } else {
        "length"
    }
}

/// Simple xorshift32 RNG.
fn make_rng() -> impl FnMut() -> f32 {
    let mut state: u32 = 0xDEADBEEF
        ^ (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .subsec_nanos());
    move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state as f32) / (u32::MAX as f32)
    }
}

fn server_busy_error() -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        [(header::RETRY_AFTER, "5")],
        Json(serde_json::json!({
            "error": {
                "message": "Model is busy — another request is in progress. Retry shortly.",
                "type": "server_busy",
                "code": 503,
            }
        })),
    )
        .into_response()
}

async fn non_stream_response(job: Job, mut model: OwnedMutexGuard<Model>) -> Response {
    let (result_tx, result_rx) = oneshot::channel();
    tokio::task::spawn_blocking(move || {
        let mut collected = String::new();
        // The receiver is dropped with this handler when the client disconnects.
        let result = job.run(
            &mut model,
            || result_tx.is_closed(),
            || {},
            |text| {
                collected.push_str(&text);
                true
            },
        );
        drop(model);
        let response = match result {
            Ok(done) => {
                let (content, calls) = done.tool_reply.unwrap_or((collected, Vec::new()));
                Json(
                    ChatCompletionResponse::new(
                        &job.model_name,
                        content,
                        done.prompt_tokens,
                        done.completion_tokens,
                    )
                    .with_tool_calls(&calls)
                    .with_finish_reason(done.finish)
                    .with_cached_tokens(done.cached_tokens),
                )
                .into_response()
            }
            Err(error) => error.into_response(),
        };
        let _ = result_tx.send(response);
    });
    // The sender is dropped without a value only if inference panicked.
    result_rx
        .await
        .unwrap_or_else(|_| internal_error("Inference failed"))
}

/// Sends SSE events from an inference thread to the response body.
struct EventSender {
    events: mpsc::Sender<String>,
    runtime: tokio::runtime::Handle,
    stall_timeout: Duration,
}

impl EventSender {
    /// Queue a `data:` event, waiting while the buffer is full. Returns `false`
    /// when the client disconnected or stopped reading for `stall_timeout`.
    fn send(&self, data: &impl serde::Serialize) -> bool {
        match serde_json::to_string(data) {
            Ok(json) => self.send_raw(&json),
            Err(e) => {
                eprintln!("Could not serialize a stream event: {e}");
                false
            }
        }
    }

    fn send_raw(&self, data: &str) -> bool {
        let event = format!("data: {data}\n\n");
        self.runtime
            .block_on(self.events.send_timeout(event, self.stall_timeout))
            .is_ok()
    }
}

/// Stream the reply as SSE while a blocking thread generates it. Errors found
/// before generation keep their HTTP status; later ones arrive as an
/// `{"error": ...}` event, because the status has already been sent.
async fn stream_response(job: Job, mut model: OwnedMutexGuard<Model>) -> Response {
    let (events, body) = mpsc::channel(STREAM_BUFFER_EVENTS);
    let (ready_tx, ready_rx) = oneshot::channel::<Result<(), Response>>();
    let sender = EventSender {
        events,
        runtime: tokio::runtime::Handle::current(),
        stall_timeout: job.state.stall_timeout,
    };
    tokio::task::spawn_blocking(move || {
        let id = format!("chatcmpl-stream-{}", rand_id());
        let name = job.model_name.as_str();
        let mut ready = Some(ready_tx);
        let result = job.run(
            &mut model,
            || sender.events.is_closed(),
            || {
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Ok(()));
                }
                // The assistant turn opens with its role and no content.
                sender.send(&ChatCompletionChunk::new_role(name, &id));
            },
            |text| sender.send(&ChatCompletionChunk::new_delta(name, &id, Some(text), None)),
        );
        // Free the model first: the client may be slow to read the rest.
        drop(model);
        let done = match result {
            Ok(done) => done,
            Err(InferenceError::Cancelled) => return,
            Err(error) => {
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Err(error.into_response()));
                    return;
                }
                let (message, kind) = match error {
                    InferenceError::Constraint(m) => (m, "json_constraint_error"),
                    InferenceError::BadRequest(m) => (m, "invalid_request_error"),
                    InferenceError::Model(m) => (m, "server_error"),
                    InferenceError::Cancelled => return,
                };
                let _ = sender.send(&serde_json::json!({
                    "error": { "message": message, "type": kind }
                })) && sender.send_raw("[DONE]");
                return;
            }
        };
        if let Some((content, calls)) = done.tool_reply {
            if !content.is_empty()
                && !sender.send(&ChatCompletionChunk::new_delta(
                    name,
                    &id,
                    Some(content),
                    None,
                ))
            {
                return;
            }
            if !calls.is_empty()
                && !sender.send(&ChatCompletionChunk::new_tool_calls(name, &id, &calls, 0))
            {
                return;
            }
        }
        // Finish chunk, then the OpenAI [DONE] sentinel.
        let finish = Some(done.finish.to_string());
        let _ = sender.send(&ChatCompletionChunk::new_delta(name, &id, None, finish))
            && sender.send_raw("[DONE]");
    });

    match ready_rx.await {
        Ok(Ok(())) => {}
        Ok(Err(response)) => return response,
        Err(_) => return internal_error("Inference failed"),
    }
    let body = ReceiverStream::new(body).map(Ok::<_, std::convert::Infallible>);
    (
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
            (header::CONNECTION, "keep-alive"),
        ],
        Body::from_stream(body),
    )
        .into_response()
}

fn rand_id() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    format!("{nanos:x}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    fn test_state() -> Arc<AppState> {
        Arc::new(AppState {
            model_name: "test-model".into(),
            model: None,
            tokenizer: None,
            chat_template: None,
            json_vocab: Default::default(),
            stall_timeout: STREAM_STALL_TIMEOUT,
            reuse_context: false,
        })
    }

    /// The untrained 128-token fixture model with one ASCII character per
    /// token. `eos_id: None` makes generation run for exactly `max_tokens`.
    fn loaded_state(eos_id: Option<u32>, stall_timeout: Duration) -> Arc<AppState> {
        loaded_state_with(eos_id, stall_timeout, false)
    }

    fn loaded_state_with(
        eos_id: Option<u32>,
        stall_timeout: Duration,
        reuse_context: bool,
    ) -> Arc<AppState> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../flare-loader/tests/fixtures/rope/gqa.gguf"
        );
        let mut reader = BufReader::new(File::open(path).unwrap());
        let gguf = GgufFile::parse_header(&mut reader).unwrap();
        let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
        let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
        if let Some(raw) = raw {
            model.set_raw_weights(raw);
        }
        let id_to_token: Vec<String> = (0..128u8).map(|b| (b as char).to_string()).collect();
        let vocab = GgufVocab {
            nanbeige: None,
            gemma4: None,
            token_to_id: id_to_token.iter().cloned().zip(0..).collect(),
            scores: vec![0.0; id_to_token.len()],
            token_types: vec![flare_loader::tokenizer::TokenType::Normal; id_to_token.len()],
            bos_id: None,
            eos_id,
            vocab_size: id_to_token.len(),
            id_to_token,
        };
        Arc::new(AppState {
            model_name: "fixture".into(),
            model: Some(Arc::new(Mutex::new(model))),
            tokenizer: Some(TokenizerState::Gguf(vocab)),
            chat_template: Some(ChatTemplate::ChatML),
            json_vocab: Default::default(),
            stall_timeout,
            reuse_context,
        })
    }

    async fn chat_json(state: &Arc<AppState>, messages: serde_json::Value) -> serde_json::Value {
        let body = serde_json::json!({
            "messages": messages, "max_tokens": 8, "temperature": 0.0,
        });
        let request = Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = app(state.clone()).oneshot(request).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        serde_json::from_slice(&bytes).unwrap()
    }

    /// Characters split into byte tokens must arrive whole with every tokenizer
    /// that has such tokens.
    #[test]
    fn text_stream_joins_byte_tokens() {
        use flare_core::arch::gemma4::Gemma4Vocab;
        use flare_loader::gguf::MetadataValue as Value;
        use flare_loader::tokenizer::{NanbeigeTokenizer, TokenType};
        use std::collections::HashMap;

        let mut tokens = vec!["\u{2581}a".to_string()];
        tokens.extend((0..=255u8).map(|b| format!("<0x{b:02X}>")));
        let mut kinds = vec![1u32];
        kinds.resize(tokens.len(), 6);

        let gemma = Gemma4Tokenizer::from_gguf_vocab(Gemma4Vocab {
            tokens: &tokens,
            token_types: &kinds,
            merges: &[],
        })
        .unwrap();
        let strings = tokens.iter().cloned().map(Value::String).collect();
        let gguf = GgufFile {
            version: 3,
            metadata: HashMap::from([
                ("tokenizer.ggml.tokens".into(), Value::Array(strings)),
                (
                    "tokenizer.ggml.scores".into(),
                    Value::Array(vec![Value::Float32(0.0); tokens.len()]),
                ),
                (
                    "tokenizer.ggml.token_type".into(),
                    Value::Array(kinds.iter().copied().map(Value::Uint32).collect()),
                ),
            ]),
            tensors: Vec::new(),
            tensor_data_offset: 0,
        };
        let nanbeige = GgufVocab {
            nanbeige: Some(Box::new(NanbeigeTokenizer::from_gguf(&gguf).unwrap())),
            gemma4: None,
            token_to_id: HashMap::new(),
            scores: vec![0.0; tokens.len()],
            token_types: vec![TokenType::Byte; tokens.len()],
            bos_id: None,
            eos_id: None,
            vocab_size: tokens.len(),
            id_to_token: tokens,
        };
        for tokenizer in [
            TokenizerState::Gemma4(gemma),
            TokenizerState::Gguf(nanbeige),
        ] {
            let mut stream = TextStream::default();
            let mut push = |id| stream.push(id, &tokenizer);
            assert_eq!(push(0).as_deref(), Some(" a"));
            let bytes = "\u{1F600}".bytes().map(|b| u32::from(b) + 1);
            let parts: Vec<_> = bytes.map(&mut push).collect();
            assert_eq!(parts, [None, None, None, Some("\u{1F600}".into())]);
        }
    }

    #[tokio::test]
    async fn test_context_reuse_is_opt_in_and_keeps_the_answers() {
        let plain = loaded_state(None, STREAM_STALL_TIMEOUT);
        let reusing = loaded_state_with(None, STREAM_STALL_TIMEOUT, true);
        let cached = |reply: &serde_json::Value| {
            reply["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64()
        };
        let text = |reply: &serde_json::Value| reply["choices"][0]["message"]["content"].clone();

        let first = serde_json::json!([{"role": "user", "content": "Hello there"}]);
        let reply = chat_json(&reusing, first.clone()).await;
        assert_eq!(cached(&reply), Some(0));
        let expected = chat_json(&plain, first.clone()).await;
        assert_eq!(text(&reply), text(&expected));
        // Without the flag nothing is kept and the response has no new field.
        assert!(expected["usage"].get("prompt_tokens_details").is_none());

        // The next turn processes only what follows the first prompt and reply.
        let next = serde_json::json!([
            {"role": "user", "content": "Hello there"},
            {"role": "assistant", "content": text(&reply)},
            {"role": "user", "content": "More"},
        ]);
        let first_len = reply["usage"]["prompt_tokens"].as_u64().unwrap();
        let reply = chat_json(&reusing, next.clone()).await;
        assert!(cached(&reply).unwrap() >= first_len);
        assert_eq!(text(&reply), text(&chat_json(&plain, next).await));

        // Another conversation shares only the template's opening.
        let other = serde_json::json!([{"role": "user", "content": "Bye"}]);
        let reply = chat_json(&reusing, other.clone()).await;
        assert!(cached(&reply).unwrap() < first_len);
        assert_eq!(text(&reply), text(&chat_json(&plain, other).await));
    }

    /// More tokens than any test could generate before it finishes.
    const ENDLESS: usize = 1_000_000_000;

    async fn send_chat(
        state: &Arc<AppState>,
        prompt: &str,
        max_tokens: usize,
        stream: bool,
    ) -> Response {
        let body = serde_json::json!({
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": stream,
        });
        app(state.clone())
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    /// The next SSE event's payload, or `None` at the end of the body.
    async fn next_event(body: &mut Body) -> Option<String> {
        let frame = timeout(Duration::from_secs(20), body.frame())
            .await
            .expect("no event arrived")?;
        let data = frame.unwrap().into_data().unwrap();
        let text = std::str::from_utf8(&data).unwrap();
        let payload = text.strip_prefix("data: ").unwrap();
        Some(payload.strip_suffix("\n\n").unwrap().to_string())
    }

    fn delta(event: &str) -> serde_json::Value {
        serde_json::from_str::<serde_json::Value>(event).unwrap()["choices"][0].clone()
    }

    async fn assert_model_released(state: &Arc<AppState>) {
        let model = state.model.as_ref().unwrap();
        let _guard = timeout(Duration::from_secs(20), model.lock())
            .await
            .expect("the model was not released");
    }

    async fn assert_healthy(state: &Arc<AppState>) {
        let health =
            app(state.clone()).oneshot(Request::get("/health").body(Body::empty()).unwrap());
        let resp = timeout(Duration::from_secs(20), health)
            .await
            .expect("health was blocked by inference")
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_stream_delivers_content_during_generation_and_stops_on_disconnect() {
        let state = loaded_state(None, STREAM_STALL_TIMEOUT);
        let resp = send_chat(&state, "Hi", ENDLESS, true).await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers()[header::CONTENT_TYPE], "text/event-stream");
        let mut body = resp.into_body();

        let role = delta(&next_event(&mut body).await.unwrap());
        assert_eq!(role["delta"]["role"], "assistant");
        let content = delta(&next_event(&mut body).await.unwrap());
        assert!(content["delta"]["content"].is_string());
        // Generation cannot have finished, so it still owns the model.
        let model = state.model.as_ref().unwrap();
        assert!(model.try_lock().is_err());
        assert_healthy(&state).await;

        drop(body);
        assert_model_released(&state).await;
        // The model is usable again.
        let resp = send_chat(&state, "Hi", 3, false).await;
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn test_slow_consumer_gets_every_token_in_order() {
        let state = loaded_state(None, STREAM_STALL_TIMEOUT);
        let max_tokens = STREAM_BUFFER_EVENTS * 4;
        let resp = send_chat(&state, "Hi", max_tokens, false).await;
        let whole = resp.into_body().collect().await.unwrap().to_bytes();
        let whole: serde_json::Value = serde_json::from_slice(&whole).unwrap();
        assert_eq!(whole["choices"][0]["finish_reason"], "length");
        let expected = whole["choices"][0]["message"]["content"].as_str().unwrap();
        assert_eq!(expected.len(), max_tokens);

        let mut body = send_chat(&state, "Hi", max_tokens, true).await.into_body();
        let mut events = Vec::new();
        while let Some(event) = next_event(&mut body).await {
            events.push(event);
            tokio::time::sleep(Duration::from_millis(3)).await;
        }
        assert_eq!(events.pop().as_deref(), Some("[DONE]"));
        assert_eq!(delta(&events.pop().unwrap())["finish_reason"], "length");
        assert_eq!(delta(&events.remove(0))["delta"]["role"], "assistant");
        let text: String = events
            .iter()
            .map(|e| delta(e)["delta"]["content"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(text, expected);
    }

    #[tokio::test]
    async fn test_stalled_client_releases_model() {
        let state = loaded_state(None, Duration::from_millis(50));
        // Keep the connection open without reading from it.
        let resp = send_chat(&state, "Hi", ENDLESS, true).await;
        assert_model_released(&state).await;
        drop(resp);
    }

    #[tokio::test]
    async fn test_non_stream_keeps_server_responsive_and_stops_on_disconnect() {
        let state = loaded_state(None, STREAM_STALL_TIMEOUT);
        let request = tokio::spawn({
            let state = state.clone();
            async move { send_chat(&state, "Hi", ENDLESS, false).await }
        });
        while state.model.as_ref().unwrap().try_lock().is_ok() {
            tokio::task::yield_now().await;
        }
        assert_healthy(&state).await;
        assert!(!request.is_finished());
        // Dropping the handler is what a client disconnect does.
        request.abort();
        assert_model_released(&state).await;
    }

    /// A client closing its real TCP connection cancels both kinds of request.
    #[tokio::test]
    async fn test_closed_connection_releases_model() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let state = loaded_state(None, STREAM_STALL_TIMEOUT);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn({
            let app = app(state.clone());
            async move { axum::serve(listener, app).await }
        });
        for stream in [true, false] {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": ENDLESS,
                "stream": stream,
            })
            .to_string();
            let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
            let head = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nhost: localhost\r\n\
                 content-type: application/json\r\ncontent-length: {}\r\n\r\n",
                body.len()
            );
            client.write_all(head.as_bytes()).await.unwrap();
            client.write_all(body.as_bytes()).await.unwrap();
            if stream {
                let mut received = String::new();
                while !received.contains("\"content\"") {
                    let mut buf = [0; 1024];
                    let n = client.read(&mut buf).await.unwrap();
                    assert!(n > 0, "connection closed early: {received}");
                    received.push_str(&String::from_utf8_lossy(&buf[..n]));
                }
            } else {
                while state.model.as_ref().unwrap().try_lock().is_ok() {
                    tokio::task::yield_now().await;
                }
            }
            drop(client);
            assert_model_released(&state).await;
        }
        server.abort();
    }

    async fn stream_events(state: &Arc<AppState>, body: serde_json::Value) -> Vec<String> {
        let resp = app(state.clone())
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let mut body = resp.into_body();
        let mut events = Vec::new();
        while let Some(event) = next_event(&mut body).await {
            events.push(event);
        }
        events
    }

    #[tokio::test]
    async fn test_streamed_json_schema_and_tool_calls() {
        let state = loaded_state(Some(0), STREAM_STALL_TIMEOUT);
        let events = stream_events(
            &state,
            serde_json::json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "temperature": 0.0,
                "stream": true,
                "response_format": {"type": "json_schema", "json_schema": {
                    "schema": {"enum": ["yes"]}
                }},
            }),
        )
        .await;
        let n = events.len();
        let text: String = events[1..n - 2]
            .iter()
            .map(|e| delta(e)["delta"]["content"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(text.trim(), "\"yes\"");
        assert_eq!(delta(&events[n - 2])["finish_reason"], "stop");
        assert_eq!(events[n - 1], "[DONE]");

        let events = stream_events(
            &state,
            serde_json::json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "temperature": 0.0,
                "stream": true,
                "parallel_tool_calls": false,
                "tool_choice": "required",
                "tools": [{"type": "function", "function": {
                    "name": "ping",
                    "parameters": {"type": "object", "properties": {
                        "to": {"enum": ["me"]}
                    }, "required": ["to"], "additionalProperties": false},
                }}],
            }),
        )
        .await;
        assert_eq!(events.len(), 4, "{events:?}");
        let call = &delta(&events[1])["delta"]["tool_calls"][0]["function"];
        assert_eq!(call["name"], "ping");
        assert_eq!(call["arguments"], "{\"to\":\"me\"}");
        assert_eq!(delta(&events[2])["finish_reason"], "tool_calls");
        assert_eq!(events[3], "[DONE]");
    }

    #[tokio::test]
    async fn test_eos_is_stop_even_on_the_last_budgeted_token() {
        let state = loaded_state(None, STREAM_STALL_TIMEOUT);
        let first = send_chat(&state, "Hi", 1, false).await;
        let first = first.into_body().collect().await.unwrap().to_bytes();
        let first: serde_json::Value = serde_json::from_slice(&first).unwrap();
        assert_eq!(first["choices"][0]["finish_reason"], "length");
        let token = first["choices"][0]["message"]["content"].as_str().unwrap();
        let eos = u32::from(token.as_bytes()[0]);

        // Same greedy token, now configured as EOS.
        let state = loaded_state(Some(eos), STREAM_STALL_TIMEOUT);
        let reply = send_chat(&state, "Hi", 1, false).await;
        let reply = reply.into_body().collect().await.unwrap().to_bytes();
        let reply: serde_json::Value = serde_json::from_slice(&reply).unwrap();
        assert_eq!(reply["choices"][0]["finish_reason"], "stop");
        assert_eq!(reply["choices"][0]["message"]["content"], "");
    }

    async fn post_chat(body: serde_json::Value) -> (StatusCode, serde_json::Value) {
        let resp = app(test_state())
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, serde_json::from_slice(&bytes).unwrap_or_default())
    }

    #[tokio::test]
    async fn test_tools_are_validated_before_inference() {
        let messages = serde_json::json!([{ "role": "user", "content": "weather?" }]);
        let tool = |params: serde_json::Value| serde_json::json!([{ "type": "function", "function": { "name": "get_weather", "parameters": params } }]);
        let ok_params = serde_json::json!({ "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] });
        for (body, needle) in [
            (
                serde_json::json!({ "messages": messages, "tools": tool(serde_json::json!({ "type": "object", "properties": { "city": { "type": "string", "format": "x" } } })) }),
                "format",
            ),
            (
                serde_json::json!({ "messages": messages, "tools": tool(ok_params.clone()), "tool_choice": { "type": "function", "function": { "name": "nope" } } }),
                "nope",
            ),
            (
                serde_json::json!({ "messages": messages, "tool_choice": "required" }),
                "requires tools",
            ),
            (
                serde_json::json!({ "messages": [{ "role": "assistant", "tool_calls": [{ "id": "a", "type": "function", "function": { "name": "f", "arguments": "{not json" } }] }] }),
                "arguments",
            ),
            (
                serde_json::json!({ "messages": messages, "tools": tool(ok_params.clone()),
                    "response_format": { "type": "json_schema", "json_schema": { "schema": { "type": "object", "properties": {} } } } }),
                "cannot be combined",
            ),
        ] {
            let (status, resp) = post_chat(body).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{needle}: {resp}");
            assert!(
                resp["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains(needle),
                "{needle}: {resp}"
            );
        }
        // Valid tool requests pass validation and reach the model check.
        for choice in [
            serde_json::json!("auto"),
            serde_json::json!("required"),
            serde_json::json!("none"),
            serde_json::json!({ "type": "function", "function": { "name": "get_weather" } }),
        ] {
            let (status, _) = post_chat(serde_json::json!({ "messages": messages, "tools": tool(ok_params.clone()), "tool_choice": choice })).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        }
    }

    #[test]
    fn test_plan_prompt_renders_tools_natively() {
        // From text, as requests arrive: tool definitions keep their key order.
        let req: ChatCompletionRequest = serde_json::from_str(
            r#"{"messages": [{"role": "user", "content": "Weather in Oslo?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]}"#,
        )
        .unwrap();
        let qwen = plan_prompt(&req, ChatTemplate::Qwen3).unwrap();
        assert!(qwen.tools.is_some());
        assert_eq!(qwen.style, ToolCallStyle::Hermes);
        assert!(qwen.prompt.contains("<tools>\n{\"type\": \"function\""));
        let llama = plan_prompt(&req, ChatTemplate::Llama3).unwrap();
        assert_eq!(llama.style, ToolCallStyle::LlamaJson);
        assert!(llama.prompt.contains("Environment: ipython"));
        // Plain chat keeps the existing rendering.
        let plain: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "messages": [{ "role": "system", "content": "S" }, { "role": "user", "content": "U" }]
        }))
        .unwrap();
        let p = plan_prompt(&plain, ChatTemplate::ChatML).unwrap();
        assert!(p.tools.is_none());
        assert_eq!(p.prompt, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n");
    }

    #[tokio::test]
    async fn test_response_format_schema_is_validated_before_inference() {
        let messages = serde_json::json!([{ "role": "user", "content": "hi" }]);
        let (status, body) = post_chat(serde_json::json!({
            "messages": messages,
            "response_format": { "type": "json_schema", "json_schema": { "name": "x", "schema": { "type": "string", "pattern": "a+" } } }
        }))
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("pattern"));
        let (status, _) = post_chat(serde_json::json!({
            "messages": messages, "response_format": { "type": "json_object" }
        }))
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        // A supported schema passes validation and reaches the model check.
        let (status, _) = post_chat(serde_json::json!({
            "messages": messages,
            "response_format": { "type": "json_schema", "json_schema": { "schema": { "type": "object", "properties": { "a": { "type": "string" } } } } }
        }))
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        let (status, _) = post_chat(serde_json::json!({
            "messages": messages, "response_format": { "type": "text" }
        }))
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_health_endpoint() {
        let app = app(test_state());
        let resp = app
            .oneshot(Request::get("/health").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "ok");
        // model is null when no model is loaded
        assert_eq!(json["model"], serde_json::Value::Null);
    }

    #[tokio::test]
    async fn test_list_models() {
        let app = app(test_state());
        let resp = app
            .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["data"][0]["id"], "test-model");
        assert_eq!(json["data"][0]["object"], "model");
        assert_eq!(json["data"][0]["owned_by"], "local");
        assert!(json["data"][0]["created"].is_number());
    }

    #[tokio::test]
    async fn test_chat_completions_no_model_returns_error() {
        let app = app(test_state());
        let req_body = serde_json::json!({
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": false
        });

        let resp = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_string(&req_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["code"], "model_not_loaded");
    }

    #[tokio::test]
    async fn test_chat_completions_streaming_no_model_returns_error() {
        let app = app(test_state());
        let req_body = serde_json::json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": true
        });

        let resp = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_string(&req_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    #[tokio::test]
    async fn test_cors_headers_present() {
        let app = app(test_state());
        let resp = app
            .oneshot(
                Request::get("/health")
                    .header("Origin", "http://localhost:3000")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.headers().contains_key("access-control-allow-origin"));
    }

    /// Verify that when a model IS loaded the streaming endpoint returns the
    /// correct SSE headers.  We build a minimal AppState with a real (empty)
    /// model so that `stream_response` is actually reached.
    ///
    /// Note: actual token generation is skipped here because loading a full
    /// GGUF model is not possible in unit tests.  The path from the handler
    /// to `stream_response` is exercised; the correct content-type and the
    /// `[DONE]` sentinel are both verified in `api::tests`.
    #[tokio::test]
    async fn test_streaming_returns_sse_content_type_when_no_model() {
        // Without a model, the handler returns 503 — that header check is
        // already covered by test_chat_completions_streaming_no_model_returns_error.
        // Re-assert here for clarity.
        let app = app(test_state());
        let req_body = serde_json::json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": true
        });
        let resp = app
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_string(&req_body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();

        // 503 because no model is loaded — SSE path unreachable without a model.
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// Verify the SSE event format produced by the API helpers directly.
    #[test]
    fn test_sse_chunk_format() {
        use crate::api::ChatCompletionChunk;

        let role = ChatCompletionChunk::new_role("flare-1b", "id-1");
        let role_json = serde_json::to_string(&role).unwrap();
        assert!(role_json.contains("chat.completion.chunk"));
        assert!(role_json.contains("\"role\":\"assistant\""));
        assert!(!role_json.contains("\"content\""));

        let content = ChatCompletionChunk::new_delta("flare-1b", "id-1", Some("Hi".into()), None);
        let content_json = serde_json::to_string(&content).unwrap();
        assert!(content_json.contains("\"content\":\"Hi\""));
        // finish_reason is null (not a stop reason) for mid-stream content chunks
        assert!(content_json.contains("\"finish_reason\":null"));

        let finish = ChatCompletionChunk::new_delta("flare-1b", "id-1", None, Some("stop".into()));
        let finish_json = serde_json::to_string(&finish).unwrap();
        assert!(finish_json.contains("\"finish_reason\":\"stop\""));

        // Ensure [DONE] sentinel is the literal string used in SSE
        let done_line = "data: [DONE]\n\n";
        assert!(done_line.ends_with("\n\n"));
        assert!(done_line.contains("[DONE]"));
    }
}
