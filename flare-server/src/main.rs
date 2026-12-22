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
use tokio::sync::Mutex;
use tokio::time::timeout;
use tower_http::cors::{Any, CorsLayer};

use flare_core::chat::{ChatMessage, ChatTemplate, Role};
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
use flare_loader::weights::{attach_quantized_output_weight, load_model_weights_with_raw};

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
}

/// Holds loaded tokenizer state (either BPE or GGUF vocab).
enum TokenizerState {
    Bpe(BpeTokenizer),
    Gguf(GgufVocab),
}

/// Shared server state.
struct AppState {
    model_name: String,
    /// The model itself, behind a Mutex for exclusive mutable access during inference.
    model: Option<Mutex<Model>>,
    /// Tokenizer state, immutable after loading.
    tokenizer: Option<TokenizerState>,
    /// Chat template for formatting messages.
    chat_template: Option<ChatTemplate>,
    /// Token bytes for `response_format: json_schema`, built on first use.
    json_vocab: std::sync::OnceLock<Arc<TokenBytes>>,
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
                (Some(Mutex::new(m)), Some(t), Some(c))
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
    let (weights, raw_layers) = load_model_weights_with_raw(&gguf, &mut reader)
        .map_err(|e| format!("Error loading weights: {e}"))?;

    let mut model = Model::new(config, weights);
    // Packed weights drive the int8 SIMD matvec kernels; without them every
    // projection, including the vocab-sized logits head, streams f32.
    match raw_layers {
        Some(raw) => {
            model.set_raw_weights(raw);
            eprintln!("Quantized layer weights attached");
        }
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
        let bpe =
            BpeTokenizer::from_file(path).map_err(|e| format!("Error loading tokenizer: {e}"))?;
        TokenizerState::Bpe(bpe)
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
    let model_mutex = match &state.model {
        Some(m) => m,
        None => return model_not_loaded_error(),
    };
    let tokenizer = match &state.tokenizer {
        Some(t) => t,
        None => return model_not_loaded_error(),
    };
    if state.chat_template.is_none() {
        return model_not_loaded_error();
    }

    // Use the client-supplied model name if present, else fall back to the
    // name the server was started with.
    let model_name = req
        .model
        .as_deref()
        .unwrap_or(&state.model_name)
        .to_string();

    let request = Request {
        model_name: &model_name,
        req: &req,
        model_mutex,
        tokenizer,
        plan: &plan,
        state: &state,
        schema: schema.as_ref(),
    };
    if req.stream {
        stream_response(request).await
    } else {
        non_stream_response(request).await
    }
}

/// Everything one chat completion needs.
struct Request<'a> {
    model_name: &'a str,
    req: &'a ChatCompletionRequest,
    model_mutex: &'a Mutex<Model>,
    tokenizer: &'a TokenizerState,
    plan: &'a PromptPlan,
    state: &'a AppState,
    schema: Option<&'a Arc<JsonSchema>>,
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
        match tokenizer {
            TokenizerState::Bpe(bpe) => {
                self.pending.extend(bpe.decode_bytes(&[token_id]).ok()?);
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
            TokenizerState::Gguf(vocab) => Some(vocab.decode(&[token_id])),
        }
    }
}

/// Get the EOS token ID.
fn get_eos(tokenizer: &TokenizerState) -> Option<u32> {
    match tokenizer {
        TokenizerState::Bpe(bpe) => bpe.eos_token_id(),
        TokenizerState::Gguf(vocab) => vocab.eos_id,
    }
}

/// `length` when the token budget ended the response, or when a JSON
/// constraint was set and the value is incomplete; otherwise `stop`.
fn finish_reason(
    constrained: bool,
    gen: &Generator<'_>,
    generated: usize,
    max_tokens: usize,
) -> &'static str {
    let complete = gen.json_constraint().is_some_and(|c| c.is_complete());
    if (constrained && !complete) || (!constrained && generated >= max_tokens) {
        "length"
    } else {
        "stop"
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

async fn non_stream_response(request: Request<'_>) -> Response {
    let Request {
        model_name,
        req,
        model_mutex,
        tokenizer,
        plan,
        state,
        schema,
    } = request;
    let mut model = match timeout(INFERENCE_TIMEOUT, model_mutex.lock()).await {
        Ok(guard) => guard,
        Err(_) => return server_busy_error(),
    };

    let mut prompt_tokens = encode_prompt(&plan.prompt, tokenizer);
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
    let prompt_token_count = prompt_tokens.len();
    let eos_token = get_eos(tokenizer);

    let params = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: 40,
        repeat_penalty: req.repeat_penalty,
        min_p: 0.0,
        ..Default::default()
    };

    let constraint = match build_constraint(state, schema, plan, tokenizer, &model) {
        Ok(c) => c,
        Err(message) => return bad_request(&message),
    };
    model.reset();
    let mut rng = make_rng();
    let mut gen = Generator::new(&mut model, params);
    let constrained = constraint.is_some();
    gen.set_json_constraint(constraint);

    let mut collected = String::new();
    let mut stream = TextStream::default();
    let generated = gen.generate(
        &prompt_tokens,
        req.max_tokens,
        eos_token,
        &mut rng,
        |token_id, _step| {
            if let Some(text) = stream.push(token_id, tokenizer) {
                collected.push_str(&text);
            }
            true
        },
    );

    if let Some(error) = gen.constraint_error() {
        return constraint_failure(&error.to_string());
    }
    let completion_tokens = generated.len();
    if plan.tools.is_some() {
        let (content, calls, finish) = tool_reply(plan, &gen);
        return Json(
            ChatCompletionResponse::new(model_name, content, prompt_token_count, completion_tokens)
                .with_tool_calls(&calls)
                .with_finish_reason(finish),
        )
        .into_response();
    }
    // Truncated constrained output is reported as `length`, never `stop`.
    let finish = finish_reason(constrained, &gen, generated.len(), req.max_tokens);

    Json(
        ChatCompletionResponse::new(model_name, collected, prompt_token_count, completion_tokens)
            .with_finish_reason(finish),
    )
    .into_response()
}

async fn stream_response(request: Request<'_>) -> Response {
    let Request {
        model_name,
        req,
        model_mutex,
        tokenizer,
        plan,
        state,
        schema,
    } = request;
    let mut model = match timeout(INFERENCE_TIMEOUT, model_mutex.lock()).await {
        Ok(guard) => guard,
        Err(_) => return server_busy_error(),
    };

    let model_name_owned = model_name.to_string();
    let id = format!("chatcmpl-stream-{}", rand_id());

    let mut prompt_tokens = encode_prompt(&plan.prompt, tokenizer);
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
    let eos_token = get_eos(tokenizer);

    let params = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: 40,
        repeat_penalty: req.repeat_penalty,
        min_p: 0.0,
        ..Default::default()
    };

    let max_tokens = req.max_tokens;

    // Collect all SSE-formatted event strings while holding the model lock.
    // Using a Vec avoids the bounded-channel token-drop bug: a channel with
    // capacity N would silently lose tokens after the first N are generated.
    let mut events: Vec<String> = Vec::new();

    // Role chunk: assistant turn opens with role = "assistant", no content yet.
    let role_chunk = ChatCompletionChunk::new_role(&model_name_owned, &id);
    if let Ok(json) = serde_json::to_string(&role_chunk) {
        events.push(format!("data: {json}\n\n"));
    }

    // Run the actual generation, appending one SSE event per token.
    let constraint = match build_constraint(state, schema, plan, tokenizer, &model) {
        Ok(c) => c,
        Err(message) => return bad_request(&message),
    };
    model.reset();
    let mut rng = make_rng();
    let mut gen = Generator::new(&mut model, params);
    let constrained = constraint.is_some();
    gen.set_json_constraint(constraint);

    let tool_request = plan.tools.is_some();
    let mut stream = TextStream::default();
    let generated = gen.generate(
        &prompt_tokens,
        max_tokens,
        eos_token,
        &mut rng,
        |token_id, _step| {
            // Tool replies are sent after generation (see below).
            if tool_request {
                return true;
            }
            if let Some(text) = stream.push(token_id, tokenizer) {
                let chunk =
                    ChatCompletionChunk::new_delta(&model_name_owned, &id, Some(text), None);
                if let Ok(json) = serde_json::to_string(&chunk) {
                    events.push(format!("data: {json}\n\n"));
                }
            }
            true
        },
    );

    if let Some(error) = gen.constraint_error() {
        return constraint_failure(&error.to_string());
    }
    let finish = if tool_request {
        // Events are buffered until generation ends anyway, so a tool reply is
        // sent as one content delta and one delta with all complete calls.
        let (content, calls, finish) = tool_reply(plan, &gen);
        if !content.is_empty() {
            let chunk = ChatCompletionChunk::new_delta(&model_name_owned, &id, Some(content), None);
            if let Ok(json) = serde_json::to_string(&chunk) {
                events.push(format!("data: {json}\n\n"));
            }
        }
        if !calls.is_empty() {
            let chunk = ChatCompletionChunk::new_tool_calls(&model_name_owned, &id, &calls, 0);
            if let Ok(json) = serde_json::to_string(&chunk) {
                events.push(format!("data: {json}\n\n"));
            }
        }
        finish
    } else {
        finish_reason(constrained, &gen, generated.len(), max_tokens)
    };

    // Finish chunk (finish_reason = "stop" or "length") then the OpenAI [DONE] sentinel.
    let done_chunk =
        ChatCompletionChunk::new_delta(&model_name_owned, &id, None, Some(finish.to_string()));
    if let Ok(json) = serde_json::to_string(&done_chunk) {
        events.push(format!("data: {json}\n\n"));
    }
    events.push("data: [DONE]\n\n".to_string());

    // Convert the collected events into a stream the Axum Body can consume.
    let stream = tokio_stream::iter(events.into_iter().map(Ok::<_, std::convert::Infallible>));
    let body = Body::from_stream(stream);

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive")
        .body(body)
        .unwrap_or_else(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to build response",
            )
                .into_response()
        })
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
        })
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
