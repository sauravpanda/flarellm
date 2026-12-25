use serde::Deserialize;
use std::collections::HashMap;
use thiserror::Error;

/// Tokenizer error types.
#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("failed to load tokenizer: {0}")]
    LoadError(String),
    #[error("encoding error: {0}")]
    EncodeError(String),
    #[error("decoding error: {0}")]
    DecodeError(String),
}

/// The core tokenizer trait for the inference engine.
pub trait Tokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError>;
    fn decode(&self, tokens: &[u32]) -> Result<String, TokenizerError>;
    /// Decode without losing characters split across tokens: feed the bytes of
    /// each token to a [`Utf8Stream`]. The default only has whole characters.
    fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        self.decode(tokens).map(String::into_bytes)
    }
    fn vocab_size(&self) -> usize;
    fn bos_token_id(&self) -> Option<u32>;
    fn eos_token_id(&self) -> Option<u32>;
}

/// Turns the bytes of generated tokens into text. A token can end in the middle
/// of a character (e.g. an emoji), so bytes wait until the character is complete.
#[derive(Debug, Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    /// Add the bytes of one token; returns any newly completed text.
    pub fn push(&mut self, bytes: &[u8]) -> Option<String> {
        self.pending.extend_from_slice(bytes);
        let ready = match std::str::from_utf8(&self.pending) {
            Ok(_) => self.pending.len(),
            // Invalid, not merely incomplete: no later byte can repair it.
            Err(e) if e.error_len().is_some() => self.pending.len(),
            Err(e) => e.valid_up_to(),
        };
        self.take(ready)
    }

    /// What is left when generation ends inside a character.
    pub fn finish(&mut self) -> Option<String> {
        self.take(self.pending.len())
    }

    fn take(&mut self, len: usize) -> Option<String> {
        if len == 0 {
            return None;
        }
        let text = String::from_utf8_lossy(&self.pending[..len]).into_owned();
        self.pending.drain(..len);
        Some(text)
    }
}

// ---------------------------------------------------------------------------
// HuggingFace tokenizer.json deserialization types
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TokenizerJson {
    model: ModelSection,
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    #[serde(default)]
    pre_tokenizer: Option<serde_json::Value>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct ModelSection {
    #[serde(default)]
    vocab: HashMap<String, u32>,
    #[serde(default)]
    merges: Vec<MergeRule>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeRule {
    Text(String),
    Pair([String; 2]),
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

// ---------------------------------------------------------------------------
// BPE tokenizer implementation
// ---------------------------------------------------------------------------

/// Explicit tokenizer.json pipelines are deliberately limited to the independently
/// tested SmolLM2, Qwen3, Qwen3.5, Llama 3 and Granite 4.2 sequences. Missing/null retains the historical whole-chunk BPE.
enum PreTokenizer {
    Legacy,
    Qwen3 {
        split: regex::Regex,
    },
    /// Qwen3.5: Qwen3's pipeline, but combining marks stay with the letters.
    Qwen35 {
        split: regex::Regex,
    },
    /// Llama 3.x: Qwen's split with digits in runs of up to three, no NFC, and
    /// `ignore_merges` (a piece that is a whole token skips the merge loop).
    Llama3 {
        split: regex::Regex,
    },
    DigitsByteLevel {
        numbers: regex::Regex,
        byte_level: regex::Regex,
    },
    /// Granite 4.2: a lone GPT-2 ByteLevel(add_prefix_space=false, use_regex=true).
    ByteLevel {
        byte_level: regex::Regex,
    },
}

/// GPT-2 ByteLevel expression, with its `\s+(?!\S)` lookahead emulated in
/// `PreTokenizer::pieces`. Contractions are intentionally case-sensitive.
const GPT2_BYTE_LEVEL: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+";

const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const QWEN35_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const LLAMA3_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

impl PreTokenizer {
    fn from_json(value: Option<&serde_json::Value>) -> Result<Self, TokenizerError> {
        let Some(value) = value else {
            return Ok(Self::Legacy);
        };
        let is_split = |pattern: &str| {
            value["type"] == "Sequence"
                && value["pretokenizers"].as_array().is_some_and(|p| {
                    p.len() == 2
                        && p[0]["type"] == "Split"
                        && p[0]["pattern"]["Regex"] == pattern
                        && p[0]["behavior"] == "Isolated"
                        && p[0]["invert"] == false
                        && p[1]["type"] == "ByteLevel"
                        && p[1]["add_prefix_space"] == false
                        && p[1]["use_regex"] == false
                })
        };
        if is_split(QWEN_SPLIT) {
            return Self::qwen3();
        }
        if is_split(QWEN35_SPLIT) {
            return Self::qwen35();
        }
        if is_split(LLAMA3_SPLIT) {
            return Self::llama3();
        }
        if value["type"] == "ByteLevel"
            && value["add_prefix_space"] == false
            && value["use_regex"] == true
        {
            return Self::byte_level();
        }
        let supported = value["type"] == "Sequence"
            && value["pretokenizers"].as_array().is_some_and(|parts| {
                parts.len() == 2
                    && parts[0]["type"] == "Digits"
                    && parts[0]["individual_digits"] == true
                    && parts[1]["type"] == "ByteLevel"
                    && parts[1]["add_prefix_space"] == false
                    && parts[1]["use_regex"] == true
            });
        if !supported {
            return Err(TokenizerError::LoadError(
                "unsupported pre_tokenizer: expected ByteLevel(add_prefix_space=false, use_regex=true), optionally preceded by Digits(individual_digits=true), or the Qwen or Llama 3 split sequence".into(),
            ));
        }
        Self::digits_byte_level()
    }

    /// Qwen2/Qwen3 split regex followed by ByteLevel without its own regex.
    fn qwen3() -> Result<Self, TokenizerError> {
        Ok(Self::Qwen3 {
            split: Self::compile_split(QWEN_SPLIT)?,
        })
    }

    /// Qwen3.5 split regex followed by ByteLevel without its own regex.
    fn qwen35() -> Result<Self, TokenizerError> {
        Ok(Self::Qwen35 {
            split: Self::compile_split(QWEN35_SPLIT)?,
        })
    }

    /// Llama 3.x split regex followed by ByteLevel without its own regex.
    fn llama3() -> Result<Self, TokenizerError> {
        Ok(Self::Llama3 {
            split: Self::compile_split(LLAMA3_SPLIT)?,
        })
    }

    fn compile_split(pattern: &str) -> Result<regex::Regex, TokenizerError> {
        // Rust regex has no lookahead. Only the final whitespace alternative
        // needs backtracking; the earlier newline alternative stays intact.
        let pattern = pattern.replace(r"\s+(?!\S)|\s+", r"(?P<space>\s+)");
        regex::Regex::new(&pattern).map_err(|e| TokenizerError::LoadError(e.to_string()))
    }

    /// SmolLM2: Digits(individual_digits) followed by GPT-2 ByteLevel regex.
    fn digits_byte_level() -> Result<Self, TokenizerError> {
        let compile = |pattern| {
            regex::Regex::new(pattern)
                .map_err(|e| TokenizerError::LoadError(format!("pre-tokenizer regex: {e}")))
        };
        Ok(Self::DigitsByteLevel {
            numbers: compile(r"\p{N}")?,
            byte_level: compile(GPT2_BYTE_LEVEL)?,
        })
    }

    /// Granite 4.2: GPT-2 ByteLevel regex over the whole text.
    fn byte_level() -> Result<Self, TokenizerError> {
        let byte_level = regex::Regex::new(GPT2_BYTE_LEVEL)
            .map_err(|e| TokenizerError::LoadError(format!("pre-tokenizer regex: {e}")))?;
        Ok(Self::ByteLevel { byte_level })
    }

    fn pieces<'a>(&self, text: &'a str) -> Vec<&'a str> {
        if let Self::Qwen3 { split } | Self::Qwen35 { split } | Self::Llama3 { split } = self {
            let mut pieces = Vec::new();
            let mut offset = 0;
            while let Some(captures) = split.captures_at(text, offset) {
                let m = captures.get(0).expect("regex match");
                let mut end = m.end();
                if end < text.len() && captures.name("space").is_some() {
                    if let Some((last, _)) = m.as_str().char_indices().next_back() {
                        if last > 0 {
                            end = m.start() + last;
                        }
                    }
                }
                pieces.push(&text[m.start()..end]);
                offset = end;
            }
            return pieces;
        }
        let (byte_level, segments) = match self {
            Self::DigitsByteLevel {
                numbers,
                byte_level,
            } => {
                // Digits isolates EACH Unicode Number (Nd, Nl, No), not only
                // ASCII or decimal digits. ByteLevel then runs separately on
                // each segment.
                let mut segments = Vec::new();
                let mut start = 0;
                for number in numbers.find_iter(text) {
                    if start < number.start() {
                        segments.push(&text[start..number.start()]);
                    }
                    segments.push(number.as_str());
                    start = number.end();
                }
                if start < text.len() {
                    segments.push(&text[start..]);
                }
                (byte_level, segments)
            }
            Self::ByteLevel { byte_level } => (byte_level, vec![text]),
            _ => return vec![text],
        };
        let mut pieces = Vec::new();
        for segment in segments {
            let mut offset = 0;
            while let Some(m) = byte_level.find_at(segment, offset) {
                let mut end = m.end();
                // Emulate \s+(?!\S)|\s+: before non-whitespace the first
                // alternative backtracks one scalar, leaving it for the next
                // match (possibly the optional ASCII space before a word).
                // At segment end all whitespace stays together.
                if end < segment.len() && m.as_str().chars().all(char::is_whitespace) {
                    if let Some((last, _)) = m.as_str().char_indices().next_back() {
                        if last > 0 {
                            end = m.start() + last;
                        }
                    }
                }
                pieces.push(&segment[m.start()..end]);
                offset = end;
            }
        }
        pieces
    }
}

/// llama.cpp token type for control tokens (e.g. `<|im_start|>`).
const GGUF_TOKEN_CONTROL: u32 = 3;
/// llama.cpp token type for user-defined added tokens (e.g. Qwen `<think>`).
const GGUF_TOKEN_USER_DEFINED: u32 = 4;

/// Byte-level BPE vocabulary as embedded in GGUF metadata
/// (`tokenizer.ggml.model == "gpt2"`).
#[derive(Debug, Clone, Copy)]
pub struct GgufBpeVocab<'a> {
    /// `tokenizer.ggml.tokens`, indexed by token ID.
    pub tokens: &'a [String],
    /// `tokenizer.ggml.token_type`; empty when the key is absent.
    pub token_types: &'a [u32],
    /// `tokenizer.ggml.merges`, `"left right"` in priority order.
    pub merges: &'a [String],
    /// `tokenizer.ggml.pre`, selecting the pre-tokenizer.
    pub pre: &'a str,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
}

/// A working byte-level BPE tokenizer that loads from HuggingFace
/// `tokenizer.json` files.
///
/// Supports SmolLM2's Digits(individual_digits=true) -> ByteLevel(false, regex)
/// Qwen3's exact Split -> ByteLevel(false, no regex) with NFC normalization,
/// Llama 3.x's Split (digits in runs of up to three) -> ByteLevel(false, no regex),
/// and Granite 4.2's lone ByteLevel(false, regex) pre-tokenizer. Other explicit pipelines return a load error; missing/null
/// retains legacy whole-chunk byte BPE. Encoding does not insert BOS/EOS or run
/// post-processors. See tests/fixtures/tokenizer/README.md for the tested scope.
#[allow(dead_code)]
pub struct BpeTokenizer {
    /// token string -> token id
    vocab: HashMap<String, u32>,
    /// token id -> token string
    id_to_token: HashMap<u32, String>,
    /// Ordered merge rules. Index = priority (lower = higher priority).
    /// Each entry is (left, right) token strings.
    merges: Vec<(String, String)>,
    /// Fast lookup: (left, right) -> merge priority rank
    merge_ranks: HashMap<(String, String), usize>,
    /// Special tokens by name
    special_tokens: HashMap<String, u32>,
    /// Set of special token strings for fast membership test
    special_token_strings: HashMap<String, u32>,
    /// BOS / EOS
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pre_tokenizer: Box<PreTokenizer>,
    normalize_nfc: bool,
}

impl BpeTokenizer {
    /// Supported decision pipeline and pinned template control IDs. Boundary
    /// labels are additionally verified for every complete decision prompt.
    pub(crate) fn is_qwen3_decision_compatible(&self) -> bool {
        matches!(*self.pre_tokenizer, PreTokenizer::Qwen3 { .. })
            && self.normalize_nfc
            && [
                ("<|im_start|>", 151644),
                ("<|im_end|>", 151645),
                ("<think>", 151667),
                ("</think>", 151668),
            ]
            .iter()
            .all(|(text, id)| self.special_tokens.get(*text) == Some(id))
    }

    /// Decode bytes without losing UTF-8 sequences split across token boundaries.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut output = String::new();

        for &id in tokens {
            match self.id_to_token.get(&id) {
                Some(token_str) => {
                    output.push_str(token_str);
                }
                None => {
                    return Err(TokenizerError::DecodeError(format!(
                        "unknown token id: {}",
                        id
                    )));
                }
            }
        }

        // Decode byte-level BPE: convert unicode chars back to bytes
        let mut bytes = Vec::new();
        for c in output.chars() {
            if let Some(b) = unicode_to_byte(c) {
                bytes.push(b);
            } else {
                // Non-BPE character, encode as UTF-8
                let mut buf = [0u8; 4];
                let s = c.encode_utf8(&mut buf);
                bytes.extend_from_slice(s.as_bytes());
            }
        }

        Ok(bytes)
    }

    /// Bytes of every token id below `len`, for constrained decoding
    /// ([`crate::json_constraint::TokenBytes`]). Special tokens and ids the
    /// tokenizer does not know map to `None`.
    pub fn token_bytes_table(&self, len: usize) -> Vec<Option<Vec<u8>>> {
        let special: std::collections::HashSet<u32> =
            self.special_tokens.values().copied().collect();
        (0..len as u32)
            .map(|id| {
                if special.contains(&id) {
                    return None;
                }
                self.id_to_token.get(&id).map(|t| byte_level_bytes(t))
            })
            .collect()
    }

    /// Load a BPE tokenizer from the contents of a HuggingFace `tokenizer.json`.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        let tj: TokenizerJson =
            serde_json::from_str(json).map_err(|e| TokenizerError::LoadError(e.to_string()))?;

        let pre_tokenizer = PreTokenizer::from_json(tj.pre_tokenizer.as_ref())?;
        let normalize_nfc = match tj.normalizer.as_ref() {
            None => false,
            Some(value) if value["type"] == "NFC" => true,
            Some(_) => {
                return Err(TokenizerError::LoadError(
                    "unsupported tokenizer normalizer".into(),
                ))
            }
        };
        let vocab = tj.model.vocab;

        // Build reverse map
        let mut id_to_token: HashMap<u32, String> = HashMap::with_capacity(vocab.len());
        for (token, &id) in &vocab {
            id_to_token.insert(id, token.clone());
        }

        // Parse merge rules
        let mut merges: Vec<(String, String)> = Vec::with_capacity(tj.model.merges.len());
        let mut merge_ranks: HashMap<(String, String), usize> =
            HashMap::with_capacity(tj.model.merges.len());

        for (rank, rule) in tj.model.merges.iter().enumerate() {
            let pair = match rule {
                MergeRule::Text(text) => text
                    .split_once(' ')
                    .map(|(a, b)| (a.to_owned(), b.to_owned())),
                MergeRule::Pair([a, b]) => Some((a.clone(), b.clone())),
            };
            if let Some(pair) = pair {
                merge_ranks.insert(pair.clone(), rank);
                merges.push(pair);
            }
        }

        // Process added tokens (special tokens)
        let mut special_tokens: HashMap<String, u32> = HashMap::new();
        let mut special_token_strings: HashMap<String, u32> = HashMap::new();
        let mut bos_id: Option<u32> = None;
        let mut eos_id: Option<u32> = None;

        for at in &tj.added_tokens {
            // Add to id_to_token so decoding works
            id_to_token.insert(at.id, at.content.clone());

            // Qwen3, Qwen3.5, Llama 3 and Granite match every added token whole, as the HF
            // tokenizer does (e.g. Granite's non-special `<think>`).
            if at.special
                || matches!(
                    pre_tokenizer,
                    PreTokenizer::Qwen3 { .. }
                        | PreTokenizer::Qwen35 { .. }
                        | PreTokenizer::Llama3 { .. }
                        | PreTokenizer::ByteLevel { .. }
                )
            {
                special_tokens.insert(at.content.clone(), at.id);
                special_token_strings.insert(at.content.clone(), at.id);
            }

            let lower = at.content.to_lowercase();
            if lower.contains("bos") || lower == "<s>" {
                bos_id = Some(at.id);
            }
            if lower.contains("eos") || lower == "</s>" || lower == "<|endoftext|>" {
                eos_id = Some(at.id);
            }
        }

        if matches!(
            pre_tokenizer,
            PreTokenizer::Qwen3 { .. } | PreTokenizer::Qwen35 { .. }
        ) {
            eos_id = special_tokens.get("<|im_end|>").copied();
        } else if matches!(pre_tokenizer, PreTokenizer::Llama3 { .. }) {
            // Base and instruct models share this file, which does not say which
            // one it belongs to; take the instruct end-of-turn token. GGUF
            // metadata and config.json EOS lists remain authoritative.
            // LFM3 has the same pipeline with its own control tokens.
            let first = |names: [&str; 2]| names.iter().find_map(|n| special_tokens.get(*n));
            bos_id = first(["<|begin_of_text|>", "<|startoftext|>"]).copied();
            eos_id = first(["<|eot_id|>", "<|im_end|>"]).copied();
        } else if matches!(pre_tokenizer, PreTokenizer::ByteLevel { .. }) {
            // Granite's chat end-of-turn token; `</s>` is not its EOS.
            if let Some(&id) = special_tokens.get("<|im_end|>") {
                eos_id = Some(id);
            }
        }
        Ok(Self {
            vocab,
            id_to_token,
            merges,
            merge_ranks,
            special_tokens,
            special_token_strings,
            bos_id,
            eos_id,
            pre_tokenizer: Box::new(pre_tokenizer),
            normalize_nfc,
        })
    }

    /// Build a byte-level BPE tokenizer from the vocabulary embedded in a GGUF
    /// file whose `tokenizer.ggml.model` is `"gpt2"`.
    ///
    /// Supported `tokenizer.ggml.pre` values are those with reference-tested
    /// pipelines: `"smollm"` (SmolLM/SmolLM2), `"qwen2"` (Qwen2/2.5/3, with
    /// NFC normalization as in their HF tokenizers), `"qwen35"` (Qwen3.5, likewise),
    /// `"llama-bpe"` (Llama 3.x) and `"lfm2"` (LFM3, the same pipeline). Anything else is a load
    /// error rather than silently mis-tokenizing. Tokens typed control (3) or
    /// user-defined (4) are matched whole and never split by BPE.
    pub fn from_gguf_vocab(vocab: GgufBpeVocab<'_>) -> Result<Self, TokenizerError> {
        let (pre_tokenizer, normalize_nfc) = match vocab.pre {
            "smollm" => (PreTokenizer::digits_byte_level()?, false),
            "qwen2" => (PreTokenizer::qwen3()?, true),
            "qwen35" => (PreTokenizer::qwen35()?, true),
            // Liquid's files say "lfm2" for LFM3 too; llama.cpp maps it to Llama 3.
            "llama-bpe" | "lfm2" => (PreTokenizer::llama3()?, false),
            other => {
                return Err(TokenizerError::LoadError(format!(
                    "unsupported GGUF byte-level BPE pre-tokenizer {other:?} (supported: \"smollm\", \"qwen2\", \"qwen35\", \"llama-bpe\", \"lfm2\"); pass a tokenizer.json instead"
                )))
            }
        };
        if !vocab.token_types.is_empty() && vocab.token_types.len() != vocab.tokens.len() {
            return Err(TokenizerError::LoadError(format!(
                "GGUF token_type length {} does not match token count {}",
                vocab.token_types.len(),
                vocab.tokens.len()
            )));
        }
        let id_of = |id: Option<u32>, what: &str| match id {
            Some(id) if id as usize >= vocab.tokens.len() => Err(TokenizerError::LoadError(
                format!("GGUF {what} token id {id} out of range"),
            )),
            other => Ok(other),
        };
        let bos_id = id_of(vocab.bos_id, "BOS")?;
        let eos_id = id_of(vocab.eos_id, "EOS")?;

        let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(vocab.tokens.len());
        let mut id_to_token: HashMap<u32, String> = HashMap::with_capacity(vocab.tokens.len());
        let mut special_tokens: HashMap<String, u32> = HashMap::new();
        for (id, token) in vocab.tokens.iter().enumerate() {
            let id = u32::try_from(id)
                .map_err(|_| TokenizerError::LoadError("GGUF vocabulary too large".into()))?;
            id_to_token.insert(id, token.clone());
            // GGUF vocabularies may repeat strings (e.g. padding); first wins.
            token_to_id.entry(token.clone()).or_insert(id);
            let ty = vocab.token_types.get(id as usize).copied().unwrap_or(1);
            if (ty == GGUF_TOKEN_CONTROL || ty == GGUF_TOKEN_USER_DEFINED) && !token.is_empty() {
                special_tokens.entry(token.clone()).or_insert(id);
            }
        }

        let mut merges = Vec::with_capacity(vocab.merges.len());
        let mut merge_ranks = HashMap::with_capacity(vocab.merges.len());
        for (rank, rule) in vocab.merges.iter().enumerate() {
            let Some((a, b)) = rule.split_once(' ') else {
                return Err(TokenizerError::LoadError(format!(
                    "malformed GGUF merge rule {rank}: {rule:?}"
                )));
            };
            let pair = (a.to_owned(), b.to_owned());
            merge_ranks.entry(pair.clone()).or_insert(rank);
            merges.push(pair);
        }

        Ok(Self {
            vocab: token_to_id,
            id_to_token,
            merges,
            merge_ranks,
            special_token_strings: special_tokens.clone(),
            special_tokens,
            bos_id,
            eos_id,
            pre_tokenizer: Box::new(pre_tokenizer),
            normalize_nfc,
        })
    }

    /// Convenience: load from a file path.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_file(path: &str) -> Result<Self, TokenizerError> {
        let json = std::fs::read_to_string(path)
            .map_err(|e| TokenizerError::LoadError(format!("{}: {}", path, e)))?;
        Self::from_json(&json)
    }

    /// Simple constructor for testing: provide vocab, merges, and optional
    /// BOS/EOS directly.
    pub fn new(_vocab_size: usize, bos_id: Option<u32>, eos_id: Option<u32>) -> Self {
        Self {
            vocab: HashMap::new(),
            id_to_token: HashMap::new(),
            merges: Vec::new(),
            merge_ranks: HashMap::new(),
            special_tokens: HashMap::new(),
            special_token_strings: HashMap::new(),
            bos_id,
            eos_id,
            pre_tokenizer: Box::new(PreTokenizer::Legacy),
            normalize_nfc: false,
        }
    }

    // -- internal helpers --

    /// Split text into initial BPE tokens using the GPT-2 byte-to-unicode mapping.
    /// Each byte of the UTF-8 input is mapped to a unicode character that the
    /// BPE vocabulary uses. For example, space (0x20) maps to 'Ġ' (U+0120).
    fn text_to_initial_tokens(&self, text: &str) -> Vec<String> {
        text.as_bytes()
            .iter()
            .map(|&b| {
                let c = byte_to_unicode(b);
                c.to_string()
            })
            .collect()
    }

    /// Run the BPE merge algorithm on a sequence of token strings.
    fn bpe_merge(&self, tokens: &[String]) -> Vec<String> {
        let mut symbols: Vec<String> = tokens.to_vec();

        loop {
            if symbols.len() < 2 {
                break;
            }

            // Find the pair with the lowest rank (highest priority)
            let mut best_rank: Option<usize> = None;
            let mut best_idx: usize = 0;

            for i in 0..symbols.len() - 1 {
                let pair = (symbols[i].clone(), symbols[i + 1].clone());
                if let Some(&rank) = self.merge_ranks.get(&pair) {
                    if best_rank.is_none() || rank < best_rank.unwrap() {
                        best_rank = Some(rank);
                        best_idx = i;
                    }
                }
            }

            match best_rank {
                Some(_) => {
                    // Merge the best pair
                    let merged = format!("{}{}", symbols[best_idx], symbols[best_idx + 1]);
                    symbols[best_idx] = merged;
                    symbols.remove(best_idx + 1);
                }
                None => break, // No more merges possible
            }
        }

        symbols
    }

    /// Split input text, respecting special tokens. Returns a list of
    /// (chunk, is_special) pairs.
    fn split_with_special_tokens<'a>(&self, text: &'a str) -> Vec<(&'a str, bool)> {
        if self.special_token_strings.is_empty() {
            return vec![(text, false)];
        }

        let mut result: Vec<(&'a str, bool)> = Vec::new();
        let mut remaining = text;

        while !remaining.is_empty() {
            // Find the earliest occurring special token
            let mut earliest_pos: Option<usize> = None;
            let mut earliest_token: Option<&str> = None;

            for st in self.special_token_strings.keys() {
                if let Some(pos) = remaining.find(st.as_str()) {
                    if earliest_pos.is_none() || pos < earliest_pos.unwrap() {
                        earliest_pos = Some(pos);
                        earliest_token = Some(st.as_str());
                    }
                }
            }

            match (earliest_pos, earliest_token) {
                (Some(pos), Some(token)) => {
                    if pos > 0 {
                        result.push((&remaining[..pos], false));
                    }
                    let end = pos + token.len();
                    result.push((&remaining[pos..end], true));
                    remaining = &remaining[end..];
                }
                _ => {
                    result.push((remaining, false));
                    break;
                }
            }
        }

        result
    }
}

impl Tokenizer for BpeTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }

        let mut output_ids: Vec<u32> = Vec::new();

        let chunks = self.split_with_special_tokens(text);

        for (chunk, is_special) in chunks {
            if is_special {
                // Look up the special token directly
                if let Some(&id) = self.special_token_strings.get(chunk) {
                    output_ids.push(id);
                } else {
                    return Err(TokenizerError::EncodeError(format!(
                        "special token not in vocab: {}",
                        chunk
                    )));
                }
                continue;
            }

            use unicode_normalization::UnicodeNormalization;
            let normalized;
            let chunk = if self.normalize_nfc {
                normalized = chunk.nfc().collect::<String>();
                &normalized
            } else {
                chunk
            };
            for piece in self.pre_tokenizer.pieces(chunk) {
                // BPE must never cross a pre-tokenizer boundary.
                let initial = self.text_to_initial_tokens(piece);

                if matches!(*self.pre_tokenizer, PreTokenizer::Llama3 { .. }) {
                    if let Some(&id) = self.vocab.get(&initial.concat()) {
                        output_ids.push(id);
                        continue;
                    }
                }

                // Apply BPE merges
                let merged = self.bpe_merge(&initial);

                // Map each merged token to its vocab id
                for token_str in &merged {
                    match self.vocab.get(token_str) {
                        Some(&id) => output_ids.push(id),
                        None => {
                            // Fallback: try encoding each byte of the token individually.
                            // This handles unknown characters by splitting to byte-level tokens.
                            let mut found_all = true;
                            let mut byte_ids = Vec::new();
                            for ch in token_str.chars() {
                                let cs = ch.to_string();
                                if let Some(&id) = self.vocab.get(&cs) {
                                    byte_ids.push(id);
                                } else {
                                    found_all = false;
                                    break;
                                }
                            }
                            if found_all {
                                output_ids.extend(byte_ids);
                            } else {
                                return Err(TokenizerError::EncodeError(format!(
                                    "token not in vocab: {:?}",
                                    token_str
                                )));
                            }
                        }
                    }
                }
            }
        }
        Ok(output_ids)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, TokenizerError> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(tokens)?).into_owned())
    }

    fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        Self::decode_bytes(self, tokens)
    }

    fn vocab_size(&self) -> usize {
        if self.vocab.is_empty() {
            // Fallback for the simple constructor
            0
        } else {
            self.vocab.len()
        }
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos_id
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos_id
    }
}

// ---------------------------------------------------------------------------
// GPT-2 byte-level BPE unicode mapping
// ---------------------------------------------------------------------------

/// Map a byte to its GPT-2 byte-level BPE unicode character.
/// The GPT-2 tokenizer maps bytes 0-255 to unicode characters to avoid
/// control characters in the vocabulary. Printable ASCII characters (33-126)
/// and some Latin-1 characters (161-172, 174-255) map to themselves.
/// All other bytes are mapped to a range starting at U+0100.
fn byte_to_unicode(b: u8) -> char {
    match b {
        // Printable ASCII: ! through ~
        33..=126 => b as char,
        // Latin-1 supplement ranges that map to themselves
        161..=172 | 174..=255 => b as char,
        // Everything else gets shifted to U+0100+
        _ => {
            // The offset for non-printable bytes
            static REMAP: std::sync::LazyLock<[char; 256]> = std::sync::LazyLock::new(|| {
                let mut table = ['\0'; 256];
                let mut n = 0u32;
                for i in 0..256u32 {
                    let b = i as u8;
                    if matches!(b, 33..=126 | 161..=172 | 174..=255) {
                        table[i as usize] = char::from(b);
                    } else {
                        table[i as usize] = char::from_u32(256 + n).unwrap_or('\u{FFFD}');
                        n += 1;
                    }
                }
                table
            });
            REMAP[b as usize]
        }
    }
}

/// Bytes of a GPT-2 byte-level BPE token string. Characters outside the
/// byte mapping are kept as UTF-8, as in [`BpeTokenizer::decode_bytes`].
pub fn byte_level_bytes(token: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(token.len());
    for c in token.chars() {
        match unicode_to_byte(c) {
            Some(b) => bytes.push(b),
            None => {
                let mut buf = [0u8; 4];
                bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    bytes
}

/// Bytes of a SentencePiece token string: `<0xNN>` byte tokens become that
/// byte and `\u{2581}` becomes a space.
pub fn sentencepiece_bytes(token: &str) -> Vec<u8> {
    if token.len() == 6 && token.starts_with("<0x") && token.ends_with('>') {
        if let Ok(b) = u8::from_str_radix(&token[3..5], 16) {
            return vec![b];
        }
    }
    token.replace('\u{2581}', " ").into_bytes()
}

/// Token bytes for constrained decoding from a GGUF-style token list.
/// `skip[id]` marks control/unknown/unused tokens (mapped to `None`).
/// `byte_level` selects GPT-2 byte-level decoding, otherwise SentencePiece.
pub fn token_bytes_from_strings(
    tokens: &[String],
    skip: &[bool],
    byte_level: bool,
    len: usize,
) -> Vec<Option<Vec<u8>>> {
    (0..len)
        .map(|id| {
            let text = tokens.get(id)?;
            if skip.get(id).copied().unwrap_or(false) {
                return None;
            }
            Some(if byte_level {
                byte_level_bytes(text)
            } else {
                sentencepiece_bytes(text)
            })
        })
        .collect()
}

/// Reverse mapping: GPT-2 unicode char back to byte.
fn unicode_to_byte(c: char) -> Option<u8> {
    let code = c as u32;

    // Direct ASCII/Latin-1 range
    if matches!(code, 33..=126 | 161..=172 | 174..=255) {
        return Some(code as u8);
    }

    // Remapped bytes start at U+0100
    if code >= 256 {
        // Build the reverse lookup
        static REVERSE: std::sync::LazyLock<HashMap<char, u8>> = std::sync::LazyLock::new(|| {
            let mut map = HashMap::new();
            let mut n = 0u32;
            for i in 0..256u32 {
                let b = i as u8;
                if !matches!(b, 33..=126 | 161..=172 | 174..=255) {
                    if let Some(ch) = char::from_u32(256 + n) {
                        map.insert(ch, b);
                    }
                    n += 1;
                }
            }
            map
        });
        return REVERSE.get(&c).copied();
    }

    None
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_stream_waits_for_whole_characters() {
        let mut stream = Utf8Stream::default();
        let mut push = |bytes: &[u8]| stream.push(bytes);
        assert_eq!(push(b"a\xF0\x9F").as_deref(), Some("a"));
        assert_eq!(push(b"\x98"), None);
        assert_eq!(push(b"\x80b\xC3").as_deref(), Some("\u{1F600}b"));
        // An ASCII byte cannot continue the character: show what is there.
        assert_eq!(push(b"c").as_deref(), Some("\u{FFFD}c"));
        assert_eq!(push(b"\xE2\x82"), None);
        assert_eq!(stream.finish().as_deref(), Some("\u{FFFD}"));
        assert_eq!(stream.finish(), None);
    }

    /// Build a minimal tokenizer.json string for testing.
    fn make_test_tokenizer_json() -> String {
        // A tiny vocab: individual chars + some merges
        // We'll tokenize simple ASCII text.
        r#"{
            "model": {
                "vocab": {
                    "h": 0,
                    "e": 1,
                    "l": 2,
                    "o": 3,
                    "w": 4,
                    "r": 5,
                    "d": 6,
                    " ": 7,
                    "he": 8,
                    "ll": 9,
                    "lo": 10,
                    "hel": 11,
                    "hello": 12
                },
                "merges": [
                    "h e",
                    "he l",
                    "l o",
                    "hel lo",
                    "l l"
                ]
            },
            "added_tokens": [
                {"id": 100, "content": "<s>", "special": true},
                {"id": 101, "content": "</s>", "special": true},
                {"id": 102, "content": "<pad>", "special": true}
            ]
        }"#
        .to_string()
    }

    #[test]
    fn granite_byte_level_pipeline() {
        let pre = PreTokenizer::from_json(Some(&serde_json::json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true
        })))
        .unwrap();
        assert!(matches!(pre, PreTokenizer::ByteLevel { .. }));
        // GPT-2 regex: digits stay grouped (no Digits splitter), contractions
        // are case-sensitive and `\s+(?!\S)` leaves one space for the word.
        assert_eq!(
            pre.pieces("It's 2026  ok\n\n"),
            vec!["It", "'s", " 2026", " ", " ok", "\n\n"]
        );
        assert_eq!(pre.pieces("We'LL"), vec!["We", "'", "LL"]);
        // Other ByteLevel settings remain unsupported.
        assert!(PreTokenizer::from_json(Some(&serde_json::json!({
            "type": "ByteLevel", "add_prefix_space": true, "use_regex": true
        })))
        .is_err());

        let json = r#"{
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "model": {"vocab": {"a": 0, "b": 1, "\u0120": 2}, "merges": []},
            "added_tokens": [
                {"id": 10, "content": "<|im_end|>", "special": true},
                {"id": 11, "content": "<think>", "special": false},
                {"id": 12, "content": "</s>", "special": true}
            ]
        }"#;
        let tok = BpeTokenizer::from_json(json).unwrap();
        assert_eq!(tok.eos_token_id(), Some(10));
        assert_eq!(
            tok.encode("a<think>b<|im_end|>").unwrap(),
            vec![0, 11, 1, 10]
        );
    }

    #[test]
    fn test_load_vocab_from_json() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        assert_eq!(tok.vocab.len(), 13);
        assert_eq!(tok.vocab["h"], 0);
        assert_eq!(tok.vocab["hello"], 12);
        assert_eq!(tok.id_to_token[&12], "hello");
    }

    #[test]
    fn test_merges_loaded() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        assert_eq!(tok.merges.len(), 5);
        assert_eq!(
            tok.merge_ranks
                .get(&("h".to_string(), "e".to_string()))
                .copied(),
            Some(0)
        );
        assert_eq!(
            tok.merge_ranks
                .get(&("hel".to_string(), "lo".to_string()))
                .copied(),
            Some(3)
        );
    }

    #[test]
    fn test_special_tokens() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        assert_eq!(tok.bos_token_id(), Some(100));
        assert_eq!(tok.eos_token_id(), Some(101));
        assert_eq!(tok.special_tokens.get("<pad>"), Some(&102));
    }

    #[test]
    fn test_encode_hello() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        // "hello" -> h,e,l,l,o -> he,l,l,o -> hel,l,o -> hel,lo -> hello
        let ids = tok.encode("hello").expect("should encode");
        assert_eq!(ids, vec![12]); // "hello" = 12
    }

    #[test]
    fn test_encode_with_unmergeable() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        // "held" -> h,e,l,d -> he,l,d -> no more merges for (he,l) wait yes -> hel,d
        let ids = tok.encode("held").expect("should encode");
        // hel=11, d=6
        assert_eq!(ids, vec![11, 6]);
    }

    #[test]
    fn test_decode_roundtrip() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        let text = "hello";
        let ids = tok.encode(text).expect("should encode");
        let decoded = tok.decode(&ids).expect("should decode");
        assert_eq!(decoded, text);
    }

    #[test]
    fn test_decode_multiple_tokens() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        // Decode hel + d directly
        let decoded = tok.decode(&[11, 6]).expect("should decode");
        assert_eq!(decoded, "held");
    }

    #[test]
    fn test_encode_special_token() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        let ids = tok.encode("<s>hello</s>").expect("should encode");
        // <s>=100, hello=12, </s>=101
        assert_eq!(ids, vec![100, 12, 101]);
    }

    #[test]
    fn test_encode_empty() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        let ids = tok.encode("").expect("should encode");
        assert!(ids.is_empty());
    }

    #[test]
    fn test_decode_unknown_id() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        let result = tok.decode(&[9999]);
        assert!(result.is_err());
    }

    #[test]
    fn test_vocab_size() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        assert_eq!(tok.vocab_size(), 13);
    }

    #[test]
    fn test_gpt2_space_decoding() {
        // Test that the Ġ character is decoded as a space
        let json = r#"{
            "model": {
                "vocab": {
                    "Ġhello": 0,
                    "Ġworld": 1
                },
                "merges": []
            },
            "added_tokens": []
        }"#;

        let tok = BpeTokenizer::from_json(json).expect("should load");
        let decoded = tok.decode(&[0, 1]).expect("should decode");
        assert_eq!(decoded, " hello world");
    }

    #[test]
    fn test_invalid_json() {
        let result = BpeTokenizer::from_json("not json");
        assert!(result.is_err());
        match result {
            Err(TokenizerError::LoadError(_)) => {} // expected
            _ => panic!("expected LoadError"),
        }
    }

    #[test]
    fn test_decode_special_tokens() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");

        // Special tokens should decode to their string content
        let decoded = tok.decode(&[100]).expect("should decode");
        assert_eq!(decoded, "<s>");
    }

    #[test]
    fn test_decode_empty_slice() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");
        let decoded = tok.decode(&[]).expect("empty decode should succeed");
        assert_eq!(decoded, "");
    }

    #[test]
    fn test_decode_consecutive_special_tokens() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");
        // BOS + EOS back-to-back should produce no extra whitespace
        let decoded = tok
            .decode(&[100, 101])
            .expect("should decode consecutive specials");
        assert_eq!(decoded, "<s></s>");
    }

    #[test]
    fn test_new_constructor_stores_bos_eos() {
        let tok = BpeTokenizer::new(0, Some(3), Some(7));
        assert_eq!(tok.bos_token_id(), Some(3));
        assert_eq!(tok.eos_token_id(), Some(7));
    }

    #[test]
    fn test_new_constructor_vocab_size_zero() {
        // new() leaves vocab empty, so vocab_size() returns 0
        let tok = BpeTokenizer::new(100, None, None);
        assert_eq!(tok.vocab_size(), 0);
    }

    #[test]
    fn test_eos_none_when_no_eos_in_added_tokens() {
        let json = r#"{
            "model": { "vocab": { "h": 0 }, "merges": [] },
            "added_tokens": [
                {"id": 1, "content": "<pad>", "special": true}
            ]
        }"#;
        let tok = BpeTokenizer::from_json(json).expect("should load");
        assert_eq!(tok.eos_token_id(), None);
        assert_eq!(tok.bos_token_id(), None);
    }

    #[test]
    fn test_encode_error_on_unknown_char() {
        let json = make_test_tokenizer_json();
        let tok = BpeTokenizer::from_json(&json).expect("should load");
        // 'z' maps to 'z' in GPT-2 byte encoding, but 'z' is not in the test vocab
        let result = tok.encode("z");
        assert!(result.is_err());
        match result {
            Err(TokenizerError::EncodeError(_)) => {}
            _ => panic!("expected EncodeError for unknown char"),
        }
    }
}

#[cfg(test)]
mod streaming_byte_tests {
    use super::*;
    #[test]
    fn bytes_preserve_unicode_split_across_tokens() {
        let tokenizer =
            BpeTokenizer::from_json(r#"{"model":{"vocab":{"â":0,"Ĥ":1,"¬":2},"merges":[]}}"#)
                .expect("fixture");
        let mut bytes = Vec::new();
        for id in 0..3 {
            bytes.extend(tokenizer.decode_bytes(&[id]).expect("known token"));
        }
        assert_eq!(bytes, "€".as_bytes());
        assert_eq!(tokenizer.decode(&[0, 1, 2]).expect("known tokens"), "€");
        assert!(tokenizer.decode_bytes(&[9]).is_err());
    }
}
