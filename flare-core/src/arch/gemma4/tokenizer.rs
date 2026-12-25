//! Gemma 4's BPE tokenizer: spaces become `▁`, merges run over the whole text
//! without word splitting, and characters outside the vocabulary fall back to
//! `<0xNN>` byte tokens.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use serde::Deserialize;

use crate::tokenizer::{Tokenizer, TokenizerError};

/// `<eos>`, `<turn|>` and `<|tool_response>`: the end tokens of the official
/// `generation_config.json`.
pub const GEMMA4_END_TOKENS: [u32; 3] = [1, 106, 50];

const SPACE: &str = "\u{2581}";
/// llama.cpp token types matched whole in the input text.
const CONTROL: u32 = 3;
const USER_DEFINED: u32 = 4;

/// Vocabulary embedded in a GGUF whose `tokenizer.ggml.model` is `gemma4`.
#[derive(Debug, Clone, Copy)]
pub struct Gemma4Vocab<'a> {
    /// `tokenizer.ggml.tokens`, indexed by token ID.
    pub tokens: &'a [String],
    /// `tokenizer.ggml.token_type`, one per token.
    pub token_types: &'a [u32],
    /// `tokenizer.ggml.merges`, `"left right"` in priority order.
    pub merges: &'a [String],
}

/// Encoding does not add `<bos>`; the chat template writes it as text.
pub struct Gemma4Tokenizer {
    vocab: HashMap<String, u32>,
    tokens: Vec<String>,
    /// Pair of token IDs to merge rank and merged ID.
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Tokens matched whole before BPE, longest first.
    special: Vec<(String, u32)>,
    /// `<0x00>` to `<0xFF>`.
    bytes: Vec<u32>,
    bos: Option<u32>,
    eos: Option<u32>,
}

#[derive(Deserialize)]
struct Json {
    normalizer: serde_json::Value,
    #[serde(default)]
    added_tokens: Vec<JsonAdded>,
    model: JsonModel,
}

#[derive(Deserialize)]
struct JsonAdded {
    id: u32,
    content: String,
}

#[derive(Deserialize)]
struct JsonModel {
    #[serde(rename = "type")]
    kind: String,
    byte_fallback: bool,
    vocab: HashMap<String, u32>,
    merges: Vec<(String, String)>,
}

fn load_error(message: impl Into<String>) -> TokenizerError {
    TokenizerError::LoadError(message.into())
}

impl Gemma4Tokenizer {
    /// Load the official `tokenizer.json`.
    pub fn from_json(json: &str) -> Result<Self, TokenizerError> {
        let json: Json = serde_json::from_str(json).map_err(|e| load_error(e.to_string()))?;
        if json.normalizer["type"] != "Replace"
            || json.normalizer["pattern"]["String"] != " "
            || json.normalizer["content"] != SPACE
            || json.model.kind != "BPE"
            || !json.model.byte_fallback
        {
            return Err(load_error("not a Gemma 4 tokenizer.json"));
        }
        let mut tokens = vec![String::new(); json.model.vocab.len()];
        for (token, &id) in &json.model.vocab {
            *tokens
                .get_mut(id as usize)
                .ok_or_else(|| load_error(format!("token id {id} out of range")))? = token.clone();
        }
        let mut special = Vec::with_capacity(json.added_tokens.len());
        for added in json.added_tokens {
            if tokens.get(added.id as usize) != Some(&added.content) {
                return Err(load_error(format!(
                    "added token {:?} is not vocabulary entry {}",
                    added.content, added.id
                )));
            }
            special.push((added.content, added.id));
        }
        let merges = json
            .model
            .merges
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()));
        Self::build(tokens, special, merges)
    }

    /// [`Self::from_json`] for a file.
    pub fn from_file(path: &str) -> Result<Self, TokenizerError> {
        let json = std::fs::read_to_string(path).map_err(|e| load_error(e.to_string()))?;
        Self::from_json(&json)
    }

    /// Build from the vocabulary embedded in a GGUF file.
    pub fn from_gguf_vocab(vocab: Gemma4Vocab<'_>) -> Result<Self, TokenizerError> {
        if vocab.token_types.len() != vocab.tokens.len() {
            return Err(load_error(format!(
                "GGUF token_type length {} does not match token count {}",
                vocab.token_types.len(),
                vocab.tokens.len()
            )));
        }
        let special = vocab
            .tokens
            .iter()
            .zip(vocab.token_types)
            .enumerate()
            // Some files type `<eos>` as a normal token.
            .filter(|(_, (token, &ty))| ty == CONTROL || ty == USER_DEFINED || *token == "<eos>")
            .map(|(id, (token, _))| (token.clone(), id as u32))
            .collect();
        let merges = vocab
            .merges
            .iter()
            .map(|rule| rule.split_once(' ').unwrap_or((rule, "")));
        Self::build(vocab.tokens.to_vec(), special, merges)
    }

    fn build<'a>(
        tokens: Vec<String>,
        mut special: Vec<(String, u32)>,
        merges: impl Iterator<Item = (&'a str, &'a str)>,
    ) -> Result<Self, TokenizerError> {
        u32::try_from(tokens.len()).map_err(|_| load_error("vocabulary too large"))?;
        let mut vocab = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            vocab.entry(token.clone()).or_insert(id as u32);
        }
        let mut ranks = HashMap::with_capacity(merges.size_hint().0);
        let mut merged = String::new();
        for (rank, (a, b)) in merges.enumerate() {
            merged.clear();
            merged.push_str(a);
            merged.push_str(b);
            match (vocab.get(a), vocab.get(b), vocab.get(&merged)) {
                (Some(&a), Some(&b), Some(&id)) => {
                    ranks.entry((a, b)).or_insert((rank as u32, id));
                }
                _ => {
                    return Err(load_error(format!(
                        "merge rule {rank} ({a:?}, {b:?}) uses tokens outside the vocabulary"
                    )))
                }
            }
        }
        let bytes = (0..=255u8)
            .map(|b| vocab.get(&format!("<0x{b:02X}>")).copied())
            .collect::<Option<Vec<u32>>>()
            .ok_or_else(|| load_error("vocabulary lacks <0xNN> byte tokens"))?;
        special.retain(|(token, _)| !token.is_empty());
        special.sort_by_key(|(token, _)| Reverse(token.len()));
        Ok(Self {
            bos: vocab.get("<bos>").copied(),
            eos: vocab.get("<eos>").copied(),
            vocab,
            tokens,
            merges: ranks,
            special,
            bytes,
        })
    }

    /// Decode bytes without losing UTF-8 sequences split across tokens.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut out = Vec::new();
        for &id in tokens {
            let token = self
                .tokens
                .get(id as usize)
                .ok_or_else(|| TokenizerError::DecodeError(format!("unknown token id: {id}")))?;
            match self.bytes.iter().position(|&b| b == id) {
                Some(byte) => out.push(byte as u8),
                None => out.extend_from_slice(token.replace(SPACE, " ").as_bytes()),
            }
        }
        Ok(out)
    }

    /// The id of a token given by its exact text.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Bytes of every token id below `len`, for constrained decoding
    /// ([`crate::json_constraint::TokenBytes`]). Tokens matched whole, such as
    /// `<turn|>`, and unknown ids map to `None`.
    pub fn token_bytes_table(&self, len: usize) -> Vec<Option<Vec<u8>>> {
        let mut table: Vec<_> = (0..len as u32)
            .map(|id| self.decode_bytes(&[id]).ok())
            .collect();
        for &(_, id) in &self.special {
            if let Some(entry) = table.get_mut(id as usize) {
                *entry = None;
            }
        }
        table
    }

    fn encode_text(&self, text: &str, out: &mut Vec<u32>) {
        const NONE: usize = usize::MAX;
        struct Symbol {
            id: u32,
            prev: usize,
            next: usize,
            live: bool,
        }
        let mut ids = Vec::with_capacity(text.len());
        let mut buffer = [0u8; 4];
        for c in text.chars() {
            let c = if c == ' ' { '\u{2581}' } else { c };
            let c: &str = c.encode_utf8(&mut buffer);
            match self.vocab.get(c) {
                Some(&id) => ids.push(id),
                None => ids.extend(c.bytes().map(|b| self.bytes[b as usize])),
            }
        }
        let count = ids.len();
        let mut symbols: Vec<Symbol> = ids
            .into_iter()
            .enumerate()
            .map(|(i, id)| Symbol {
                id,
                prev: i.checked_sub(1).unwrap_or(NONE),
                next: if i + 1 == count { NONE } else { i + 1 },
                live: true,
            })
            .collect();
        // Lowest rank first, then leftmost. Entries are checked when popped,
        // because an earlier merge may have replaced either side.
        let mut queue = BinaryHeap::new();
        let push = |queue: &mut BinaryHeap<_>, symbols: &[Symbol], left: usize| {
            let Some(right) = symbols.get(left).map(|s| s.next).filter(|&n| n != NONE) else {
                return;
            };
            let pair = (symbols[left].id, symbols[right].id);
            if let Some(&(rank, merged)) = self.merges.get(&pair) {
                queue.push(Reverse((rank, left, pair, merged)));
            }
        };
        for left in 0..symbols.len() {
            push(&mut queue, &symbols, left);
        }
        while let Some(Reverse((_, left, pair, merged))) = queue.pop() {
            let right = symbols[left].next;
            if !symbols[left].live || right == NONE || (symbols[left].id, symbols[right].id) != pair
            {
                continue;
            }
            symbols[left].id = merged;
            symbols[right].live = false;
            let next = symbols[right].next;
            symbols[left].next = next;
            if next != NONE {
                symbols[next].prev = left;
            }
            push(&mut queue, &symbols, symbols[left].prev);
            push(&mut queue, &symbols, left);
        }
        out.extend(symbols.iter().filter(|s| s.live).map(|s| s.id));
    }
}

impl Tokenizer for Gemma4Tokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut out = Vec::new();
        let mut pending = 0;
        let mut at = 0;
        while at < text.len() {
            let rest = &text[at..];
            match self
                .special
                .iter()
                .find(|(token, _)| rest.starts_with(token.as_str()))
            {
                Some((token, id)) => {
                    self.encode_text(&text[pending..at], &mut out);
                    out.push(*id);
                    at += token.len();
                    pending = at;
                }
                None => at += rest.chars().next().map_or(1, char::len_utf8),
            }
        }
        self.encode_text(&text[pending..], &mut out);
        Ok(out)
    }

    fn decode(&self, tokens: &[u32]) -> Result<String, TokenizerError> {
        Ok(String::from_utf8_lossy(&self.decode_bytes(tokens)?).into_owned())
    }

    fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        Self::decode_bytes(self, tokens)
    }

    fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos
    }
}
