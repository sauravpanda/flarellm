//! The SentencePiece BPE tokenizer embedded in Nanbeige GGUF files.
//!
//! IDs follow the original `tokenizer.json`: a word-start marker (`▁`) is put
//! before the text only at its very beginning (Metaspace `prepend_scheme`
//! `first`), never after a special token. llama.cpp at
//! `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29` ignores that setting and also
//! adds the marker after every special token, so it gives other IDs for chat
//! prompts.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use flare_core::tokenizer::{Tokenizer, TokenizerError};

use crate::gguf::{GgufError, GgufFile, MetadataValue};
use crate::tokenizer::{GgufVocab, TokenType};

const SPACE: char = '\u{2581}';
/// Marks a byte whose token has not been found yet.
const NO_ID: u32 = u32::MAX;

/// Encodes and decodes text with the vocabulary of a Nanbeige GGUF.
pub struct NanbeigeTokenizer {
    /// Bytes each token stands for.
    bytes: Vec<Vec<u8>>,
    /// Pieces that merging may produce.
    pieces: HashMap<String, u32>,
    scores: Vec<f32>,
    byte_ids: [u32; 256],
    /// Tokens matched as a whole, before any merging, longest first.
    added: Vec<(String, u32)>,
    control: Vec<bool>,
    prefix: bool,
    bos: Option<u32>,
    eos: Option<u32>,
}

impl NanbeigeTokenizer {
    /// Build the tokenizer from GGUF metadata.
    ///
    /// # Errors
    ///
    /// Returns an error when the file has no SentencePiece vocabulary, when
    /// its arrays disagree in length, when a byte token is missing, or when
    /// it asks for another way of adding the word-start marker.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let invalid = |message: &str| GgufError::InvalidFormat(format!("tokenizer: {message}"));
        let vocab = GgufVocab::read(gguf)?;
        if vocab.scores.len() != vocab.vocab_size || vocab.token_types.len() != vocab.vocab_size {
            return Err(invalid("tokens, scores and token types differ in length"));
        }
        if vocab.scores.iter().any(|score| score.is_nan()) {
            return Err(invalid("a score is not a number"));
        }
        if gguf
            .metadata
            .get("tokenizer.ggml.metaspace.prepend_scheme")
            .is_some_and(|v| v.as_str() != Some("first"))
        {
            return Err(invalid("unsupported metaspace.prepend_scheme"));
        }
        let prefix = match gguf.metadata.get("tokenizer.ggml.add_space_prefix") {
            None => true,
            Some(MetadataValue::Bool(add)) => *add,
            Some(_) => return Err(invalid("add_space_prefix is not a boolean")),
        };
        let in_vocab = |id: Option<u32>| id.is_none_or(|id| (id as usize) < vocab.vocab_size);
        if !in_vocab(vocab.bos_id) || !in_vocab(vocab.eos_id) {
            return Err(invalid("a special token ID is outside the vocabulary"));
        }

        let mut byte_ids = [NO_ID; 256];
        let mut pieces = HashMap::with_capacity(vocab.vocab_size);
        let mut added = Vec::new();
        let mut bytes = Vec::with_capacity(vocab.vocab_size);
        for (id, (token, kind)) in vocab.id_to_token.iter().zip(&vocab.token_types).enumerate() {
            let id = id as u32;
            bytes.push(match kind {
                TokenType::Byte => {
                    let byte = token
                        .strip_prefix("<0x")
                        .and_then(|rest| rest.strip_suffix('>'))
                        .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                        .ok_or_else(|| invalid("malformed byte token"))?;
                    byte_ids[byte as usize] = id;
                    vec![byte]
                }
                TokenType::Normal => {
                    pieces.insert(token.clone(), id);
                    token.replace(SPACE, " ").into_bytes()
                }
                TokenType::Control | TokenType::Unknown | TokenType::UserDefined => {
                    if !token.is_empty() {
                        added.push((token.clone(), id));
                    }
                    token.clone().into_bytes()
                }
                TokenType::Unused => Vec::new(),
            });
        }
        if byte_ids.contains(&NO_ID) {
            return Err(invalid("a byte token is missing"));
        }
        added.sort_by_key(|a: &(String, u32)| std::cmp::Reverse(a.0.len()));
        Ok(Self {
            bytes,
            pieces,
            scores: vocab.scores,
            byte_ids,
            added,
            control: vocab
                .token_types
                .iter()
                .map(|t| matches!(t, TokenType::Control | TokenType::Unknown))
                .collect(),
            prefix,
            bos: vocab.bos_id,
            eos: vocab.eos_id,
        })
    }

    /// Encode `text`, matching added tokens such as `<|im_start|>` whole. No
    /// BOS is added: the chat template already starts with it.
    pub fn ids(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut from = 0;
        while from < text.len() {
            let found = self.next_added(text, from);
            let end = found.map_or(text.len(), |(start, _, _)| start);
            if end > from {
                let mut part = text[from..end].replace(' ', "\u{2581}");
                if from == 0 && self.prefix && !part.starts_with(SPACE) {
                    part.insert(0, SPACE);
                }
                self.merge(&part, &mut out);
            }
            match found {
                Some((_, after, id)) => {
                    out.push(id);
                    from = after;
                }
                None => break,
            }
        }
        out
    }

    /// Bytes of `tokens`, for streaming: a character may be split between
    /// tokens. Control tokens such as `<|im_end|>` give their name.
    ///
    /// # Errors
    ///
    /// Returns an error for an ID outside the vocabulary.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut out = Vec::new();
        for &token in tokens {
            out.extend_from_slice(self.bytes.get(token as usize).ok_or_else(|| {
                TokenizerError::DecodeError(format!("token {token} is outside the vocabulary"))
            })?);
        }
        Ok(out)
    }

    /// Whether `token` is a control token, such as `<|im_end|>`.
    pub fn is_control(&self, token: u32) -> bool {
        self.control.get(token as usize).copied().unwrap_or(false)
    }

    /// The next added token at or after `from`: the earliest, then longest.
    fn next_added(&self, text: &str, from: usize) -> Option<(usize, usize, u32)> {
        text[from..].char_indices().find_map(|(offset, _)| {
            let start = from + offset;
            self.added
                .iter()
                .find(|(token, _)| text[start..].starts_with(token.as_str()))
                .map(|(token, id)| (start, start + token.len(), *id))
        })
    }

    /// Merge the characters of `text`, best score first, and append the IDs.
    fn merge(&self, text: &str, out: &mut Vec<u32>) {
        const END: usize = usize::MAX;
        struct Symbol {
            start: usize,
            /// Equal to `start` once merged into the symbol before it.
            end: usize,
            previous: usize,
            next: usize,
        }
        let count = text.chars().count();
        let mut symbols: Vec<Symbol> = text
            .char_indices()
            .enumerate()
            .map(|(i, (start, c))| Symbol {
                start,
                end: start + c.len_utf8(),
                previous: i.checked_sub(1).unwrap_or(END),
                next: if i + 1 < count { i + 1 } else { END },
            })
            .collect();
        let candidate = |symbols: &[Symbol], left: usize, right: usize| {
            if left == END || right == END {
                return None;
            }
            let (start, end) = (symbols[left].start, symbols[right].end);
            self.pieces.get(&text[start..end]).map(|&id| Merge {
                score: self.scores[id as usize],
                left,
                right,
                len: end - start,
            })
        };
        let mut queue: BinaryHeap<Merge> = (1..symbols.len())
            .filter_map(|right| candidate(&symbols, right - 1, right))
            .collect();
        while let Some(Merge {
            left, right, len, ..
        }) = queue.pop()
        {
            let size = |s: &Symbol| s.end - s.start;
            let (l, r) = (size(&symbols[left]), size(&symbols[right]));
            // Skip a pair in which either side has changed since.
            if l == 0 || r == 0 || l + r != len {
                continue;
            }
            symbols[left].end = symbols[right].end;
            symbols[right].end = symbols[right].start;
            let next = symbols[right].next;
            symbols[left].next = next;
            if next != END {
                symbols[next].previous = left;
            }
            queue.extend(candidate(&symbols, symbols[left].previous, left));
            queue.extend(candidate(&symbols, left, next));
        }
        let mut at = if symbols.is_empty() { END } else { 0 };
        while at != END {
            let piece = &text[symbols[at].start..symbols[at].end];
            match self.pieces.get(piece) {
                Some(&id) => out.push(id),
                // Only a single character can be missing from the vocabulary.
                None => out.extend(piece.bytes().map(|b| self.byte_ids[b as usize])),
            }
            at = symbols[at].next;
        }
    }
}

/// A possible merge of two neighbouring symbols.
struct Merge {
    score: f32,
    left: usize,
    right: usize,
    len: usize,
}

impl Ord for Merge {
    /// The best score first, then the leftmost pair.
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}
impl PartialOrd for Merge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Merge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Merge {}

impl Tokenizer for NanbeigeTokenizer {
    fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        Ok(self.ids(text))
    }

    /// Decode `tokens`, dropping the one leading space that [`Self::ids`]
    /// adds, as the original tokenizer does.
    fn decode(&self, tokens: &[u32]) -> Result<String, TokenizerError> {
        let bytes = self.decode_bytes(tokens)?;
        let text = String::from_utf8_lossy(&bytes);
        Ok(text.strip_prefix(' ').unwrap_or(&text).to_string())
    }

    fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        Self::decode_bytes(self, tokens)
    }

    fn vocab_size(&self) -> usize {
        self.bytes.len()
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.bos
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.eos
    }
}
