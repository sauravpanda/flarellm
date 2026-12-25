//! Real-model oracle: a byte-level BPE GGUF (no tokenizer.json) must encode
//! exactly like the model's Hugging Face `tokenizer.json`.
//!
//! Set `SMOLLM2_GGUF` and `SMOLLM2_TOKENIZER_JSON` (and/or `QWEN3_GGUF` with
//! `QWEN3_TOKENIZER_JSON`, `LLAMA32_Q4KM_GGUF` with `LLAMA32_TOKENIZER_JSON`,
//! `QWEN35_GGUF` with `QWEN35_TOKENIZER_JSON`) and run with `--ignored`. The GGUF
//! header is enough: a file cut off after its tensor table works too.

use std::{fs::File, io::BufReader};

use flare_core::tokenizer::{BpeTokenizer, Tokenizer};
use flare_loader::{gguf::GgufFile, tokenizer::bpe_tokenizer_from_gguf};

const TEXTS: &[&str] = &[
    "Hello, world!",
    "  leading and trailing spaces  ",
    "line one\nline two\n\n\tindented\r\n",
    "Numbers: 12345, 3.14159, 1e-9 and ½ ² Ⅻ",
    "Contractions: I'm, you're, it's, WE'LL, they'd",
    "Unicode: café naïve Ελληνικά русский 日本語 한국어 العربية",
    "Emoji: 🚀🔥 👩‍💻 🇺🇸 ❤️",
    "Code: fn main() { println!(\"{}\", x[0] >= 1); }",
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
];

fn check(gguf_var: &str, json_var: &str) {
    let (Ok(gguf_path), Ok(json_path)) = (std::env::var(gguf_var), std::env::var(json_var)) else {
        eprintln!("skipping: set {gguf_var} and {json_var}");
        return;
    };
    let mut reader = BufReader::new(File::open(&gguf_path).unwrap());
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let from_gguf = bpe_tokenizer_from_gguf(&gguf).unwrap();
    let oracle = BpeTokenizer::from_file(&json_path).unwrap();
    for text in TEXTS {
        let ids = from_gguf.encode(text).unwrap();
        assert_eq!(ids, oracle.encode(text).unwrap(), "{text:?}");
        let decoded = from_gguf.decode(&ids).unwrap();
        assert!(!decoded.contains('Ġ') && !decoded.contains('Ċ'));
        assert_eq!(&decoded, text);
    }
    // EOS comes from GGUF metadata (e.g. SmolLM2-Instruct: <|im_end|>), which
    // is authoritative; tokenizer.json's name heuristic may pick <|endoftext|>.
    let eos = gguf
        .metadata
        .get("tokenizer.ggml.eos_token_id")
        .and_then(|v| v.as_u32());
    assert_eq!(from_gguf.eos_token_id(), eos);
}

#[test]
#[ignore = "requires a local SmolLM2 GGUF and tokenizer.json"]
fn real_smollm2_gguf_matches_tokenizer_json() {
    check("SMOLLM2_GGUF", "SMOLLM2_TOKENIZER_JSON");
}

#[test]
#[ignore = "requires a local Qwen3 GGUF and tokenizer.json"]
fn real_qwen3_gguf_matches_tokenizer_json() {
    check("QWEN3_GGUF", "QWEN3_TOKENIZER_JSON");
}

#[test]
#[ignore = "requires a local Llama 3.2 GGUF and tokenizer.json"]
fn real_llama32_gguf_matches_tokenizer_json() {
    check("LLAMA32_Q4KM_GGUF", "LLAMA32_TOKENIZER_JSON");
}

#[test]
#[ignore = "requires a local Qwen3.5 GGUF and tokenizer.json"]
fn real_qwen35_gguf_matches_tokenizer_json() {
    check("QWEN35_GGUF", "QWEN35_TOKENIZER_JSON");
}
