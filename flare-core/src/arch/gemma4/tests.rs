use super::*;
use crate::tokenizer::Tokenizer;

/// Characters, byte tokens, and a few merges.
fn tiny_vocab() -> (Vec<String>, Vec<u32>, Vec<String>) {
    let mut tokens: Vec<String> = ["<pad>", "<eos>", "<bos>", "<turn|>", "▁", "a", "b", "\n"]
        .map(String::from)
        .to_vec();
    let mut types = vec![3, 1, 3, 3, 1, 1, 1, 1];
    for byte in 0..=255u8 {
        tokens.push(format!("<0x{byte:02X}>"));
        types.push(6);
    }
    for token in ["ab", "▁a", "aa", "▁ab", "aab"] {
        tokens.push(token.into());
        types.push(1);
    }
    let merges = ["a b", "▁ a", "a a", "▁ ab", "a ab"].map(String::from);
    (tokens, types, merges.to_vec())
}

fn tiny() -> Gemma4Tokenizer {
    let (tokens, types, merges) = tiny_vocab();
    Gemma4Tokenizer::from_gguf_vocab(Gemma4Vocab {
        tokens: &tokens,
        token_types: &types,
        merges: &merges,
    })
    .unwrap()
}

#[test]
fn merges_by_rank_then_position_across_words() {
    let tokenizer = tiny();
    let text = |ids: &[u32]| -> Vec<String> {
        ids.iter()
            .map(|&id| tiny_vocab().0[id as usize].clone())
            .collect()
    };
    let split = |input: &str| text(&tokenizer.encode(input).unwrap());
    assert_eq!(split(" ab"), ["▁ab"]);
    assert_eq!(split("aaa"), ["aa", "a"]);
    assert_eq!(split("aab"), ["aab"]);
    assert_eq!(split("aaab"), ["aa", "ab"]);
    assert_eq!(split("b a\nab"), ["b", "▁a", "\n", "ab"]);
    assert!(split("").is_empty());
}

#[test]
fn special_tokens_and_unknown_characters_round_trip() {
    let tokenizer = tiny();
    // `<eos>` is matched whole even though this vocabulary types it as normal.
    let ids = tokenizer.encode("<bos>a é<turn|>b<eos>").unwrap();
    let byte = |b: u32| 8 + b;
    assert_eq!(ids, [2, 5, 4, byte(0xC3), byte(0xA9), 3, 6, 1]);
    assert_eq!(tokenizer.decode(&ids).unwrap(), "<bos>a é<turn|>b<eos>");
    assert_eq!(tokenizer.decode_bytes(&ids[3..4]).unwrap(), [0xC3]);
    assert!(tokenizer.decode(&[9999]).is_err());
    assert_eq!(tokenizer.bos_token_id(), Some(2));
    assert_eq!(tokenizer.eos_token_id(), Some(1));
}

#[test]
fn malformed_vocabularies_are_errors() {
    let (tokens, types, merges) = tiny_vocab();
    let build = |tokens: &[String], types: &[u32], merges: &[String]| {
        Gemma4Tokenizer::from_gguf_vocab(Gemma4Vocab {
            tokens,
            token_types: types,
            merges,
        })
    };
    assert!(build(&tokens, &types[1..], &merges).is_err());
    assert!(build(&tokens[..100], &types[..100], &[]).is_err());
    for rule in ["ab", "a c", "b a", ""] {
        assert!(build(&tokens, &types, &[rule.into()]).is_err(), "{rule:?}");
    }
    for json in ["", "{}", r#"{"normalizer":null,"model":{}}"#] {
        assert!(Gemma4Tokenizer::from_json(json).is_err());
    }
}
