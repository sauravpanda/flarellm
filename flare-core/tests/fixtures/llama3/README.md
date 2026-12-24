# Llama 3.x tokenizer reference

`tokenizer.json` is a small byte-level BPE trained by `generate.py` on the test
texts. It uses the Llama 3 pipeline (the same split expression, ByteLevel
without its own expression, `ignore_merges`) but holds no Llama vocabulary, so
it is redistributable under this repository's license. `reference.json` has its
token IDs for 62 texts from **Hugging Face tokenizers 0.22.2**, not Flare. CI
checks them through `tokenizer.json` and through GGUF-style arrays
(`tokenizer.ggml.pre = "llama-bpe"`). Splitting digits one at a time, as Qwen
does, or ignoring `ignore_merges` fails the reference.

`real-ids.json` has the IDs of the same texts from the full Llama 3.2
tokenizer (`unsloth/Llama-3.2-1B-Instruct@5a8abab4a5d6f164389b1079fb721cfab8d7126c`,
SHA-256 in the file). It contains token IDs only. The check is opt-in:

```sh
LLAMA32_TOKENIZER_JSON=/path/to/tokenizer.json \
  cargo test --release -p flarellm-core --test llama3_tokenizer -- --include-ignored
```

Regenerate with `tokenizers==0.22.2`; the output is byte-identical:

```sh
python3 flare-core/tests/fixtures/llama3/generate.py [/path/to/tokenizer.json]
```

`tokenizer.json` does not say whether it belongs to a base or an instruct
model, so `from_json` reports `<|eot_id|>` as EOS. GGUF metadata is
authoritative when present. Encoding does not add BOS;
`ChatTemplate::Llama3` writes `<|begin_of_text|>` itself.
