# Independent Nanbeige references

None of the expected values come from Flare. Logits come from llama.cpp, token
IDs from the original Hugging Face tokenizer and prompts from the original chat
template.

| File | Contents |
|---|---|
| `gqa.gguf` | Untrained model from `generate.py`: 2 layers run twice, 64 wide, 4 heads of 32 (so 128 wide in attention), 2 KV heads, 128 tokens, untied output. F32 embedding, norms and output, Q8_0 layers |
| `gqa.json` | llama.cpp on that file: a 3-token and a 40-token prompt, plus the 40-token prompt with `skip_loop_final_norm`, with one loop and with three |
| `q4km.gguf`, `q4km.json` | The type mix of the official Q4_K_M file (Q4_K, Q5_K, Q6_K, Q8_0) at 256 wide, both prompts |
| `vocabulary.json` | The part of the real vocabulary the test texts can reach, at its real IDs |
| `prompts.json` | IDs of 24 texts and 5 rendered conversations |

Every case with two loops and the norm between them has 8 greedy tokens, the
others have 3. They must match exactly. All 128 logits of the first two and the
last step must match within a bound. The bound is `0.04 + 0.002 * |reference|`
for `gqa`, as for the other architectures, and `0.5` for `q4km`, as for the
Llama K-quant fixture: llama.cpp and Flare round K-quant inputs differently.
`flare-web/tests/browser/nanbeige-reference.mjs` repeats the two-loop cases with
the same bounds in the packaged SDK on WASM CPU.

The seeds in `generate.py` come from `select_seeds.py`, which looks only at
llama.cpp's output. It takes the first seed for which every greedy token leads
the runner-up by at least 0.05 (`gqa`) or 0.12 (`q4km`), because two correct
implementations may disagree on a near-tie.

`vocabulary.json` and `prompts.json` contain parts of the Nanbeige tokenizer and
chat template, licensed under [Apache-2.0](LICENSE-APACHE).

## Pinned sources

- llama.cpp `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`, the pin of the other
  fixtures. It already contains `nanbeige`: `src/models/nanbeige.cpp`,
  `conversion/nanbeige.py`, and `LLAMA_ROPE_TYPE_NORM` in
  `src/llama-model.cpp`.
- `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d`
  (Apache-2.0): `config.json`, `modeling_nanbeige.py`, `tokenizer.json`,
  `tokenizer.model` and `tokenizer_config.json`. SHA-256 values are in
  `prompts.json`.

**Where the norm goes.** Both implementations apply `output_norm` after every
loop, including the last: once between the two loops and once before the output
layer. With `skip_loop_final_norm = true` it is applied only at the end.

**Tokenizer.** llama.cpp is not the reference for IDs. The file sets
`tokenizer.ggml.metaspace.prepend_scheme = first`: the word-start marker `▁`
goes only before the very first text. The pinned llama.cpp does not read that
key and adds `▁` after every special token too, for example `▁system` instead
of `system` after `<|im_start|>`.

The fast (`tokenizer.json`) and SentencePiece (`tokenizer.model`) tokenizers
agree except when the text itself starts with a space: the fast one does not
add a second `▁`. Flare follows the fast one. Chat prompts start with
`<|im_start|>`, so they are not affected.

## Reproduce

Build `../qwen3/reference.cpp` against the pinned llama.cpp CPU library, as in
`../rope/README.md`. On Apple Silicon use an arm64 CMake.

```sh
cd flare-loader/tests/fixtures/nanbeige
python3 generate.py
python3 export_tokenizer.py /path/to/Nanbeige4.3-3B
python3 export_reference.py /path/to/llama.cpp /path/to/reference-client
cargo test -p flarellm-loader --test nanbeige
```

The official file, opt-in:

```sh
# The first 4 MB are enough for the configuration and the full vocabulary.
curl -L -r 0-4194303 -o header.gguf https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q4_K_M.gguf
NANBEIGE_HEADER=header.gguf cargo test -p flarellm-loader --test nanbeige real_header -- --ignored

# All 2.8 GB: write real-*.json with llama.cpp, then compare.
python3 export_reference.py /path/to/llama.cpp /path/to/reference-client Nanbeige4.3-3B-Q4_K_M.gguf
NANBEIGE_GGUF=Nanbeige4.3-3B-Q4_K_M.gguf NANBEIGE_REFERENCE=$PWD \
  cargo test --release -p flarellm-loader --test nanbeige real_model -- --ignored --nocapture
```
