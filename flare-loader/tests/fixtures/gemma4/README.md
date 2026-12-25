# Independent Gemma 4 reference

`e2b-f32.gguf` and `e2b-q4_0.gguf` are deterministic untrained models written by
`generate.py` under this repository's license, without ML dependencies or
downloaded weights. They have the layout of Gemma 4 E2B at a small size: six
layers alternating sliding-window (8 tokens) and global attention, of which the
last two reuse the keys and values of layers 2 and 3; 32-wide sliding and
64-wide global heads; per-layer input embeddings; proportional RoPE through
`rope_freqs`; tied output; and a logit cap of 30. E2B itself has four sliding
layers per global one and a window of 512.

- `e2b-f32.gguf`: F32 matrices and an F16 per-layer table.
- `e2b-q4_0.gguf`: the formats of the official Q4_0 file (Q8_0 token embedding,
  Q4_0 layers and per-layer table, BF16 projection).

`e2b-f32.json` and `e2b-q4_0.json` hold all 128 logits per step from llama.cpp,
not Flare, for prompts of 3, 40 and 300 tokens followed by 15, 7 and 3 greedy
steps.

## Bounds

- **F32: every logit within 0.05, exact greedy tokens.** The exporter only
  accepts prompts whose greedy token wins by more than 0.1 at every step.
- **Q4_0: every logit within 1.0**, following the reference tokens. llama.cpp
  rounds the inputs of these matrices to 8 bits, and random weights amplify
  that: it differs from itself by up to 0.83 when it processes the same
  40-token prompt whole or one token at a time. This is a coarse check.

Changing the window, either RoPE base, the logit cap or the output scales makes
the F32 comparison fail (`each_architecture_feature_is_needed_to_match`).

## Pinned implementation

llama.cpp `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`: `src/models/gemma4.cpp`,
`conversion/gemma.py` and the `gemma4` tokenizer. The reference client
(`reference.cpp`) runs on the CPU with flash attention disabled and F32 keys and
values.

## Tokenizer and chat template

`tokenizer-ids.json` holds token IDs from Hugging Face `tokenizers` and prompts
rendered from the official `chat_template.jinja` (text only, thinking disabled),
written by `export_tokenizer.py`. The template test runs in CI. The token IDs
need the 262k-token vocabulary, which is not redistributed here, so those tests
are opt-in.

## Reproduce

Build the pinned llama.cpp CPU library as described in `../rope/README.md`, and
`reference.cpp` against it.

```sh
python3 flare-loader/tests/fixtures/gemma4/generate.py
python3 flare-loader/tests/fixtures/gemma4/export_reference.py \
  /path/to/pinned/llama.cpp /path/to/reference-client
cargo test -p flarellm-loader --test gemma4 --test gemma4_tokenizer
```

Opt-in tests:

```sh
# Tokenizer: the official tokenizer.json, or a real GGUF (its first 24 MiB suffice).
GEMMA4_TOKENIZER=/path/to/tokenizer.json GEMMA4_GGUF=/path/to/gemma-4-E2B.gguf \
  cargo test --release -p flarellm-loader --test gemma4_tokenizer -- --include-ignored
# Real weights: write a reference for some prompt IDs, then compare (bound 1.0,
# or GEMMA4_BOUND).
python3 flare-loader/tests/fixtures/gemma4/export_reference.py /path/to/pinned/llama.cpp \
  /path/to/reference-client /path/to/gemma-4-E2B.gguf /path/to/reference.json "2 105 2364 107"
GEMMA4_GGUF=/path/to/gemma-4-E2B.gguf GEMMA4_REFERENCE=/path/to/reference.json \
  cargo test --release -p flarellm-loader --test gemma4 real_model -- --include-ignored
```
