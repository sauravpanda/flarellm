# Independent Q4_K_M reference (#441)

`gqa.gguf` is a deterministic untrained Llama model from `generate.py`, under
this repository's license, without ML packages or downloaded weights. It has two
layers, 256 hidden units (one K-quant super-block per row), four query heads,
two KV heads and 128 vocabulary entries. Like a real Q4_K_M file it mixes
Q4_K with Q6_K (tied embedding, some `attn_v` and `ffn_down`) and carries Llama
3's `rope_freqs.weight` factors.

`reference.json` has all 128 logits for prefill `[2,4,7]` and 15 greedy steps
from llama.cpp `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29` (the pin of the other
fixtures), never from Flare, in two runs:

- `f32Steps`: the same weights expanded to F32 by `dequantize.py`, a separate
  decoder. Flare's dequantized path must be within `0.04 + 0.002 * abs(x)`, the
  bound of the other fixtures.
- `steps`: the packed file. llama.cpp rounds K-quant activations to 8 bits, and
  so does Flare, but not identically. That rounding alone moves llama.cpp's own
  logits by up to 0.287 on this random model, so packed paths use 0.5.

Greedy tokens must be equal in both. The generator's seed was picked, using
llama.cpp only, so that every greedy choice leads by at least 0.52 logits;
otherwise rounding could flip one. Ignoring the RoPE factors fails the
reference. The packaged browser runner and `flare-gpu/tests/q4km_fixture.rs`
use the same files.

## Real model

`real-q4_k_m.json` and `real-q8_0.json` record four prompts for
`bartowski/Llama-3.2-1B-Instruct-GGUF@067b946cf014b7c697f3654f621d577a3e3afd1c`
(file checksums inside): prompt IDs from the original tokenizer, every greedy
token, and selected logits (every 384th entry plus each step's top ten). Three
replies end at EOS, one stops at 16 tokens. The bound is `0.8 + 0.02 * abs(x)`
with equal tokens, as for the other real models: a coarse check across
different kernels, not a precision claim. No weights or vocabulary are included.

Prompts use the message format `ChatTemplate::Llama3` renders. The official 3.2
template also inserts a system header with the knowledge cutoff and the current
date, which Flare does not.

## Reproduce

Build the shared `../qwen3/reference.cpp` client as described in
`../rope/README.md`.

```sh
python3 flare-loader/tests/fixtures/q4km/generate.py
python3 flare-loader/tests/fixtures/q4km/export_reference.py \
  /tmp/llama-reference /tmp/llama-reference-client \
  /directory/with/both/ggufs/and/tokenizer.json   # last argument is optional
cargo test -p flarellm-loader --test q4km
LLAMA32_Q4KM_GGUF=/path/to/Q4_K_M.gguf LLAMA32_Q8_GGUF=/path/to/Q8_0.gguf \
  cargo test --release -p flarellm-loader --test q4km -- --include-ignored
```
