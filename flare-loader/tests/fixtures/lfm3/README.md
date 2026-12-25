# Independent LFM3 reference

`f32.gguf` and `q8_0.gguf` are the same deterministic untrained model, written
by `generate.py` under this repository's license. No Liquid AI weights, code or
vocabulary are used. The model has eight layers (convolution, convolution, full,
convolution, sliding, convolution, full, sliding), 32 hidden units, four 16-wide
Q heads, two KV heads, 64 FFN units, 128 vocabulary entries, a tied output head,
a sliding window of 8 tokens and a convolution of width 7. As in LFM3 1.7B, full
attention rotates half of each head with base 1e6, sliding attention the whole
head with base 1e4, and every block has sandwich norms.

`reference.json` has all 128 logits of 16 greedy steps after prompts of 3, 8, 9
and 70 tokens, for both files, from llama.cpp, not Flare.

## Pinned implementation

llama.cpp `b8cf501a3b19f7c474770e1af8dc87d58af4f9de` (2026-12-18), **for this
model only**. The pin of the other fixtures,
`f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`, predates LFM3 support, which arrived
in `19cce6919992fdffd92e0ac152caaf1e2b8f254e`. The new pin is the last commit
that changed `src/models/lfm3.cpp`. The reference ran on arm64 macOS: CPU,
flash attention disabled, f32 KV cache.

The exporter checks that llama.cpp gives the same result for the whole prompt,
five tokens at a time and one at a time (largest difference 3.3e-6).

## Bounds

Greedy tokens must be equal. The largest accepted logit error is:

- **F32: 5e-5.** Observed: 4e-6 natively, 5.2e-6 in WASM. `wrong_settings_fail_the_reference` shows that a
  window one token off, either rotary base, the norm epsilon or a full instead of
  partial rotation fails it.
- **Q8_0: 0.3.** Observed: 0.24, for logits up to 7.4. Both engines quantize the
  activations to Q8_0, but llama.cpp rounds their scales to f16 and Flare keeps
  f32. Rounding Flare's scales the same way, as an experiment, brought the
  first-step difference on an earlier version of this fixture to 1e-6. Against
  exact arithmetic both engines are about equally far off. Single 32-wide blocks
  and random weights amplify this; it says little about a trained model.

- **WebGPU: 5e-3**, for both files. Observed: 1.3e-3 on an Apple GPU, which
  keeps keys and values as f16, and 5e-6 there with `shader-f16` turned off.
  SwiftShader is off by 6e-4 with f32 state; WGSL allows `sin` and `cos` errors of
  that size, so the bound cannot be the CPU's. The GPU does not round activations, so Q8_0 is
  compared with `reference-decoded.json`: llama.cpp on the weights of `q8_0.gguf`
  decoded to F32. The two references differ by up to the Q8_0 bound above and
  choose different tokens at one close step of the 9-token prompt.
  `wrong_window_gate_or_convolution_state_fails_the_reference` shows that each of
  these errors fails it.

## Real model

`real-prompts.json` holds three rendered prompts with their IDs, one longer than
the sliding window. `tokenizer-ids.json` holds Hugging Face `tokenizers` 0.22.2
IDs of LiquidAI/LFM3-1.7B@f72dfe953f534820b0cbbbff63b003fd2d43ced5. Neither
contains the vocabulary. The real model's own reference is not in the
repository; `export_real.py` creates it from a local file.

The weights are under the LFM Open License v1.0, which limits commercial use by
revenue. Read it before using them.

## Reproduce

```sh
git clone https://github.com/ggml-org/llama.cpp /tmp/llama-lfm3
git -C /tmp/llama-lfm3 checkout b8cf501a3b19f7c474770e1af8dc87d58af4f9de
cmake -S /tmp/llama-lfm3 -B /tmp/llama-lfm3/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=OFF -DGGML_OPENMP=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_MTMD=OFF
cmake --build /tmp/llama-lfm3/build --target llama -j 3
c++ -std=c++17 -O2 flare-loader/tests/fixtures/lfm3/reference.cpp \
  -I/tmp/llama-lfm3/include -I/tmp/llama-lfm3/ggml/include \
  -L/tmp/llama-lfm3/build/bin -lllama -lggml -lggml-base \
  -Wl,-rpath,/tmp/llama-lfm3/build/bin -o /tmp/lfm3-reference
python3 flare-loader/tests/fixtures/lfm3/generate.py
python3 flare-loader/tests/fixtures/lfm3/export_reference.py /tmp/llama-lfm3 /tmp/lfm3-reference
cargo test -p flarellm-loader --test lfm3
cargo test -p flarellm-gpu --test lfm3_fixture -- --ignored
```

Opt-in, with files you downloaded yourself:

```sh
python3 flare-loader/tests/fixtures/lfm3/export_real.py \
  /tmp/lfm3-reference /path/to/LFM3-1.7B-Q8_0.gguf /tmp/lfm3-real.json
LFM3_GGUF=/path/to/LFM3-1.7B-Q8_0.gguf LFM3_REFERENCE=/tmp/lfm3-real.json \
LFM3_HEADER=/path/to/LFM3-1.7B-Q8_0.gguf LFM3_TOKENIZER=/path/to/tokenizer.json \
  cargo test --release -p flarellm-loader --test lfm3 -- --include-ignored
```
