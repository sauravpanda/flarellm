// Pinned model, tokenizer and runtime budget for the text assistant.
// The browser loads both files from this app's own origin (see scripts/fetch-model.mjs);
// the remote URLs below are only used by that script, never by the page.

export const MODEL = {
  id: 'smollm2-135m-instruct-q8_0',
  name: 'SmolLM2-135M-Instruct Q8_0',
  license: 'Apache-2.0',
  gguf: {
    path: './models/SmolLM2-135M-Instruct-Q8_0.gguf',
    remote: 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q8_0.gguf',
    repository: 'bartowski/SmolLM2-135M-Instruct-GGUF',
    revision: '09816acd5d99df7be770d85ea30822623dab342c',
    bytes: 144811360,
    sha256: '5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83',
  },
  tokenizer: {
    path: './models/smollm2-135m-instruct-tokenizer.json',
    remote: 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json',
    repository: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    revision: '12fd25f77366fa6b3b4b768ec3050bf629380bac',
    bytes: 2104556,
    sha256: '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c',
  },
  /** `llama.context_length` in the GGUF; the engine's hard limit. */
  modelContextTokens: 8192,
};

export const BUDGET = {
  /**
   * Application limit for prompt + output. Lower than the model's 8192 so a
   * full-length request finishes in a tolerable time on CPU and stays inside
   * the range where this 135M model still follows instructions. See README.
   */
  contextTokens: 2048,
  /** Tokens reserved for template differences between the counter and the engine. */
  safetyMarginTokens: 16,
};

export const SAMPLING = {
  temperature: 0,
  // 1.0: a repetition penalty also penalises copying names and numbers from the input.
  repeatPenalty: 1.0,
  seed: 42,
};

/** `?backend=cpu|webgpu` overrides this. */
export const DEFAULT_BACKEND = 'cpu';
