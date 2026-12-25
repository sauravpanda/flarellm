// Pinned models, tokenizers and runtime budgets for the text assistant.
// The browser loads both files from this app's own origin (see scripts/fetch-model.mjs);
// the remote URLs below are only used by that script, never by the page.
// `?model=<id>` selects another pinned model (app and eval runner); the default
// is the model chosen by the evaluation in README.md.

export const MODELS = {
  'qwen3-0.6b': {
    id: 'qwen3-0.6b-q8_0',
    name: 'Qwen3-0.6B Q8_0',
    license: 'Apache-2.0',
    gguf: {
      path: './models/Qwen3-0.6B-Q8_0.gguf',
      remote: 'https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf',
      repository: 'Qwen/Qwen3-0.6B-GGUF',
      revision: '23749fefcc72300e3a2ad315e1317431b06b590a',
      bytes: 639446688,
      sha256: '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031',
    },
    tokenizer: {
      path: './models/qwen3-0.6b-tokenizer.json',
      remote: 'https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json',
      repository: 'Qwen/Qwen3-0.6B',
      revision: 'c1899de289a04d12100db370d81485cdf75e47ca',
      bytes: 11422654,
      sha256: 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    },
    /** `qwen3.context_length` is 40,960; the browser allocates only `BUDGET.contextTokens`. */
    modelContextTokens: 40960,
    /**
     * Prompt + output. Qwen3's f32 KV cache costs 224 KiB per token, so 1,024
     * tokens keep the WASM heap near 2.2 GB (QWEN3.md); every held-out case
     * except the deliberate over-budget one fits.
     */
    contextTokens: 1024,
    /** CPU only: this app's evaluation predates Qwen3 on WebGPU (QWEN3.md). */
    backends: ['cpu'],
  },
  'smollm2-360m': {
    id: 'smollm2-360m-instruct-q8_0',
    name: 'SmolLM2-360M-Instruct Q8_0',
    license: 'Apache-2.0',
    gguf: {
      path: './models/SmolLM2-360M-Instruct-Q8_0.gguf',
      remote: 'https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec/SmolLM2-360M-Instruct-Q8_0.gguf',
      repository: 'bartowski/SmolLM2-360M-Instruct-GGUF',
      revision: '7be6f65f1db715fe5dc5a4634c0d459b4eed42ec',
      bytes: 386405280,
      sha256: 'c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b',
    },
    tokenizer: {
      path: './models/smollm2-360m-instruct-tokenizer.json',
      remote: 'https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/a10cc1512eabd3dde888204e902eca88bddb4951/tokenizer.json',
      repository: 'HuggingFaceTB/SmolLM2-360M-Instruct',
      revision: 'a10cc1512eabd3dde888204e902eca88bddb4951',
      bytes: 2104556,
      sha256: '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c',
    },
    modelContextTokens: 8192,
    contextTokens: 2048,
    backends: ['cpu', 'webgpu'],
  },
  'smollm2-135m': {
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
    /**
     * Lower than 8192 so a full-length request finishes in a tolerable time
     * on CPU and stays inside the range where this model still follows
     * instructions. See README.
     */
    contextTokens: 2048,
    backends: ['cpu', 'webgpu'],
  },
};

export const DEFAULT_MODEL = 'qwen3-0.6b';

const requested = typeof location === 'undefined' ? null : new URLSearchParams(location.search).get('model');
/** Model selected by `?model=` (unknown ids fall back to the default). */
export const MODEL = MODELS[requested] ?? MODELS[DEFAULT_MODEL];

export const BUDGET = {
  /** Application limit for prompt + output, also passed to the SDK as `contextLength`. */
  contextTokens: MODEL.contextTokens,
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
