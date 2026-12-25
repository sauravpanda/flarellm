//! Nanbeige 4.x: a Llama-style decoder whose layers run more than once.
//!
//! The graph follows llama.cpp `src/models/nanbeige.cpp` at
//! `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`:
//!
//! - the whole stack of layers runs `num_loops` times with the same weights;
//! - every (loop, layer) pair has its own keys and values, at index
//!   `loop * num_layers + layer`;
//! - `output_norm` is applied after every loop. With `skip_loop_final_norm`
//!   it is applied only once, after the last loop;
//! - the head size is independent of `hidden_dim / num_heads`;
//! - RoPE rotates adjacent pairs over the whole head. The GGUF row order of
//!   Q and K already matches, so the weights are used as they are stored and
//!   can stay in a memory-mapped file.

// `is_multiple_of` needs Rust 1.87; the MSRV is 1.85.
#![allow(unknown_lints, clippy::manual_is_multiple_of)]

use crate::attention::{causal_attention, AttentionShape};
use crate::chat::{ChatMessage, Role};
use crate::error::ModelError;
use crate::model::{
    init_rayon_pool_once, matvec_q8_0_dequant, raw_weight_cpu_dispatchable, rmsnorm_into,
    silu_mul_into, ComputeBackend, CpuBackend, RawWeight, WeightFormat,
};

/// Most (loop, layer) pairs accepted, llama.cpp's `LLAMA_MAX_LAYERS`.
pub const MAX_LOGICAL_LAYERS: usize = 512;

/// Prompt tokens run through the layers together. Longer chunks are split so
/// that scratch memory does not grow with the prompt.
const MAX_BATCH: usize = 256;

/// Hyperparameters of a Nanbeige model.
#[derive(Debug, Clone, PartialEq)]
pub struct NanbeigeConfig {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    /// Layers stored in the file. Each one runs `num_loops` times.
    pub num_layers: usize,
    pub num_loops: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Longest context this instance accepts.
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Apply `output_norm` only after the last loop.
    pub skip_loop_final_norm: bool,
}

fn invalid(message: impl Into<String>) -> ModelError {
    ModelError::InvalidConfig(format!("Nanbeige: {}", message.into()))
}

impl NanbeigeConfig {
    /// Check every value the forward pass relies on.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] for zero or inconsistent sizes,
    /// too many loops, sizes that overflow, and unusable RoPE or norm values.
    pub fn validate(&self) -> Result<(), ModelError> {
        for (name, value) in [
            ("vocabulary size", self.vocab_size),
            ("hidden size", self.hidden_dim),
            ("feed-forward size", self.intermediate_dim),
            ("layer count", self.num_layers),
            ("loop count", self.num_loops),
            ("head count", self.num_heads),
            ("key/value head count", self.num_kv_heads),
            ("head size", self.head_dim),
            ("context length", self.max_seq_len),
        ] {
            if value == 0 {
                return Err(invalid(format!("{name} must not be zero")));
            }
        }
        if self
            .num_layers
            .checked_mul(self.num_loops)
            .is_none_or(|n| n > MAX_LOGICAL_LAYERS)
        {
            return Err(invalid(format!(
                "{} layers times {} loops exceeds {MAX_LOGICAL_LAYERS}",
                self.num_layers, self.num_loops
            )));
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err(invalid("heads must be a multiple of key/value heads"));
        }
        if self.head_dim % 2 != 0 {
            return Err(invalid("rotary embeddings need an even head size"));
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return Err(invalid(format!("invalid RoPE base {}", self.rope_theta)));
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            return Err(invalid(format!(
                "invalid RMSNorm epsilon {}",
                self.rms_norm_eps
            )));
        }
        let widest = self
            .num_heads
            .checked_mul(self.head_dim)
            .map(|q| q.max(self.hidden_dim).max(self.intermediate_dim));
        // The largest buffers: a scratch batch and one layer's keys.
        if widest
            .and_then(|w| w.checked_mul(MAX_BATCH.max(self.max_seq_len)))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .is_none()
        {
            return Err(invalid("tensor sizes overflow"));
        }
        Ok(())
    }

    /// Key/value sets: one per layer and loop.
    pub fn kv_layers(&self) -> usize {
        self.num_layers.saturating_mul(self.num_loops)
    }

    /// Bytes of f32 keys and values for `context` tokens, over all loops.
    pub fn kv_bytes(&self, context: usize) -> u64 {
        [
            self.num_loops,
            2,
            self.num_kv_heads,
            self.head_dim,
            context,
            std::mem::size_of::<f32>(),
        ]
        .iter()
        .fold(self.num_layers as u64, |n, &x| n.saturating_mul(x as u64))
    }
}

/// A weight matrix of `rows` outputs by `cols` inputs.
pub enum Matrix {
    /// Quantized rows in a format with a CPU kernel, possibly borrowed from a
    /// memory-mapped file.
    Packed(RawWeight),
    /// Row-major f32 values, for F32, F16 and BF16 files.
    Dense(Vec<f32>),
}

impl Matrix {
    fn check(&self, name: &str, rows: usize, cols: usize) -> Result<(), ModelError> {
        let ok = match self {
            Matrix::Packed(raw) => {
                raw_weight_cpu_dispatchable(raw)
                    && raw.num_rows == rows
                    && crate::model::packed::packed_row_bytes(raw.format, cols)
                        .and_then(|bytes| bytes.checked_mul(rows))
                        .is_some_and(|bytes| bytes == raw.data.len())
                    && raw.blocks_per_row == cols / raw.format.weights_per_block()
            }
            Matrix::Dense(data) => rows.checked_mul(cols) == Some(data.len()),
        };
        if ok {
            Ok(())
        } else {
            Err(invalid(format!("{name} is not a {rows} x {cols} matrix")))
        }
    }

    /// Multiply `batch` input rows, giving `batch` rows of `rows` outputs.
    fn apply(&self, input: &[f32], rows: usize, cols: usize, batch: usize) -> Vec<f32> {
        match self {
            Matrix::Packed(raw) => CpuBackend.batched_dequant_matmul(raw, input, batch),
            Matrix::Dense(data) => CpuBackend.batched_matmul(data, input, rows, cols, batch),
        }
    }

    /// Copy one row as f32. The caller checks that `row` exists.
    fn row_into(&self, row: usize, out: &mut [f32]) {
        match self {
            Matrix::Packed(raw) => {
                let bytes = raw.data.len() / raw.num_rows;
                crate::model::packed::dequant_packed_row_into(
                    raw.format,
                    &raw.data[row * bytes..(row + 1) * bytes],
                    out,
                );
            }
            Matrix::Dense(data) => {
                out.copy_from_slice(&data[row * out.len()..(row + 1) * out.len()]);
            }
        }
    }
}

/// Weights of one layer, shared by all loops. Q and K rows keep the GGUF
/// (adjacent-pair) rotary order.
pub struct NanbeigeLayer {
    pub attn_norm: Vec<f32>,
    pub wq: Matrix,
    pub wk: Matrix,
    pub wv: Matrix,
    pub wo: Matrix,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Matrix,
    pub w_up: Matrix,
    pub w_down: Matrix,
}

pub struct NanbeigeWeights {
    pub token_embedding: Matrix,
    pub layers: Vec<NanbeigeLayer>,
    /// Applied between loops (unless skipped) and before the output layer.
    pub output_norm: Vec<f32>,
    /// `None` when the output layer is tied to the token embedding.
    pub output: Option<Matrix>,
}

/// Keys and values of one (loop, layer) pair, `cached tokens * kv_dim` each.
struct KeyValues {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// A loaded model and its context.
pub struct NanbeigeModel {
    config: NanbeigeConfig,
    weights: NanbeigeWeights,
    /// Indexed by `loop * num_layers + layer`.
    kv: Vec<KeyValues>,
    inv_freq: Vec<f64>,
    len: usize,
}

impl NanbeigeModel {
    /// Check the weights against `config` and reserve the context.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] when the configuration or a
    /// tensor size is wrong, or when the context does not fit in memory.
    pub fn new(config: NanbeigeConfig, weights: NanbeigeWeights) -> Result<Self, ModelError> {
        config.validate()?;
        init_rayon_pool_once();
        let c = &config;
        let (dim, ffn) = (c.hidden_dim, c.intermediate_dim);
        let (q_dim, kv_dim) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        if weights.layers.len() != c.num_layers {
            return Err(invalid(format!(
                "expected {} layers, got {}",
                c.num_layers,
                weights.layers.len()
            )));
        }
        weights
            .token_embedding
            .check("token embedding", c.vocab_size, dim)?;
        if let Some(output) = &weights.output {
            output.check("output", c.vocab_size, dim)?;
        }
        let mut norms = vec![&weights.output_norm];
        for layer in &weights.layers {
            norms.extend([&layer.attn_norm, &layer.ffn_norm]);
            for (name, matrix, rows, cols) in [
                ("attn_q", &layer.wq, q_dim, dim),
                ("attn_k", &layer.wk, kv_dim, dim),
                ("attn_v", &layer.wv, kv_dim, dim),
                ("attn_output", &layer.wo, dim, q_dim),
                ("ffn_gate", &layer.w_gate, ffn, dim),
                ("ffn_up", &layer.w_up, ffn, dim),
                ("ffn_down", &layer.w_down, dim, ffn),
            ] {
                matrix.check(name, rows, cols)?;
            }
        }
        if norms.iter().any(|norm| norm.len() != dim) {
            return Err(invalid(format!("norms must have {dim} values")));
        }

        // Reserve the context now, so that a context that is too long fails
        // here. Pages are only touched as tokens arrive.
        let mut kv = Vec::with_capacity(c.kv_layers());
        for _ in 0..c.kv_layers() {
            let mut set = KeyValues {
                keys: Vec::new(),
                values: Vec::new(),
            };
            for buffer in [&mut set.keys, &mut set.values] {
                buffer
                    .try_reserve_exact(c.max_seq_len * kv_dim)
                    .map_err(|_| {
                        invalid(format!(
                            "no memory for a {}-token context ({} bytes over {} loops)",
                            c.max_seq_len,
                            c.kv_bytes(c.max_seq_len),
                            c.num_loops
                        ))
                    })?;
            }
            kv.push(set);
        }
        let inv_freq = (0..c.head_dim / 2)
            .map(|i| f64::from(c.rope_theta).powf(-2.0 * i as f64 / c.head_dim as f64))
            .collect();
        Ok(Self {
            config,
            weights,
            kv,
            inv_freq,
            len: 0,
        })
    }

    pub fn config(&self) -> &NanbeigeConfig {
        &self.config
    }

    /// Tokens in the context.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Drop the context.
    pub fn reset(&mut self) {
        self.keep_prefix(0);
    }

    /// Keep the first `tokens` tokens of the context and drop the rest, in
    /// every loop. Returns how many were kept.
    pub fn keep_prefix(&mut self, tokens: usize) -> usize {
        self.len = self.len.min(tokens);
        let values = self.len * self.config.num_kv_heads * self.config.head_dim;
        for set in &mut self.kv {
            set.keys.truncate(values);
            set.values.truncate(values);
        }
        self.len
    }

    /// Bytes reserved for the keys and values of all loops.
    pub fn state_bytes(&self) -> u64 {
        self.config.kv_bytes(self.config.max_seq_len)
    }

    /// Run `tokens`, which start at position `start`, and return the logits
    /// after the last one.
    ///
    /// # Errors
    ///
    /// Returns an error, and leaves the context unchanged, when `tokens` is
    /// empty, holds an ID outside the vocabulary, does not continue the
    /// context, or does not fit in it.
    pub fn forward(&mut self, tokens: &[u32], start: usize) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(invalid("at least one token is required"));
        }
        if start != self.len {
            return Err(invalid(format!(
                "tokens start at position {start}, but the context holds {}",
                self.len
            )));
        }
        let end = start.saturating_add(tokens.len());
        if end > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: end,
                max: self.config.max_seq_len,
            });
        }
        if let Some(token) = tokens
            .iter()
            .find(|&&t| t as usize >= self.config.vocab_size)
        {
            return Err(invalid(format!(
                "token {token} is outside the {}-entry vocabulary",
                self.config.vocab_size
            )));
        }
        let mut hidden = Vec::new();
        for batch in tokens.chunks(MAX_BATCH) {
            hidden = self.run_layers(batch);
            self.len += batch.len();
        }
        let dim = self.config.hidden_dim;
        let last = &hidden[hidden.len() - dim..];
        // `run_layers` normalizes after every loop unless told to skip it.
        let last = if self.config.skip_loop_final_norm {
            self.normalize(last, &self.weights.output_norm)
        } else {
            last.to_vec()
        };
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding);
        let rows = self.config.vocab_size;
        Ok(match output {
            // As in `Model`, a Q8_0 output layer keeps its input in f32.
            Matrix::Packed(raw) if raw.format == WeightFormat::Q8_0 => {
                matvec_q8_0_dequant(&raw.data, &last, rows, dim)
            }
            _ => output.apply(&last, rows, dim, 1),
        })
    }

    /// RMSNorm of every `hidden_dim`-sized row.
    fn normalize(&self, input: &[f32], weight: &[f32]) -> Vec<f32> {
        let dim = self.config.hidden_dim;
        let mut out = vec![0.0; input.len()];
        for (x, o) in input.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            rmsnorm_into(x, weight, self.config.rms_norm_eps, o);
        }
        out
    }

    /// All loops over one batch of tokens at the end of the context. Returns
    /// one hidden row per token and appends to every key/value set.
    fn run_layers(&mut self, tokens: &[u32]) -> Vec<f32> {
        let c = self.config.clone();
        let (dim, ffn, n) = (c.hidden_dim, c.intermediate_dim, tokens.len());
        let (q_dim, kv_dim) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        let rotations = self.rotations(n);
        let shape = AttentionShape {
            n_q: n,
            n_kv: self.len + n,
            num_heads: c.num_heads,
            num_kv_heads: c.num_kv_heads,
            head_dim: c.head_dim,
            softcap: 0.0,
        };

        let mut x = vec![0.0; n * dim];
        for (row, &token) in x.chunks_exact_mut(dim).zip(tokens) {
            self.weights.token_embedding.row_into(token as usize, row);
        }
        for loop_index in 0..c.num_loops {
            for (i, layer) in self.weights.layers.iter().enumerate() {
                let normed = self.normalize(&x, &layer.attn_norm);
                let mut q = layer.wq.apply(&normed, q_dim, dim, n);
                let mut k = layer.wk.apply(&normed, kv_dim, dim, n);
                let v = layer.wv.apply(&normed, kv_dim, dim, n);
                rotate(&mut q, q_dim, c.head_dim, &rotations);
                rotate(&mut k, kv_dim, c.head_dim, &rotations);
                let set = &mut self.kv[loop_index * c.num_layers + i];
                set.keys.extend_from_slice(&k);
                set.values.extend_from_slice(&v);
                let mut attended = vec![0.0; n * q_dim];
                causal_attention(&q, &set.keys, &set.values, shape, &mut attended);
                add(&mut x, &layer.wo.apply(&attended, dim, q_dim, n));

                let normed = self.normalize(&x, &layer.ffn_norm);
                let gate = layer.w_gate.apply(&normed, ffn, dim, n);
                let up = layer.w_up.apply(&normed, ffn, dim, n);
                let mut activated = vec![0.0; n * ffn];
                silu_mul_into(&gate, &up, &mut activated);
                add(&mut x, &layer.w_down.apply(&activated, dim, ffn, n));
            }
            if !c.skip_loop_final_norm {
                x = self.normalize(&x, &self.weights.output_norm);
            }
        }
        x
    }

    /// (cos, sin) of every rotary pair for the next `count` positions.
    fn rotations(&self, count: usize) -> Vec<(f32, f32)> {
        (self.len..self.len + count)
            .flat_map(|position| {
                self.inv_freq.iter().map(move |freq| {
                    let (sin, cos) = (position as f64 * freq).sin_cos();
                    (cos as f32, sin as f32)
                })
            })
            .collect()
    }
}

/// Rotate the adjacent pairs of every head; one `row_len` row per position.
fn rotate(data: &mut [f32], row_len: usize, head_dim: usize, rotations: &[(f32, f32)]) {
    let pairs = head_dim / 2;
    for (row, rotation) in data
        .chunks_exact_mut(row_len)
        .zip(rotations.chunks_exact(pairs))
    {
        for head in row.chunks_exact_mut(head_dim) {
            for (pair, &(cos, sin)) in head.chunks_exact_mut(2).zip(rotation) {
                let (a, b) = (pair[0], pair[1]);
                pair[0] = a * cos - b * sin;
                pair[1] = a * sin + b * cos;
            }
        }
    }
}

fn add(x: &mut [f32], delta: &[f32]) {
    for (x, d) in x.iter_mut().zip(delta) {
        *x += d;
    }
}

/// System prompt the official chat template adds when there is none.
const DEFAULT_SYSTEM: &str = "你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。";

/// The official chat template for text messages without tools, with
/// `enable_thinking=false` and past reasoning kept (the template's default).
pub fn chat_prompt(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    if messages.first().is_none_or(|m| m.role != Role::System) {
        out.push_str(&format!("<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n"));
    }
    for message in messages {
        let content = &message.content;
        match message.role {
            Role::System => out.push_str(&format!("<|im_start|>system\n{content}<|im_end|>\n")),
            Role::User => out.push_str(&format!("<|im_start|>user\n{content}<|im_end|>\n")),
            Role::Assistant => {
                let (reasoning, answer) = match content.split_once("</think>") {
                    Some((before, _)) => (
                        before.rsplit("<think>").next().unwrap_or(before),
                        content.rsplit("</think>").next().unwrap_or(""),
                    ),
                    None => ("", content.as_str()),
                };
                out.push_str(&format!(
                    "<|im_start|>assistant\n<think>\n{}\n</think>\n\n{}<|im_end|>\n",
                    reasoning.trim(),
                    answer.trim()
                ));
            }
        }
    }
    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> NanbeigeConfig {
        NanbeigeConfig {
            vocab_size: 16,
            hidden_dim: 6,
            intermediate_dim: 10,
            num_layers: 2,
            num_loops: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            max_seq_len: 12,
            rope_theta: 1.2e8,
            rms_norm_eps: 1e-5,
            skip_loop_final_norm: false,
        }
    }

    /// Deterministic dense weights without a random number crate.
    fn weights(c: &NanbeigeConfig) -> NanbeigeWeights {
        let mut state = 7u32;
        let mut dense = |n: usize| {
            (0..n)
                .map(|_| {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    ((state >> 16) & 0x7fff) as f32 / 32_768.0 - 0.5
                })
                .collect::<Vec<f32>>()
        };
        let (dim, ffn) = (c.hidden_dim, c.intermediate_dim);
        let (q, kv) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        NanbeigeWeights {
            token_embedding: Matrix::Dense(dense(c.vocab_size * dim)),
            layers: (0..c.num_layers)
                .map(|_| NanbeigeLayer {
                    attn_norm: vec![1.0; dim],
                    wq: Matrix::Dense(dense(q * dim)),
                    wk: Matrix::Dense(dense(kv * dim)),
                    wv: Matrix::Dense(dense(kv * dim)),
                    wo: Matrix::Dense(dense(dim * q)),
                    ffn_norm: vec![1.0; dim],
                    w_gate: Matrix::Dense(dense(ffn * dim)),
                    w_up: Matrix::Dense(dense(ffn * dim)),
                    w_down: Matrix::Dense(dense(dim * ffn)),
                })
                .collect(),
            output_norm: vec![1.5; dim],
            output: None,
        }
    }

    #[test]
    fn bad_configurations_are_errors() {
        assert!(config().validate().is_ok());
        type Edit = fn(&mut NanbeigeConfig);
        let edits: [Edit; 14] = [
            |c| c.vocab_size = 0,
            |c| c.hidden_dim = 0,
            |c| c.num_layers = 0,
            |c| c.num_loops = 0,
            |c| c.num_loops = 257,
            |c| c.num_loops = usize::MAX,
            |c| c.num_kv_heads = 0,
            |c| c.num_kv_heads = 3,
            |c| c.head_dim = 3,
            |c| c.head_dim = usize::MAX - 1,
            |c| c.max_seq_len = usize::MAX,
            |c| c.rope_theta = f32::NAN,
            |c| c.rope_theta = 0.0,
            |c| c.rms_norm_eps = -1.0,
        ];
        for (i, edit) in edits.iter().enumerate() {
            let mut c = config();
            edit(&mut c);
            assert!(c.validate().is_err(), "case {i}");
        }
    }

    #[test]
    fn wrong_tensor_sizes_are_errors() {
        let c = config();
        let mut w = weights(&c);
        w.layers[1].wo = Matrix::Dense(vec![0.0; 5]);
        assert!(NanbeigeModel::new(c.clone(), w).is_err());
        let mut w = weights(&c);
        w.layers.pop();
        assert!(NanbeigeModel::new(c.clone(), w).is_err());
        let mut w = weights(&c);
        w.output_norm.pop();
        assert!(NanbeigeModel::new(c, w).is_err());
    }

    #[test]
    fn a_context_that_cannot_be_allocated_is_an_error() {
        let mut c = config();
        c.max_seq_len = usize::MAX / 1024;
        let w = weights(&c);
        assert!(NanbeigeModel::new(c, w).is_err());
    }

    #[test]
    fn invalid_calls_leave_the_context_unchanged() {
        let c = config();
        let mut model = NanbeigeModel::new(c.clone(), weights(&c)).unwrap();
        model.forward(&[1, 2, 3], 0).unwrap();
        assert!(model.forward(&[], 3).is_err());
        assert!(model.forward(&[1], 2).is_err());
        assert!(model.forward(&[1, 16], 3).is_err());
        assert!(matches!(
            model.forward(&[1; 10], 3),
            Err(ModelError::ContextLengthExceeded {
                current: 13,
                max: 12
            })
        ));
        assert_eq!(model.len(), 3);
        let after = model.forward(&[4], 3).unwrap();
        model.reset();
        assert_eq!(model.len(), 0);
        let fresh = model.forward(&[1, 2, 3, 4], 0).unwrap();
        for (a, b) in after.iter().zip(&fresh) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn every_loop_has_its_own_keys_and_values() {
        let c = config();
        // 2 layers x 2 loops x (keys + values) x 2 heads x 4 x f32.
        assert_eq!(c.kv_bytes(1), 2 * 2 * 2 * 2 * 4 * 4);
        let mut model = NanbeigeModel::new(c.clone(), weights(&c)).unwrap();
        assert_eq!(model.state_bytes(), c.kv_bytes(12));
        model.forward(&[1, 2, 3], 0).unwrap();
        assert_eq!(model.kv.len(), 4);
        assert!(model.kv.iter().all(|set| set.keys.len() == 3 * 8));
        assert_ne!(model.kv[0].keys, model.kv[2].keys);
        assert_eq!(model.keep_prefix(2), 2);
        assert_eq!(model.keep_prefix(9), 2);
        assert!(model.kv.iter().all(|set| set.values.len() == 2 * 8));
    }
}
