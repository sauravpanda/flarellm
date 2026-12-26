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

use super::gpu::{GpuAttention, GpuGraph, GpuMatrix, GpuOp};
use super::ArchGraph;
use crate::attention::{causal_attention, AttentionShape};
use crate::chat::{ChatMessage, Role};
use crate::error::ModelError;
use crate::model::{
    matvec_q8_0_dequant, raw_weight_cpu_dispatchable, rmsnorm_into, silu_mul_into, ComputeBackend,
    CpuBackend, GpuOutputHead, RawWeight, WeightFormat,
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
    /// Trained context.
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
        if u32::try_from(self.max_seq_len).is_err() {
            return Err(invalid("context length exceeds 32 bits"));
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
        // The largest scratch buffer.
        if widest
            .and_then(|w| w.checked_mul(MAX_BATCH))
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

    fn for_gpu(&self, rows: usize, cols: usize) -> GpuMatrix<'_> {
        match self {
            Matrix::Packed(raw) => GpuMatrix::Packed(raw),
            Matrix::Dense(data) => GpuMatrix::Dense { data, rows, cols },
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
#[derive(Default)]
struct KeyValues {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// A loaded model and its context.
pub struct NanbeigeModel {
    config: NanbeigeConfig,
    weights: NanbeigeWeights,
    /// Indexed by `loop * num_layers + layer`. Position `p` is in row
    /// `p % capacity`, so a full context replaces its oldest token.
    kv: Vec<KeyValues>,
    inv_freq: Vec<f64>,
    /// `inv_freq` for the GPU.
    inv_freq_f32: Vec<f32>,
    /// Positions the context can hold.
    capacity: usize,
    /// Tokens processed since the last reset: the next position.
    position: usize,
}

impl NanbeigeModel {
    /// Check the weights against `config`. [`ArchGraph::allocate`] sets the
    /// context length before the first token.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::InvalidConfig`] when the configuration or a
    /// tensor size is wrong.
    pub fn new(config: NanbeigeConfig, weights: NanbeigeWeights) -> Result<Self, ModelError> {
        config.validate()?;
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

        let inv_freq: Vec<f64> = (0..c.head_dim / 2)
            .map(|i| f64::from(c.rope_theta).powf(-2.0 * i as f64 / c.head_dim as f64))
            .collect();
        let kv = (0..c.kv_layers()).map(|_| KeyValues::default()).collect();
        Ok(Self {
            config,
            weights,
            kv,
            inv_freq_f32: inv_freq.iter().map(|&f| f as f32).collect(),
            inv_freq,
            capacity: 0,
            position: 0,
        })
    }

    /// Tokens in the context.
    fn len(&self) -> usize {
        self.position.min(self.capacity)
    }

    /// Logits for one normalized hidden row.
    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let (rows, dim) = (self.config.vocab_size, self.config.hidden_dim);
        let output = self
            .weights
            .output
            .as_ref()
            .unwrap_or(&self.weights.token_embedding);
        match output {
            // As in `Model`, a Q8_0 output layer keeps its input in f32.
            Matrix::Packed(raw) if raw.format == WeightFormat::Q8_0 => {
                matvec_q8_0_dequant(&raw.data, hidden, rows, dim)
            }
            _ => output.apply(hidden, rows, dim, 1),
        }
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
    /// one hidden row per token and stores its keys and values in every set.
    /// The batch must fit in the context, or be a single token.
    fn run_layers(&mut self, tokens: &[u32]) -> Vec<f32> {
        let c = self.config.clone();
        let (dim, ffn, n) = (c.hidden_dim, c.intermediate_dim, tokens.len());
        let (q_dim, kv_dim) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        let rotations = self.rotations(n);
        let shape = AttentionShape {
            n_q: n,
            n_kv: (self.position + n).min(self.capacity),
            num_heads: c.num_heads,
            num_kv_heads: c.num_kv_heads,
            head_dim: c.head_dim,
            softcap: 0.0,
        };

        let mut x = self.embed(tokens);
        for loop_index in 0..c.num_loops {
            for (i, layer) in self.weights.layers.iter().enumerate() {
                let normed = self.normalize(&x, &layer.attn_norm);
                let mut q = layer.wq.apply(&normed, q_dim, dim, n);
                let mut k = layer.wk.apply(&normed, kv_dim, dim, n);
                let v = layer.wv.apply(&normed, kv_dim, dim, n);
                rotate(&mut q, q_dim, c.head_dim, &rotations);
                rotate(&mut k, kv_dim, c.head_dim, &rotations);
                let set = &mut self.kv[loop_index * c.num_layers + i];
                let row = self.position % self.capacity * kv_dim;
                store(&mut set.keys, row, &k);
                store(&mut set.values, row, &v);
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

    /// One embedding row per token.
    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let dim = self.config.hidden_dim;
        let mut x = vec![0.0; tokens.len() * dim];
        for (row, &token) in x.chunks_exact_mut(dim).zip(tokens) {
            self.weights.token_embedding.row_into(token as usize, row);
        }
        x
    }

    /// (cos, sin) of every rotary pair for the next `count` positions.
    fn rotations(&self, count: usize) -> Vec<(f32, f32)> {
        (self.position..self.position + count)
            .flat_map(|position| {
                self.inv_freq.iter().map(move |freq| {
                    let (sin, cos) = (position as f64 * freq).sin_cos();
                    (cos as f32, sin as f32)
                })
            })
            .collect()
    }
}

impl ArchGraph for NanbeigeModel {
    fn allocate(&mut self, max_seq_len: usize) {
        self.reset();
        self.capacity = max_seq_len.max(1);
        let values = self
            .capacity
            .saturating_mul(self.config.num_kv_heads * self.config.head_dim);
        for set in &mut self.kv {
            for buffer in [&mut set.keys, &mut set.values] {
                *buffer = Vec::new();
                // If this much cannot be reserved (a trained context of
                // 524,288 tokens needs 184 GB), the buffer grows on demand.
                let _ = buffer.try_reserve_exact(values);
            }
        }
    }

    fn forward(&mut self, tokens: &[u32], start: usize) -> Vec<f32> {
        debug_assert_eq!(start, self.position, "chunks must continue the context");
        let mut hidden = Vec::new();
        let mut rest = tokens;
        while !rest.is_empty() {
            // Once the context is full, every token drops the oldest one.
            let free = self.capacity.saturating_sub(self.position).max(1);
            let (batch, after) = rest.split_at(rest.len().min(free).min(MAX_BATCH));
            hidden = self.run_layers(batch);
            self.position += batch.len();
            rest = after;
        }
        let last = &hidden[hidden.len() - self.config.hidden_dim..];
        // `run_layers` normalizes after every loop unless told to skip it.
        if self.config.skip_loop_final_norm {
            self.logits(&self.normalize(last, &self.weights.output_norm))
        } else {
            self.logits(last)
        }
    }

    fn reset(&mut self) {
        self.position = 0;
        for set in &mut self.kv {
            set.keys.clear();
            set.values.clear();
        }
    }

    fn keep_prefix(&mut self, len: usize) -> usize {
        if len >= self.len() {
            return self.len();
        }
        if self.position > self.capacity {
            // The first tokens are gone, so no shorter prefix is left.
            self.reset();
            return 0;
        }
        self.position = len;
        let values = len * self.config.num_kv_heads * self.config.head_dim;
        for set in &mut self.kv {
            set.keys.truncate(values);
            set.values.truncate(values);
        }
        len
    }

    fn state_bytes(&self) -> u64 {
        self.kv
            .iter()
            .map(|set| (set.keys.capacity() + set.values.capacity()) as u64)
            .sum::<u64>()
            * std::mem::size_of::<f32>() as u64
    }

    fn gpu_input(&self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        Ok(self.embed(tokens))
    }

    fn gpu_graph(&self) -> Option<GpuGraph<'_>> {
        let (c, w) = (&self.config, &self.weights);
        let (dim, ffn, eps) = (c.hidden_dim, c.intermediate_dim, c.rms_norm_eps);
        let (q_dim, kv_dim) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        let head = match w.output.as_ref().unwrap_or(&w.token_embedding) {
            Matrix::Packed(raw) => GpuOutputHead::Packed(raw),
            Matrix::Dense(data) => GpuOutputHead::F32(data),
        };
        let mut g = GpuGraph::new(dim, &w.output_norm, eps, head);
        // Intermediate buffers, shared by all layers; `x` is the residual stream.
        let mut x = g.hidden;
        let mut normed = g.scratch(dim);
        let y = g.scratch(dim);
        let [q, attended] = [0; 2].map(|_| g.scratch(q_dim));
        let [k, v] = [0; 2].map(|_| g.scratch(kv_dim));
        let [gate, up, mixed] = [0; 3].map(|_| g.scratch(ffn));
        let inv_freqs = g.vector(&self.inv_freq_f32);
        let loop_norm = g.vector(&w.output_norm);
        // Every weight is added once; all loops refer to it.
        let layers: Vec<_> = w
            .layers
            .iter()
            .map(|layer| {
                let norms = [&layer.attn_norm, &layer.ffn_norm].map(|norm| g.vector(norm));
                let matrices = [
                    layer.wq.for_gpu(q_dim, dim),
                    layer.wk.for_gpu(kv_dim, dim),
                    layer.wv.for_gpu(kv_dim, dim),
                    layer.wo.for_gpu(dim, q_dim),
                    layer.w_gate.for_gpu(ffn, dim),
                    layer.w_up.for_gpu(ffn, dim),
                    layer.w_down.for_gpu(dim, ffn),
                ]
                .map(|matrix| g.matrix(matrix));
                (norms, matrices)
            })
            .collect();

        for loop_index in 0..c.num_loops {
            if loop_index > 0 && !c.skip_loop_final_norm {
                g.ops.push(GpuOp::RmsNorm {
                    weight: loop_norm,
                    input: x,
                    output: normed,
                    eps,
                });
                std::mem::swap(&mut x, &mut normed);
            }
            for &([attn_norm, ffn_norm], [wq, wk, wv, wo, w_gate, w_up, w_down]) in &layers {
                // Keys and values belong to this loop and layer alone.
                let [keys, values] = [0; 2].map(|_| g.state(self.capacity, kv_dim, true));
                let norm = |weight| GpuOp::RmsNorm {
                    weight,
                    input: x,
                    output: normed,
                    eps,
                };
                let mat_mul = |matrix, input, output| GpuOp::MatMul {
                    matrix,
                    input,
                    output,
                };
                g.ops.extend([
                    norm(attn_norm),
                    mat_mul(wq, normed, q),
                    mat_mul(wk, normed, k),
                    mat_mul(wv, normed, v),
                    GpuOp::RopePairs { inv_freqs, data: q },
                    GpuOp::RopePairs { inv_freqs, data: k },
                    GpuOp::Append {
                        input: k,
                        state: keys,
                    },
                    GpuOp::Append {
                        input: v,
                        state: values,
                    },
                    GpuOp::Attention(GpuAttention {
                        query: q,
                        keys,
                        values,
                        output: attended,
                        num_heads: c.num_heads,
                        num_kv_heads: c.num_kv_heads,
                        head_dim: c.head_dim,
                        window: self.capacity,
                        scale: 1.0 / (c.head_dim as f32).sqrt(),
                    }),
                    mat_mul(wo, attended, y),
                    GpuOp::Add { input: y, data: x },
                    norm(ffn_norm),
                    mat_mul(w_gate, normed, gate),
                    mat_mul(w_up, normed, up),
                    GpuOp::SiluMul {
                        gate,
                        up,
                        output: mixed,
                    },
                    mat_mul(w_down, mixed, y),
                    GpuOp::Add { input: y, data: x },
                ]);
            }
        }
        // The output head starts with the norm of the last loop.
        g.hidden = x;
        Some(g)
    }
}

/// Write `rows` at `offset`: at the end of `buffer`, or over older rows.
fn store(buffer: &mut Vec<f32>, offset: usize, rows: &[f32]) {
    if offset == buffer.len() {
        buffer.extend_from_slice(rows);
    } else {
        buffer[offset..offset + rows.len()].copy_from_slice(rows);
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
            for (i, &(cos, sin)) in rotation.iter().enumerate() {
                let (a, b) = (head[2 * i], head[2 * i + 1]);
                head[2 * i] = a * cos - b * sin;
                head[2 * i + 1] = a * sin + b * cos;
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

    fn model(context: usize) -> NanbeigeModel {
        let c = config();
        let mut model = NanbeigeModel::new(c.clone(), weights(&c)).unwrap();
        model.allocate(context);
        model
    }

    fn assert_close(a: &[f32], b: &[f32]) {
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn a_context_too_long_to_reserve_grows_on_demand() {
        let mut huge = model(usize::MAX);
        assert_eq!(huge.state_bytes(), 0);
        assert_close(&huge.forward(&[1, 2], 0), &model(12).forward(&[1, 2], 0));
        assert!(huge.state_bytes() > 0);
    }

    /// Attention sees the newest `context` tokens at their own positions,
    /// however the tokens were split.
    #[test]
    fn a_full_context_drops_the_oldest_token() {
        let tokens: Vec<u32> = (0..15).map(|i| (i * 5 + 2) % 16).collect();
        let mut whole = model(6);
        let expected = whole.forward(&tokens, 0);
        let mut single = model(6);
        let mut last = Vec::new();
        for (i, token) in tokens.iter().enumerate() {
            last = single.forward(&[*token], i);
        }
        assert_close(&expected, &last);
        let mut unbounded = model(20);
        let all = unbounded.forward(&tokens, 0);
        assert!(all.iter().zip(&last).any(|(a, b)| (a - b).abs() > 1e-3));
        assert!(single.kv.iter().all(|set| set.keys.len() == 6 * 8));

        // One layer and loop: only the window can influence the last token.
        let c = NanbeigeConfig {
            num_layers: 1,
            num_loops: 1,
            ..config()
        };
        let run = |tokens: &[u32]| {
            let mut model = NanbeigeModel::new(c.clone(), weights(&c)).unwrap();
            model.allocate(6);
            model.forward(tokens, 0)
        };
        let mut old = tokens.clone();
        old[8] = 0; // the last token sees positions 9 to 14
        assert_close(&run(&tokens), &run(&old));
        old[9] = 1;
        let changed = run(&old);
        assert!(run(&tokens)
            .iter()
            .zip(&changed)
            .any(|(a, b)| (a - b).abs() > 1e-3));

        // Its length can be kept; an earlier prefix is gone.
        assert_eq!(single.keep_prefix(6), 6);
        assert_eq!(single.keep_prefix(5), 0);
        assert_close(&single.forward(&[1, 2], 0), &model(6).forward(&[1, 2], 0));
    }

    /// Loops add keys, values and operations, but no weights.
    #[test]
    fn gpu_loops_share_the_weights_and_keep_their_own_state() {
        let describe = |num_loops: usize, skip_loop_final_norm: bool| {
            let c = NanbeigeConfig {
                num_loops,
                skip_loop_final_norm,
                ..config()
            };
            let mut model = NanbeigeModel::new(c.clone(), weights(&c)).unwrap();
            model.allocate(12);
            let graph = model.gpu_graph().unwrap();
            graph.validate().unwrap();
            let mut appended: Vec<_> = graph
                .ops
                .iter()
                .filter_map(|op| match op {
                    GpuOp::Append { state, .. } => Some(state.0),
                    _ => None,
                })
                .collect();
            // Every buffer is written by exactly one operation.
            appended.sort_unstable();
            assert_eq!(appended, (0..graph.state.len()).collect::<Vec<_>>());
            let norms = graph.ops.iter();
            let norms = norms
                .filter(|op| matches!(op, GpuOp::RmsNorm { .. }))
                .count();
            (
                graph.matrices.len(),
                graph.vectors.len(),
                graph.state.len(),
                norms,
            )
        };
        // 2 layers of 7 matrices and 2 norms; frequencies and the output norm.
        // The last loop's norm is part of the output head.
        assert_eq!(describe(1, false), (14, 6, 4, 4));
        assert_eq!(describe(2, false), (14, 6, 8, 8 + 1));
        assert_eq!(describe(3, false), (14, 6, 12, 12 + 2));
        assert_eq!(describe(3, true), (14, 6, 12, 12));
    }

    #[test]
    fn every_loop_has_its_own_keys_and_values() {
        // 2 layers x 2 loops x (keys + values) x 2 heads x 4 x f32.
        assert_eq!(config().kv_layers(), 4);
        let mut model = model(12);
        assert_eq!(model.state_bytes(), 12 * 2 * 2 * 2 * 2 * 4 * 4);
        model.forward(&[1, 2, 3], 0);
        assert_eq!(model.kv.len(), 4);
        assert!(model.kv.iter().all(|set| set.keys.len() == 3 * 8));
        assert_ne!(model.kv[0].keys, model.kv[2].keys);
        assert_eq!(model.keep_prefix(2), 2);
        assert_eq!(model.keep_prefix(9), 2);
        assert!(model.kv.iter().all(|set| set.values.len() == 2 * 8));
    }
}
