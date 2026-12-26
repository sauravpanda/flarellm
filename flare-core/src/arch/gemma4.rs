//! Gemma 4 dense text models (E2B layout): per-layer input embeddings,
//! sliding-window and global attention, and key/value sharing across the last
//! layers.
//!
//! The maths follows llama.cpp's `src/models/gemma4.cpp`; the reference tests
//! are in `flare-loader/tests/gemma4.rs`. Mixture-of-experts variants, vision
//! and audio are not implemented.
//!
//! Layers `0..num_kv_layers` write keys and values. Every later layer reads
//! the cache of the last writing layer of its own kind, so those layers are
//! only evaluated for the token whose logits are needed.

// `is_multiple_of` needs Rust 1.87; the MSRV is 1.85.
#![allow(unknown_lints, clippy::manual_is_multiple_of)]

mod chat;
mod tokenizer;

pub use chat::format_gemma4;
pub use tokenizer::{Gemma4Tokenizer, Gemma4Vocab, GEMMA4_END_TOKENS};

use std::f32::consts::FRAC_1_SQRT_2;

use crate::arch::gpu::{GpuAttention, GpuGraph, GpuLastToken, GpuMatrix, GpuOp};
use crate::arch::ArchGraph;
use crate::error::ModelError;
use crate::model::{
    raw_weight_cpu_dispatchable, ComputeBackend, CpuBackend, GpuOutputHead, RawWeight, WeightFormat,
};

/// Tokens evaluated together. Longer inputs are split, which bounds scratch
/// memory and how much history a sliding layer must keep.
const MAX_BATCH: usize = 256;

/// Decodes single rows of a large table, so the table itself can stay packed
/// (and memory-mapped, or in a file).
pub trait RowTable: Send + Sync {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    /// Decode `row` into `out`, which holds [`Self::cols`] values.
    ///
    /// # Errors
    /// [`ModelError::WeightRead`] if the row cannot be read. Tables in memory
    /// never fail.
    ///
    /// # Panics
    /// Panics if `row` is outside the table.
    fn row_into(&self, row: usize, out: &mut [f32]) -> Result<(), ModelError>;
}

/// A weight matrix: `rows` outputs from `cols` inputs.
pub enum Matrix {
    Dense {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    /// Packed GGUF blocks with a CPU kernel (Q8_0, Q4_0, Q4_1, Q4_K, Q6_K).
    Packed(RawWeight),
}

impl Matrix {
    fn shape(&self) -> (usize, usize) {
        match self {
            Self::Dense { rows, cols, .. } => (*rows, *cols),
            Self::Packed(w) => (
                w.num_rows,
                w.blocks_per_row
                    .saturating_mul(w.format.weights_per_block()),
            ),
        }
    }

    fn check(&self, name: &str, rows: usize, cols: usize) -> Result<(), ModelError> {
        if self.shape() != (rows, cols) {
            return Err(ModelError::InvalidWeights(format!(
                "{name} is {:?}, expected {:?}",
                self.shape(),
                (rows, cols)
            )));
        }
        let complete = match self {
            Self::Dense { data, .. } => rows.checked_mul(cols) == Some(data.len()),
            // The kernels take their input in blocks of 32 values.
            Self::Packed(w) => {
                raw_weight_cpu_dispatchable(w)
                    && cols % 32 == 0
                    && w.blocks_per_row
                        .checked_mul(block_bytes(w.format))
                        .and_then(|row| row.checked_mul(rows))
                        == Some(w.data.len())
            }
        };
        if !complete {
            return Err(ModelError::InvalidWeights(format!(
                "{name} has the wrong data length or an unsupported format"
            )));
        }
        Ok(())
    }

    fn for_gpu(&self) -> GpuMatrix<'_> {
        match self {
            Self::Dense { data, rows, cols } => GpuMatrix::Dense {
                data,
                rows: *rows,
                cols: *cols,
            },
            Self::Packed(raw) => GpuMatrix::Packed(raw),
        }
    }

    /// Multiply each of the `batch` rows of `input`; returns `[batch][rows]`.
    fn apply(&self, input: &[f32], batch: usize) -> Vec<f32> {
        match self {
            Self::Dense { data, rows, cols } => {
                let mut out = vec![0.0; batch * rows];
                for (x, y) in input.chunks_exact(*cols).zip(out.chunks_exact_mut(*rows)) {
                    for_each_chunk(y, 64, rows * cols, |first, y| {
                        for (i, y) in y.iter_mut().enumerate() {
                            let row = first * 64 + i;
                            *y = dot(&data[row * cols..(row + 1) * cols], x);
                        }
                    });
                }
                out
            }
            Self::Packed(w) => CpuBackend.batched_dequant_matmul(w, input, batch),
        }
    }
}

fn block_bytes(format: WeightFormat) -> usize {
    match format {
        WeightFormat::Q8_0 => 34,
        WeightFormat::Q4_0 => 18,
        WeightFormat::Q4_1 => 20,
        WeightFormat::Q4K => 144,
        WeightFormat::Q6K => 210,
        // Refused by `raw_weight_cpu_dispatchable` before this matters.
        _ => 0,
    }
}

/// Model dimensions. Per-layer lists have one entry per layer.
#[derive(Debug, Clone, PartialEq)]
pub struct Gemma4Config {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    /// Width of the per-layer input embedding (256 for E2B).
    pub per_layer_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: Vec<usize>,
    pub ffn_dims: Vec<usize>,
    /// `true` for sliding-window layers, `false` for global ones.
    pub sliding: Vec<bool>,
    /// Layers that write keys and values; the rest reuse them.
    pub num_kv_layers: usize,
    pub sliding_window: usize,
    pub head_dim_sliding: usize,
    pub head_dim_global: usize,
    pub rope_theta_sliding: f32,
    pub rope_theta_global: f32,
    pub rms_norm_eps: f32,
    /// `cap * tanh(logit / cap)`; `None` leaves logits unchanged.
    pub final_logit_softcap: Option<f32>,
    /// Longest context: the trained length, or what [`ArchGraph::allocate`]
    /// was given.
    pub max_seq_len: usize,
}

impl Gemma4Config {
    pub fn num_layers(&self) -> usize {
        self.sliding.len()
    }

    pub fn head_dim(&self, layer: usize) -> usize {
        if self.sliding[layer] {
            self.head_dim_sliding
        } else {
            self.head_dim_global
        }
    }

    /// The layer whose keys and values `layer` attends to.
    pub fn kv_source(&self, layer: usize) -> usize {
        if layer < self.num_kv_layers {
            layer
        } else if self.sliding[layer] {
            self.num_kv_layers - 2
        } else {
            self.num_kv_layers - 1
        }
    }

    /// Positions a layer's cache holds. Sliding layers keep a second window so
    /// that a recent part of the context can still be reused.
    fn cache_capacity(&self, layer: usize) -> usize {
        if self.sliding[layer] {
            self.sliding_window
                .saturating_add(self.sliding_window.max(MAX_BATCH))
                .min(self.max_seq_len)
        } else {
            self.max_seq_len
        }
    }

    /// Check every dimension the forward pass relies on.
    pub fn validate(&self) -> Result<(), ModelError> {
        let err = |message: String| Err(ModelError::InvalidConfig(format!("gemma4: {message}")));
        let layers = self.num_layers();
        if self.num_kv_heads.len() != layers || self.ffn_dims.len() != layers {
            return err("per-layer lists differ in length".into());
        }
        // Bounds keep every product below in range, also on 32-bit targets.
        for (name, value, max) in [
            ("layer count", layers, 1 << 10),
            ("vocabulary size", self.vocab_size, 1 << 24),
            ("embedding length", self.hidden_dim, 1 << 16),
            ("per-layer embedding length", self.per_layer_dim, 1 << 12),
            ("head count", self.num_heads, 1 << 10),
            ("sliding head size", self.head_dim_sliding, 1 << 12),
            ("global head size", self.head_dim_global, 1 << 12),
            ("sliding window", self.sliding_window, 1 << 24),
            ("context length", self.max_seq_len, 1 << 24),
        ] {
            if value == 0 || value > max {
                return err(format!("{name} {value} is out of range"));
            }
        }
        for (layer, (&kv, &ffn)) in self.num_kv_heads.iter().zip(&self.ffn_dims).enumerate() {
            if kv == 0 || self.num_heads % kv != 0 {
                return err(format!(
                    "layer {layer}: {} heads cannot share {kv} key/value heads",
                    self.num_heads
                ));
            }
            if ffn == 0 || ffn > 1 << 20 {
                return err(format!(
                    "layer {layer}: feed-forward length {ffn} is out of range"
                ));
            }
        }
        if self.head_dim_sliding % 2 != 0 || self.head_dim_global % 2 != 0 {
            return err("head sizes must be even".into());
        }
        if self.num_kv_layers == 0 || self.num_kv_layers > layers {
            return err(format!(
                "{} of {layers} layers have keys and values",
                self.num_kv_layers
            ));
        }
        for layer in self.num_kv_layers..layers {
            let source = self
                .num_kv_layers
                .checked_sub(if self.sliding[layer] { 2 } else { 1 });
            let compatible = source.is_some_and(|source| {
                self.sliding[source] == self.sliding[layer]
                    && self.num_kv_heads[source] == self.num_kv_heads[layer]
            });
            if !compatible {
                return err(format!(
                    "layer {layer} cannot share the keys and values of layer {source:?}"
                ));
            }
        }
        for (name, value) in [
            ("sliding rope base", self.rope_theta_sliding),
            ("global rope base", self.rope_theta_global),
            ("norm epsilon", self.rms_norm_eps),
            ("logit cap", self.final_logit_softcap.unwrap_or(1.0)),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return err(format!("{name} {value} must be positive"));
            }
        }
        Ok(())
    }

    /// Bytes of keys and values allocated for `max_seq_len`, without building
    /// a model. Saturates.
    pub fn kv_cache_bytes(&self) -> u64 {
        (0..self.num_kv_layers.min(self.num_layers()))
            .map(|layer| {
                (self.cache_capacity(layer) as u64)
                    .saturating_mul((self.num_kv_heads[layer] * self.head_dim(layer)) as u64)
                    .saturating_mul(2 * size_of::<f32>() as u64)
            })
            .fold(0, u64::saturating_add)
    }
}

/// Keys and values of a layer that writes them.
pub struct KvProjection {
    pub wk: Matrix,
    pub wv: Matrix,
    pub k_norm: Vec<f32>,
}

pub struct Gemma4Layer {
    pub attn_norm: Vec<f32>,
    pub wq: Matrix,
    pub q_norm: Vec<f32>,
    /// `Some` exactly for layers below `num_kv_layers`.
    pub kv: Option<KvProjection>,
    pub wo: Matrix,
    pub post_attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: Matrix,
    pub w_up: Matrix,
    pub w_down: Matrix,
    pub post_ffn_norm: Vec<f32>,
    pub per_layer_gate: Matrix,
    pub per_layer_proj: Matrix,
    pub per_layer_post_norm: Vec<f32>,
    pub output_scale: f32,
}

pub struct Gemma4Weights {
    pub token_embedding: Box<dyn RowTable>,
    /// Output projection; for tied files, the same bytes as the embedding.
    pub output: Matrix,
    /// `[vocab][layers * per_layer_dim]`.
    pub per_layer_embedding: Box<dyn RowTable>,
    /// Projects a token embedding to `layers * per_layer_dim`.
    pub per_layer_model_proj: Matrix,
    pub per_layer_proj_norm: Vec<f32>,
    /// Divisors of the global layers' rotary frequencies (`head_dim / 2`).
    pub rope_factors: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Gemma4Layer>,
}

/// Keys and values of one layer, in a ring indexed by `position % capacity`.
struct LayerCache {
    keys: Vec<f32>,
    values: Vec<f32>,
    capacity: usize,
    /// Values per position.
    width: usize,
    /// Positions a token attends to, including its own.
    window: usize,
}

/// A loaded Gemma 4 text model with its conversation state.
pub struct Gemma4Model {
    config: Gemma4Config,
    weights: Gemma4Weights,
    /// One cache per layer below `num_kv_layers`, once allocated.
    caches: Vec<LayerCache>,
    freqs_sliding: Vec<f64>,
    freqs_global: Vec<f64>,
    /// The two tables above for a GPU, which has no f64.
    freqs_sliding_f32: Vec<f32>,
    freqs_global_f32: Vec<f32>,
    /// Weights of a norm without any, for the longer head.
    ones: Vec<f32>,
    position: usize,
    /// End of the furthest position written since the last reset. A cache has
    /// overwritten everything older than this minus its capacity.
    written: usize,
    error: Option<ModelError>,
}

impl Gemma4Model {
    /// Check that `weights` match `config`. State comes from
    /// [`ArchGraph::allocate`].
    pub fn new(config: Gemma4Config, weights: Gemma4Weights) -> Result<Self, ModelError> {
        config.validate()?;
        check_weights(&config, &weights)?;
        let freqs = |theta: f32, head_dim: usize| -> Vec<f64> {
            (0..head_dim / 2)
                .map(|i| f64::from(theta).powf(-2.0 * i as f64 / head_dim as f64))
                .collect()
        };
        let freqs_sliding = freqs(config.rope_theta_sliding, config.head_dim_sliding);
        let freqs_global: Vec<f64> = freqs(config.rope_theta_global, config.head_dim_global)
            .into_iter()
            .zip(&weights.rope_factors)
            .map(|(freq, &factor)| freq / f64::from(factor))
            .collect();
        let to_f32 = |freqs: &[f64]| freqs.iter().map(|&f| f as f32).collect();
        Ok(Self {
            freqs_sliding_f32: to_f32(&freqs_sliding),
            freqs_global_f32: to_f32(&freqs_global),
            ones: vec![1.0; config.head_dim_sliding.max(config.head_dim_global)],
            config,
            weights,
            caches: Vec::new(),
            freqs_sliding,
            freqs_global,
            position: 0,
            written: 0,
            error: None,
        })
    }

    /// How many tokens can be processed together at the current position. A
    /// batch is stored before it is read, so it must not overwrite positions
    /// its first token still attends to.
    fn batch_limit(&self) -> usize {
        let limit = |cache: &LayerCache| {
            let before_wrap = cache.capacity.saturating_sub(self.position);
            before_wrap.max(cache.capacity - cache.window + 1)
        };
        self.caches.iter().map(limit).fold(MAX_BATCH, usize::min)
    }

    /// Run one batch at `self.position`. Returns the last token's normalized
    /// hidden state if `want_output`, else only fills the caches.
    ///
    /// Tables are read first, so an error leaves the caches unchanged.
    fn forward_batch(&mut self, tokens: &[u32], want_output: bool) -> Result<Vec<f32>, ModelError> {
        let (config, weights) = (&self.config, &self.weights);
        let (dim, eps) = (config.hidden_dim, config.rms_norm_eps);
        let mut hidden = vec![0.0; tokens.len() * dim];
        for (&token, row) in tokens.iter().zip(hidden.chunks_exact_mut(dim)) {
            scaled_row(&*weights.token_embedding, token, row)?;
        }
        let mut per_layer = self.per_layer_inputs(tokens, &hidden)?;
        let mut start = self.position;

        for (index, layer) in weights.layers.iter().enumerate() {
            if index == config.num_kv_layers {
                // No later layer writes state, so other tokens are finished.
                if !want_output {
                    return Ok(Vec::new());
                }
                hidden.drain(..hidden.len() - dim);
                let row = config.num_layers() * config.per_layer_dim;
                per_layer.drain(..per_layer.len() - row);
                start = self.position + tokens.len() - 1;
            }
            let batch = hidden.len() / dim;
            let head_dim = config.head_dim(index);
            let freqs = if config.sliding[index] {
                &self.freqs_sliding
            } else {
                &self.freqs_global
            };

            // Attention.
            let normed = rms_norm(&hidden, &layer.attn_norm, eps);
            let mut queries = layer.wq.apply(&normed, batch);
            rms_norm_in_place(&mut queries, Some(&layer.q_norm), head_dim, eps);
            rotate(&mut queries, head_dim, config.num_heads, start, freqs);
            if let Some(kv) = &layer.kv {
                let mut keys = kv.wk.apply(&normed, batch);
                let mut values = kv.wv.apply(&normed, batch);
                rms_norm_in_place(&mut keys, Some(&kv.k_norm), head_dim, eps);
                rms_norm_in_place(&mut values, None, head_dim, eps);
                rotate(
                    &mut keys,
                    head_dim,
                    config.num_kv_heads[index],
                    start,
                    freqs,
                );
                self.caches[index].write(start, &keys, &values);
            }
            let attended = self.caches[config.kv_source(index)].attend(
                &queries,
                start,
                config.num_heads,
                head_dim,
            );
            let mut out = layer.wo.apply(&attended, batch);
            rms_norm_in_place(&mut out, Some(&layer.post_attn_norm), dim, eps);
            add(&mut hidden, &out);

            // Feed-forward.
            let normed = rms_norm(&hidden, &layer.ffn_norm, eps);
            let mut gate = layer.w_gate.apply(&normed, batch);
            let up = layer.w_up.apply(&normed, batch);
            gelu_mul(&mut gate, &up);
            let mut out = layer.w_down.apply(&gate, batch);
            rms_norm_in_place(&mut out, Some(&layer.post_ffn_norm), dim, eps);
            add(&mut hidden, &out);

            // Per-layer input.
            let mut gate = layer.per_layer_gate.apply(&hidden, batch);
            let width = config.per_layer_dim;
            let inputs: Vec<f32> = per_layer
                .chunks_exact(config.num_layers() * width)
                .flat_map(|token| &token[index * width..(index + 1) * width])
                .copied()
                .collect();
            gelu_mul(&mut gate, &inputs);
            let mut out = layer.per_layer_proj.apply(&gate, batch);
            rms_norm_in_place(&mut out, Some(&layer.per_layer_post_norm), dim, eps);
            add(&mut hidden, &out);
            hidden.iter_mut().for_each(|v| *v *= layer.output_scale);
        }
        if !want_output {
            return Ok(Vec::new());
        }
        let last = &hidden[hidden.len() - dim..];
        Ok(rms_norm(last, &weights.output_norm, eps))
    }

    /// `[token][layer][per_layer_dim]` inputs, from the per-layer table and a
    /// projection of the scaled token embeddings.
    fn per_layer_inputs(&self, tokens: &[u32], embedded: &[f32]) -> Result<Vec<f32>, ModelError> {
        let (config, weights) = (&self.config, &self.weights);
        let width = config.per_layer_dim;
        let mut out = weights.per_layer_model_proj.apply(embedded, tokens.len());
        let scale = 1.0 / (config.hidden_dim as f32).sqrt();
        out.iter_mut().for_each(|v| *v *= scale);
        rms_norm_in_place(
            &mut out,
            Some(&weights.per_layer_proj_norm),
            width,
            config.rms_norm_eps,
        );
        let mut row = vec![0.0; config.num_layers() * width];
        for (&token, out) in tokens.iter().zip(out.chunks_exact_mut(row.len())) {
            per_layer_row(&*weights.per_layer_embedding, token, width, &mut row)?;
            for (o, &r) in out.iter_mut().zip(&row) {
                *o = (*o + r) * FRAC_1_SQRT_2;
            }
        }
        Ok(out)
    }
}

impl ArchGraph for Gemma4Model {
    fn allocate(&mut self, max_seq_len: usize) {
        self.config.max_seq_len = max_seq_len.max(1);
        self.reset();
        self.caches = (0..self.config.num_kv_layers)
            .map(|layer| {
                let width = self.config.num_kv_heads[layer] * self.config.head_dim(layer);
                let capacity = self.config.cache_capacity(layer);
                let window = if self.config.sliding[layer] {
                    self.config.sliding_window.min(capacity)
                } else {
                    capacity
                };
                LayerCache {
                    keys: vec![0.0; capacity * width],
                    values: vec![0.0; capacity * width],
                    capacity,
                    width,
                    window,
                }
            })
            .collect();
    }

    /// # Panics
    /// Panics if a token is outside the vocabulary, as the shared graph does.
    fn forward(&mut self, tokens: &[u32], start: usize) -> Vec<f32> {
        assert_eq!(start, self.position, "tokens must continue the context");
        let mut hidden = Vec::new();
        let mut rest = tokens;
        while !rest.is_empty() {
            let (batch, later) = rest.split_at(rest.len().min(self.batch_limit()));
            hidden = match self.forward_batch(batch, later.is_empty()) {
                Ok(hidden) => hidden,
                Err(error) => {
                    self.error = Some(error);
                    return vec![0.0; self.config.vocab_size];
                }
            };
            self.position += batch.len();
            self.written = self.written.max(self.position);
            rest = later;
        }
        let mut logits = self.weights.output.apply(&hidden, 1);
        if let Some(cap) = self.config.final_logit_softcap {
            for logit in &mut logits {
                *logit = cap * (*logit / cap).tanh();
            }
        }
        logits
    }

    fn take_error(&mut self) -> Option<ModelError> {
        self.error.take()
    }

    fn reset(&mut self) {
        self.position = 0;
        self.written = 0;
        self.error = None;
    }

    /// Caches discard old positions, so a prefix that ends too far back cannot
    /// be continued: then nothing is kept.
    fn keep_prefix(&mut self, len: usize) -> usize {
        if len < self.position {
            // The next token attends to the window that ends with it.
            let usable = self.caches.iter().all(|cache| {
                let oldest = self.written.saturating_sub(cache.capacity);
                oldest <= (len + 1).saturating_sub(cache.window)
            });
            if usable {
                self.position = len;
            } else {
                self.reset();
            }
        }
        self.position
    }

    fn state_bytes(&self) -> u64 {
        let values = |c: &LayerCache| (c.keys.len() + c.values.len()) as u64;
        self.caches.iter().map(values).sum::<u64>() * size_of::<f32>() as u64
    }

    /// A row holds the scaled token embedding, then the token's row of the
    /// per-layer table.
    fn gpu_input(&self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        let (config, weights) = (&self.config, &self.weights);
        let (dim, width) = (config.hidden_dim, config.per_layer_dim);
        let row = dim + config.num_layers() * width;
        let mut input = vec![0.0; tokens.len() * row];
        for (&token, row) in tokens.iter().zip(input.chunks_exact_mut(row)) {
            let (hidden, per_layer) = row.split_at_mut(dim);
            scaled_row(&*weights.token_embedding, token, hidden)?;
            per_layer_row(&*weights.per_layer_embedding, token, width, per_layer)?;
        }
        Ok(input)
    }

    fn gpu_graph(&self) -> Option<GpuGraph<'_>> {
        let (c, w) = (&self.config, &self.weights);
        let (dim, width, eps) = (c.hidden_dim, c.per_layer_dim, c.rms_norm_eps);
        let head = match &w.output {
            Matrix::Packed(raw) => GpuOutputHead::Packed(raw),
            Matrix::Dense { data, .. } => GpuOutputHead::F32(data),
        };
        let mut g = GpuGraph::new(dim, &w.output_norm, eps, head);
        // Intermediate buffers, shared by all layers of the same shape; `x` is
        // the residual stream.
        let mut x = g.hidden;
        let [normed, y] = [0; 2].map(|_| g.scratch(dim));
        let [narrow_gate, narrow_input, narrow] = [0; 3].map(|_| g.scratch(width));
        let mut shared = Vec::new();
        let mut scratch = |g: &mut GpuGraph<'_>, name: &'static str, width: usize| {
            let key = (name, width);
            if let Some(&(_, id)) = shared.iter().find(|(k, _)| *k == key) {
                return id;
            }
            let id = g.scratch(width);
            shared.push((key, id));
            id
        };

        // Split the input, and finish the per-layer rows as `per_layer_inputs`.
        let table = c.num_layers() * width;
        let input = g.scratch(dim + table);
        g.input = input;
        let [mut per_layer, spare] = [0; 2].map(|_| g.scratch(table));
        for (output, offset) in [(x, 0), (spare, dim)] {
            g.ops.push(GpuOp::Slice {
                input,
                output,
                stride: dim + table,
                offset,
            });
        }
        let projected = scratch(&mut g, "projected", table);
        g.mat_mul(w.per_layer_model_proj.for_gpu(), x, projected);
        // The projection is not divided by sqrt(dim): a larger epsilon does the
        // same to its normalized rows.
        g.rms_norm(
            &w.per_layer_proj_norm,
            projected,
            per_layer,
            eps * dim as f32,
        );
        g.ops.push(GpuOp::AddScaled {
            input: spare,
            data: per_layer,
            scale: FRAC_1_SQRT_2,
        });

        let freqs_sliding = g.vector(&self.freqs_sliding_f32);
        let freqs_global = g.vector(&self.freqs_global_f32);
        let mut states = Vec::with_capacity(c.num_kv_layers);
        for (i, layer) in w.layers.iter().enumerate() {
            if i == c.num_kv_layers {
                // No later layer writes keys or values: as in `forward_batch`.
                let last_x = g.scratch(dim);
                g.last_token = Some(GpuLastToken {
                    first_op: g.ops.len(),
                    rows: vec![(x, last_x), (per_layer, spare)],
                });
                (x, per_layer) = (last_x, spare);
                g.hidden = x;
            }
            let (head_dim, kv_heads) = (c.head_dim(i), c.num_kv_heads[i]);
            let (q_dim, kv_dim) = (c.num_heads * head_dim, kv_heads * head_dim);
            let (inv_freqs, window) = if c.sliding[i] {
                (freqs_sliding, c.sliding_window.min(c.max_seq_len))
            } else {
                (freqs_global, c.max_seq_len)
            };

            // Attention.
            g.rms_norm(&layer.attn_norm, x, normed, eps);
            let q = scratch(&mut g, "q", q_dim);
            let query = scratch(&mut g, "query", q_dim);
            g.mat_mul(layer.wq.for_gpu(), normed, q);
            g.rms_norm(&layer.q_norm, q, query, eps);
            g.ops.push(GpuOp::Rope {
                inv_freqs,
                data: query,
                head_dim,
            });
            if let Some(kv) = &layer.kv {
                let projected = scratch(&mut g, "kv projected", kv_dim);
                let kv_normed = scratch(&mut g, "kv normed", kv_dim);
                let rows = GpuGraph::window_rows(window, c.max_seq_len);
                let [keys, values] = [0; 2].map(|_| g.state(rows, kv_dim, true));
                for (matrix, norm, state, rotated) in [
                    (&kv.wk, &kv.k_norm[..], keys, true),
                    (&kv.wv, &self.ones[..head_dim], values, false),
                ] {
                    g.mat_mul(matrix.for_gpu(), normed, projected);
                    g.rms_norm(norm, projected, kv_normed, eps);
                    if rotated {
                        g.ops.push(GpuOp::Rope {
                            inv_freqs,
                            data: kv_normed,
                            head_dim,
                        });
                    }
                    g.ops.push(GpuOp::Append {
                        input: kv_normed,
                        state,
                    });
                }
                states.push((keys, values));
            }
            let (keys, values) = states[c.kv_source(i)];
            g.ops.push(GpuOp::Attention(GpuAttention {
                query,
                keys,
                values,
                // Free again, and as wide as the result.
                output: q,
                num_heads: c.num_heads,
                num_kv_heads: kv_heads,
                head_dim,
                window,
                scale: 1.0,
            }));
            g.mat_mul(layer.wo.for_gpu(), q, y);
            g.rms_norm(&layer.post_attn_norm, y, normed, eps);
            g.ops.push(GpuOp::Add {
                input: normed,
                data: x,
            });

            // Feed-forward.
            g.rms_norm(&layer.ffn_norm, x, normed, eps);
            let [gate, up, mixed] =
                ["gate", "up", "mixed"].map(|name| scratch(&mut g, name, c.ffn_dims[i]));
            g.mat_mul(layer.w_gate.for_gpu(), normed, gate);
            g.mat_mul(layer.w_up.for_gpu(), normed, up);
            g.ops.push(GpuOp::GeluMul {
                gate,
                up,
                output: mixed,
            });
            g.mat_mul(layer.w_down.for_gpu(), mixed, y);
            g.rms_norm(&layer.post_ffn_norm, y, normed, eps);
            g.ops.push(GpuOp::Add {
                input: normed,
                data: x,
            });

            // Per-layer input.
            g.mat_mul(layer.per_layer_gate.for_gpu(), x, narrow_gate);
            g.ops.push(GpuOp::Slice {
                input: per_layer,
                output: narrow_input,
                stride: table,
                offset: i * width,
            });
            g.ops.push(GpuOp::GeluMul {
                gate: narrow_gate,
                up: narrow_input,
                output: narrow,
            });
            g.mat_mul(layer.per_layer_proj.for_gpu(), narrow, y);
            g.rms_norm(&layer.per_layer_post_norm, y, normed, eps);
            g.ops.push(GpuOp::AddScaled {
                input: normed,
                data: x,
                scale: layer.output_scale,
            });
        }
        Some(g)
    }
}

/// A token embedding times the square root of its length.
fn scaled_row(table: &dyn RowTable, token: u32, out: &mut [f32]) -> Result<(), ModelError> {
    table.row_into(token as usize, out)?;
    let scale = (out.len() as f32).sqrt();
    out.iter_mut().for_each(|v| *v *= scale);
    Ok(())
}

/// The token's rows of all layers, each `width` long and times its square root.
fn per_layer_row(
    table: &dyn RowTable,
    token: u32,
    width: usize,
    out: &mut [f32],
) -> Result<(), ModelError> {
    table.row_into(token as usize, out)?;
    let scale = (width as f32).sqrt();
    out.iter_mut().for_each(|v| *v *= scale);
    Ok(())
}

impl LayerCache {
    fn write(&mut self, start: usize, keys: &[f32], values: &[f32]) {
        let width = self.width;
        for (i, (k, v)) in keys
            .chunks_exact(width)
            .zip(values.chunks_exact(width))
            .enumerate()
        {
            let at = (start + i) % self.capacity * width;
            self.keys[at..at + width].copy_from_slice(k);
            self.values[at..at + width].copy_from_slice(v);
        }
    }

    /// Causal attention of `[token][head][head_dim]` queries at `start..` over
    /// the last [`Self::window`] positions.
    fn attend(&self, queries: &[f32], start: usize, heads: usize, head_dim: usize) -> Vec<f32> {
        let sharing = heads / (self.width / head_dim);
        let mut out = vec![0.0; queries.len()];
        let window = self.window;
        let work = queries.len() * window.min(start + 1);
        for_each_chunk(&mut out, head_dim, work, |index, out| {
            let query = &queries[index * head_dim..][..out.len()];
            let position = start + index / heads;
            let offset = index % heads / sharing * head_dim;
            let slots = (position + 1).saturating_sub(window)..position + 1;
            let at = |p: usize| p % self.capacity * self.width + offset;
            let mut scores: Vec<f32> = slots
                .clone()
                .map(|p| dot(query, &self.keys[at(p)..][..head_dim]))
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0;
            for score in &mut scores {
                *score = (*score - max).exp();
                sum += *score;
            }
            for (p, score) in slots.zip(scores) {
                let weight = score / sum;
                for (o, &v) in out.iter_mut().zip(&self.values[at(p)..][..head_dim]) {
                    *o += weight * v;
                }
            }
        });
        out
    }
}

fn check_weights(config: &Gemma4Config, weights: &Gemma4Weights) -> Result<(), ModelError> {
    let (dim, layers) = (config.hidden_dim, config.num_layers());
    let per_layer = layers * config.per_layer_dim;
    let vector = |name: &str, data: &[f32], len: usize| {
        if data.len() == len {
            Ok(())
        } else {
            Err(ModelError::InvalidWeights(format!(
                "{name} has {} values, expected {len}",
                data.len()
            )))
        }
    };
    let table = |name: &str, table: &dyn RowTable, cols: usize| {
        if (table.rows(), table.cols()) == (config.vocab_size, cols) {
            Ok(())
        } else {
            Err(ModelError::InvalidWeights(format!(
                "{name} is {}x{}, expected {}x{cols}",
                table.rows(),
                table.cols(),
                config.vocab_size
            )))
        }
    };
    table("token embedding", &*weights.token_embedding, dim)?;
    table(
        "per-layer embedding",
        &*weights.per_layer_embedding,
        per_layer,
    )?;
    weights
        .output
        .check("output projection", config.vocab_size, dim)?;
    weights
        .per_layer_model_proj
        .check("per-layer model projection", per_layer, dim)?;
    vector(
        "per-layer projection norm",
        &weights.per_layer_proj_norm,
        config.per_layer_dim,
    )?;
    vector("output norm", &weights.output_norm, dim)?;
    vector(
        "rope factors",
        &weights.rope_factors,
        config.head_dim_global / 2,
    )?;
    if weights
        .rope_factors
        .iter()
        .any(|f| !f.is_finite() || *f <= 0.0)
    {
        return Err(ModelError::InvalidWeights(
            "rope factors must be positive".into(),
        ));
    }
    if weights.layers.len() != layers {
        return Err(ModelError::InvalidWeights(format!(
            "{} layers, expected {layers}",
            weights.layers.len()
        )));
    }
    for (i, layer) in weights.layers.iter().enumerate() {
        let name = |part: &str| format!("layer {i} {part}");
        let head_dim = config.head_dim(i);
        let q_dim = config.num_heads * head_dim;
        let ffn = config.ffn_dims[i];
        for (part, data, len) in [
            ("attention norm", &layer.attn_norm, dim),
            ("query norm", &layer.q_norm, head_dim),
            ("post-attention norm", &layer.post_attn_norm, dim),
            ("feed-forward norm", &layer.ffn_norm, dim),
            ("post-feed-forward norm", &layer.post_ffn_norm, dim),
            ("per-layer norm", &layer.per_layer_post_norm, dim),
        ] {
            vector(&name(part), data, len)?;
        }
        for (part, matrix, rows, cols) in [
            ("query projection", &layer.wq, q_dim, dim),
            ("attention output", &layer.wo, dim, q_dim),
            ("feed-forward gate", &layer.w_gate, ffn, dim),
            ("feed-forward up", &layer.w_up, ffn, dim),
            ("feed-forward down", &layer.w_down, dim, ffn),
            (
                "per-layer gate",
                &layer.per_layer_gate,
                config.per_layer_dim,
                dim,
            ),
            (
                "per-layer projection",
                &layer.per_layer_proj,
                dim,
                config.per_layer_dim,
            ),
        ] {
            matrix.check(&name(part), rows, cols)?;
        }
        match (&layer.kv, i < config.num_kv_layers) {
            (Some(kv), true) => {
                let kv_dim = config.num_kv_heads[i] * head_dim;
                kv.wk.check(&name("key projection"), kv_dim, dim)?;
                kv.wv.check(&name("value projection"), kv_dim, dim)?;
                vector(&name("key norm"), &kv.k_norm, head_dim)?;
            }
            (None, false) => {}
            (kv, _) => {
                return Err(ModelError::InvalidWeights(format!(
                    "layer {i} {} key/value weights",
                    if kv.is_some() {
                        "must not have"
                    } else {
                        "lacks"
                    }
                )))
            }
        }
    }
    Ok(())
}

/// Call `f(index, chunk)` for consecutive `len`-sized chunks of `data`, on the
/// worker threads if `work` multiply-adds are worth waking them.
fn for_each_chunk(
    data: &mut [f32],
    len: usize,
    work: usize,
    f: impl Fn(usize, &mut [f32]) + Send + Sync,
) {
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm_threads")))]
    let _ = work;
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
    if work >= 1 << 18 {
        use rayon::prelude::*;
        data.par_chunks_mut(len)
            .enumerate()
            .for_each(|(i, chunk)| f(i, chunk));
        return;
    }
    for (i, chunk) in data.chunks_mut(len).enumerate() {
        f(i, chunk);
    }
}

/// Dot product in eight lanes, which compilers turn into SIMD.
// `as_chunks` needs Rust 1.88; the MSRV is 1.85.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0f32; 8];
    let (a_blocks, b_blocks) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = a_blocks
        .remainder()
        .iter()
        .zip(b_blocks.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in a_blocks.zip(b_blocks) {
        for ((lane, x), y) in lanes.iter_mut().zip(x).zip(y) {
            *lane += x * y;
        }
    }
    lanes.iter().sum::<f32>() + tail
}

fn add(out: &mut [f32], other: &[f32]) {
    for (o, &v) in out.iter_mut().zip(other) {
        *o += v;
    }
}

fn rms_norm(data: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = data.to_vec();
    rms_norm_in_place(&mut out, Some(weight), weight.len(), eps);
    out
}

/// Normalize each `width`-sized row to unit RMS, then scale by `weight`.
fn rms_norm_in_place(data: &mut [f32], weight: Option<&[f32]>, width: usize, eps: f32) {
    for row in data.chunks_exact_mut(width) {
        let scale = 1.0 / (dot(row, row) / width as f32 + eps).sqrt();
        match weight {
            Some(weight) => row
                .iter_mut()
                .zip(weight)
                .for_each(|(v, w)| *v *= scale * w),
            None => row.iter_mut().for_each(|v| *v *= scale),
        }
    }
}

/// Rotate `[token][head][head_dim]` rows at positions `start..`, pairing value
/// `i` with `i + head_dim / 2`.
fn rotate(data: &mut [f32], head_dim: usize, heads: usize, start: usize, freqs: &[f64]) {
    for (i, token) in data.chunks_exact_mut(heads * head_dim).enumerate() {
        let table: Vec<(f32, f32)> = freqs
            .iter()
            .map(|freq| {
                let (sin, cos) = ((start + i) as f64 * freq).sin_cos();
                (sin as f32, cos as f32)
            })
            .collect();
        for head in token.chunks_exact_mut(head_dim) {
            let (low, high) = head.split_at_mut(head_dim / 2);
            for ((a, b), (sin, cos)) in low.iter_mut().zip(high).zip(&table) {
                (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
            }
        }
    }
}

/// `gate = gelu(gate) * other`, with the tanh approximation of GELU.
fn gelu_mul(gate: &mut [f32], other: &[f32]) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    for (g, &o) in gate.iter_mut().zip(other) {
        let x = *g;
        *g = 0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + 0.044715 * x * x)).tanh()) * o;
    }
}

#[cfg(test)]
mod tests;
