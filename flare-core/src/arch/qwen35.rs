//! Qwen3.5 text models (GGUF architecture `qwen35`).
//!
//! Three of every four layers replace attention with a Gated DeltaNet: a short
//! causal convolution over the Q/K/V projections, then a per-head recurrent
//! matrix `S` updated once per token. Every fourth layer is ordinary
//! grouped-query attention with Q/K norms, rotary positions on the first part
//! of each head, and a sigmoid gate on its output.
//!
//! For head `h` of a Gated DeltaNet layer, with unit-length `q` and `k`:
//!
//! ```text
//! S    = S * exp(a_h * softplus(alpha_h + dt_h))      a_h = -exp(A_log)
//! S   += beta_h * (v - S k) k^T
//! out  = S q / sqrt(d)
//! ```
//!
//! Formulas and tensor meanings follow llama.cpp
//! `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29` (`src/models/qwen35.cpp`,
//! `src/models/delta-net-base.cpp`, `ggml_compute_forward_gated_delta_net`).
//!
//! `S` and the convolution history hold every past token folded together, so
//! tokens cannot be removed again. `keep_prefix` therefore keeps either the
//! whole context or nothing. When the context is longer than `max_seq_len`, full
//! attention drops its oldest token for each new one; the recurrent state goes on.

use super::gpu::{GpuAttention, GpuGatedDeltaNet, GpuGraph, GpuMatrix, GpuOp, ScratchId, VectorId};
use super::ArchGraph;
use crate::attention::{axpy, causal_attention, dot, scale_in_place, AttentionShape};
use crate::error::ModelError;
use crate::model::packed::{dequant_packed_row_into, packed_cols, packed_row_bytes};
use crate::model::{matvec_into, rmsnorm_into, silu_mul_into};
use crate::model::{ComputeBackend, CpuBackend, GpuOutputHead, RawWeight};

/// Longest run of tokens computed at once. Longer inputs are split, which
/// bounds the temporary buffers and does not change the result.
const MAX_BATCH: usize = 256;
/// Largest Gated DeltaNet head the model accepts (real models use 128). The
/// recurrent state grows with its square.
const MAX_STATE_DIM: usize = 1024;
/// Multiply-adds below which the recurrence stays on one thread.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
const PARALLEL_MIN_WORK: usize = 1 << 18;

/// How a layer mixes information between tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet with a recurrent state of fixed size.
    Linear,
    /// Gated grouped-query attention over all earlier tokens.
    Full,
}

/// Dimensions of a Qwen3.5 text model, without vision or MTP layers.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    /// One entry per text layer.
    pub layers: Vec<LayerKind>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Leading values of each head that receive rotary positions.
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub max_seq_len: usize,
    /// Width of the causal convolution, counting the current token.
    pub conv_kernel: usize,
    /// Gated DeltaNet head width; `S` is `state_dim * state_dim` per value head.
    pub state_dim: usize,
    pub key_heads: usize,
    /// A multiple of `key_heads`. Value head `h` uses key head `h % key_heads`.
    pub value_heads: usize,
}

impl Qwen35Config {
    /// Check that the dimensions describe a model this module can run.
    #[allow(clippy::manual_is_multiple_of)] // `is_multiple_of` is newer than the MSRV
    pub fn validate(&self) -> Result<(), ModelError> {
        let bad = |what: &str| Err(ModelError::InvalidConfig(format!("Qwen3.5: {what}")));
        if [
            self.vocab_size,
            self.hidden_dim,
            self.intermediate_dim,
            self.layers.len(),
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.max_seq_len,
            self.conv_kernel,
            self.state_dim,
            self.key_heads,
            self.value_heads,
        ]
        .contains(&0)
        {
            return bad("every dimension must be positive");
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return bad("attention heads must be a multiple of KV heads");
        }
        if self.value_heads % self.key_heads != 0 {
            return bad("value heads must be a multiple of key heads");
        }
        if self.rope_dim % 2 != 0 || self.rope_dim > self.head_dim {
            return bad("the rotary part must be even and fit in the head");
        }
        if self.state_dim > MAX_STATE_DIM {
            return bad("the Gated DeltaNet head is too wide");
        }
        if !(self.rope_theta.is_finite() && self.rope_theta > 0.0) {
            return bad("the rotary base must be positive");
        }
        if !(self.rms_norm_eps.is_finite() && self.rms_norm_eps > 0.0) {
            return bad("the RMSNorm epsilon must be positive");
        }
        let sizes = [
            self.num_heads
                .checked_mul(self.head_dim)
                .and_then(|n| n.checked_mul(2)),
            self.checked_conv_dim()
                .and_then(|n| n.checked_mul(self.conv_kernel)),
            self.checked_recurrent_bytes(),
        ];
        if sizes.contains(&None) {
            return bad("dimensions overflow");
        }
        Ok(())
    }

    fn checked_conv_dim(&self) -> Option<usize> {
        self.key_heads
            .checked_mul(2)?
            .checked_add(self.value_heads)?
            .checked_mul(self.state_dim)
    }

    fn checked_recurrent_bytes(&self) -> Option<usize> {
        let conv = self
            .checked_conv_dim()?
            .checked_mul(self.conv_kernel.checked_sub(1)?)?;
        let state = self
            .state_dim
            .checked_mul(self.state_dim)?
            .checked_mul(self.value_heads)?;
        conv.checked_add(state)?
            .checked_mul(self.count(LayerKind::Linear))?
            .checked_mul(size_of::<f32>())
    }

    fn count(&self, kind: LayerKind) -> usize {
        self.layers.iter().filter(|&&k| k == kind).count()
    }

    /// Rows of the fused Q/K/V projection of a Gated DeltaNet layer.
    pub fn conv_dim(&self) -> usize {
        (2 * self.key_heads + self.value_heads) * self.state_dim
    }

    /// Output width of a Gated DeltaNet layer before its final projection.
    pub fn inner_dim(&self) -> usize {
        self.value_heads * self.state_dim
    }

    /// Bytes of state for a context of `tokens` tokens: keys and values of the
    /// full-attention layers, plus recurrent state of a fixed size.
    pub fn state_bytes(&self, tokens: u64) -> u64 {
        let full = self.layers.iter().filter(|&&k| k == LayerKind::Full);
        [2, self.num_kv_heads, self.head_dim, size_of::<f32>()]
            .iter()
            .fold(tokens, |bytes, &n| bytes.saturating_mul(n as u64))
            .saturating_mul(full.count() as u64)
            .saturating_add(
                self.checked_recurrent_bytes()
                    .map_or(u64::MAX, |bytes| bytes as u64),
            )
    }
}

/// A weight matrix: packed blocks a CPU kernel can read, or plain f32.
pub enum Matrix {
    Packed(RawWeight),
    Dense {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl Matrix {
    fn check(&self, rows: usize, cols: usize, what: &str) -> Result<(), ModelError> {
        let expected = match self {
            Matrix::Packed(w) => {
                w.num_rows == rows
                    && packed_row_bytes(w.format, cols).is_some_and(|row| {
                        packed_cols(w) == cols && rows.checked_mul(row) == Some(w.data.len())
                    })
            }
            Matrix::Dense {
                data,
                rows: r,
                cols: c,
            } => (*r, *c) == (rows, cols) && rows.checked_mul(cols) == Some(data.len()),
        };
        if expected {
            Ok(())
        } else {
            Err(ModelError::InvalidWeights(format!(
                "Qwen3.5 {what} must be {rows} rows of {cols} columns in a format with a CPU kernel"
            )))
        }
    }

    /// Multiply `batch` input rows.
    fn apply(&self, input: &[f32], batch: usize) -> Vec<f32> {
        match self {
            Matrix::Packed(weight) => CpuBackend.batched_dequant_matmul(weight, input, batch),
            Matrix::Dense { data, rows, cols } => {
                let mut output = vec![0.0; batch * rows];
                for (x, y) in input
                    .chunks_exact(*cols)
                    .zip(output.chunks_exact_mut(*rows))
                {
                    matvec_into(data, x, *rows, *cols, y);
                }
                output
            }
        }
    }

    fn for_gpu(&self) -> GpuMatrix<'_> {
        match self {
            Matrix::Packed(raw) => GpuMatrix::Packed(raw),
            Matrix::Dense { data, rows, cols } => GpuMatrix::Dense {
                data,
                rows: *rows,
                cols: *cols,
            },
        }
    }

    fn row_into(&self, row: usize, out: &mut [f32]) {
        let cols = out.len();
        match self {
            Matrix::Packed(w) => {
                let bytes = w.data.len() / w.num_rows;
                dequant_packed_row_into(w.format, &w.data[row * bytes..(row + 1) * bytes], out);
            }
            Matrix::Dense { data, .. } => {
                out.copy_from_slice(&data[row * cols..(row + 1) * cols]);
            }
        }
    }
}

/// Gated DeltaNet weights. Value-head rows are in llama.cpp's tiled order.
pub struct LinearAttention {
    /// `conv_dim` rows: all queries, all keys, then all values.
    pub qkv: Matrix,
    /// `inner_dim` rows gating the output through SiLU.
    pub gate: Matrix,
    /// `[conv_dim][conv_kernel]`, oldest token first.
    pub conv: Vec<f32>,
    /// `-exp(A_log)`, one per value head.
    pub a: Vec<f32>,
    /// Bias added to `alpha`, one per value head.
    pub dt: Vec<f32>,
    pub alpha: Matrix,
    pub beta: Matrix,
    /// RMSNorm weight shared by all value heads.
    pub norm: Vec<f32>,
    pub output: Matrix,
}

/// Gated full-attention weights.
pub struct FullAttention {
    /// For each head, `head_dim` query rows then `head_dim` gate rows.
    pub query_gate: Matrix,
    pub key: Matrix,
    pub value: Matrix,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub output: Matrix,
}

pub enum Mixer {
    Linear(LinearAttention),
    Full(FullAttention),
}

pub struct Qwen35Layer {
    pub input_norm: Vec<f32>,
    pub mixer: Mixer,
    pub post_norm: Vec<f32>,
    pub ffn_gate: Matrix,
    pub ffn_up: Matrix,
    pub ffn_down: Matrix,
}

pub struct Qwen35Weights {
    pub token_embedding: Matrix,
    pub layers: Vec<Qwen35Layer>,
    pub output_norm: Vec<f32>,
    /// `None` when the output head is tied to the embedding.
    pub output: Option<Matrix>,
}

/// What a layer remembers between calls.
enum LayerState {
    Linear {
        /// The last `conv_kernel - 1` projected Q/K/V rows, oldest first.
        history: Vec<f32>,
        /// `[value_heads][state_dim][state_dim]`. Row `j` of a head holds the
        /// weights that produce output `j` (llama.cpp's transposed layout).
        s: Vec<f32>,
    },
    /// One row per token. Once `max_seq_len` rows are used, a new token
    /// replaces the oldest one.
    Full { keys: Vec<f32>, values: Vec<f32> },
}

/// A Qwen3.5 text model with its context.
pub struct Qwen35Model {
    config: Qwen35Config,
    weights: Qwen35Weights,
    /// Convolution kernels as `[conv_kernel][conv_dim]`; empty for full attention.
    kernels: Vec<Vec<f32>>,
    /// For the GPU: `a`, then `dt` of each value head; empty for full attention.
    decays: Vec<Vec<f32>>,
    /// For the GPU: RMSNorm weights that give a head unit length.
    unit_norm: Vec<f32>,
    inv_freqs: Vec<f32>,
    state: Vec<LayerState>,
    /// Tokens processed since the last reset, which may exceed `max_seq_len`.
    len: usize,
}

impl Qwen35Model {
    /// # Errors
    ///
    /// Returns an error when the configuration is unusable or a weight does
    /// not have the shape the configuration implies.
    pub fn new(config: Qwen35Config, weights: Qwen35Weights) -> Result<Self, ModelError> {
        config.validate()?;
        check_weights(&config, &weights)?;
        let (rows, width) = (config.conv_dim(), config.conv_kernel);
        let kernels = weights
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::Linear(w) => (0..width)
                    .flat_map(|i| (0..rows).map(move |c| w.conv[c * width + i]))
                    .collect(),
                Mixer::Full(_) => Vec::new(),
            })
            .collect();
        let decays = weights
            .layers
            .iter()
            .map(|layer| match &layer.mixer {
                Mixer::Linear(w) => [w.a.as_slice(), &w.dt].concat(),
                Mixer::Full(_) => Vec::new(),
            })
            .collect();
        let unit_norm = vec![1.0 / (config.state_dim as f32).sqrt(); config.state_dim];
        let inv_freqs = (0..config.rope_dim / 2)
            .map(|i| {
                config
                    .rope_theta
                    .powf(-2.0 * i as f32 / config.rope_dim as f32)
            })
            .collect();
        let state = config
            .layers
            .iter()
            .map(|kind| match kind {
                LayerKind::Linear => LayerState::Linear {
                    history: vec![0.0; (width - 1) * rows],
                    s: vec![0.0; config.inner_dim() * config.state_dim],
                },
                LayerKind::Full => LayerState::Full {
                    keys: Vec::new(),
                    values: Vec::new(),
                },
            })
            .collect();
        Ok(Self {
            config,
            weights,
            kernels,
            decays,
            unit_norm,
            inv_freqs,
            state,
            len: 0,
        })
    }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let dim = self.config.hidden_dim;
        let mut x = vec![0.0; tokens.len() * dim];
        for (&token, row) in tokens.iter().zip(x.chunks_exact_mut(dim)) {
            self.weights.token_embedding.row_into(token as usize, row);
        }
        x
    }

    /// Run every layer over one batch and advance the context.
    fn hidden_states(&mut self, tokens: &[u32]) -> Vec<f32> {
        let config = &self.config;
        let (eps, batch) = (config.rms_norm_eps, tokens.len());
        let mut x = self.embed(tokens);
        for ((layer, state), kernel) in self
            .weights
            .layers
            .iter()
            .zip(&mut self.state)
            .zip(&self.kernels)
        {
            let normed = norm_rows(&x, &layer.input_norm, eps);
            let mixed = match (&layer.mixer, state) {
                (Mixer::Linear(w), LayerState::Linear { history, s }) => {
                    linear_attention(config, w, kernel, &normed, batch, history, s)
                }
                (Mixer::Full(w), LayerState::Full { keys, values }) => {
                    let past = PastTokens { keys, values };
                    full_attention(config, w, &self.inv_freqs, &normed, self.len, batch, past)
                }
                // `new` builds the state from the same layer kinds it checks.
                _ => unreachable!("layer state does not match its weights"),
            };
            add(&mut x, &mixed);

            let normed = norm_rows(&x, &layer.post_norm, eps);
            let gate = layer.ffn_gate.apply(&normed, batch);
            let up = layer.ffn_up.apply(&normed, batch);
            let mut inner = vec![0.0; gate.len()];
            silu_mul_into(&gate, &up, &mut inner);
            add(&mut x, &layer.ffn_down.apply(&inner, batch));
        }
        self.len += batch;
        x
    }
}

impl ArchGraph for Qwen35Model {
    fn allocate(&mut self, max_seq_len: usize) {
        self.config.max_seq_len = max_seq_len.max(1);
        self.reset();
    }

    /// # Panics
    ///
    /// Panics if a token is outside the vocabulary, like the shared graph.
    fn forward(&mut self, tokens: &[u32], start: usize) -> Vec<f32> {
        debug_assert_eq!(start, self.len, "chunks must continue the context");
        let dim = self.config.hidden_dim;
        let mut last = vec![0.0; dim];
        let mut rest = tokens;
        while !rest.is_empty() {
            // With a full context every token attends to a different window.
            let room = self.config.max_seq_len.saturating_sub(self.len);
            let (batch, later) = rest.split_at(rest.len().min(room.clamp(1, MAX_BATCH)));
            let hidden = self.hidden_states(batch);
            last.copy_from_slice(&hidden[hidden.len() - dim..]);
            rest = later;
        }
        let normed = norm_rows(&last, &self.weights.output_norm, self.config.rms_norm_eps);
        let head = self.weights.output.as_ref();
        head.unwrap_or(&self.weights.token_embedding)
            .apply(&normed, 1)
    }

    fn reset(&mut self) {
        for state in &mut self.state {
            match state {
                LayerState::Linear { history, s } => {
                    history.fill(0.0);
                    s.fill(0.0);
                }
                LayerState::Full { keys, values } => {
                    keys.clear();
                    values.clear();
                }
            }
        }
        self.len = 0;
    }

    /// Everything or nothing: the recurrent state cannot go back.
    fn keep_prefix(&mut self, len: usize) -> usize {
        let current = self.len.min(self.config.max_seq_len);
        if len < current {
            self.reset();
            return 0;
        }
        current
    }

    fn state_bytes(&self) -> u64 {
        let floats: usize = self
            .state
            .iter()
            .map(|state| match state {
                LayerState::Linear { history, s } => history.capacity() + s.capacity(),
                LayerState::Full { keys, values } => keys.capacity() + values.capacity(),
            })
            .sum();
        (floats * size_of::<f32>()) as u64
    }

    fn gpu_input(&self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        Ok(self.embed(tokens))
    }

    fn gpu_graph(&self) -> Option<GpuGraph<'_>> {
        let (c, w) = (&self.config, &self.weights);
        if c.conv_kernel < 2 {
            return None; // there would be no convolution state
        }
        let eps = c.rms_norm_eps;
        let head = match w.output.as_ref().unwrap_or(&w.token_embedding) {
            Matrix::Packed(raw) => GpuOutputHead::Packed(raw),
            Matrix::Dense { data, .. } => GpuOutputHead::F32(data),
        };
        let mut g = GpuGraph::new(c.hidden_dim, &w.output_norm, eps, head);
        // Intermediate buffers, shared by all layers; `x` is the residual stream.
        let x = g.hidden;
        let [normed, y] = [0; 2].map(|_| g.scratch(c.hidden_dim));
        let [gate, up, mixed] = [0; 3].map(|_| g.scratch(c.intermediate_dim));
        let (q_dim, kv_dim) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
        let full = FullBuffers {
            query_gate: g.scratch(2 * q_dim),
            q: [0; 2].map(|_| g.scratch(q_dim)),
            gate: g.scratch(q_dim),
            kv: [0; 3].map(|_| g.scratch(kv_dim)),
            // Without rotated values there is nothing to upload.
            inv_freqs: (!self.inv_freqs.is_empty()).then(|| g.vector(&self.inv_freqs)),
        };
        let linear = LinearBuffers {
            qkv: [0; 3].map(|_| g.scratch(c.conv_dim())),
            heads: [0; 2].map(|_| g.scratch(c.value_heads)),
            inner: [0; 3].map(|_| g.scratch(c.inner_dim())),
        };

        for (i, layer) in w.layers.iter().enumerate() {
            g.rms_norm(&layer.input_norm, x, normed, eps);
            match &layer.mixer {
                Mixer::Linear(w) => self.gpu_linear(&mut g, w, i, &linear, normed, y),
                Mixer::Full(w) => self.gpu_full(&mut g, w, &full, normed, y),
            }
            g.ops.push(GpuOp::Add { input: y, data: x });

            g.rms_norm(&layer.post_norm, x, normed, eps);
            g.mat_mul(layer.ffn_gate.for_gpu(), normed, gate);
            g.mat_mul(layer.ffn_up.for_gpu(), normed, up);
            g.ops.push(GpuOp::SiluMul {
                gate,
                up,
                output: mixed,
            });
            g.mat_mul(layer.ffn_down.for_gpu(), mixed, y);
            g.ops.push(GpuOp::Add { input: y, data: x });
        }
        Some(g)
    }
}

/// Intermediate GPU buffers of a full-attention layer.
struct FullBuffers {
    query_gate: ScratchId,
    q: [ScratchId; 2],
    gate: ScratchId,
    kv: [ScratchId; 3],
    inv_freqs: Option<VectorId>,
}

/// Intermediate GPU buffers of a Gated DeltaNet layer.
struct LinearBuffers {
    qkv: [ScratchId; 3],
    heads: [ScratchId; 2],
    inner: [ScratchId; 3],
}

impl Qwen35Model {
    /// [`linear_attention`] of `input` into `output`.
    fn gpu_linear<'a>(
        &'a self,
        g: &mut GpuGraph<'a>,
        w: &'a LinearAttention,
        layer: usize,
        buffers: &LinearBuffers,
        input: ScratchId,
        output: ScratchId,
    ) {
        let (c, d) = (&self.config, self.config.state_dim);
        let [projected, qkv, unit] = buffers.qkv;
        let [alpha, beta] = buffers.heads;
        let [mixed, gate, gated] = buffers.inner;
        let eps = c.rms_norm_eps;
        g.mat_mul(w.qkv.for_gpu(), input, projected);
        let kernel = g.vector(&self.kernels[layer]);
        let state = g.state(c.conv_kernel - 1, c.conv_dim(), false);
        g.ops.push(GpuOp::CausalConv {
            input: projected,
            kernel,
            state,
            output: qkv,
        });
        // `x / sqrt(sum + eps)` as an RMSNorm: `x / sqrt(d) / sqrt(sum / d + eps / d)`.
        g.rms_norm(&self.unit_norm, qkv, unit, eps / d as f32);
        g.mat_mul(w.alpha.for_gpu(), input, alpha);
        g.mat_mul(w.beta.for_gpu(), input, beta);
        let decay = g.vector(&self.decays[layer]);
        let state = g.state(c.inner_dim(), d, false);
        g.ops.push(GpuOp::GatedDeltaNet(GpuGatedDeltaNet {
            unit,
            values: qkv,
            alpha,
            beta,
            decay,
            state,
            output: mixed,
            key_heads: c.key_heads,
            value_heads: c.value_heads,
            head_dim: d,
            scale: 1.0 / (d as f32).sqrt(),
        }));
        g.rms_norm(&w.norm, mixed, gated, eps);
        g.mat_mul(w.gate.for_gpu(), input, gate);
        g.ops.push(GpuOp::SiluMul {
            gate,
            up: gated,
            output: mixed,
        });
        g.mat_mul(w.output.for_gpu(), mixed, output);
    }

    /// [`full_attention`] of `input` into `output`.
    fn gpu_full<'a>(
        &'a self,
        g: &mut GpuGraph<'a>,
        w: &'a FullAttention,
        buffers: &FullBuffers,
        input: ScratchId,
        output: ScratchId,
    ) {
        let (c, d) = (&self.config, self.config.head_dim);
        let query_gate = buffers.query_gate;
        let ([q, q_normed], gate) = (buffers.q, buffers.gate);
        let [k, k_normed, v] = buffers.kv;
        g.mat_mul(w.query_gate.for_gpu(), input, query_gate);
        for (output, offset) in [(q, 0), (gate, d)] {
            g.ops.push(GpuOp::Slice {
                input: query_gate,
                output,
                stride: 2 * d,
                offset,
            });
        }
        g.mat_mul(w.key.for_gpu(), input, k);
        g.mat_mul(w.value.for_gpu(), input, v);
        for (norm, input, data) in [(&w.query_norm, q, q_normed), (&w.key_norm, k, k_normed)] {
            g.rms_norm(norm, input, data, c.rms_norm_eps);
            if let Some(inv_freqs) = buffers.inv_freqs {
                g.ops.push(GpuOp::Rope {
                    inv_freqs,
                    data,
                    head_dim: d,
                });
            }
        }
        let [keys, values] = [k_normed, v].map(|input| {
            let state = g.state(c.max_seq_len, c.num_kv_heads * d, true);
            g.ops.push(GpuOp::Append { input, state });
            state
        });
        g.ops.push(GpuOp::Attention(GpuAttention {
            query: q_normed,
            keys,
            values,
            // Free again, and as wide as the result.
            output: q,
            num_heads: c.num_heads,
            num_kv_heads: c.num_kv_heads,
            head_dim: d,
            window: c.max_seq_len,
            scale: 1.0 / (d as f32).sqrt(),
        }));
        // A gate for every value.
        g.ops.push(GpuOp::SigmoidGate { gate, data: q });
        g.mat_mul(w.output.for_gpu(), q, output);
    }
}

fn check_weights(config: &Qwen35Config, weights: &Qwen35Weights) -> Result<(), ModelError> {
    let vector = |values: &[f32], len: usize, what: &str| {
        if values.len() == len {
            Ok(())
        } else {
            Err(ModelError::InvalidWeights(format!(
                "Qwen3.5 {what} must have {len} values, found {}",
                values.len()
            )))
        }
    };
    let dim = config.hidden_dim;
    let (vocab, ffn) = (config.vocab_size, config.intermediate_dim);
    weights
        .token_embedding
        .check(vocab, dim, "token embedding")?;
    if let Some(output) = &weights.output {
        output.check(vocab, dim, "output head")?;
    }
    vector(&weights.output_norm, dim, "output norm")?;
    if weights.layers.len() != config.layers.len() {
        return Err(ModelError::InvalidWeights(format!(
            "Qwen3.5 needs {} layers, found {}",
            config.layers.len(),
            weights.layers.len()
        )));
    }
    for (layer, kind) in weights.layers.iter().zip(&config.layers) {
        vector(&layer.input_norm, dim, "input norm")?;
        vector(&layer.post_norm, dim, "post-attention norm")?;
        layer.ffn_gate.check(ffn, dim, "FFN gate")?;
        layer.ffn_up.check(ffn, dim, "FFN up projection")?;
        layer.ffn_down.check(dim, ffn, "FFN down projection")?;
        match (&layer.mixer, kind) {
            (Mixer::Linear(w), LayerKind::Linear) => {
                let (inner, heads) = (config.inner_dim(), config.value_heads);
                w.qkv.check(config.conv_dim(), dim, "Q/K/V projection")?;
                w.gate.check(inner, dim, "output gate")?;
                w.alpha.check(heads, dim, "alpha projection")?;
                w.beta.check(heads, dim, "beta projection")?;
                w.output.check(dim, inner, "output projection")?;
                let conv = config.conv_dim() * config.conv_kernel;
                vector(&w.conv, conv, "convolution")?;
                vector(&w.a, heads, "decay")?;
                vector(&w.dt, heads, "decay bias")?;
                vector(&w.norm, config.state_dim, "head norm")?;
            }
            (Mixer::Full(w), LayerKind::Full) => {
                let q_dim = config.num_heads * config.head_dim;
                let kv_dim = config.num_kv_heads * config.head_dim;
                w.query_gate.check(2 * q_dim, dim, "query projection")?;
                w.key.check(kv_dim, dim, "key projection")?;
                w.value.check(kv_dim, dim, "value projection")?;
                w.output.check(dim, q_dim, "output projection")?;
                vector(&w.query_norm, config.head_dim, "query norm")?;
                vector(&w.key_norm, config.head_dim, "key norm")?;
            }
            _ => {
                return Err(ModelError::InvalidWeights(
                    "Qwen3.5 layer kinds do not match the configuration".into(),
                ))
            }
        }
    }
    Ok(())
}

fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}

/// RMSNorm over every `weight.len()`-wide row.
fn norm_rows(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    let dim = weight.len();
    for (x, y) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        rmsnorm_into(x, weight, eps, y);
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// `x / sqrt(sum(x^2) + eps)`
fn normalize(x: &mut [f32], eps: f32) {
    let scale = 1.0 / (dot(x, x) + eps).sqrt();
    scale_in_place(x, scale);
}

fn linear_attention(
    config: &Qwen35Config,
    w: &LinearAttention,
    kernel: &[f32],
    x: &[f32],
    batch: usize,
    history: &mut [f32],
    s: &mut [f32],
) -> Vec<f32> {
    let (d, heads, eps) = (config.state_dim, config.value_heads, config.rms_norm_eps);
    let (conv_dim, inner) = (config.conv_dim(), config.inner_dim());

    // Convolve each channel over the stored rows followed by the new ones.
    let projected = w.qkv.apply(x, batch);
    let mut rows = Vec::with_capacity(history.len() + projected.len());
    rows.extend_from_slice(history);
    rows.extend_from_slice(&projected);
    let mut raw = vec![0.0; batch * conv_dim];
    for (t, out) in raw.chunks_exact_mut(conv_dim).enumerate() {
        let window = &rows[t * conv_dim..];
        for (weights, row) in kernel
            .chunks_exact(conv_dim)
            .zip(window.chunks_exact(conv_dim))
        {
            for ((o, k), x) in out.iter_mut().zip(weights).zip(row) {
                *o += k * x;
            }
        }
    }
    history.copy_from_slice(&rows[batch * conv_dim..]);
    let mut qkv = vec![0.0; raw.len()];
    silu_mul_into(&raw, &vec![1.0; raw.len()], &mut qkv);
    let key_end = 2 * config.key_heads * d;
    for row in qkv.chunks_exact_mut(conv_dim) {
        for head in row[..key_end].chunks_exact_mut(d) {
            normalize(head, eps);
        }
    }

    let mut decay = w.alpha.apply(x, batch);
    for row in decay.chunks_exact_mut(heads) {
        for ((g, dt), a) in row.iter_mut().zip(&w.dt).zip(&w.a) {
            *g = (softplus(*g + dt) * a).exp();
        }
    }
    let mut beta = w.beta.apply(x, batch);
    beta.iter_mut().for_each(|b| *b = sigmoid(*b));

    // Heads are independent, so each one runs through the batch on its own.
    let scale = 1.0 / (d as f32).sqrt();
    let mut by_head = vec![0.0; batch * inner];
    let run_head = |(h, (s, out)): (usize, (&mut [f32], &mut [f32]))| {
        let key_head = h % config.key_heads;
        for (t, out) in out.chunks_exact_mut(d).enumerate() {
            let row = &qkv[t * conv_dim..(t + 1) * conv_dim];
            let q = &row[key_head * d..][..d];
            let k = &row[(config.key_heads + key_head) * d..][..d];
            let v = &row[key_end + h * d..][..d];
            let (decay, beta) = (decay[t * heads + h], beta[t * heads + h]);
            for ((s, &v), out) in s.chunks_exact_mut(d).zip(v).zip(out) {
                scale_in_place(s, decay);
                let error = (v - dot(s, k)) * beta;
                axpy(s, error, k);
                *out = dot(s, q) * scale;
            }
        }
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
    let parallel = batch * inner * d >= PARALLEL_MIN_WORK;
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm_threads")))]
    let parallel = false;
    if parallel {
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
        {
            use rayon::prelude::*;
            s.par_chunks_mut(d * d)
                .zip(by_head.par_chunks_mut(batch * d))
                .enumerate()
                .for_each(run_head);
        }
    } else {
        s.chunks_mut(d * d)
            .zip(by_head.chunks_mut(batch * d))
            .enumerate()
            .for_each(run_head);
    }

    let mut normed = vec![0.0; batch * inner];
    for (h, out) in by_head.chunks_exact(batch * d).enumerate() {
        for (t, out) in out.chunks_exact(d).enumerate() {
            rmsnorm_into(out, &w.norm, eps, &mut normed[t * inner + h * d..][..d]);
        }
    }
    let gate = w.gate.apply(x, batch);
    let mut gated = vec![0.0; normed.len()];
    silu_mul_into(&gate, &normed, &mut gated);
    w.output.apply(&gated, batch)
}

/// Keys and values of the tokens already in the context.
struct PastTokens<'a> {
    keys: &'a mut Vec<f32>,
    values: &'a mut Vec<f32>,
}

/// Store the rows of the tokens at `start..`. They fit, or it is a single token
/// that replaces the oldest one: attention from one token does not depend on
/// the order of the rows.
fn store_rows(stored: &mut Vec<f32>, new: &[f32], start: usize, width: usize, max_rows: usize) {
    let limit = max_rows.saturating_mul(width);
    if stored.len() + new.len() > limit {
        let oldest = start % max_rows * width;
        stored[oldest..oldest + width].copy_from_slice(new);
        return;
    }
    let needed = stored.len() + new.len();
    if needed > stored.capacity() {
        // Grow in steps, but never past what the context can use.
        let target = (2 * needed).max(MAX_BATCH * width).min(limit);
        stored.reserve_exact(target - stored.len());
    }
    stored.extend_from_slice(new);
}

fn full_attention(
    config: &Qwen35Config,
    w: &FullAttention,
    inv_freqs: &[f32],
    x: &[f32],
    start: usize,
    batch: usize,
    past: PastTokens<'_>,
) -> Vec<f32> {
    let (hd, eps) = (config.head_dim, config.rms_norm_eps);
    let q_dim = config.num_heads * hd;
    let query_gate = w.query_gate.apply(x, batch);
    let mut q = Vec::with_capacity(batch * q_dim);
    let mut gate = Vec::with_capacity(batch * q_dim);
    for head in query_gate.chunks_exact(2 * hd) {
        q.extend_from_slice(&head[..hd]);
        gate.extend_from_slice(&head[hd..]);
    }
    let mut q = norm_rows(&q, &w.query_norm, eps);
    let mut k = norm_rows(&w.key.apply(x, batch), &w.key_norm, eps);
    rotate(&mut q, q_dim, hd, start, inv_freqs);
    rotate(&mut k, config.num_kv_heads * hd, hd, start, inv_freqs);
    let (kv_dim, max) = (config.num_kv_heads * hd, config.max_seq_len);
    store_rows(past.keys, &k, start, kv_dim, max);
    store_rows(past.values, &w.value.apply(x, batch), start, kv_dim, max);

    let mut out = vec![0.0; batch * q_dim];
    let shape = AttentionShape {
        n_q: batch,
        n_kv: past.keys.len() / kv_dim,
        num_heads: config.num_heads,
        num_kv_heads: config.num_kv_heads,
        head_dim: hd,
        softcap: 0.0,
    };
    causal_attention(&q, past.keys, past.values, shape, &mut out);
    for (o, g) in out.iter_mut().zip(&gate) {
        *o *= sigmoid(*g);
    }
    w.output.apply(&out, batch)
}

/// Rotary positions on the first `2 * inv_freqs.len()` values of each head,
/// pairing value `i` with `i + inv_freqs.len()`.
///
/// Qwen3.5's interleaved M-RoPE gives every rotary pair a time, height or
/// width position. For text all three equal the token position, so this is
/// ordinary RoPE (the loader refuses section layouts where it would not be).
fn rotate(x: &mut [f32], row: usize, head_dim: usize, start: usize, inv_freqs: &[f32]) {
    let half = inv_freqs.len();
    for (t, row) in x.chunks_exact_mut(row).enumerate() {
        let angles: Vec<(f32, f32)> = inv_freqs
            .iter()
            .map(|f| ((start + t) as f32 * f).sin_cos())
            .collect();
        for head in row.chunks_exact_mut(head_dim) {
            let (a, b) = head[..2 * half].split_at_mut(half);
            for ((a, b), (sin, cos)) in a.iter_mut().zip(b).zip(&angles) {
                (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
            }
        }
    }
}
