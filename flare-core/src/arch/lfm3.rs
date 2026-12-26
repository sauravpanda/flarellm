//! Liquid LFM3 (text only): the CPU graph, and its description for a GPU.
//!
//! Written from the graph in llama.cpp `b8cf501a3b19f7c474770e1af8dc87d58af4f9de`
//! (`src/models/lfm3.cpp`, `src/models/lfm-base.cpp`) and checked against its
//! output, see `flare-loader/tests/fixtures/lfm3`.
//!
//! Every layer is `x += post_norm(op(norm(x)))`, then the same around a SwiGLU
//! feed-forward block. The post norms are optional in the file. `op` is one of:
//!
//! * **short convolution**: `[b, c, v] = in_proj(x)`, then
//!   `out_proj(c * conv(b * v))` with a causal depthwise convolution. Its state
//!   is the last `kernel - 1` rows of `b * v`;
//! * **attention**, full or over a sliding window: RMS-normalized Q and K,
//!   split-half RoPE, and a sigmoid gate per head on the output. The two kinds
//!   use different rotary bases, and full attention rotates only the pairs
//!   that `rope_freqs` leaves unmasked.
//!
//! The convolution and window states only move forward, so a context can be
//! continued or restarted, but not cut back.

use super::gpu::{GpuAttention, GpuGraph, GpuMatrix, GpuOp};
use super::ArchGraph;
use crate::attention::{causal_attention, AttentionShape};
use crate::error::ModelError;
use crate::model::{
    apply_rope_with_table, dequant_packed_row_into, matvec_into, output_matvec, packed_row_bytes,
    rmsnorm_into, silu_mul_into, ComputeBackend, CpuBackend, GpuOutputHead, RawWeight, RopeTable,
};

/// Most tokens run through the layers at once; bounds temporary memory.
const MAX_BATCH: usize = 512;
/// Full-attention keys and values grow by this many tokens at a time.
const GROW_TOKENS: usize = 256;

/// What a layer uses to mix tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lfm3LayerKind {
    ShortConv,
    FullAttention,
    SlidingAttention,
}

/// Shape and constants of an LFM3 model.
#[derive(Debug, Clone, PartialEq)]
pub struct Lfm3Config {
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub layers: Vec<Lfm3LayerKind>,
    pub norm_eps: f32,
    pub rope_theta_full: f32,
    pub rope_theta_sliding: f32,
    /// Divisors of the `head_dim / 2` rotary frequencies of the full-attention
    /// layers. A huge divisor leaves its pair unrotated (partial RoPE).
    pub full_rope_factors: Vec<f32>,
    /// Tokens a sliding-attention query sees, itself included.
    pub sliding_window: usize,
    /// Width of the short convolution.
    pub conv_kernel: usize,
    /// Longest context. Full attention drops the oldest token beyond it.
    pub max_seq_len: usize,
}

impl Lfm3Config {
    /// Check that the values describe a model this module can run.
    pub fn validate(&self) -> Result<(), ModelError> {
        let bad = |what: &str| Err(ModelError::InvalidConfig(format!("LFM3: {what}")));
        if [
            self.vocab_size,
            self.hidden_dim,
            self.intermediate_dim,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.layers.len(),
            self.sliding_window,
            self.max_seq_len,
        ]
        .contains(&0)
        {
            return bad("a dimension is zero");
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) || !self.head_dim.is_multiple_of(2) {
            return bad("invalid attention head dimensions");
        }
        if self.conv_kernel < 2 {
            return bad("the convolution needs a width of at least 2");
        }
        let positive = |v: f32| v.is_finite() && v > 0.0;
        if ![self.norm_eps, self.rope_theta_full, self.rope_theta_sliding]
            .into_iter()
            .all(positive)
        {
            return bad("the norm epsilon and rotary bases must be positive");
        }
        if self.full_rope_factors.len() != self.head_dim / 2
            || !self.full_rope_factors.iter().copied().all(positive)
        {
            return bad("rope_freqs must hold one positive factor per rotary pair");
        }
        // Products of these sizes index buffers; keep them far from overflow,
        // also with the 32-bit `usize` of WASM.
        let limit = 1u64 << 31;
        let wide = |a: usize, b: usize| (a as u64).saturating_mul(b as u64) >= limit;
        if wide(self.num_heads, self.head_dim)
            || wide(self.hidden_dim, 3)
            || wide(self.sliding_window, self.kv_dim())
            || wide(self.conv_kernel, self.hidden_dim)
        {
            return bad("dimensions are too large");
        }
        Ok(())
    }

    fn q_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }

    /// Tokens an attention query sees, itself included.
    fn window(&self, sliding: bool) -> usize {
        if sliding {
            self.sliding_window.min(self.max_seq_len)
        } else {
            self.max_seq_len
        }
    }

    /// Most bytes of convolution and attention state `tokens` tokens can take,
    /// including the room kept for the next ones.
    pub fn state_bytes(&self, tokens: usize) -> u64 {
        // Rows a window keeps while a batch is added, in allocation steps.
        // Saturating: preflight calls this with sizes from an untrusted header.
        let kept = |window: usize| {
            let rows = tokens.min((window - 1).saturating_add(MAX_BATCH)) as u64;
            let step = GROW_TOKENS as u64;
            rows.div_ceil(step).saturating_mul(step)
        };
        let values = |kind| match kind {
            Lfm3LayerKind::ShortConv => (self.conv_kernel - 1) as u64 * self.hidden_dim as u64,
            Lfm3LayerKind::FullAttention => {
                kept(self.max_seq_len).saturating_mul(2 * self.kv_dim() as u64)
            }
            Lfm3LayerKind::SlidingAttention => kept(self.sliding_window.min(self.max_seq_len))
                .saturating_mul(2 * self.kv_dim() as u64),
        };
        self.layers
            .iter()
            .fold(0u64, |sum, &kind| sum.saturating_add(values(kind)))
            .saturating_mul(std::mem::size_of::<f32>() as u64)
    }
}

/// A weight matrix, `rows` outputs by `cols` inputs.
pub enum Lfm3Matrix {
    Dense {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    /// Quantized bytes in a format the CPU kernels read directly.
    Packed(RawWeight),
}

impl Lfm3Matrix {
    fn check(&self, name: &str, rows: usize, cols: usize) -> Result<(), ModelError> {
        let ok = match self {
            Self::Dense {
                data,
                rows: r,
                cols: c,
            } => (*r, *c) == (rows, cols) && Some(data.len()) == rows.checked_mul(cols),
            Self::Packed(raw) => {
                raw.num_rows == rows
                    && raw
                        .blocks_per_row
                        .checked_mul(raw.format.weights_per_block())
                        == Some(cols)
                    && packed_row_bytes(raw.format, cols).and_then(|b| b.checked_mul(rows))
                        == Some(raw.data.len())
            }
        };
        if ok {
            Ok(())
        } else {
            Err(ModelError::InvalidWeights(format!(
                "LFM3: {name} is not a {rows}x{cols} matrix"
            )))
        }
    }

    /// Multiply `batch` rows of `input`.
    fn mul(&self, input: &[f32], batch: usize) -> Vec<f32> {
        match self {
            Self::Packed(raw) => CpuBackend.batched_dequant_matmul(raw, input, batch),
            Self::Dense { data, rows, cols } => {
                let mut out = vec![0.0; batch * rows];
                for (x, y) in input.chunks_exact(*cols).zip(out.chunks_exact_mut(*rows)) {
                    matvec_into(data, x, *rows, *cols, y);
                }
                out
            }
        }
    }

    fn row_into(&self, row: usize, out: &mut [f32]) {
        match self {
            Self::Dense { data, cols, .. } => {
                out.copy_from_slice(&data[row * cols..(row + 1) * cols])
            }
            Self::Packed(raw) => {
                let bytes = raw.data.len() / raw.num_rows;
                dequant_packed_row_into(raw.format, &raw.data[row * bytes..][..bytes], out);
            }
        }
    }

    fn for_gpu(&self) -> GpuMatrix<'_> {
        match self {
            Self::Packed(raw) => GpuMatrix::Packed(raw),
            Self::Dense { data, rows, cols } => GpuMatrix::Dense {
                data,
                rows: *rows,
                cols: *cols,
            },
        }
    }

    /// Output projection of one hidden state.
    fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        match self {
            Self::Dense { data, rows, cols } => output_matvec(None, data, hidden, *rows, *cols),
            Self::Packed(raw) => output_matvec(Some(raw), &[], hidden, raw.num_rows, hidden.len()),
        }
    }
}

/// Weights of the token-mixing half of a layer.
pub enum Lfm3Operator {
    ShortConv {
        in_proj: Lfm3Matrix,
        out_proj: Lfm3Matrix,
        /// `[hidden_dim][conv_kernel]`, oldest token first.
        conv: Vec<f32>,
    },
    Attention {
        q: Lfm3Matrix,
        k: Lfm3Matrix,
        v: Lfm3Matrix,
        out: Lfm3Matrix,
        /// One output per head.
        gate: Lfm3Matrix,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

/// Weights of one layer.
pub struct Lfm3Layer {
    pub operator_norm: Vec<f32>,
    pub operator: Lfm3Operator,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: Lfm3Matrix,
    pub ffn_up: Lfm3Matrix,
    pub ffn_down: Lfm3Matrix,
    /// Norms of the operator and feed-forward outputs ("sandwich" norms).
    pub post_norms: Option<(Vec<f32>, Vec<f32>)>,
}

/// All weights of a model.
pub struct Lfm3Weights {
    pub token_embedding: Lfm3Matrix,
    pub layers: Vec<Lfm3Layer>,
    pub output_norm: Vec<f32>,
    /// `None` reuses the token embedding.
    pub output: Option<Lfm3Matrix>,
}

/// State a layer carries from one token to the next.
enum LayerState {
    /// `[conv_kernel - 1][hidden_dim]`, oldest first; zero before the start.
    Conv(Vec<f32>),
    /// `[tokens][kv_dim]` keys and values. Sliding layers keep only the rows
    /// that a later token can still see.
    Attention { k: Vec<f32>, v: Vec<f32> },
}

/// An LFM3 model together with its context.
pub struct Lfm3Model {
    config: Lfm3Config,
    weights: Lfm3Weights,
    rope_full: RopeTable,
    rope_sliding: RopeTable,
    state: Vec<LayerState>,
    len: usize,
}

impl Lfm3Model {
    /// Build a model with an empty context.
    ///
    /// # Errors
    /// When the configuration is invalid or a weight has the wrong shape.
    pub fn new(config: Lfm3Config, mut weights: Lfm3Weights) -> Result<Self, ModelError> {
        config.validate()?;
        check_weights(&config, &weights)?;
        // Kernels are stored per channel; the convolution runs per time step.
        for layer in &mut weights.layers {
            if let Lfm3Operator::ShortConv { conv, .. } = &mut layer.operator {
                let kernel = config.conv_kernel;
                *conv = (0..kernel)
                    .flat_map(|step| conv.iter().skip(step).step_by(kernel).copied())
                    .collect();
            }
        }
        let mut model = Self {
            // Without `allocate`, angles are computed as needed.
            rope_full: rope(&config, 0, false),
            rope_sliding: rope(&config, 0, true),
            config,
            weights,
            state: Vec::new(),
            len: 0,
        };
        model.reset();
        Ok(model)
    }

    pub fn config(&self) -> &Lfm3Config {
        &self.config
    }

    fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let dim = self.config.hidden_dim;
        let mut x = vec![0.0; tokens.len() * dim];
        for (&token, row) in tokens.iter().zip(x.chunks_exact_mut(dim)) {
            self.weights.token_embedding.row_into(token as usize, row);
        }
        x
    }

    /// Run tokens through every layer; returns their hidden states.
    fn run(&mut self, tokens: &[u32]) -> Vec<f32> {
        let mut x = self.embed(tokens);
        let (c, n) = (&self.config, tokens.len());
        for ((layer, state), kind) in self
            .weights
            .layers
            .iter()
            .zip(&mut self.state)
            .zip(&c.layers)
        {
            let normed = norm_rows(&x, &layer.operator_norm, c.norm_eps);
            let mut y = match (&layer.operator, state) {
                (
                    Lfm3Operator::ShortConv {
                        in_proj,
                        out_proj,
                        conv,
                    },
                    LayerState::Conv(past),
                ) => short_conv(c, in_proj, out_proj, conv, past, &normed, n),
                (operator @ Lfm3Operator::Attention { .. }, LayerState::Attention { k, v }) => {
                    let rope = match kind {
                        Lfm3LayerKind::SlidingAttention => (&self.rope_sliding, true),
                        _ => (&self.rope_full, false),
                    };
                    attention(c, operator, k, v, rope, &normed, self.len)
                }
                // `new` checked the weights and `reset` built the state, both
                // against `config.layers`.
                _ => unreachable!("layer state does not match its operator"),
            };
            if let Some((post, _)) = &layer.post_norms {
                y = norm_rows(&y, post, c.norm_eps);
            }
            add(&mut x, &y);

            let normed = norm_rows(&x, &layer.ffn_norm, c.norm_eps);
            let gate = layer.ffn_gate.mul(&normed, n);
            let up = layer.ffn_up.mul(&normed, n);
            let mut mixed = vec![0.0; gate.len()];
            silu_mul_into(&gate, &up, &mut mixed);
            let mut y = layer.ffn_down.mul(&mixed, n);
            if let Some((_, post)) = &layer.post_norms {
                y = norm_rows(&y, post, c.norm_eps);
            }
            add(&mut x, &y);
        }
        self.len += n;
        x
    }
}

impl ArchGraph for Lfm3Model {
    fn allocate(&mut self, max_seq_len: usize) {
        self.config.max_seq_len = max_seq_len.max(1);
        self.rope_full = rope(&self.config, max_seq_len, false);
        self.rope_sliding = rope(&self.config, max_seq_len, true);
        self.reset();
    }

    /// Tokens always continue the context, so the position is known here.
    /// Like the shared graph, panics for a token outside the vocabulary.
    fn forward(&mut self, tokens: &[u32], _start: usize) -> Vec<f32> {
        let dim = self.config.hidden_dim;
        let mut hidden = vec![0.0; dim];
        for batch in tokens.chunks(MAX_BATCH) {
            hidden = self.run(batch);
        }
        let mut normed = vec![0.0; dim];
        rmsnorm_into(
            &hidden[hidden.len() - dim..],
            &self.weights.output_norm,
            self.config.norm_eps,
            &mut normed,
        );
        let output = self.weights.output.as_ref();
        output
            .unwrap_or(&self.weights.token_embedding)
            .logits(&normed)
    }

    fn reset(&mut self) {
        let c = &self.config;
        self.len = 0;
        self.state = c
            .layers
            .iter()
            .map(|kind| match kind {
                Lfm3LayerKind::ShortConv => {
                    LayerState::Conv(vec![0.0; (c.conv_kernel - 1) * c.hidden_dim])
                }
                _ => LayerState::Attention {
                    k: Vec::new(),
                    v: Vec::new(),
                },
            })
            .collect();
    }

    /// All or nothing: the convolution inputs and the part of the sliding
    /// window an earlier position needs are gone.
    fn keep_prefix(&mut self, len: usize) -> usize {
        if len != self.len {
            self.reset();
        }
        self.len
    }

    fn state_bytes(&self) -> u64 {
        let floats = |s: &LayerState| match s {
            LayerState::Conv(rows) => rows.capacity(),
            LayerState::Attention { k, v } => k.capacity() + v.capacity(),
        };
        let floats = self.state.iter().map(floats).sum::<usize>();
        floats as u64 * std::mem::size_of::<f32>() as u64
    }

    fn gpu_input(&self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        Ok(self.embed(tokens))
    }

    fn gpu_graph(&self) -> Option<GpuGraph<'_>> {
        let (c, w) = (&self.config, &self.weights);
        let eps = c.norm_eps;
        let head = match w.output.as_ref().unwrap_or(&w.token_embedding) {
            Lfm3Matrix::Packed(raw) => GpuOutputHead::Packed(raw),
            Lfm3Matrix::Dense { data, .. } => GpuOutputHead::F32(data),
        };
        let mut g = GpuGraph::new(c.hidden_dim, &w.output_norm, eps, head);
        // Intermediate buffers, shared by all layers; `x` is the residual stream.
        let x = g.hidden;
        let normed = g.scratch(c.hidden_dim);
        let y = g.scratch(c.hidden_dim);
        let projected = g.scratch(3 * c.hidden_dim);
        let [q, q_normed] = [0; 2].map(|_| g.scratch(c.q_dim()));
        let [k, k_normed, v] = [0; 3].map(|_| g.scratch(c.kv_dim()));
        let head_gates = g.scratch(c.num_heads);
        let [gate, up, mixed] = [0; 3].map(|_| g.scratch(c.intermediate_dim));
        let freqs_full = g.vector(self.rope_full.inv_freqs());
        let freqs_sliding = g.vector(self.rope_sliding.inv_freqs());
        // `x += y`, normalized first in a file with post norms.
        let residual = |g: &mut GpuGraph<'_>, post_norm| {
            let input = match post_norm {
                Some(weight) => {
                    g.ops.push(GpuOp::RmsNorm {
                        weight,
                        input: y,
                        output: normed,
                        eps,
                    });
                    normed
                }
                None => y,
            };
            g.ops.push(GpuOp::Add { input, data: x });
        };

        for (layer, &kind) in w.layers.iter().zip(&c.layers) {
            g.rms_norm(&layer.operator_norm, x, normed, eps);
            match &layer.operator {
                Lfm3Operator::ShortConv {
                    in_proj,
                    out_proj,
                    conv,
                } => {
                    g.mat_mul(in_proj.for_gpu(), normed, projected);
                    let kernel = g.vector(conv);
                    let state = g.state(c.conv_kernel - 1, c.hidden_dim, false);
                    g.ops.push(GpuOp::ShortConv {
                        input: projected,
                        kernel,
                        state,
                        output: normed,
                    });
                    g.mat_mul(out_proj.for_gpu(), normed, y);
                }
                Lfm3Operator::Attention {
                    q: wq,
                    k: wk,
                    v: wv,
                    out,
                    gate: head_gate,
                    q_norm,
                    k_norm,
                } => {
                    let sliding = kind == Lfm3LayerKind::SlidingAttention;
                    let inv_freqs = if sliding { freqs_sliding } else { freqs_full };
                    g.mat_mul(wq.for_gpu(), normed, q);
                    g.mat_mul(wk.for_gpu(), normed, k);
                    g.mat_mul(wv.for_gpu(), normed, v);
                    g.mat_mul(head_gate.for_gpu(), normed, head_gates);
                    for (norm, input, output) in [(q_norm, q, q_normed), (k_norm, k, k_normed)] {
                        g.rms_norm(norm, input, output, eps);
                        g.ops.push(GpuOp::Rope {
                            inv_freqs,
                            data: output,
                            head_dim: c.head_dim,
                        });
                    }
                    let window = c.window(sliding);
                    let rows = GpuGraph::window_rows(window, c.max_seq_len);
                    let [keys, values] = [k_normed, v].map(|input| {
                        let state = g.state(rows, c.kv_dim(), true);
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
                        head_dim: c.head_dim,
                        window,
                        scale: 1.0 / (c.head_dim as f32).sqrt(),
                    }));
                    g.ops.push(GpuOp::SigmoidGate {
                        gate: head_gates,
                        data: q,
                    });
                    g.mat_mul(out.for_gpu(), q, y);
                }
            }
            let post = layer.post_norms.as_ref();
            let post = post.map(|(operator, ffn)| (g.vector(operator), g.vector(ffn)));
            residual(&mut g, post.map(|p| p.0));

            g.rms_norm(&layer.ffn_norm, x, normed, eps);
            g.mat_mul(layer.ffn_gate.for_gpu(), normed, gate);
            g.mat_mul(layer.ffn_up.for_gpu(), normed, up);
            g.ops.push(GpuOp::SiluMul {
                gate,
                up,
                output: mixed,
            });
            g.mat_mul(layer.ffn_down.for_gpu(), mixed, y);
            residual(&mut g, post.map(|p| p.1));
        }
        Some(g)
    }
}

/// Rotary angles of one attention kind for the first `positions` tokens.
fn rope(c: &Lfm3Config, positions: usize, sliding: bool) -> RopeTable {
    if sliding {
        RopeTable::new(c.head_dim, positions, c.rope_theta_sliding)
    } else {
        let factors = Some(c.full_rope_factors.as_slice());
        RopeTable::with_factors(c.head_dim, positions, c.rope_theta_full, factors)
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}

/// RMSNorm of consecutive rows as long as `weight`.
fn norm_rows(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (x, y) in x
        .chunks_exact(weight.len())
        .zip(out.chunks_exact_mut(weight.len()))
    {
        rmsnorm_into(x, weight, eps, y);
    }
    out
}

/// Gated causal depthwise convolution. `past` holds the previous
/// `conv_kernel - 1` inputs and is updated.
fn short_conv(
    c: &Lfm3Config,
    in_proj: &Lfm3Matrix,
    out_proj: &Lfm3Matrix,
    conv: &[f32],
    past: &mut [f32],
    x: &[f32],
    n: usize,
) -> Vec<f32> {
    let dim = c.hidden_dim;
    let projected = in_proj.mul(x, n);
    let mut inputs = Vec::with_capacity(past.len() + n * dim);
    inputs.extend_from_slice(past);
    for row in projected.chunks_exact(3 * dim) {
        let (b, rest) = row.split_at(dim);
        inputs.extend(b.iter().zip(&rest[dim..]).map(|(b, v)| b * v));
    }
    let mut y = vec![0.0; n * dim];
    for (t, out) in y.chunks_exact_mut(dim).enumerate() {
        let window = &inputs[t * dim..][..c.conv_kernel * dim];
        for (input, weights) in window.chunks_exact(dim).zip(conv.chunks_exact(dim)) {
            for ((o, i), w) in out.iter_mut().zip(input).zip(weights) {
                *o += i * w;
            }
        }
        let gate = &projected[(3 * t + 1) * dim..][..dim];
        for (o, g) in out.iter_mut().zip(gate) {
            *o *= g;
        }
    }
    past.copy_from_slice(&inputs[n * dim..]);
    out_proj.mul(&y, n)
}

/// Gated attention of the rows of `x`, which start at position `start`.
/// Appends their keys and values to `ks` and `vs`.
fn attention(
    c: &Lfm3Config,
    weights: &Lfm3Operator,
    ks: &mut Vec<f32>,
    vs: &mut Vec<f32>,
    (rope, sliding): (&RopeTable, bool),
    x: &[f32],
    start: usize,
) -> Vec<f32> {
    let Lfm3Operator::Attention {
        q: wq,
        k: wk,
        v: wv,
        out: wo,
        gate: wg,
        q_norm,
        k_norm,
    } = weights
    else {
        unreachable!("called for attention layers only");
    };
    let n = x.len() / c.hidden_dim;
    let (q_dim, kv_dim, head_dim) = (c.q_dim(), c.kv_dim(), c.head_dim);
    let theta = if sliding {
        c.rope_theta_sliding
    } else {
        c.rope_theta_full
    };
    let rotate = |rows: &mut [f32], heads: usize| {
        for (i, row) in rows.chunks_exact_mut(heads * head_dim).enumerate() {
            apply_rope_with_table(row, heads, head_dim, start + i, theta, rope);
        }
    };
    let mut q = norm_rows(&wq.mul(x, n), q_norm, c.norm_eps);
    let mut k = norm_rows(&wk.mul(x, n), k_norm, c.norm_eps);
    rotate(&mut q, c.num_heads);
    rotate(&mut k, c.num_kv_heads);
    append(ks, &k, GROW_TOKENS * kv_dim);
    append(vs, &wv.mul(x, n), GROW_TOKENS * kv_dim);

    let shape = AttentionShape {
        n_q: n,
        n_kv: ks.len() / kv_dim,
        num_heads: c.num_heads,
        num_kv_heads: c.num_kv_heads,
        head_dim,
        softcap: 0.0,
    };
    let window = c.window(sliding);
    let mut y = vec![0.0; n * q_dim];
    if shape.n_kv <= window {
        causal_attention(&q, ks, vs, shape, &mut y);
    } else {
        // Every query has its own first visible key.
        let past = shape.n_kv - n;
        for (i, (q, y)) in q
            .chunks_exact(q_dim)
            .zip(y.chunks_exact_mut(q_dim))
            .enumerate()
        {
            let end = past + i + 1;
            let first = end.saturating_sub(window);
            let rows = first * kv_dim..end * kv_dim;
            let shape = AttentionShape {
                n_q: 1,
                n_kv: end - first,
                ..shape
            };
            causal_attention(q, &ks[rows.clone()], &vs[rows], shape, y);
        }
    }
    // The next token sees at most `window - 1` of these rows.
    let evicted = shape.n_kv.saturating_sub(window - 1) * kv_dim;
    ks.drain(..evicted);
    vs.drain(..evicted);

    let gates = wg.mul(x, n);
    for (head, gate) in y.chunks_exact_mut(head_dim).zip(gates) {
        let open = 1.0 / (1.0 + (-gate).exp());
        head.iter_mut().for_each(|y| *y *= open);
    }
    wo.mul(&y, n)
}

/// Append `rows`, growing in steps of `step` rather than doubling: a long
/// context would otherwise reserve up to twice its size.
fn append(to: &mut Vec<f32>, rows: &[f32], step: usize) {
    let need = to.len() + rows.len();
    if need > to.capacity() {
        to.reserve_exact(need.next_multiple_of(step) - to.len());
    }
    to.extend_from_slice(rows);
}

fn check_weights(c: &Lfm3Config, w: &Lfm3Weights) -> Result<(), ModelError> {
    let vector = |name: &str, data: &[f32], len: usize| {
        if data.len() == len {
            Ok(())
        } else {
            Err(ModelError::InvalidWeights(format!(
                "LFM3: {name} has {} values instead of {len}",
                data.len()
            )))
        }
    };
    let (dim, ffn, q_dim, kv_dim) = (c.hidden_dim, c.intermediate_dim, c.q_dim(), c.kv_dim());
    w.token_embedding
        .check("token embedding", c.vocab_size, dim)?;
    if let Some(output) = &w.output {
        output.check("output", c.vocab_size, dim)?;
    }
    vector("output norm", &w.output_norm, dim)?;
    if w.layers.len() != c.layers.len() {
        return Err(ModelError::InvalidWeights(format!(
            "LFM3: {} layers instead of {}",
            w.layers.len(),
            c.layers.len()
        )));
    }
    for (i, (layer, kind)) in w.layers.iter().zip(&c.layers).enumerate() {
        let name = |part: &str| format!("layer {i} {part}");
        vector(&name("operator norm"), &layer.operator_norm, dim)?;
        vector(&name("ffn norm"), &layer.ffn_norm, dim)?;
        if let Some((operator, ffn)) = &layer.post_norms {
            vector(&name("post operator norm"), operator, dim)?;
            vector(&name("post ffn norm"), ffn, dim)?;
        }
        layer.ffn_gate.check(&name("ffn gate"), ffn, dim)?;
        layer.ffn_up.check(&name("ffn up"), ffn, dim)?;
        layer.ffn_down.check(&name("ffn down"), dim, ffn)?;
        match (&layer.operator, kind) {
            (
                Lfm3Operator::ShortConv {
                    in_proj,
                    out_proj,
                    conv,
                },
                Lfm3LayerKind::ShortConv,
            ) => {
                in_proj.check(&name("conv input"), 3 * dim, dim)?;
                out_proj.check(&name("conv output"), dim, dim)?;
                vector(&name("conv kernel"), conv, c.conv_kernel * dim)?;
            }
            (
                Lfm3Operator::Attention {
                    q,
                    k,
                    v,
                    out,
                    gate,
                    q_norm,
                    k_norm,
                },
                Lfm3LayerKind::FullAttention | Lfm3LayerKind::SlidingAttention,
            ) => {
                q.check(&name("query"), q_dim, dim)?;
                k.check(&name("key"), kv_dim, dim)?;
                v.check(&name("value"), kv_dim, dim)?;
                out.check(&name("attention output"), dim, q_dim)?;
                gate.check(&name("attention gate"), c.num_heads, dim)?;
                vector(&name("query norm"), q_norm, c.head_dim)?;
                vector(&name("key norm"), k_norm, c.head_dim)?;
            }
            _ => {
                return Err(ModelError::InvalidWeights(format!(
                    "LFM3: layer {i} weights do not match its type {kind:?}"
                )))
            }
        }
    }
    Ok(())
}
