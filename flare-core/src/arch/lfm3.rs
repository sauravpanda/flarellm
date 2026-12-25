//! Liquid LFM3 (text only) on the CPU.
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
//! continued or restarted, but not cut back: see [`Lfm3Model::retain`].

use crate::attention::{causal_attention, AttentionShape};
use crate::error::ModelError;
use crate::model::{
    apply_rope_with_table, dequant_packed_row_into, matvec_into, output_matvec, packed_row_bytes,
    rmsnorm_into, silu_mul_into, ComputeBackend, CpuBackend, RawWeight, RopeTable,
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
    /// Longest context this instance accepts.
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

    /// Bytes of convolution and attention state for `tokens` tokens.
    pub fn state_bytes(&self, tokens: usize) -> u64 {
        let rows = |kind| match kind {
            Lfm3LayerKind::ShortConv => (self.conv_kernel - 1) as u64 * self.hidden_dim as u64,
            Lfm3LayerKind::FullAttention => 2 * tokens as u64 * self.kv_dim() as u64,
            Lfm3LayerKind::SlidingAttention => {
                2 * tokens.min(self.sliding_window - 1) as u64 * self.kv_dim() as u64
            }
        };
        let floats = self.layers.iter().map(|&kind| rows(kind)).sum::<u64>();
        floats * std::mem::size_of::<f32>() as u64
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
        let rope_full = RopeTable::with_factors(
            config.head_dim,
            config.max_seq_len,
            config.rope_theta_full,
            Some(&config.full_rope_factors),
        );
        let rope_sliding = RopeTable::new(
            config.head_dim,
            config.max_seq_len,
            config.rope_theta_sliding,
        );
        let mut model = Self {
            config,
            weights,
            rope_full,
            rope_sliding,
            state: Vec::new(),
            len: 0,
        };
        model.reset();
        Ok(model)
    }

    pub fn config(&self) -> &Lfm3Config {
        &self.config
    }

    /// Tokens in the context.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Empty the context and release its memory.
    pub fn reset(&mut self) {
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

    /// Keep the first `len` tokens of the context and return how many were
    /// really kept: all of them, or 0 after starting over.
    ///
    /// The convolution state and the evicted part of the sliding window at an
    /// earlier position are gone, so nothing in between can be exact.
    pub fn retain(&mut self, len: usize) -> usize {
        if len != self.len {
            self.reset();
        }
        self.len
    }

    /// Bytes the context uses now.
    pub fn state_bytes(&self) -> usize {
        let floats = |s: &LayerState| match s {
            LayerState::Conv(rows) => rows.capacity(),
            LayerState::Attention { k, v } => k.capacity() + v.capacity(),
        };
        self.state.iter().map(floats).sum::<usize>() * std::mem::size_of::<f32>()
    }

    /// Append `tokens` at position `start` and return the logits after the
    /// last one. How a prompt is split into calls does not matter beyond
    /// floating-point rounding.
    ///
    /// # Errors
    /// For no tokens, a token outside the vocabulary, a `start` that is not
    /// the end of the context, or a full context. The context is unchanged.
    pub fn process(&mut self, tokens: &[u32], start: usize) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::InvalidConfig("LFM3: no tokens".into()));
        }
        if start != self.len {
            return Err(ModelError::InvalidConfig(format!(
                "LFM3: the context holds {} tokens, cannot continue at {start}",
                self.len
            )));
        }
        let vocab = self.config.vocab_size;
        if let Some(token) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(ModelError::InvalidConfig(format!(
                "LFM3: token {token} is outside the vocabulary of {vocab}"
            )));
        }
        let end = start.saturating_add(tokens.len());
        if end > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: end,
                max: self.config.max_seq_len,
            });
        }
        let dim = self.config.hidden_dim;
        let mut hidden = Vec::new();
        for batch in tokens.chunks(MAX_BATCH) {
            hidden = self.forward(batch);
        }
        let mut normed = vec![0.0; dim];
        rmsnorm_into(
            &hidden[hidden.len() - dim..],
            &self.weights.output_norm,
            self.config.norm_eps,
            &mut normed,
        );
        let output = self.weights.output.as_ref();
        Ok(output
            .unwrap_or(&self.weights.token_embedding)
            .logits(&normed))
    }

    /// Run checked tokens through every layer; returns their hidden states.
    fn forward(&mut self, tokens: &[u32]) -> Vec<f32> {
        let (c, n) = (&self.config, tokens.len());
        let mut x = vec![0.0; n * c.hidden_dim];
        for (&token, row) in tokens.iter().zip(x.chunks_exact_mut(c.hidden_dim)) {
            self.weights.token_embedding.row_into(token as usize, row);
        }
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
    past: &mut Vec<f32>,
    x: &[f32],
    n: usize,
) -> Vec<f32> {
    let dim = c.hidden_dim;
    let projected = in_proj.mul(x, n);
    let kept = past.len();
    for row in projected.chunks_exact(3 * dim) {
        let (b, rest) = row.split_at(dim);
        past.extend(b.iter().zip(&rest[dim..]).map(|(b, v)| b * v));
    }
    let mut y = vec![0.0; n * dim];
    for (t, out) in y.chunks_exact_mut(dim).enumerate() {
        let window = &past[t * dim..][..c.conv_kernel * dim];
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
    past.drain(..past.len() - kept);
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
    let mut y = vec![0.0; n * q_dim];
    if sliding {
        // Every query has its own first visible key.
        let past = shape.n_kv - n;
        for (i, (q, y)) in q
            .chunks_exact(q_dim)
            .zip(y.chunks_exact_mut(q_dim))
            .enumerate()
        {
            let end = past + i + 1;
            let first = end.saturating_sub(c.sliding_window);
            let rows = first * kv_dim..end * kv_dim;
            let shape = AttentionShape {
                n_q: 1,
                n_kv: end - first,
                ..shape
            };
            causal_attention(q, &ks[rows.clone()], &vs[rows], shape, y);
        }
        // The next token sees at most `sliding_window - 1` of these rows.
        let evicted = shape.n_kv.saturating_sub(c.sliding_window - 1) * kv_dim;
        ks.drain(..evicted);
        vs.drain(..evicted);
    } else {
        causal_attention(&q, ks, vs, shape, &mut y);
    }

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
