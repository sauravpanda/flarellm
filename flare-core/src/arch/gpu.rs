//! Description of a model graph for a GPU backend.
//!
//! An [`ArchGraph`](super::ArchGraph) lists its weights, its state and the
//! operations of one batch of tokens; the backend uploads the weights once and
//! runs the operations for every batch without copying anything back but the
//! logits. An architecture that needs a new kind of layer adds a [`GpuOp`].
//!
//! State is addressed by position: position `p` is in row `p % rows`. No
//! operation reads a position before 0, so starting over at position 0 needs no
//! clearing. An operation with recurrent state must take it as zero when the
//! batch starts at 0.

use crate::model::{GpuOutputHead, RawWeight};

/// Most tokens in one batch. A state buffer that a batch both writes and looks
/// back in needs room for it; see [`GpuGraph::window_rows`].
pub const GPU_MAX_BATCH: usize = 512;

/// A weight matrix, `rows` outputs by `cols` inputs.
#[derive(Clone, Copy)]
pub enum GpuMatrix<'a> {
    Packed(&'a RawWeight),
    Dense {
        data: &'a [f32],
        rows: usize,
        cols: usize,
    },
}

impl GpuMatrix<'_> {
    pub fn rows(&self) -> usize {
        match self {
            Self::Packed(raw) => raw.num_rows,
            Self::Dense { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::Packed(raw) => raw.blocks_per_row * raw.format.weights_per_block(),
            Self::Dense { cols, .. } => *cols,
        }
    }
}

/// A buffer kept from one batch to the next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuStateBuffer {
    pub rows: usize,
    pub width: usize,
    /// Store f16 where the device can, as the shared K/V cache does. Only for
    /// rows that are written once: in recurrent state the rounding would add up.
    pub half: bool,
}

/// Index of a matrix in [`GpuGraph::matrices`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixId(pub usize);
/// Index of a vector in [`GpuGraph::vectors`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VectorId(pub usize);
/// Index of a state buffer in [`GpuGraph::state`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateId(pub usize);
/// Index of an intermediate buffer in [`GpuGraph::scratch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchId(pub usize);

/// Attention of the batch over keys and values that it already appended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuAttention {
    pub query: ScratchId,
    pub keys: StateId,
    pub values: StateId,
    pub output: ScratchId,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Positions a query sees, its own included.
    pub window: usize,
    /// Factor on the scores, usually `1 / sqrt(head_dim)`.
    pub scale: f32,
}

/// Gated DeltaNet recurrence. For each value head, with unit-length `q` and `k`
/// of key head `head % key_heads`, every token updates a matrix `S`:
///
/// ```text
/// S    = S * exp(a * softplus(alpha + dt))
/// S   += sigmoid(beta) * (v - S k) k^T
/// out  = S q * scale
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuGatedDeltaNet {
    /// Queries, then keys, `key_heads` heads each, all of unit length. As wide as
    /// `values`; the rest is not read.
    pub unit: ScratchId,
    /// The values follow room for the queries and keys.
    pub values: ScratchId,
    /// One value per value head, as is `beta`.
    pub alpha: ScratchId,
    pub beta: ScratchId,
    /// `a` of every value head, then `dt` of every value head.
    pub decay: VectorId,
    /// `S` of every value head; row `j` holds the weights of output `j`. The
    /// whole buffer is rewritten by each token, not addressed by position.
    pub state: StateId,
    pub output: ScratchId,
    pub key_heads: usize,
    pub value_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
}

/// One step of a batch. Buffers hold one row per token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GpuOp {
    /// `output = matrix * input`.
    MatMul {
        matrix: MatrixId,
        input: ScratchId,
        output: ScratchId,
    },
    /// RMSNorm of each consecutive piece as long as `weight`.
    RmsNorm {
        weight: VectorId,
        input: ScratchId,
        output: ScratchId,
        eps: f32,
    },
    /// Split-half rotary embedding in place, on the first `2 * inv_freqs.len()`
    /// of the `head_dim` values of each head.
    Rope {
        inv_freqs: VectorId,
        data: ScratchId,
        head_dim: usize,
    },
    /// Copy a part of each consecutive piece of `stride` values: `output` gets
    /// the values from `offset` on, as many of each piece as it has room for.
    Slice {
        input: ScratchId,
        output: ScratchId,
        stride: usize,
        offset: usize,
    },
    /// Like `Rope`, for the adjacent pairs of GGUF Q and K rows.
    RopePairs {
        inv_freqs: VectorId,
        data: ScratchId,
    },
    /// Write the rows of `input` to their positions in `state`.
    Append {
        input: ScratchId,
        state: StateId,
    },
    Attention(GpuAttention),
    GatedDeltaNet(GpuGatedDeltaNet),
    /// Multiply each head of `data` by the sigmoid of its value in `gate`.
    SigmoidGate {
        gate: ScratchId,
        data: ScratchId,
    },
    /// `output = silu(gate) * up`.
    SiluMul {
        gate: ScratchId,
        up: ScratchId,
        output: ScratchId,
    },
    /// `output = gelu(gate) * up`, with the tanh approximation of GELU.
    GeluMul {
        gate: ScratchId,
        up: ScratchId,
        output: ScratchId,
    },
    /// `data += input`.
    Add {
        input: ScratchId,
        data: ScratchId,
    },
    /// `data = (data + input) * scale`.
    AddScaled {
        input: ScratchId,
        data: ScratchId,
        scale: f32,
    },
    /// Gated causal depthwise convolution. A row of `input` is `[b, c, v]`;
    /// `output = c * conv(b * v)`. `kernel` is `[steps][width]`, oldest first,
    /// and `state` holds `b * v` of the last `steps - 1` tokens.
    ShortConv {
        input: ScratchId,
        kernel: VectorId,
        state: StateId,
        output: ScratchId,
    },
    /// Causal depthwise convolution: `output = silu(conv(input))`. `kernel` is
    /// `[steps][width]`, oldest first, and `state` holds the last `steps - 1`
    /// rows of `input`.
    CausalConv {
        input: ScratchId,
        kernel: VectorId,
        state: StateId,
        output: ScratchId,
    },
}

/// Where a graph stops running every token. The operations before `first_op`
/// write all of the state; those from it on matter only for the logits, so they
/// run once per call, for its last token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuLastToken {
    pub first_op: usize,
    /// Buffers that the later operations read. The last token's row of the first
    /// of each pair becomes the only row of the second.
    pub rows: Vec<(ScratchId, ScratchId)>,
}

/// A model graph: everything but the lookup of the input rows.
pub struct GpuGraph<'a> {
    pub matrices: Vec<GpuMatrix<'a>>,
    pub vectors: Vec<&'a [f32]>,
    pub state: Vec<GpuStateBuffer>,
    /// Values per token of each intermediate buffer.
    pub scratch: Vec<usize>,
    pub ops: Vec<GpuOp>,
    /// `None` when every operation runs for every token.
    pub last_token: Option<GpuLastToken>,
    /// Receives the rows of [`ArchGraph::gpu_input`](super::ArchGraph::gpu_input).
    pub input: ScratchId,
    /// Holds the last hidden states once all `ops` ran.
    pub hidden: ScratchId,
    pub output_norm: &'a [f32],
    pub output_norm_eps: f32,
    pub output_head: GpuOutputHead<'a>,
}

impl<'a> GpuGraph<'a> {
    /// An empty graph whose input rows are the first hidden states.
    pub fn new(
        hidden_dim: usize,
        output_norm: &'a [f32],
        output_norm_eps: f32,
        output_head: GpuOutputHead<'a>,
    ) -> Self {
        Self {
            matrices: Vec::new(),
            vectors: Vec::new(),
            state: Vec::new(),
            scratch: vec![hidden_dim],
            ops: Vec::new(),
            last_token: None,
            input: ScratchId(0),
            hidden: ScratchId(0),
            output_norm,
            output_norm_eps,
            output_head,
        }
    }

    /// Add a matrix and multiply `input` by it.
    pub fn mat_mul(&mut self, matrix: GpuMatrix<'a>, input: ScratchId, output: ScratchId) {
        let matrix = self.matrix(matrix);
        self.ops.push(GpuOp::MatMul {
            matrix,
            input,
            output,
        });
    }

    /// Add a matrix. It is uploaded once, however many operations use it.
    pub fn matrix(&mut self, matrix: GpuMatrix<'a>) -> MatrixId {
        self.matrices.push(matrix);
        MatrixId(self.matrices.len() - 1)
    }

    /// Add norm weights and normalize `input` with them.
    pub fn rms_norm(&mut self, weight: &'a [f32], input: ScratchId, output: ScratchId, eps: f32) {
        let weight = self.vector(weight);
        self.ops.push(GpuOp::RmsNorm {
            weight,
            input,
            output,
            eps,
        });
    }

    pub fn vector(&mut self, data: &'a [f32]) -> VectorId {
        self.vectors.push(data);
        VectorId(self.vectors.len() - 1)
    }

    pub fn state(&mut self, rows: usize, width: usize, half: bool) -> StateId {
        self.state.push(GpuStateBuffer { rows, width, half });
        StateId(self.state.len() - 1)
    }

    pub fn scratch(&mut self, width: usize) -> ScratchId {
        self.scratch.push(width);
        ScratchId(self.scratch.len() - 1)
    }

    /// Rows of a state buffer in which every token of a batch sees `window`
    /// positions. A batch of several tokens never goes past `max_seq_len`.
    pub fn window_rows(window: usize, max_seq_len: usize) -> usize {
        window
            .saturating_add(GPU_MAX_BATCH - 1)
            .min(max_seq_len)
            .max(1)
    }

    /// Check that every index and size fits together.
    pub fn validate(&self) -> Result<(), String> {
        let scratch = |id: ScratchId| self.scratch.get(id.0).copied().ok_or("unknown buffer");
        let vector = |id: VectorId| {
            self.vectors
                .get(id.0)
                .map(|v| v.len())
                .ok_or("unknown vector")
        };
        let state = |id: StateId| self.state.get(id.0).copied().ok_or("unknown state buffer");
        let check = |op: &GpuOp| -> Result<bool, &'static str> {
            Ok(match *op {
                GpuOp::MatMul {
                    matrix,
                    input,
                    output,
                } => {
                    let m = self.matrices.get(matrix.0).ok_or("unknown matrix")?;
                    input != output && (m.cols(), m.rows()) == (scratch(input)?, scratch(output)?)
                }
                GpuOp::RmsNorm {
                    weight,
                    input,
                    output,
                    ..
                } => {
                    let width = vector(weight)?;
                    input != output
                        && width > 0
                        && scratch(input)?.is_multiple_of(width)
                        && scratch(input)? == scratch(output)?
                }
                GpuOp::RopePairs { inv_freqs, data } => {
                    let half = vector(inv_freqs)?;
                    half > 0 && scratch(data)?.is_multiple_of(2 * half)
                }
                GpuOp::Rope {
                    inv_freqs,
                    data,
                    head_dim,
                } => {
                    let half = vector(inv_freqs)?;
                    half > 0 && 2 * half <= head_dim && scratch(data)?.is_multiple_of(head_dim)
                }
                GpuOp::Slice {
                    input,
                    output,
                    stride,
                    offset,
                } => {
                    let (from, to) = (scratch(input)?, scratch(output)?);
                    let pieces = from.checked_div(stride).unwrap_or(0);
                    input != output
                        && pieces > 0
                        && from.is_multiple_of(stride)
                        && to > 0
                        && to.is_multiple_of(pieces)
                        && offset < stride
                        && to / pieces <= stride - offset
                }
                GpuOp::Append { input, state: to } => {
                    let to = state(to)?;
                    to.rows > 0 && scratch(input)? == to.width
                }
                GpuOp::Attention(a) => {
                    let (keys, values) = (state(a.keys)?, state(a.values)?);
                    a.query != a.output
                        && a.num_kv_heads > 0
                        && a.num_heads.is_multiple_of(a.num_kv_heads)
                        && a.head_dim > 0
                        && a.window > 0
                        && a.window <= keys.rows
                        && keys == values
                        && keys.width == a.num_kv_heads * a.head_dim
                        && scratch(a.query)? == a.num_heads * a.head_dim
                        && scratch(a.output)? == a.num_heads * a.head_dim
                }
                GpuOp::GatedDeltaNet(n) => {
                    let state = state(n.state)?;
                    let inner = n.value_heads * n.head_dim;
                    let row = 2 * n.key_heads * n.head_dim + inner;
                    ![n.unit, n.values, n.alpha, n.beta].contains(&n.output)
                        && n.key_heads > 0
                        && inner > 0
                        && n.value_heads.is_multiple_of(n.key_heads)
                        && (scratch(n.unit)?, scratch(n.values)?) == (row, row)
                        && scratch(n.alpha)? == n.value_heads
                        && scratch(n.beta)? == n.value_heads
                        && scratch(n.output)? == inner
                        && vector(n.decay)? == 2 * n.value_heads
                        && !state.half
                        && (state.rows, state.width) == (inner, n.head_dim)
                }
                GpuOp::CausalConv {
                    input,
                    kernel,
                    state: past,
                    output,
                } => {
                    let (width, past) = (scratch(output)?, state(past)?);
                    input != output
                        && !past.half
                        && past.rows > 0
                        && past.width == width
                        && scratch(input)? == width
                        && vector(kernel)? == (past.rows + 1) * width
                }
                GpuOp::SigmoidGate { gate, data } => {
                    let heads = scratch(gate)?;
                    gate != data && heads > 0 && scratch(data)?.is_multiple_of(heads)
                }
                GpuOp::SiluMul { gate, up, output } | GpuOp::GeluMul { gate, up, output } => {
                    gate != output
                        && up != output
                        && scratch(gate)? == scratch(up)?
                        && scratch(gate)? == scratch(output)?
                }
                GpuOp::Add { input, data } | GpuOp::AddScaled { input, data, .. } => {
                    input != data && scratch(input)? == scratch(data)?
                }
                GpuOp::ShortConv {
                    input,
                    kernel,
                    state: past,
                    output,
                } => {
                    let (width, past) = (scratch(output)?, state(past)?);
                    input != output
                        && !past.half
                        && past.rows > 0
                        && past.width == width
                        && scratch(input)? == 3 * width
                        && vector(kernel)? == (past.rows + 1) * width
                }
            })
        };
        for (i, op) in self.ops.iter().enumerate() {
            match check(op) {
                Ok(true) => {}
                Ok(false) => return Err(format!("operation {i} has mismatched sizes: {op:?}")),
                Err(what) => return Err(format!("operation {i} names an {what}: {op:?}")),
            }
        }
        if let Some(last) = &self.last_token {
            let later = self.ops.get(last.first_op..);
            let later = later.ok_or("the last-token part starts after the operations")?;
            let writes_state = |op: &GpuOp| {
                matches!(
                    op,
                    GpuOp::Append { .. }
                        | GpuOp::GatedDeltaNet(_)
                        | GpuOp::ShortConv { .. }
                        | GpuOp::CausalConv { .. }
                )
            };
            if later.iter().any(writes_state) {
                return Err("an operation for the last token only writes state".into());
            }
            for &(from, to) in &last.rows {
                if from == to || scratch(from)? != scratch(to)? {
                    return Err("a last-token row does not fit its buffer".into());
                }
            }
        }
        let hidden = scratch(self.hidden)?;
        scratch(self.input)?;
        let head = match self.output_head {
            GpuOutputHead::F32(data) => hidden > 0 && data.len().is_multiple_of(hidden),
            GpuOutputHead::Packed(raw) => GpuMatrix::Packed(raw).cols() == hidden,
        };
        if !head || self.output_norm.len() != hidden {
            return Err("the output norm or head does not match the hidden state".into());
        }
        Ok(())
    }
}
