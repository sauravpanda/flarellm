//! GPU-resident pass of a model with its own graph.
//!
//! Runs the operations a [`GpuGraph`] lists, in batches of up to
//! [`GPU_MAX_BATCH`] tokens with one readback at the end, like the shared pass
//! in `prefill.rs`, whose kernels it reuses. State stays in GPU buffers.

use flare_core::arch::gpu::{
    GpuAttention, GpuGatedDeltaNet, GpuGraph, GpuLastToken, GpuMatrix, GpuOp, GpuStateBuffer,
    ScratchId, GPU_MAX_BATCH,
};

use super::prefill::TOKEN_GROUP;
use super::*;

const ROPE_PAIRS_SHADER: &str = include_str!("../../shaders/graph/rope_pairs.wgsl");
const SIGMOID_GATE_SHADER: &str = include_str!("../../shaders/graph/sigmoid_gate.wgsl");
const GELU_MUL_SHADER: &str = include_str!("../../shaders/graph/gelu_mul.wgsl");
const ADD_SCALED_SHADER: &str = include_str!("../../shaders/graph/add_scaled.wgsl");
const SLICE_SHADER: &str = include_str!("../../shaders/graph/slice.wgsl");
const CAUSAL_CONV_SHADER: &str = include_str!("../../shaders/graph/causal_conv.wgsl");
const CAUSAL_CONV_SAVE_SHADER: &str = include_str!("../../shaders/graph/causal_conv_save.wgsl");
const GATED_DELTA_NET_SHADER: &str = include_str!("../../shaders/graph/gated_delta_net.wgsl");
const SHORT_CONV_SHADER: &str = include_str!("../../shaders/graph/short_conv.wgsl");
const SHORT_CONV_SAVE_SHADER: &str = include_str!("../../shaders/graph/short_conv_save.wgsl");

/// Kernel name and shader for f32 and for f16 state.
type StateKernels = [(&'static str, &'static str); 2];

macro_rules! state_kernels {
    ($name:literal) => {
        [
            (
                concat!("graph_", $name, "_f32"),
                concat!(
                    "alias StateElem = f32;\n",
                    include_str!(concat!("../../shaders/graph/", $name, ".wgsl"))
                ),
            ),
            (
                concat!("graph_", $name, "_f16"),
                concat!(
                    "enable f16;\nalias StateElem = f16;\n",
                    include_str!(concat!("../../shaders/graph/", $name, ".wgsl"))
                ),
            ),
        ]
    };
}
const APPEND: StateKernels = state_kernels!("append");
const ATTENTION: StateKernels = state_kernels!("attention");

/// Workgroups that one dimension of a dispatch can have.
const MAX_WORKGROUPS: usize = 65_535;

enum Matrix {
    Packed(GpuWeightBuffer),
    Dense {
        buf: wgpu::Buffer,
        rows: usize,
        cols: usize,
    },
}

struct State {
    buf: wgpu::Buffer,
    shape: GpuStateBuffer,
    f16: bool,
}

/// An uploaded [`GpuGraph`]. The output norm and head are in
/// [`GpuResidentWeights`], which has no layers then.
pub(super) struct ResidentGraph {
    matrices: Vec<Matrix>,
    vectors: Vec<(wgpu::Buffer, usize)>,
    state: Vec<State>,
    scratch: Vec<usize>,
    ops: Vec<GpuOp>,
    last_token: Option<GpuLastToken>,
    input: ScratchId,
    hidden: ScratchId,
    output_norm_eps: f32,
    /// Intermediate buffers of a one-token pass, created on first use.
    decode: std::sync::OnceLock<Vec<wgpu::Buffer>>,
}

/// What the operations of one batch share.
struct Batch<'a> {
    graph: &'a ResidentGraph,
    scratch: &'a [wgpu::Buffer],
    /// Position of the first token.
    start: usize,
    tokens: usize,
}

impl Batch<'_> {
    fn buffer(&self, id: ScratchId) -> &wgpu::Buffer {
        &self.scratch[id.0]
    }

    fn width(&self, id: ScratchId) -> usize {
        self.graph.scratch[id.0]
    }
}

/// Whether the kernels can run `graph` within the device limits.
fn check_graph(graph: &GpuGraph<'_>, limits: &wgpu::Limits) -> Result<(), String> {
    graph.validate()?;
    let max_bytes = limits
        .max_buffer_size
        .min(limits.max_storage_buffer_binding_size);
    let fits = |what: &str, values: usize, bytes: usize| {
        let size = (values as u64).saturating_mul(bytes as u64);
        if size <= max_bytes {
            Ok(())
        } else {
            Err(format!(
                "{what} needs a {size}-byte buffer; the device allows {max_bytes}"
            ))
        }
    };
    for matrix in &graph.matrices {
        match matrix {
            GpuMatrix::Packed(raw) => fits("a weight matrix", raw.data.len(), 1)?,
            GpuMatrix::Dense { data, .. } => fits("a weight matrix", data.len(), 4)?,
        }
        if matrix.rows() > MAX_WORKGROUPS {
            return Err("a weight matrix has too many rows".into());
        }
    }
    for state in &graph.state {
        // As f32: whether f16 is used is up to the device.
        fits("the context", state.rows.saturating_mul(state.width), 4)?;
    }
    for &width in &graph.scratch {
        fits("a batch", width.saturating_mul(GPU_MAX_BATCH), 4)?;
        if width.saturating_mul(GPU_MAX_BATCH).div_ceil(256) > MAX_WORKGROUPS {
            return Err("a batch is too large for one dispatch".into());
        }
    }
    if let GpuOutputHead::F32(data) = graph.output_head {
        let shard = (data.len() * 4).min(WebGpuBackend::MAX_BUFFER_BYTES);
        fits("the output head", shard, 1)?;
    }
    for op in &graph.ops {
        let ok = match *op {
            // One workgroup per piece and token.
            GpuOp::RmsNorm { weight, input, .. } => {
                let pieces = graph.scratch[input.0] / graph.vectors[weight.0].len();
                pieces * GPU_MAX_BATCH <= MAX_WORKGROUPS
            }
            GpuOp::Attention(GpuAttention { head_dim, .. }) => {
                head_dim.is_multiple_of(4) && head_dim <= 512
            }
            GpuOp::GatedDeltaNet(GpuGatedDeltaNet { head_dim, .. }) => {
                head_dim.is_multiple_of(4) && head_dim <= 256
            }
            _ => true,
        };
        if !ok {
            return Err(format!("no kernel for these sizes: {op:?}"));
        }
    }
    Ok(())
}

impl WebGpuBackend {
    /// Upload a model graph and allocate its state.
    pub(super) fn upload_resident_graph(&self, graph: &GpuGraph<'_>) -> Result<(), String> {
        check_graph(graph, &self.device.limits())?;
        let matrix = |m: &GpuMatrix<'_>| match *m {
            GpuMatrix::Packed(raw) => Matrix::Packed(self.upload_raw_weight(raw)),
            GpuMatrix::Dense { data, rows, cols } => Matrix::Dense {
                buf: self.upload_f32_buffer(data),
                rows,
                cols,
            },
        };
        let state = |shape: &GpuStateBuffer| {
            let f16 = shape.half && self.supports_shader_f16();
            let values = shape.rows * shape.width;
            State {
                buf: self.create_intermediate_buffer(if f16 { values.div_ceil(2) } else { values }),
                shape: *shape,
                f16,
            }
        };
        let resident = ResidentGraph {
            matrices: graph.matrices.iter().map(matrix).collect(),
            vectors: graph
                .vectors
                .iter()
                .map(|v| (self.upload_f32_buffer(v), v.len()))
                .collect(),
            state: graph.state.iter().map(state).collect(),
            scratch: graph.scratch.clone(),
            ops: graph.ops.clone(),
            last_token: graph.last_token.clone(),
            input: graph.input,
            hidden: graph.hidden,
            output_norm_eps: graph.output_norm_eps,
            decode: std::sync::OnceLock::new(),
        };
        // The output projection is the shared one, without any shared layers.
        self.upload_weights_to_gpu(&[], &[], graph.output_norm, graph.output_head);
        *self.graph.lock().expect("graph mutex poisoned") = Some(resident);
        Ok(())
    }

    /// Run `input` rows from position `start`; the last token's logits.
    pub(super) async fn run_resident_graph(
        &self,
        input: &[f32],
        start: usize,
    ) -> Result<Vec<f32>, GpuError> {
        self.submit_checked(|| self.submit_graph(input, start))
            .await
    }

    fn submit_graph(&self, input: &[f32], start: usize) -> wgpu::Buffer {
        let graph = self.graph.lock().expect("graph mutex poisoned");
        let graph = graph.as_ref().expect("a graph was uploaded");
        let weights = self.gpu_weights.lock().expect("gpu_weights mutex poisoned");
        let weights = weights.as_ref().expect("uploaded with the graph");
        let forward = self
            .gpu_forward_buffers
            .lock()
            .expect("gpu_forward_buffers mutex poisoned");
        let forward = forward.as_ref().expect("allocated with the weights");
        let mut arena = self
            .uniform_arena
            .lock()
            .expect("uniform_arena mutex poisoned");

        let width = graph.scratch[graph.input.0];
        let tokens = input.len() / width;
        let capacity = tokens.min(GPU_MAX_BATCH).next_multiple_of(TOKEN_GROUP);
        let create = || -> Vec<wgpu::Buffer> {
            let buffer = |width: &usize| self.create_intermediate_buffer(capacity * width);
            graph.scratch.iter().map(buffer).collect()
        };
        // Decoding allocates its buffers once, not for every token.
        let prompt_buffers;
        let scratch: &[wgpu::Buffer] = if capacity == TOKEN_GROUP {
            graph.decode.get_or_init(create)
        } else {
            prompt_buffers = create();
            &prompt_buffers
        };
        let logits_size = (weights.vocab_size * 4) as u64;
        let staging = self.pool.get_staging(&self.device, logits_size);

        for (index, rows) in input.chunks(GPU_MAX_BATCH * width).enumerate() {
            let mut batch = Batch {
                graph,
                scratch,
                start: start + index * GPU_MAX_BATCH,
                tokens: rows.len() / width,
            };
            arena.reset();
            if capacity == TOKEN_GROUP {
                arena.keep_bind_groups();
            }
            self.queue
                .write_buffer(batch.buffer(graph.input), 0, bytemuck::cast_slice(rows));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("graph_gpu"),
                });
            let mut record = |encoder: &mut wgpu::CommandEncoder, batch: &Batch<'_>, ops| {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("graph"),
                    timestamp_writes: None,
                });
                for op in ops {
                    self.record_graph_op(&mut pass, &mut arena, batch, op);
                }
            };
            let (every_token, last_token) = match &graph.last_token {
                Some(last) => graph.ops.split_at(last.first_op),
                None => (&graph.ops[..], &[][..]),
            };
            record(&mut encoder, &batch, every_token);
            if index * GPU_MAX_BATCH + batch.tokens == tokens {
                if let Some(last) = &graph.last_token {
                    let row = batch.tokens - 1;
                    for &(from, to) in &last.rows {
                        let bytes = (batch.width(from) * 4) as u64;
                        encoder.copy_buffer_to_buffer(
                            batch.buffer(from),
                            row as u64 * bytes,
                            batch.buffer(to),
                            0,
                            bytes,
                        );
                    }
                    batch.start += row;
                    batch.tokens = 1;
                    record(&mut encoder, &batch, last_token);
                }
                let row_bytes = (weights.dim * 4) as u64;
                encoder.copy_buffer_to_buffer(
                    batch.buffer(graph.hidden),
                    (batch.tokens as u64 - 1) * row_bytes,
                    &forward.x,
                    0,
                    row_bytes,
                );
                self.record_output_head(
                    &mut encoder,
                    &mut arena,
                    weights,
                    forward,
                    graph.output_norm_eps,
                );
                encoder.copy_buffer_to_buffer(&forward.logits, 0, &staging, 0, logits_size);
            }
            arena.upload(&self.queue);
            self.queue.submit(Some(encoder.finish()));
        }
        staging
    }

    fn record_graph_op(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        b: &Batch<'_>,
        op: &GpuOp,
    ) {
        let (start, tokens) = (b.start as u32, b.tokens as u32);
        match *op {
            GpuOp::MatMul {
                matrix,
                input,
                output,
            } => {
                let (input, output) = (b.buffer(input), b.buffer(output));
                match &b.graph.matrices[matrix.0] {
                    Matrix::Packed(weight) => {
                        self.dispatch_prefill_matmul(pass, arena, weight, input, output, b.tokens)
                    }
                    Matrix::Dense { buf, rows, cols } => {
                        let (name, shader) = self.batched_matvec_shader_pair();
                        self.dispatch_kernel(
                            pass,
                            arena,
                            (name, shader, "batched_matvec"),
                            &Self::standard_layout(),
                            &[buf, input, output].map(wgpu::Buffer::as_entire_buffer_binding),
                            &[*rows as u32, *cols as u32, tokens],
                            [*rows as u32, tokens],
                        );
                    }
                }
            }
            GpuOp::RmsNorm {
                weight,
                input,
                output,
                eps,
            } => {
                let (weight, len) = &b.graph.vectors[weight.0];
                let rows = b.tokens * (b.width(input) / len);
                let (input, output) = (b.buffer(input), b.buffer(output));
                self.dispatch_rmsnorm(pass, arena, input, weight, output, *len, rows, eps);
            }
            GpuOp::Rope {
                inv_freqs,
                data,
                head_dim,
            } => {
                let (freqs, half) = &b.graph.vectors[inv_freqs.0];
                let heads = b.width(data) / head_dim;
                let data = b.buffer(data);
                self.dispatch_prefill_rope(
                    pass,
                    arena,
                    freqs,
                    data,
                    heads,
                    (2 * half, head_dim),
                    b.start,
                    b.tokens,
                );
            }
            GpuOp::RopePairs { inv_freqs, data } => {
                let (freqs, half) = &b.graph.vectors[inv_freqs.0];
                let width = b.width(data) as u32;
                self.dispatch_kernel(
                    pass,
                    arena,
                    ("graph_rope_pairs", ROPE_PAIRS_SHADER, "graph_rope_pairs"),
                    &Self::single_input_layout(),
                    &[freqs, b.buffer(data)].map(wgpu::Buffer::as_entire_buffer_binding),
                    &[start, width, *half as u32],
                    [(width / 2).div_ceil(64), tokens],
                );
            }
            GpuOp::Append { input, state } => {
                let state = &b.graph.state[state.0];
                let (name, shader) = APPEND[usize::from(state.f16)];
                let width = state.shape.width as u32;
                self.dispatch_kernel(
                    pass,
                    arena,
                    (name, shader, "graph_append"),
                    &Self::single_input_layout(),
                    &[b.buffer(input), &state.buf].map(wgpu::Buffer::as_entire_buffer_binding),
                    &[start, width, state.shape.rows as u32],
                    [width.div_ceil(64), tokens],
                );
            }
            GpuOp::Attention(attention) => {
                self.record_graph_attention(pass, arena, b, &attention);
            }
            GpuOp::GatedDeltaNet(net) => self.record_graph_delta_net(pass, arena, b, &net),
            GpuOp::Slice {
                input,
                output,
                stride,
                offset,
            } => {
                let pieces = b.width(input) / stride;
                let len = b.width(output) / pieces;
                self.dispatch_kernel(
                    pass,
                    arena,
                    ("graph_slice", SLICE_SHADER, "graph_slice"),
                    &Self::single_input_layout(),
                    &[input, output].map(|id| b.buffer(id).as_entire_buffer_binding()),
                    &[pieces, stride, offset, len].map(|n| n as u32),
                    [(b.width(output) as u32).div_ceil(64), tokens],
                );
            }
            GpuOp::CausalConv {
                input,
                kernel,
                state,
                output,
            } => {
                let state = &b.graph.state[state.0];
                let (rows, width) = (state.shape.rows as u32, state.shape.width as u32);
                let input = b.buffer(input);
                let kernel = &b.graph.vectors[kernel.0].0;
                self.dispatch_kernel(
                    pass,
                    arena,
                    ("graph_causal_conv", CAUSAL_CONV_SHADER, "graph_causal_conv"),
                    &Self::attention_layout(),
                    &[input, kernel, &state.buf, b.buffer(output)]
                        .map(wgpu::Buffer::as_entire_buffer_binding),
                    &[start, width, rows + 1],
                    [width.div_ceil(64), tokens],
                );
                self.dispatch_kernel(
                    pass,
                    arena,
                    (
                        "graph_causal_conv_save",
                        CAUSAL_CONV_SAVE_SHADER,
                        "graph_causal_conv_save",
                    ),
                    &Self::single_input_layout(),
                    &[input, &state.buf].map(wgpu::Buffer::as_entire_buffer_binding),
                    &[start, width, rows, tokens],
                    [width.div_ceil(64), tokens.min(rows)],
                );
            }
            GpuOp::SigmoidGate { gate, data } => {
                let (heads, width) = (b.width(gate) as u32, b.width(data) as u32);
                self.dispatch_kernel(
                    pass,
                    arena,
                    (
                        "graph_sigmoid_gate",
                        SIGMOID_GATE_SHADER,
                        "graph_sigmoid_gate",
                    ),
                    &Self::single_input_layout(),
                    &[gate, data].map(|id| b.buffer(id).as_entire_buffer_binding()),
                    &[heads, width / heads],
                    [width.div_ceil(64), tokens],
                );
            }
            GpuOp::SiluMul { gate, up, output } => {
                let size = b.tokens * b.width(output);
                let [gate, up, output] = [gate, up, output].map(|id| b.buffer(id));
                self.dispatch_silu_mul(pass, arena, gate, up, output, size);
            }
            GpuOp::GeluMul { gate, up, output } => {
                let size = (b.tokens * b.width(output)) as u32;
                self.dispatch_kernel(
                    pass,
                    arena,
                    ("graph_gelu_mul", GELU_MUL_SHADER, "graph_gelu_mul"),
                    &Self::standard_layout(),
                    &[gate, up, output].map(|id| b.buffer(id).as_entire_buffer_binding()),
                    &[size],
                    [size.div_ceil(256), 1],
                );
            }
            GpuOp::AddScaled { input, data, scale } => {
                let size = (b.tokens * b.width(data)) as u32;
                self.dispatch_kernel(
                    pass,
                    arena,
                    ("graph_add_scaled", ADD_SCALED_SHADER, "graph_add_scaled"),
                    &Self::single_input_layout(),
                    &[input, data].map(|id| b.buffer(id).as_entire_buffer_binding()),
                    &[size, scale.to_bits()],
                    [size.div_ceil(256), 1],
                );
            }
            GpuOp::Add { input, data } => {
                let size = b.tokens * b.width(data);
                self.dispatch_add_residual(pass, arena, b.buffer(input), b.buffer(data), size);
            }
            GpuOp::ShortConv {
                input,
                kernel,
                state,
                output,
            } => {
                let state = &b.graph.state[state.0];
                let (rows, width) = (state.shape.rows as u32, state.shape.width as u32);
                let input = b.buffer(input);
                self.dispatch_kernel(
                    pass,
                    arena,
                    ("graph_short_conv", SHORT_CONV_SHADER, "graph_short_conv"),
                    // Three inputs and an output, like attention.
                    &Self::attention_layout(),
                    &[
                        input,
                        &b.graph.vectors[kernel.0].0,
                        &state.buf,
                        b.buffer(output),
                    ]
                    .map(wgpu::Buffer::as_entire_buffer_binding),
                    &[start, width, rows + 1],
                    [width.div_ceil(64), tokens],
                );
                self.dispatch_kernel(
                    pass,
                    arena,
                    (
                        "graph_short_conv_save",
                        SHORT_CONV_SAVE_SHADER,
                        "graph_short_conv_save",
                    ),
                    &Self::single_input_layout(),
                    &[input, &state.buf].map(wgpu::Buffer::as_entire_buffer_binding),
                    &[start, width, rows, tokens],
                    [width.div_ceil(64), tokens.min(rows)],
                );
            }
        }
    }

    fn record_graph_delta_net(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        b: &Batch<'_>,
        net: &GpuGatedDeltaNet,
    ) {
        self.dispatch_kernel(
            pass,
            arena,
            (
                "graph_gated_delta_net",
                GATED_DELTA_NET_SHADER,
                "graph_gated_delta_net",
            ),
            &[
                storage_ro_entry(0),
                storage_ro_entry(1),
                storage_ro_entry(2),
                storage_ro_entry(3),
                storage_ro_entry(4),
                storage_rw_entry(5),
                storage_rw_entry(6),
                uniform_entry(7),
            ],
            &[
                b.buffer(net.unit),
                b.buffer(net.values),
                b.buffer(net.alpha),
                b.buffer(net.beta),
                &b.graph.vectors[net.decay.0].0,
                &b.graph.state[net.state.0].buf,
                b.buffer(net.output),
            ]
            .map(wgpu::Buffer::as_entire_buffer_binding),
            &[
                b.start as u32,
                b.tokens as u32,
                net.key_heads as u32,
                net.value_heads as u32,
                net.head_dim as u32,
                net.scale.to_bits(),
            ],
            [(net.head_dim as u32).div_ceil(64), net.value_heads as u32],
        );
    }

    fn record_graph_attention(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        b: &Batch<'_>,
        a: &GpuAttention,
    ) {
        // `validate` made sure that both have the same shape.
        let (keys, values) = (&b.graph.state[a.keys.0], &b.graph.state[a.values.0]);
        let (name, shader) = ATTENTION[usize::from(keys.f16)];
        let params = [
            b.start as u32,
            a.num_heads as u32,
            a.num_kv_heads as u32,
            a.head_dim as u32,
            a.window as u32,
            keys.shape.rows as u32,
            a.scale.to_bits(),
        ];
        self.dispatch_kernel(
            pass,
            arena,
            (name, shader, "graph_attention"),
            &Self::attention_layout(),
            &[
                b.buffer(a.query),
                &keys.buf,
                &values.buf,
                b.buffer(a.output),
            ]
            .map(wgpu::Buffer::as_entire_buffer_binding),
            &params,
            [b.tokens as u32, a.num_heads as u32],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checked before anything is allocated, so a refusal leaves nothing behind.
    #[test]
    fn graphs_beyond_the_device_limits_are_refused() {
        let (norm, weights) = ([1.0; 8], [0.0; 64]);
        let graph = |rows: usize| {
            let mut g = GpuGraph::new(8, &norm, 1e-5, GpuOutputHead::F32(&weights));
            let out = g.scratch(8);
            let dense = GpuMatrix::Dense {
                data: &weights,
                rows: 8,
                cols: 8,
            };
            g.mat_mul(dense, g.input, out);
            let state = g.state(rows, 8, true);
            g.ops.push(GpuOp::Append { input: out, state });
            g
        };
        // A batch takes 512 * 8 * 4 bytes, as do 512 rows of state.
        let limits = |binding: u64, buffer: u64| wgpu::Limits {
            max_storage_buffer_binding_size: binding,
            max_buffer_size: buffer,
            ..Default::default()
        };
        const SIZE: u64 = 512 * 8 * 4;
        assert_eq!(check_graph(&graph(512), &limits(SIZE, SIZE)), Ok(()));
        let context = check_graph(&graph(513), &limits(SIZE, 1 << 30)).unwrap_err();
        assert!(context.contains("the context needs"), "{context}");
        assert!(check_graph(&graph(513), &limits(1 << 30, SIZE)).is_err());
        assert!(check_graph(&graph(usize::MAX), &limits(1 << 30, 1 << 30)).is_err());
        let weight = check_graph(&graph(1), &limits(255, 1 << 30)).unwrap_err();
        assert!(weight.contains("a weight matrix needs"), "{weight}");
    }

    /// Two operations on one matrix, as in a model that repeats its layers.
    #[test]
    #[ignore = "requires a real GPU adapter"]
    fn a_matrix_used_twice_is_uploaded_once() {
        // Row i has its only value, 2, in column i + 1: a rotation and a factor.
        let mut shift = [0.0; 64];
        let mut identity = [0.0; 64];
        for i in 0..8 {
            shift[i * 8 + (i + 1) % 8] = 2.0;
            identity[i * 8 + i] = 1.0;
        }
        let norm = [1.0; 8];
        let mut g = GpuGraph::new(8, &norm, 1e-5, GpuOutputHead::F32(&identity));
        let [once, twice] = [0; 2].map(|_| g.scratch(8));
        let matrix = g.matrix(GpuMatrix::Dense {
            data: &shift,
            rows: 8,
            cols: 8,
        });
        for (input, output) in [(g.input, once), (once, twice)] {
            g.ops.push(GpuOp::MatMul {
                matrix,
                input,
                output,
            });
        }
        g.hidden = twice;

        let backend = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
        backend.upload_resident_graph(&g).unwrap();
        let resident = backend.graph.lock().unwrap();
        assert_eq!(resident.as_ref().unwrap().matrices.len(), 1);
        drop(resident);

        let input = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0, 7.0, 8.0];
        let logits = pollster::block_on(backend.run_resident_graph(&input, 0)).unwrap();
        let rms = (input.iter().map(|x| x * x).sum::<f32>() / 8.0).sqrt();
        for (i, logit) in logits.iter().enumerate() {
            let expected = input[(i + 2) % 8] / rms;
            assert!(
                (logit - expected).abs() < 1e-4,
                "{i}: {logit} vs {expected}"
            );
        }
    }

    #[test]
    fn recurrent_convolution_rows_must_stay_f32() {
        let (norm, weights, kernel) = ([1.0; 8], [0.0; 64], [0.0; 24]);
        let causal = |half: bool| {
            let mut g = GpuGraph::new(8, &norm, 1e-5, GpuOutputHead::F32(&weights));
            let [input, output] = [0; 2].map(|_| g.scratch(8));
            let kernel = g.vector(&kernel);
            let state = g.state(2, 8, half);
            g.ops.push(GpuOp::CausalConv {
                input,
                kernel,
                state,
                output,
            });
            g.validate()
        };
        assert_eq!(causal(false), Ok(()));
        assert!(causal(true).is_err());
        let graph = |half: bool| {
            let mut g = GpuGraph::new(8, &norm, 1e-5, GpuOutputHead::F32(&weights));
            let (input, output) = (g.scratch(24), g.scratch(8));
            let kernel = g.vector(&kernel);
            let state = g.state(2, 8, half);
            g.ops.push(GpuOp::ShortConv {
                input,
                kernel,
                state,
                output,
            });
            g.validate()
        };
        assert_eq!(graph(false), Ok(()));
        assert!(graph(true).is_err());
    }

    #[test]
    fn delta_net_state_must_be_f32_and_heads_must_fit_the_kernel() {
        let (norm, weights, decay) = ([1.0; 8], [0.0; 64], [0.0; 4]);
        let check = |half: bool, head_dim: usize| {
            let mut g = GpuGraph::new(8, &norm, 1e-5, GpuOutputHead::F32(&weights));
            // One key head for two value heads.
            let [unit, values] = [0; 2].map(|_| g.scratch(4 * head_dim));
            let [alpha, beta] = [0; 2].map(|_| g.scratch(2));
            let output = g.scratch(2 * head_dim);
            let decay = g.vector(&decay);
            let state = g.state(2 * head_dim, head_dim, half);
            g.ops.push(GpuOp::GatedDeltaNet(GpuGatedDeltaNet {
                unit,
                values,
                alpha,
                beta,
                decay,
                state,
                output,
                key_heads: 1,
                value_heads: 2,
                head_dim,
                scale: 1.0,
            }));
            check_graph(&g, &wgpu::Limits::default())
        };
        assert_eq!(check(false, 128), Ok(()));
        assert!(check(true, 128).unwrap_err().contains("mismatched sizes"));
        for unsupported in [126, 260] {
            assert!(check(false, unsupported).unwrap_err().contains("no kernel"));
        }
    }

    #[test]
    fn graph_shaders_pass_naga_validation() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let others = [
            ("rope pairs", ROPE_PAIRS_SHADER),
            ("sigmoid gate", SIGMOID_GATE_SHADER),
            ("gelu mul", GELU_MUL_SHADER),
            ("add scaled", ADD_SCALED_SHADER),
            ("slice", SLICE_SHADER),
            ("causal conv", CAUSAL_CONV_SHADER),
            ("causal conv save", CAUSAL_CONV_SAVE_SHADER),
            ("gated delta net", GATED_DELTA_NET_SHADER),
            ("short conv", SHORT_CONV_SHADER),
            ("short conv save", SHORT_CONV_SAVE_SHADER),
        ];
        for (name, source) in others.into_iter().chain(APPEND).chain(ATTENTION) {
            let source = crate::pipeline::native_wgsl(source);
            let module = wgpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
        }
    }
}
