//! GPU-resident prefill.
//!
//! The prompt is embedded on the CPU, uploaded once and run through every layer
//! on the GPU. K/V go straight into the GPU KV cache that decode reads, and only
//! the last token's logits are copied back. Long prompts are split into batches
//! of [`MAX_BATCH`] tokens, which bounds both the intermediate buffers and the
//! length of a single submission; batches need no readback between them.

use flare_core::model::{GpuPrefillInput, WeightFormat};

use super::*;

/// Most prompt tokens per submission. The largest intermediate is
/// `MAX_BATCH * intermediate_dim * 4` bytes, 16 MiB at 8192.
const MAX_BATCH: usize = 512;
/// The matmul kernels read inputs for whole groups of this many tokens.
pub(super) const TOKEN_GROUP: usize = 4;

const ROPE_SHADER: &str = include_str!("../../shaders/prefill/rope.wgsl");
const ATTENTION_F32_SHADER: &str = concat!(
    "alias KvElem = f32;\n",
    include_str!("../../shaders/prefill/attention.wgsl")
);
const ATTENTION_F16_SHADER: &str = concat!(
    "enable f16;\nalias KvElem = f16;\n",
    include_str!("../../shaders/prefill/attention.wgsl")
);
/// Kernel names and shaders for a batch of tokens and for a single one.
type MatmulKernels = [(&'static str, &'static str); 2];

macro_rules! matmul_kernels {
    ($name:literal) => {
        [
            (
                concat!("prefill_matmul_", $name),
                concat!(
                    include_str!("../../shaders/prefill/tokens_batch.wgsl"),
                    include_str!("../../shaders/prefill/matmul.wgsl"),
                    include_str!(concat!("../../shaders/prefill/matmul_", $name, ".wgsl"))
                ),
            ),
            (
                concat!("prefill_matmul_single_", $name),
                concat!(
                    include_str!("../../shaders/prefill/tokens_single.wgsl"),
                    include_str!("../../shaders/prefill/matmul.wgsl"),
                    include_str!(concat!("../../shaders/prefill/matmul_", $name, ".wgsl"))
                ),
            ),
        ]
    };
}
const MATMUL_Q8_0: MatmulKernels = matmul_kernels!("q8_0");
const MATMUL_Q4K: MatmulKernels = matmul_kernels!("q4k");
const MATMUL_Q6K: MatmulKernels = matmul_kernels!("q6k");

/// Intermediate buffers for one batch, reused by every layer.
pub(super) struct PrefillBuffers {
    x: wgpu::Buffer,
    normed: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    /// Output of a block before it is added to `x`.
    block_out: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    hidden: wgpu::Buffer,
    inv_freqs: wgpu::Buffer,
}

impl WebGpuBackend {
    fn create_prefill_buffers(
        &self,
        weights: &GpuResidentWeights,
        capacity: usize,
        inv_freqs: usize,
    ) -> PrefillBuffers {
        let buffer = |width: usize| self.create_intermediate_buffer(capacity * width);
        PrefillBuffers {
            x: buffer(weights.dim),
            normed: buffer(weights.dim),
            q: buffer(weights.q_dim),
            k: buffer(weights.kv_dim),
            v: buffer(weights.kv_dim),
            attn_out: buffer(weights.q_dim),
            block_out: buffer(weights.dim),
            gate: buffer(weights.intermediate_dim),
            up: buffer(weights.intermediate_dim),
            hidden: buffer(weights.intermediate_dim),
            // Not `create_buffer_init`, which panics instead of reporting device loss.
            inv_freqs: self.create_intermediate_buffer(inv_freqs),
        }
    }

    /// Whether the kernels and buffers below can run `input`.
    fn can_prefill(&self, input: &GpuPrefillInput<'_>) -> bool {
        let fits_cache = self
            .gpu_kv_cache
            .lock()
            .expect("gpu_kv_cache mutex poisoned")
            .as_ref()
            .is_some_and(|kv| input.start_pos + input.seq_len <= kv.max_seq_len);
        fits_cache
            && self.has_gpu_weights()
            && input.seq_len > 0
            && input.head_dim.is_multiple_of(4)
            && input.head_dim <= 256
            // The per-head norms run one workgroup per head and token.
            && input.num_heads * MAX_BATCH <= 65_535
            && input.rope_inv_freqs.len() == input.head_dim / 2
    }

    /// Run a prefill; `Ok(None)` if this input needs the CPU path.
    pub(super) async fn prefill_resident(
        &self,
        input: GpuPrefillInput<'_>,
    ) -> Result<Option<Vec<f32>>, GpuError> {
        if !self.can_prefill(&input) {
            return Ok(None);
        }
        // As in `try_forward_single_token_gpu_async`: cover pipeline creation,
        // encoding and submission, and pop every scope before the first await.
        let oom_scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal_scope = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let staging = self.submit_prefill(&input);
        let validation = validation_scope.pop();
        let internal = internal_scope.pop();
        let oom = oom_scope.pop();
        let logits = self
            .read_logits_checked(staging, [validation, internal, oom])
            .await;
        if logits.is_err() {
            // One of them may be what failed.
            self.forget_bind_groups();
        }
        logits.map(Some)
    }

    /// Record and submit every batch. Returns the staging buffer that receives
    /// the last token's logits.
    fn submit_prefill(&self, input: &GpuPrefillInput<'_>) -> wgpu::Buffer {
        let weights = self.gpu_weights.lock().expect("gpu_weights mutex poisoned");
        let weights = weights.as_ref().expect("checked by can_prefill");
        let kv = self
            .gpu_kv_cache
            .lock()
            .expect("gpu_kv_cache mutex poisoned");
        let kv = kv.as_ref().expect("checked by can_prefill");
        let forward = self
            .gpu_forward_buffers
            .lock()
            .expect("gpu_forward_buffers mutex poisoned");
        let forward = forward.as_ref().expect("allocated with the weights");
        let mut arena = self
            .uniform_arena
            .lock()
            .expect("uniform_arena mutex poisoned");

        let dim = weights.dim;
        let capacity = input.seq_len.min(MAX_BATCH).next_multiple_of(TOKEN_GROUP);
        let create = || self.create_prefill_buffers(weights, capacity, input.rope_inv_freqs.len());
        // Decoding allocates its buffers once, not for every token.
        let prompt_buffers;
        let buffers = if capacity == TOKEN_GROUP {
            forward.decode.get_or_init(create)
        } else {
            prompt_buffers = create();
            &prompt_buffers
        };
        self.queue.write_buffer(
            &buffers.inv_freqs,
            0,
            bytemuck::cast_slice(input.rope_inv_freqs),
        );
        let logits_size = (weights.vocab_size * 4) as u64;
        let staging = self.pool.get_staging(&self.device, logits_size);

        for (index, embeddings) in input.embeddings.chunks(MAX_BATCH * dim).enumerate() {
            let batch = embeddings.len() / dim;
            let start = input.start_pos + index * MAX_BATCH;
            arena.reset();
            if capacity == TOKEN_GROUP {
                arena.keep_bind_groups();
            }
            self.queue
                .write_buffer(&buffers.x, 0, bytemuck::cast_slice(embeddings));
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("prefill_gpu"),
                });
            for (layer_idx, layer) in weights.layers.iter().enumerate() {
                self.record_prefill_layer(
                    &mut encoder,
                    &mut arena,
                    weights,
                    layer,
                    (kv.key_buf(layer_idx), kv.val_buf(layer_idx), kv.is_f16()),
                    buffers,
                    input,
                    start,
                    batch,
                );
            }
            if index * MAX_BATCH + batch == input.seq_len {
                let row_bytes = (dim * 4) as u64;
                encoder.copy_buffer_to_buffer(
                    &buffers.x,
                    (batch as u64 - 1) * row_bytes,
                    &forward.x,
                    0,
                    row_bytes,
                );
                self.record_output_head(
                    &mut encoder,
                    &mut arena,
                    weights,
                    forward,
                    input.rms_norm_eps,
                );
                encoder.copy_buffer_to_buffer(&forward.logits, 0, &staging, 0, logits_size);
            }
            arena.upload(&self.queue);
            self.queue.submit(Some(encoder.finish()));
        }
        staging
    }

    #[allow(clippy::too_many_arguments)]
    fn record_prefill_layer(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        arena: &mut UniformArena,
        weights: &GpuResidentWeights,
        layer: &GpuLayerWeights,
        (keys, values, kv_f16): (&wgpu::Buffer, &wgpu::Buffer, bool),
        b: &PrefillBuffers,
        input: &GpuPrefillInput<'_>,
        start: usize,
        batch: usize,
    ) {
        let dim = weights.dim;
        let eps = input.rms_norm_eps;
        let kv_count = batch * weights.kv_dim;
        let kv_offset = start * weights.kv_dim;
        fn begin<'e>(encoder: &'e mut wgpu::CommandEncoder) -> wgpu::ComputePass<'e> {
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("prefill"),
                timestamp_writes: None,
            })
        }

        let mut pass = begin(encoder);
        self.dispatch_rmsnorm(
            &mut pass,
            arena,
            &b.x,
            &layer.attn_norm,
            &b.normed,
            dim,
            batch,
            eps,
        );
        for (weight, norm, heads, out) in [
            (&layer.wq, &layer.q_norm, input.num_heads, &b.q),
            (&layer.wk, &layer.k_norm, input.num_kv_heads, &b.k),
        ] {
            // Normalized per head (Qwen3) by way of `attn_out`, free until the
            // attention below.
            let projected = if norm.is_some() { &b.attn_out } else { out };
            self.dispatch_prefill_matmul(&mut pass, arena, weight, &b.normed, projected, batch);
            if let Some(norm) = norm {
                self.dispatch_rmsnorm(
                    &mut pass,
                    arena,
                    projected,
                    norm,
                    out,
                    input.head_dim,
                    batch * heads,
                    eps,
                );
            }
        }
        self.dispatch_prefill_matmul(&mut pass, arena, &layer.wv, &b.normed, &b.v, batch);
        for (data, heads) in [(&b.q, input.num_heads), (&b.k, input.num_kv_heads)] {
            self.dispatch_prefill_rope(
                &mut pass,
                arena,
                &b.inv_freqs,
                data,
                heads,
                input.head_dim,
                start,
                batch,
            );
        }

        // Append K/V to the cache, then attend over it.
        if kv_f16 {
            self.dispatch_f32_to_f16(&mut pass, arena, &b.k, keys, kv_count, kv_offset);
            self.dispatch_f32_to_f16(&mut pass, arena, &b.v, values, kv_count, kv_offset);
        } else {
            drop(pass);
            let (offset, size) = ((kv_offset * 4) as u64, (kv_count * 4) as u64);
            encoder.copy_buffer_to_buffer(&b.k, 0, keys, offset, size);
            encoder.copy_buffer_to_buffer(&b.v, 0, values, offset, size);
            pass = begin(encoder);
        }
        self.dispatch_prefill_attention(
            &mut pass, arena, keys, values, kv_f16, b, input, start, batch,
        );
        self.dispatch_prefill_matmul(
            &mut pass,
            arena,
            &layer.wo,
            &b.attn_out,
            &b.block_out,
            batch,
        );
        self.dispatch_prefill_residual(
            &mut pass,
            arena,
            layer.post_attn_norm.as_ref(),
            b,
            dim,
            batch,
            eps,
        );

        self.dispatch_rmsnorm(
            &mut pass,
            arena,
            &b.x,
            &layer.ffn_norm,
            &b.normed,
            dim,
            batch,
            eps,
        );
        self.dispatch_prefill_matmul(&mut pass, arena, &layer.w_gate, &b.normed, &b.gate, batch);
        self.dispatch_prefill_matmul(&mut pass, arena, &layer.w_up, &b.normed, &b.up, batch);
        self.dispatch_silu_mul(
            &mut pass,
            arena,
            &b.gate,
            &b.up,
            &b.hidden,
            batch * weights.intermediate_dim,
        );
        self.dispatch_prefill_matmul(
            &mut pass,
            arena,
            &layer.w_down,
            &b.hidden,
            &b.block_out,
            batch,
        );
        self.dispatch_prefill_residual(
            &mut pass,
            arena,
            layer.post_ffn_norm.as_ref(),
            b,
            dim,
            batch,
            eps,
        );
    }

    /// `x += block_out`, normalized first when the layer has a post-norm.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_prefill_residual(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        post_norm: Option<&wgpu::Buffer>,
        b: &PrefillBuffers,
        dim: usize,
        batch: usize,
        eps: f32,
    ) {
        let contribution = match post_norm {
            Some(norm) => {
                self.dispatch_rmsnorm(pass, arena, &b.block_out, norm, &b.normed, dim, batch, eps);
                &b.normed
            }
            None => &b.block_out,
        };
        self.dispatch_add_residual(pass, arena, contribution, &b.x, batch * dim);
    }

    /// `output = weight × input` for every token of the batch.
    fn dispatch_prefill_matmul(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        weight: &GpuWeightBuffer,
        input: &wgpu::Buffer,
        output: &wgpu::Buffer,
        batch: usize,
    ) {
        self.dispatch_matmul_into(
            pass,
            arena,
            weight,
            input,
            output.as_entire_buffer_binding(),
            batch,
        );
    }

    /// Logits of one shard of a packed output head, from `final_normed`.
    pub(super) fn dispatch_packed_head(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        weight: &GpuWeightBuffer,
        row_offset: usize,
        forward: &GpuForwardBuffers,
    ) {
        let logits = wgpu::BufferBinding {
            buffer: &forward.logits,
            offset: (row_offset * 4) as u64,
            size: std::num::NonZeroU64::new((weight.num_rows * 4) as u64),
        };
        self.dispatch_matmul_into(pass, arena, weight, &forward.final_normed, logits, 1);
    }

    fn dispatch_matmul_into(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        weight: &GpuWeightBuffer,
        input: &wgpu::Buffer,
        output: wgpu::BufferBinding<'_>,
        batch: usize,
    ) {
        let rows = weight.num_rows as u32;
        let tiled = match weight.format {
            WeightFormat::Q8_0 => Some(MATMUL_Q8_0),
            WeightFormat::Q4K => Some(MATMUL_Q4K),
            WeightFormat::Q6K => Some(MATMUL_Q6K),
            _ => None,
        };
        let (kernel, workgroups) = match tiled {
            Some([_, (name, shader)]) if batch == 1 => {
                ((name, shader, "prefill_matmul"), [rows.div_ceil(16), 1])
            }
            Some([(name, shader), _]) => (
                (name, shader, "prefill_matmul"),
                [rows.div_ceil(64), batch.div_ceil(TOKEN_GROUP) as u32],
            ),
            // Other formats run the decode kernel, one workgroup per result.
            None => {
                let name = Self::dequant_shader_name(weight.format);
                let shader = Self::dequant_shader_source(weight.format);
                ((name, shader, name), [rows, batch as u32])
            }
        };
        let params = [rows, weight.blocks_per_row as u32, batch as u32];
        self.dispatch_kernel(
            pass,
            arena,
            kernel,
            &Self::standard_layout(),
            &[
                weight.buf.as_entire_buffer_binding(),
                input.as_entire_buffer_binding(),
                output,
            ],
            &params,
            workgroups,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_prefill_rope(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        inv_freqs: &wgpu::Buffer,
        data: &wgpu::Buffer,
        heads: usize,
        head_dim: usize,
        start: usize,
        batch: usize,
    ) {
        let params = [heads as u32, head_dim as u32, batch as u32, start as u32];
        self.dispatch_kernel(
            pass,
            arena,
            ("prefill_rope", ROPE_SHADER, "prefill_rope"),
            &Self::single_input_layout(),
            &[
                inv_freqs.as_entire_buffer_binding(),
                data.as_entire_buffer_binding(),
            ],
            &params,
            [((heads * head_dim / 2) as u32).div_ceil(64), batch as u32],
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_prefill_attention(
        &self,
        pass: &mut wgpu::ComputePass<'_>,
        arena: &mut UniformArena,
        keys: &wgpu::Buffer,
        values: &wgpu::Buffer,
        kv_f16: bool,
        b: &PrefillBuffers,
        input: &GpuPrefillInput<'_>,
        start: usize,
        batch: usize,
    ) {
        let (name, shader) = if kv_f16 {
            ("prefill_attention_f16", ATTENTION_F16_SHADER)
        } else {
            ("prefill_attention_f32", ATTENTION_F32_SHADER)
        };
        let params = [
            start as u32,
            input.num_heads as u32,
            input.num_kv_heads as u32,
            input.head_dim as u32,
            self.resident_attention_scale(input.head_dim).to_bits(),
        ];
        self.dispatch_kernel(
            pass,
            arena,
            (name, shader, "prefill_attention"),
            &Self::attention_layout(),
            &[&b.q, keys, values, &b.attn_out].map(wgpu::Buffer::as_entire_buffer_binding),
            &params,
            [batch as u32, input.num_heads as u32],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composed_shaders_pass_naga_validation() {
        use wgpu::naga::valid::{Capabilities, ValidationFlags, Validator};
        let others = [
            ("rope", ROPE_SHADER),
            ("attention f32", ATTENTION_F32_SHADER),
            ("attention f16", ATTENTION_F16_SHADER),
        ];
        let matmuls = [MATMUL_Q8_0, MATMUL_Q4K, MATMUL_Q6K];
        for (name, source) in others.into_iter().chain(matmuls.into_iter().flatten()) {
            let module = wgpu::naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16)
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
        }
    }

    #[test]
    #[ignore = "requires a real GPU adapter"]
    fn bind_groups_are_reused_only_for_the_same_buffers() {
        let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
        let layout = gpu
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &WebGpuBackend::single_input_layout(),
            });
        let [a, b, c] = [0; 3].map(|_| gpu.create_intermediate_buffer(64));
        let mut arena = UniformArena::new(256);
        let mut submit = |keep: bool, pairs: &[[&wgpu::Buffer; 2]]| -> Vec<wgpu::BindGroup> {
            arena.reset();
            if keep {
                arena.keep_bind_groups();
            }
            let groups = pairs.iter().map(|pair| {
                let slot = arena.push(&gpu.device, &[0; 4]);
                let resources = pair.map(wgpu::Buffer::as_entire_buffer_binding);
                arena.bind_group(&gpu.device, "test", &layout, &resources, slot)
            });
            groups.collect()
        };

        let first = submit(true, &[[&a, &b], [&b, &c]]);
        assert!(first == submit(true, &[[&a, &b], [&b, &c]]), "reused");
        // A submit that doesn't keep them neither uses nor replaces them.
        assert!(first[0] != submit(false, &[[&a, &b]])[0]);
        let changed = submit(true, &[[&a, &b], [&a, &c]]);
        assert!(first[0] == changed[0] && first[1] != changed[1]);
        assert!(changed == submit(true, &[[&a, &b], [&a, &c]]));

        arena.forget_bind_groups();
        arena.reset();
        arena.keep_bind_groups();
        let slot = arena.push(&gpu.device, &[0; 4]);
        let resources = [&a, &b].map(wgpu::Buffer::as_entire_buffer_binding);
        assert!(first[0] != arena.bind_group(&gpu.device, "test", &layout, &resources, slot));
    }

    /// The tiled kernels against the per-row kernels that the format tests
    /// check, for sizes that leave partial tiles and unaligned blocks.
    #[test]
    #[ignore = "requires a real GPU adapter"]
    fn tiled_matmul_matches_dequant_matvec() {
        let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
        let mut state = 7u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 24
        };
        // Block size, and the offsets of its f16 scales.
        let formats: [(WeightFormat, usize, &[usize]); 3] = [
            (WeightFormat::Q8_0, 34, &[0]),
            (WeightFormat::Q4K, 144, &[0, 2]),
            (WeightFormat::Q6K, 210, &[208]),
        ];
        for (format, block_bytes, scale_offsets) in formats {
            for (rows, blocks, batch) in
                [(1, 1, 1), (67, 3, 1), (130, 20, 1), (67, 3, 5), (130, 6, 8)]
            {
                let mut data: Vec<u8> = (0..rows * blocks * block_bytes)
                    .map(|_| next() as u8)
                    .collect();
                for block in data.chunks_exact_mut(block_bytes) {
                    for &at in scale_offsets {
                        let scale = half::f16::from_f32((1 + next() % 9) as f32 / 1024.0);
                        block[at..at + 2].copy_from_slice(&scale.to_le_bytes());
                    }
                }
                let cols = blocks * format.weights_per_block();
                let input: Vec<f32> = (0..batch * cols)
                    .map(|_| next() as f32 / 128.0 - 1.0)
                    .collect();
                let raw = RawWeight {
                    data: data.into(),
                    format,
                    num_rows: rows,
                    blocks_per_row: blocks,
                };
                let expected = gpu.batched_dequant_matmul(&raw, &input, batch);

                let weight = gpu.upload_raw_weight(&raw);
                let padded = batch.next_multiple_of(TOKEN_GROUP);
                let x = gpu.create_intermediate_buffer(padded * cols);
                gpu.queue.write_buffer(&x, 0, bytemuck::cast_slice(&input));
                let out = gpu.create_intermediate_buffer(batch * rows);
                let bytes = (batch * rows * 4) as u64;
                let staging = gpu.pool.get_staging(&gpu.device, bytes);
                let mut arena = gpu.uniform_arena.lock().unwrap();
                arena.reset();
                let mut encoder = gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    gpu.dispatch_prefill_matmul(&mut pass, &mut arena, &weight, &x, &out, batch);
                }
                encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, bytes);
                arena.upload(&gpu.queue);
                gpu.queue.submit(Some(encoder.finish()));
                let none = || std::future::ready(None);
                let actual =
                    pollster::block_on(gpu.read_logits_checked(staging, [none(), none(), none()]))
                        .unwrap();

                let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
                assert!(scale > 0.0);
                for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (a - e).abs() <= 1e-4 * scale,
                        "{format:?} {rows}x{blocks} batch {batch} [{i}]: {a} vs {e}"
                    );
                }
            }
        }
    }
}
