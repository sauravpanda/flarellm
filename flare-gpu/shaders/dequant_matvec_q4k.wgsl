// Fused Q4_K dequantize + batched matrix-vector multiply on GPU.
//
// Computes: output[b * num_rows + row] = Σ_j  dequant(raw[row, j]) * vec[b * in_cols + j]
// for each batch item b ∈ [0, batch_size) and output row ∈ [0, num_rows).
//
// Q4_K block layout (144 bytes = 36 u32 per block, 256 weights per block):
//   u32[0]     : d (f16 LE, lower 16 bits) + dmin (f16 LE, upper 16 bits)
//   u32[1..4]  : scales[12] — 8 (scale, min) pairs packed in 12 bytes
//   u32[4..36] : qs[128] — 4-bit nibbles in 4 groups of 32 bytes; group g holds
//                           weights 64g..64g+31 in its low nibbles (sub-block 2g)
//                           and 64g+32..64g+63 in its high nibbles (sub-block 2g+1)
//
// Scale decoding (ggml `get_scale_min_k4`, same as dequant_q4k.wgsl):
//   sc[i]     = scales_raw[i]   & 0x3F
//   mn[i]     = scales_raw[i+4] & 0x3F
//   sc[i+4]   = (scales_raw[i+8] & 0x0F) | ((scales_raw[i] >> 6) << 4)
//   mn[i+4]   = (scales_raw[i+8] >> 4) | ((scales_raw[i+4] >> 6) << 4)
//
// Weight reconstruction: w[j] = d * sc[j/32] * nibble - dmin * mn[j/32]
//
// One workgroup per (output row, batch item). 64 threads split the blocks;
// a tree reduction over workgroup-shared memory accumulates partial sums.
//
// Bindings (standard 4-entry layout: 2 read-only, 1 read-write, 1 uniform):
//   binding 0: raw    — packed Q4_K weight data [num_rows * num_blocks_per_row * 36]
//   binding 1: vec    — f32 input matrix        [batch_size * num_blocks_per_row * 256]
//   binding 2: output — f32 result              [batch_size * num_rows]
//   binding 3: params — uniform

@group(0) @binding(0) var<storage, read> raw: array<u32>;
@group(0) @binding(1) var<storage, read> vec: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    num_rows:           u32,
    num_blocks_per_row: u32,
    batch_size:         u32,
}
@group(0) @binding(3) var<uniform> params: Params;

/// Workgroup-shared partial sums for the tree reduction.
var<workgroup> partials: array<f32, 64>;

@compute @workgroup_size(64)
fn dequant_matvec_q4k(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row   = wid.x;
    let batch = wid.y;
    if row >= params.num_rows || batch >= params.batch_size {
        return;
    }

    let tid = lid.x;
    let in_cols = params.num_blocks_per_row * 256u;
    var acc: f32 = 0.0;

    // Each thread strides across blocks in this row.
    var b: u32 = tid;
    loop {
        if b >= params.num_blocks_per_row {
            break;
        }

        // Base offset for this block in the raw u32 array (36 u32 per block).
        let raw_base = (row * params.num_blocks_per_row + b) * 36u;
        // Corresponding start position in the input matrix for this batch item.
        let vec_base = batch * in_cols + b * 256u;

        // d and dmin packed as two f16 in the first u32 of the block.
        let dm = unpack2x16float(raw[raw_base]);
        let d = dm.x;
        let dmin = dm.y;

        // Decode 8 scale/min pairs from scales_raw[0..12].
        var sc: array<u32, 8>;
        var mn: array<u32, 8>;
        for (var i = 0u; i < 4u; i = i + 1u) {
            let sr_i  = (raw[raw_base + 1u] >> (i * 8u)) & 0xFFu;
            let sr_i4 = (raw[raw_base + 2u] >> (i * 8u)) & 0xFFu;
            let sr_i8 = (raw[raw_base + 3u] >> (i * 8u)) & 0xFFu;
            sc[i]      = sr_i & 0x3Fu;
            mn[i]      = sr_i4 & 0x3Fu;
            sc[i + 4u] = (sr_i8 & 0x0Fu) | ((sr_i >> 6u) << 4u);
            mn[i + 4u] = (sr_i8 >> 4u) | ((sr_i4 >> 6u) << 4u);
        }

        // Process qs[128]: each byte yields two 4-bit nibbles → two weights.
        // Byte j is in group g = j / 32: weights 32g + j (low) and 32g + j + 32 (high).
        for (var j = 0u; j < 128u; j = j + 1u) {
            let q_u32    = raw[raw_base + 4u + j / 4u];
            let byte_val = (q_u32 >> ((j % 4u) * 8u)) & 0xFFu;
            let lo = f32(byte_val & 0x0Fu);
            let hi = f32((byte_val >> 4u) & 0x0Fu);
            let g = j / 32u;

            let w_lo = d * f32(sc[2u * g])      * lo - dmin * f32(mn[2u * g]);
            let w_hi = d * f32(sc[2u * g + 1u]) * hi - dmin * f32(mn[2u * g + 1u]);

            let pos = 32u * g + j;
            acc = acc + w_lo * vec[vec_base + pos];
            acc = acc + w_hi * vec[vec_base + pos + 32u];
        }

        b = b + 64u;
    }

    partials[tid] = acc;
    workgroupBarrier();

    // Parallel tree reduction: 64 → 1.
    if tid < 32u {
        partials[tid] = partials[tid] + partials[tid + 32u];
    }
    workgroupBarrier();
    if tid < 16u {
        partials[tid] = partials[tid] + partials[tid + 16u];
    }
    workgroupBarrier();
    if tid < 8u {
        partials[tid] = partials[tid] + partials[tid + 8u];
    }
    workgroupBarrier();
    if tid < 4u {
        partials[tid] = partials[tid] + partials[tid + 4u];
    }
    workgroupBarrier();
    if tid < 2u {
        partials[tid] = partials[tid] + partials[tid + 2u];
    }
    workgroupBarrier();
    if tid < 1u {
        partials[tid] = partials[tid] + partials[tid + 1u];
    }
    workgroupBarrier();

    if tid == 0u {
        output[batch * params.num_rows + row] = partials[0u];
    }
}
