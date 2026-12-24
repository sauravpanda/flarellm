// Fused Q2_K dequantize + batched matrix-vector multiply on GPU.
//
// Computes: output[b * num_rows + row] = Σ_j  dequant(raw[row, j]) * vec[b * in_cols + j]
// for each batch item b ∈ [0, batch_size) and output row ∈ [0, num_rows).
//
// Q2_K block layout (84 bytes = 21 u32 per block, 256 weights per block):
//   u32[0..4]   : scales[16]— per-sub-block nibbles: low nibble = scale, high nibble = min
//   u32[4..20]  : qs[64]    — 2-bit quantized values, 4 weights per byte, 32 weights apart
//   u32[20]     : d (f16 LE, lower 16 bits) + dmin (f16 LE, upper 16 bits)
//
// Weight reconstruction: w[i] = d * scale_nibble * q2 − dmin * min_nibble
//   where:
//     sub          = i / 16             (sub-block index, 0..15)
//     scale_nibble = scales[sub] & 0xF
//     min_nibble   = scales[sub] >> 4
//     q2           = (qs[(i/128)*32 + i%32] >> (((i%128)/32) * 2)) & 3
//
// One workgroup per (output row, batch item). 64 threads split the blocks;
// a tree reduction over workgroup-shared memory accumulates partial sums.
//
// Bindings (standard 4-entry layout: 2 read-only, 1 read-write, 1 uniform):
//   binding 0: raw    — packed Q2_K weight data [num_rows * num_blocks_per_row * 21]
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
fn dequant_matvec_q2k(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id)        wid: vec3<u32>,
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

        // Base offset for this block in the raw u32 array (21 u32 per block).
        let raw_base = (row * params.num_blocks_per_row + b) * 21u;
        // Corresponding start position in the input matrix for this batch item.
        let vec_base = batch * in_cols + b * 256u;

        // d and dmin packed as two f16 in u32[20].
        let dm   = unpack2x16float(raw[raw_base + 20u]);
        let d    = dm.x;
        let dmin = dm.y;

        // Iterate over 16 sub-blocks; each covers 16 weights, one from
        // each of 16 consecutive qs bytes.
        for (var sub = 0u; sub < 16u; sub = sub + 1u) {
            // scales[16] sit in u32[0..4].
            // Byte `sub` is at u32[sub/4], bit offset (sub%4)*8.
            let scale_byte   = (raw[raw_base + sub / 4u] >> ((sub % 4u) * 8u)) & 0xFFu;
            let scale_nibble = f32(scale_byte & 0x0Fu);
            let min_nibble   = f32((scale_byte >> 4u) & 0x0Fu);

            // Sub-blocks come in groups of 8 (128 weights, 32 qs bytes). Within a
            // group, sub-blocks 2s and 2s+1 use bits 2s..2s+1 of qs bytes 0-15 and 16-31.
            let qs_base = (sub / 8u) * 32u + (sub % 2u) * 16u;
            let shift   = (sub % 8u) / 2u * 2u;
            for (var l = 0u; l < 16u; l = l + 1u) {
                let k = qs_base + l; // qs byte index (0..63)
                // Byte k is at u32[4 + k/4], bit offset (k%4)*8.
                let q2 = f32((raw[raw_base + 4u + k / 4u] >> ((k % 4u) * 8u + shift)) & 3u);
                let w  = d * scale_nibble * q2 - dmin * min_nibble;
                acc = acc + w * vec[vec_base + sub * 16u + l];
            }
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
