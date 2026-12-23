// Dequantize Q4_K blocks on GPU.
//
// Layout (144 bytes / 36 u32 per block, 256 weights per block):
//   bytes  0-1  : d    (f16 LE overall delta)
//   bytes  2-3  : dmin (f16 LE overall min delta)
//   bytes  4-15 : scales[12] — 8 sub-block (scale, min) pairs encoded in 12 bytes
//   bytes 16-143: qs[128]    — 4-bit nibbles in 4 groups of 32 bytes; group g holds
//                              weights 64g..64g+31 in its low nibbles (sub-block 2g)
//                              and 64g+32..64g+63 in its high nibbles (sub-block 2g+1)
//
// Scale decoding (ggml `get_scale_min_k4`):
//   For i in 0..4:
//     sc[i]     = scales_raw[i]     & 0x3F
//     mn[i]     = scales_raw[i+4]   & 0x3F
//     sc[i+4]   = (scales_raw[i+8] & 0x0F) | ((scales_raw[i]   >> 6) << 4)
//     mn[i+4]   = (scales_raw[i+8] >> 4)   | ((scales_raw[i+4] >> 6) << 4)
//
// Reconstruction: output[j] = d * sc[j/32] * nibble - dmin * mn[j/32]
//
// Each thread handles one block.

@group(0) @binding(0) var<storage, read> raw: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    num_blocks: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn dequant_q4k(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let block_idx = gid.x;
    if block_idx >= params.num_blocks {
        return;
    }

    // 144 bytes per block = 36 u32
    let u = block_idx * 36u;

    // d and dmin as two f16 packed in the first u32
    let dm = unpack2x16float(raw[u]);
    let d = dm.x;
    let dmin = dm.y;

    // Decode 8 scale/min pairs from scales_raw[0..12] = raw[u+1 .. u+4]
    // scales_raw[0..4]  packed in raw[u+1]
    // scales_raw[4..8]  packed in raw[u+2]
    // scales_raw[8..12] packed in raw[u+3]
    var sc: array<u32, 8>;
    var mn: array<u32, 8>;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let sr_i  = (raw[u + 1u] >> (i * 8u)) & 0xFFu;
        let sr_i4 = (raw[u + 2u] >> (i * 8u)) & 0xFFu;
        let sr_i8 = (raw[u + 3u] >> (i * 8u)) & 0xFFu;
        sc[i]      = sr_i & 0x3Fu;
        mn[i]      = sr_i4 & 0x3Fu;
        sc[i + 4u] = (sr_i8 & 0x0Fu) | ((sr_i >> 6u) << 4u);
        mn[i + 4u] = (sr_i8 >> 4u) | ((sr_i4 >> 6u) << 4u);
    }

    // qs[128] at bytes 16-143 = raw[u+4 .. u+36]  (32 u32 = 128 bytes)
    let out_base = block_idx * 256u;
    for (var j = 0u; j < 128u; j = j + 1u) {
        let q_u32    = raw[u + 4u + j / 4u];
        let byte_val = (q_u32 >> ((j % 4u) * 8u)) & 0xFFu;
        let lo_nibble = byte_val & 0x0Fu;
        let hi_nibble = (byte_val >> 4u) & 0x0Fu;

        // Byte j is in group g: weights 32g + j (low) and 32g + j + 32 (high).
        let g = j / 32u;
        let pos = out_base + 32u * g + j;
        output[pos]       = d * f32(sc[2u * g])      * f32(lo_nibble) - dmin * f32(mn[2u * g]);
        output[pos + 32u] = d * f32(sc[2u * g + 1u]) * f32(hi_nibble) - dmin * f32(mn[2u * g + 1u]);
    }
}
