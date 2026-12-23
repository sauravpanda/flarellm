// Dequantize Q5_K blocks on GPU.
//
// Layout (176 bytes / 44 u32 per block, 256 weights per block):
//   bytes  0-1  : d    (f16 LE)
//   bytes  2-3  : dmin (f16 LE)
//   bytes  4-15 : scales[12] — 8 (scale, min) pairs, same 6-bit encoding as Q4_K
//   bytes 16-47 : qh[32]    — high bits; bit w/32 of qh[w%32] is the 5th bit of weight w
//   bytes 48-175: ql[128]   — low 4 bits in 4 groups of 32 bytes; group g holds
//                             weights 64g..64g+31 in its low nibbles (sub-block 2g)
//                             and 64g+32..64g+63 in its high nibbles (sub-block 2g+1)
//
// Reconstruction: output[j] = d * sc[j/32] * q - dmin * mn[j/32]
//   where q = nibble | (high bit << 4)
//
// Scale decoding: identical to Q4_K (scales_raw[0..12] in bytes 4-15).
// Each thread handles one block.

@group(0) @binding(0) var<storage, read> raw: array<u32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    num_blocks: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn dequant_q5k(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let block_idx = gid.x;
    if block_idx >= params.num_blocks {
        return;
    }

    // 176 bytes per block = 44 u32; u is the base u32 index for this block.
    let u = block_idx * 44u;

    // d and dmin packed as two f16 in the first u32.
    let dm = unpack2x16float(raw[u]);
    let d    = dm.x;
    let dmin = dm.y;

    // Decode 8 scale/min pairs from scales_raw[0..12] = raw[u+1 .. u+4].
    //   scales_raw[0..4]  packed in raw[u+1]
    //   scales_raw[4..8]  packed in raw[u+2]
    //   scales_raw[8..12] packed in raw[u+3]
    // Same 6-bit encoding as Q4_K.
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

    // qh at raw[u+4 .. u+12]  (8 u32 = 32 bytes, bytes 16-47 of block)
    // ql at raw[u+12 .. u+44] (32 u32 = 128 bytes, bytes 48-175 of block)
    let out_base = block_idx * 256u;
    // Each ql byte yields a low-nibble and a high-nibble weight; qh holds the 5th bits.
    // Byte j is in group g = j / 32: weights 32g + j (low) and 32g + j + 32 (high).
    for (var j = 0u; j < 128u; j = j + 1u) {
        let ql_byte = (raw[u + 12u + j / 4u] >> ((j % 4u) * 8u)) & 0xFFu;
        let g = j / 32u;
        let l = j % 32u;

        // Bits 2g (low) and 2g+1 (high) of qh byte l.
        let qh_bits = raw[u + 4u + l / 4u] >> ((l % 4u) * 8u + 2u * g);
        let q_lo = (ql_byte & 0x0Fu) | ((qh_bits & 1u) << 4u);
        let q_hi = (ql_byte >> 4u) | (((qh_bits >> 1u) & 1u) << 4u);

        let w_lo = d * f32(sc[2u * g])      * f32(q_lo) - dmin * f32(mn[2u * g]);
        let w_hi = d * f32(sc[2u * g + 1u]) * f32(q_hi) - dmin * f32(mn[2u * g + 1u]);

        let pos = out_base + 32u * g + j;
        output[pos]       = w_lo;
        output[pos + 32u] = w_hi;
    }
}
