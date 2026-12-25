
// Q4_K: 36-word blocks of 256 weights in 8 sub-blocks of 32 (one unit each).
// See dequant_matvec_q4k.wgsl for the layout.
//   w = d * scale[unit] * nibble - dmin * min[unit]

const UNITS_PER_BLOCK: u32 = 8u;

fn nibbles(word: u32, shift: u32) -> vec4<f32> {
    let bytes = vec4<u32>(word >> shift) >> vec4<u32>(0u, 8u, 16u, 24u);
    return vec4<f32>(bytes & vec4<u32>(15u));
}

/// (d * scale, dmin * min) of one unit of the block at word `base`.
fn scale_and_min(base: u32, unit: u32) -> vec2<f32> {
    let shift = (unit & 3u) * 8u;
    let a = (raw[base + 1u] >> shift) & 0xffu;
    let b = (raw[base + 2u] >> shift) & 0xffu;
    let c = (raw[base + 3u] >> shift) & 0xffu;
    let low = vec2<u32>(a, b) & vec2<u32>(63u);
    let high = vec2<u32>((c & 15u) | ((a >> 6u) << 4u), (c >> 4u) | ((b >> 6u) << 4u));
    return unpack2x16float(raw[base]) * vec2<f32>(select(low, high, unit >= 4u));
}

fn add_unit(
    blocks: vec4<u32>,
    unit: u32,
    x: u32,
    stride: u32,
    total: ptr<function, mat4x4<f32>>,
) {
    let bases = blocks * 36u;
    let words = bases + 4u + (unit / 2u) * UNIT_VEC4S;
    let shift = (unit & 1u) * 4u;

    var acc = mat4x4<f32>();
    var sums = vec4<f32>(0.0);
    for (var j = 0u; j < UNIT_VEC4S; j = j + 1u) {
        let tokens = inputs(x + j, stride);
        sums += vec4<f32>(1.0) * tokens;
        acc[0] += nibbles(raw[words[0] + j], shift) * tokens;
        acc[1] += nibbles(raw[words[1] + j], shift) * tokens;
        acc[2] += nibbles(raw[words[2] + j], shift) * tokens;
        acc[3] += nibbles(raw[words[3] + j], shift) * tokens;
    }
    let minus_sums = -sums;
    (*total)[0] += mat2x4<f32>(acc[0], minus_sums) * scale_and_min(bases[0], unit);
    (*total)[1] += mat2x4<f32>(acc[1], minus_sums) * scale_and_min(bases[1], unit);
    (*total)[2] += mat2x4<f32>(acc[2], minus_sums) * scale_and_min(bases[2], unit);
    (*total)[3] += mat2x4<f32>(acc[3], minus_sums) * scale_and_min(bases[3], unit);
}
