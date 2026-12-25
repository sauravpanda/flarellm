
// Q6_K: 210-byte blocks of 256 weights. A unit is 32 weights with two signed
// scales, one per 16. See dequant_matvec_q6k.wgsl for the layout.
//   w = d * scale * ((low 4 bits | high 2 bits << 4) - 32)

const UNITS_PER_BLOCK: u32 = 8u;

/// Four bytes from an even byte offset.
fn quad_at(byte: u32) -> u32 {
    let word = byte / 4u;
    if (byte & 2u) == 0u {
        return raw[word];
    }
    return (raw[word] >> 16u) | (raw[word + 1u] << 16u);
}

fn six_bits(low: u32, high: u32) -> vec4<f32> {
    let bytes = (low & 0x0f0f0f0fu) | ((high & 0x03030303u) << 4u);
    let codes = (vec4<u32>(bytes) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(63u);
    return vec4<f32>(codes) - 32.0;
}

/// d times each of the two scales of one unit of the block at byte `base`.
fn scale_pair(base: u32, unit: u32) -> vec2<f32> {
    // The 16 scales are ordered by half, quarter, then weight.
    let pair = vec2<u32>(quad_at(base + 192u + unit * 2u));
    let scales = vec2<f32>(bitcast<vec2<i32>>(pair << vec2<u32>(24u, 16u)) >> vec2<u32>(24u));
    let d_at = base + 208u;
    return half_float(raw[d_at / 4u] >> ((d_at & 2u) * 8u)) * scales;
}

fn add_unit(
    blocks: vec4<u32>,
    unit: u32,
    x: u32,
    stride: u32,
    total: ptr<function, mat4x4<f32>>,
) {
    let half = unit / 4u;
    let quarter = unit % 4u;
    let bases = blocks * 210u;
    let low = bases + half * 64u + (quarter & 1u) * 32u;
    let low_shift = (quarter >> 1u) * 4u;
    let high = bases + 128u + half * 32u;
    let high_shift = quarter * 2u;

    let scales = mat4x2<f32>(
        scale_pair(bases[0], unit),
        scale_pair(bases[1], unit),
        scale_pair(bases[2], unit),
        scale_pair(bases[3], unit),
    );
    for (var j = 0u; j < UNIT_VEC4S; j = j + 1u) {
        let tokens = inputs(x + j, stride);
        let at = j * 4u;
        // The first scale covers weights 0..16 of the unit, the second 16..32.
        let second = j >= 4u;
        (*total)[0] += select(scales[0].x, scales[0].y, second)
            * (six_bits(quad_at(low[0] + at) >> low_shift, quad_at(high[0] + at) >> high_shift) * tokens);
        (*total)[1] += select(scales[1].x, scales[1].y, second)
            * (six_bits(quad_at(low[1] + at) >> low_shift, quad_at(high[1] + at) >> high_shift) * tokens);
        (*total)[2] += select(scales[2].x, scales[2].y, second)
            * (six_bits(quad_at(low[2] + at) >> low_shift, quad_at(high[2] + at) >> high_shift) * tokens);
        (*total)[3] += select(scales[3].x, scales[3].y, second)
            * (six_bits(quad_at(low[3] + at) >> low_shift, quad_at(high[3] + at) >> high_shift) * tokens);
    }
}
