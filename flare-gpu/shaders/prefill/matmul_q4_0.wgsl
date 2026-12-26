
// Q4_0: 18-byte blocks of an f16 scale and 32 weights of 4 bits. The low halves
// of the 16 bytes are weights 0 to 15 and the high halves 16 to 31.
//   w = scale * (nibble - 8)
//
// A block starts at byte 0 or byte 2 of a u32, as in matmul_q8_0.wgsl.

const UNITS_PER_BLOCK: u32 = 1u;

fn nibbles(word: u32, shift: u32) -> vec4<f32> {
    let bytes = vec4<u32>(word >> shift) >> vec4<u32>(0u, 8u, 16u, 24u);
    return vec4<f32>(bytes & vec4<u32>(15u)) - 8.0;
}

fn add_unit(
    blocks: vec4<u32>,
    unit: u32,
    x: u32,
    stride: u32,
    total: ptr<function, mat4x4<f32>>,
) {
    let bytes = blocks * 18u;
    let words = bytes / 4u;
    let aligned = (bytes & vec4<u32>(2u)) != vec4<u32>(0u);
    var previous = vec4<u32>(raw[words.x], raw[words.y], raw[words.z], raw[words.w]);
    let scales = select(previous, previous >> vec4<u32>(16u), aligned);

    var acc = mat4x4<f32>();
    for (var j = 0u; j < UNIT_VEC4S / 2u; j = j + 1u) {
        let at = words + 1u + j;
        let next = vec4<u32>(raw[at.x], raw[at.y], raw[at.z], raw[at.w]);
        let quads = select(
            (previous >> vec4<u32>(16u)) | (next << vec4<u32>(16u)),
            next,
            aligned,
        );
        previous = next;
        let low = inputs(x + j, stride);
        let high = inputs(x + UNIT_VEC4S / 2u + j, stride);
        acc[0] += nibbles(quads[0], 0u) * low + nibbles(quads[0], 4u) * high;
        acc[1] += nibbles(quads[1], 0u) * low + nibbles(quads[1], 4u) * high;
        acc[2] += nibbles(quads[2], 0u) * low + nibbles(quads[2], 4u) * high;
        acc[3] += nibbles(quads[3], 0u) * low + nibbles(quads[3], 4u) * high;
    }
    (*total)[0] += half_float(scales[0]) * acc[0];
    (*total)[1] += half_float(scales[1]) * acc[1];
    (*total)[2] += half_float(scales[2]) * acc[2];
    (*total)[3] += half_float(scales[3]) * acc[3];
}
