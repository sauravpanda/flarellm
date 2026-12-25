
// Q8_0: 34-byte blocks of an f16 scale and 32 signed bytes. A block starts at
// byte 0 or byte 2 of a u32; `aligned` marks the rows whose weights then start
// on a u32 boundary.
//
// The four rows are written out, here and in the other formats: indexing a
// local vector or matrix with a loop variable is far slower on Metal.

const UNITS_PER_BLOCK: u32 = 1u;

fn signed_bytes(quad: u32) -> vec4<f32> {
    let high = vec4<u32>(quad) << vec4<u32>(24u, 16u, 8u, 0u);
    return vec4<f32>(bitcast<vec4<i32>>(high) >> vec4<u32>(24u));
}

fn add_unit(
    blocks: vec4<u32>,
    unit: u32,
    x: u32,
    stride: u32,
    total: ptr<function, mat4x4<f32>>,
) {
    let bytes = blocks * 34u;
    let words = bytes / 4u;
    let aligned = (bytes & vec4<u32>(2u)) != vec4<u32>(0u);
    var previous = vec4<u32>(raw[words.x], raw[words.y], raw[words.z], raw[words.w]);
    let scales = select(previous, previous >> vec4<u32>(16u), aligned);

    var acc = mat4x4<f32>();
    for (var j = 0u; j < UNIT_VEC4S; j = j + 1u) {
        let at = words + 1u + j;
        let next = vec4<u32>(raw[at.x], raw[at.y], raw[at.z], raw[at.w]);
        let quads = select(
            (previous >> vec4<u32>(16u)) | (next << vec4<u32>(16u)),
            next,
            aligned,
        );
        previous = next;
        let tokens = inputs(x + j, stride);
        acc[0] += signed_bytes(quads[0]) * tokens;
        acc[1] += signed_bytes(quads[1]) * tokens;
        acc[2] += signed_bytes(quads[2]) * tokens;
        acc[3] += signed_bytes(quads[3]) * tokens;
    }
    (*total)[0] += half_float(scales[0]) * acc[0];
    (*total)[1] += half_float(scales[1]) * acc[1];
    (*total)[2] += half_float(scales[2]) * acc[2];
    (*total)[3] += half_float(scales[3]) * acc[3];
}
