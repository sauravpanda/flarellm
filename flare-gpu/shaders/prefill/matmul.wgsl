// Quantized weight matrix times a batch of prompt tokens, for prefill.
//
// Computes the same result as the dequant_matvec_* kernels:
//   output[b * num_rows + row] = Σ_j  dequant(raw[row, j]) * vec[b * in_cols + j]
// but each invocation handles a tile of 4 rows × 4 tokens, so every decoded
// weight and every loaded input is used four times.
//
// A row is split across SEGMENTS invocations, whose partial sums are then added
// up. That shortens the longest dependency chain, which dominates when a short
// prompt has fewer tiles than the GPU has lanes.
//
// This is the format-independent half. src/backend/prefill.rs appends one of
// matmul_*.wgsl, which provides:
//   const UNITS_PER_BLOCK  — units of 32 weights per quantized block
//   fn add_unit(blocks, unit, x, stride, total)
//       adds the product of one unit in four rows and four tokens to `total`
//
// Bindings:
//   binding 0: raw    — packed weights, padded to 4 bytes
//   binding 1: vec    — f32 inputs, rows padded up to a multiple of 4 tokens
//   binding 2: output — f32 results [batch_size * num_rows]
//   binding 3: params — uniform
//
// Dispatch: [ceil(num_rows / 64), ceil(batch_size / 4), 1].

@group(0) @binding(0) var<storage, read> raw: array<u32>;
@group(0) @binding(1) var<storage, read> vec: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    num_rows:           u32,
    num_blocks_per_row: u32,
    batch_size:         u32,
}
@group(0) @binding(3) var<uniform> params: Params;

const SEGMENTS: u32 = 4u;
/// vec4 inputs per unit of 32 weights.
const UNIT_VEC4S: u32 = 8u;

/// Column r holds row r of the tile; its component t is token t.
var<workgroup> partials: array<mat4x4<f32>, 64>;

/// Four consecutive inputs of each of the four tokens.
fn inputs(at: u32, stride: u32) -> mat4x4<f32> {
    return mat4x4<f32>(vec[at], vec[at + stride], vec[at + 2u * stride], vec[at + 3u * stride]);
}

/// The f16 in the low half of `bits`.
fn half_float(bits: u32) -> f32 {
    return unpack2x16float(bits).x;
}

@compute @workgroup_size(64)
fn prefill_matmul(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let row = (wid.x * (64u / SEGMENTS) + lane / SEGMENTS) * 4u;
    let first = wid.y * 4u;

    var total = mat4x4<f32>();
    if row < params.num_rows {
        // Rows past the end repeat the last one; their results are dropped.
        let rows = min(row + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(params.num_rows - 1u));
        let units = params.num_blocks_per_row * UNITS_PER_BLOCK;
        let stride = units * UNIT_VEC4S;
        for (var u = lane % SEGMENTS; u < units; u = u + SEGMENTS) {
            let blocks = rows * params.num_blocks_per_row + u / UNITS_PER_BLOCK;
            add_unit(blocks, u % UNITS_PER_BLOCK, first * stride + u * UNIT_VEC4S, stride, &total);
        }
    }

    partials[lane] = total;
    workgroupBarrier();
    if lane % SEGMENTS != 0u {
        return;
    }
    for (var s = 1u; s < SEGMENTS; s = s + 1u) {
        total += partials[lane + s];
    }

    for (var r = 0u; r < 4u; r = r + 1u) {
        for (var t = 0u; t < 4u; t = t + 1u) {
            if row + r < params.num_rows && first + t < params.batch_size {
                output[(first + t) * params.num_rows + row + r] = total[r][t];
            }
        }
    }
}
