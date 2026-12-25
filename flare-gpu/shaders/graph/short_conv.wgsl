// Gated causal depthwise convolution of a batch of tokens.
//
// A row of `input` is [b, c, v], each `width` long. Channel d of token t is
//   c[t][d] * Σ_j kernel[j][d] * (b * v)[t - (steps - 1) + j][d]
// Products of earlier batches come from `state`, where short_conv_save.wgsl put
// position p in row p % (steps - 1). Positions before 0 count as zero.
//
// Bindings:
//   binding 0: input  — f32 [batch, 3, width]
//   binding 1: kernel — f32 [steps, width], oldest token first
//   binding 2: state  — f32 [steps - 1, width]
//   binding 3: output — f32 [batch, width]
//   binding 4: params — uniform
//
// Dispatch: [ceil(width / 64), batch, 1].

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> kernel: array<f32>;
@group(0) @binding(2) var<storage, read> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct Params {
    start_pos: u32,
    width:     u32,
    steps:     u32,
}
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(64)
fn graph_short_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let width = params.width;
    if d >= width {
        return;
    }
    let past = params.steps - 1u;
    var sum = 0.0;
    for (var j = 0u; j < params.steps; j = j + 1u) {
        // Tokens back from this one.
        let back = past - j;
        var product = 0.0;
        if back <= gid.y {
            let row = (gid.y - back) * 3u * width + d;
            product = input[row] * input[row + 2u * width];
        } else if back <= params.start_pos + gid.y {
            let position = params.start_pos + gid.y - back;
            product = state[(position % past) * width + d];
        }
        sum += kernel[j * width + d] * product;
    }
    output[gid.y * width + d] = sum * input[(gid.y * 3u + 1u) * width + d];
}
