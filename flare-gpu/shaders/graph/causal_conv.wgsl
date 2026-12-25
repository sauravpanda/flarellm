// Causal depthwise convolution of a batch of tokens, followed by SiLU.
//
// Channel d of token t is silu(Σ_j kernel[j][d] * input[t - (steps - 1) + j][d]).
// Rows of earlier batches come from `state`, where causal_conv_save.wgsl put
// position p in row p % (steps - 1). Positions before 0 count as zero.
//
// Bindings:
//   binding 0: input  — f32 [batch, width]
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
fn graph_causal_conv(@builtin(global_invocation_id) gid: vec3<u32>) {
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
        var x = 0.0;
        if back <= gid.y {
            x = input[(gid.y - back) * width + d];
        } else if back <= params.start_pos + gid.y {
            let position = params.start_pos + gid.y - back;
            x = state[(position % past) * width + d];
        }
        sum += kernel[j * width + d] * x;
    }
    output[gid.y * width + d] = sum / (1.0 + exp(-sum));
}
