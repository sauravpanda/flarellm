// Keep the convolution inputs that the next batch needs.
//
// Stores b * v of the last min(batch, rows) tokens; position p goes to row
// p % rows. Runs after short_conv.wgsl, which reads the previous contents.
//
// Bindings:
//   binding 0: input  — f32 [batch, 3, width], rows of [b, c, v]
//   binding 1: state  — f32 [rows, width]
//   binding 2: params — uniform
//
// Dispatch: [ceil(width / 64), min(batch, rows), 1].

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> state: array<f32>;

struct Params {
    start_pos: u32,
    width:     u32,
    rows:      u32,
    batch:     u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn graph_short_conv_save(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if d >= params.width {
        return;
    }
    let token = params.batch - min(params.batch, params.rows) + gid.y;
    let row = token * 3u * params.width + d;
    let to = (params.start_pos + token) % params.rows;
    state[to * params.width + d] = input[row] * input[row + 2u * params.width];
}
