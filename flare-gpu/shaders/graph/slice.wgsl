// Copy the same part of every piece of a batch: value i of output piece p is
// value offset + i of input piece p.
//
// Bindings:
//   binding 0: input  — f32 [batch, pieces, stride]
//   binding 1: output — f32 [batch, pieces, len]
//   binding 2: params — uniform
//
// Dispatch: [ceil(pieces * len / 64), batch, 1].

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    pieces: u32,
    stride: u32,
    offset: u32,
    len:    u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn graph_slice(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.pieces * params.len;
    if gid.x >= width {
        return;
    }
    let piece = gid.y * params.pieces + gid.x / params.len;
    output[gid.y * width + gid.x] =
        input[piece * params.stride + params.offset + gid.x % params.len];
}
