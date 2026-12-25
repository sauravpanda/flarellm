// Multiply each head of a batch by the sigmoid of its gate.
//
// Bindings:
//   binding 0: gate   — f32 [batch, heads]
//   binding 1: data   — f32 [batch, heads, head_dim], modified in place
//   binding 2: params — uniform
//
// Dispatch: [ceil(heads * head_dim / 64), batch, 1].

@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;

struct Params {
    heads:    u32,
    head_dim: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn graph_sigmoid_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = params.heads * params.head_dim;
    if gid.x >= width {
        return;
    }
    let g = gate[gid.y * params.heads + gid.x / params.head_dim];
    data[gid.y * width + gid.x] *= 1.0 / (1.0 + exp(-g));
}
