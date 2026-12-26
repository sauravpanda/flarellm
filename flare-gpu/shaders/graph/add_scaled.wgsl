// data = (data + input) * scale.
//
// Bindings:
//   binding 0: input  — f32 [size]
//   binding 1: data   — f32 [size], modified in place
//   binding 2: params — uniform
//
// Dispatch: [ceil(size / 256), 1, 1].

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;

struct Params {
    size:  u32,
    scale: f32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn graph_add_scaled(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x < params.size {
        data[gid.x] = (data[gid.x] + input[gid.x]) * params.scale;
    }
}
