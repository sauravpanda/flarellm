// output = gelu(gate) * up, with the tanh approximation of GELU.
//
// Bindings:
//   binding 0: gate   — f32 [size]
//   binding 1: up     — f32 [size]
//   binding 2: output — f32 [size]
//   binding 3: params — uniform
//
// Dispatch: [ceil(size / 256), 1, 1].

@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

const SQRT_2_OVER_PI: f32 = 0.7978846;

@compute @workgroup_size(256)
fn graph_gelu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= params.size {
        return;
    }
    let x = gate[i];
    // tanh of a large number is NaN on some GPUs. It is 1 in f32 from 10 on.
    let t = clamp(SQRT_2_OVER_PI * x * (1.0 + 0.044715 * x * x), -10.0, 10.0);
    output[i] = 0.5 * x * (1.0 + tanh(t)) * up[i];
}
