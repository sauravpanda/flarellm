// In-place rotary position embedding of adjacent pairs, (0, 1), (2, 3), ...,
// the order of GGUF Q and K rows. `prefill/rope.wgsl` rotates split halves.
//
// Bindings:
//   binding 0: inv_freq — f32 [head_dim / 2]
//   binding 1: data     — f32 [tokens * width], modified in place
//   binding 2: params   — uniform
//
// Dispatch: [ceil(width / 2 / 64), tokens, 1].

@group(0) @binding(0) var<storage, read>       inv_freq: array<f32>;
@group(0) @binding(1) var<storage, read_write> data:     array<f32>;

struct Params {
    start: u32, // position of the first token
    width: u32, // values per token, a multiple of head_dim
    half:  u32, // head_dim / 2
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn graph_rope_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    if 2u * gid.x >= params.width {
        return;
    }
    let angle = f32(params.start + gid.y) * inv_freq[gid.x % params.half];
    let c = cos(angle);
    let s = sin(angle);
    let at = gid.y * params.width + 2u * gid.x;
    let a = data[at];
    let b = data[at + 1u];
    data[at] = a * c - b * s;
    data[at + 1u] = a * s + b * c;
}
