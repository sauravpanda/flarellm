// Rotary position embedding of one token with per-frequency divisors
// (Llama 3.1/3.2 `rope_freqs.weight`). Same buffers and pair order as
// batched_rope.wgsl, which models without divisors keep using.
//
// Dispatch: [num_heads * head_dim / 2, 1, 1].

@group(0) @binding(0) var<storage, read>       inp:    array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    num_heads: u32,
    head_dim:  u32,
    position:  u32,
    theta:     f32,
    // head_dim / 2 divisors, at most MAX_ROPE_FACTORS in backend.rs.
    factors:   array<vec4<f32>, 32>,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn scaled_rope(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let half = params.head_dim / 2u;
    let i = gid.x % half;
    let h = gid.x / half;
    if h >= params.num_heads {
        return;
    }

    let freq = 1.0 / pow(params.theta, f32(2u * i) / f32(params.head_dim));
    let angle = f32(params.position) * (freq / params.factors[i / 4u][i % 4u]);
    let cos_val = cos(angle);
    let sin_val = sin(angle);

    let idx0 = h * params.head_dim + i;
    let idx1 = idx0 + half;
    let v0 = inp[idx0];
    let v1 = inp[idx1];
    output[idx0] = v0 * cos_val - v1 * sin_val;
    output[idx1] = v0 * sin_val + v1 * cos_val;
}
