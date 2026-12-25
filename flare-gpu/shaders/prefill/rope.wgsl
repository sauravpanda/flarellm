// In-place rotary position embedding for a batch of prompt tokens.
//
// Token t of the batch has position start_pos + t. The inverse frequencies come
// from the CPU, so models with RoPE scaling factors need no separate shader.
//
// Bindings:
//   binding 0: inv_freq — f32 [head_dim / 2], of the first head_dim of the
//                         `stride` values of each head
//   binding 1: data     — f32 [seq_len * num_heads * stride], modified in place
//   binding 2: params   — uniform
//
// Dispatch: [ceil(num_heads * head_dim / 2 / 64), seq_len, 1].

@group(0) @binding(0) var<storage, read>       inv_freq: array<f32>;
@group(0) @binding(1) var<storage, read_write> data:     array<f32>;

struct Params {
    num_heads: u32,
    head_dim:  u32,
    seq_len:   u32,
    start_pos: u32,
    stride:    u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn prefill_rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = params.head_dim / 2u;
    let head = gid.x / half;
    let i = gid.x % half;
    if head >= params.num_heads || gid.y >= params.seq_len {
        return;
    }

    let angle = f32(params.start_pos + gid.y) * inv_freq[i];
    let c = cos(angle);
    let s = sin(angle);

    let lo = (gid.y * params.num_heads + head) * params.stride + i;
    let hi = lo + half;
    let a = data[lo];
    let b = data[hi];
    data[lo] = a * c - b * s;
    data[hi] = a * s + b * c;
}
