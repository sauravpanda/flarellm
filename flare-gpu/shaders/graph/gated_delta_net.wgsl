// Gated DeltaNet recurrence over a batch of tokens.
//
// Every value head has a head_dim x head_dim matrix S, updated once per token:
//   S   = S * exp(a * softplus(alpha + dt))
//   S  += sigmoid(beta) * (v - S k) k^T
//   out = S q * scale
// Row j of S needs only itself and v[j], so one invocation takes one row through
// all tokens. S counts as zero when the batch starts at position 0. It is f32:
// rounding would add up, because every token rewrites it.
//
// Bindings:
//   binding 0: unit   — f32 [batch, row]: queries [key_heads, head_dim], then
//                       keys [key_heads, head_dim], both of unit length
//   binding 1: values — f32 [batch, row], used from 2 * key_heads * head_dim:
//                       [value_heads, head_dim]
//   binding 2: alpha  — f32 [batch, value_heads]
//   binding 3: beta   — f32 [batch, value_heads]
//   binding 4: decay  — f32 [2, value_heads]: a, then dt
//   binding 5: state  — f32 [value_heads, head_dim, head_dim]
//   binding 6: output — f32 [batch, value_heads, head_dim]
//   binding 7: params — uniform
//
// Dispatch: [ceil(head_dim / 64), value_heads, 1]. head_dim must be a multiple
// of 4 and at most 256.

@group(0) @binding(0) var<storage, read> unit: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read> alpha: array<f32>;
@group(0) @binding(3) var<storage, read> beta: array<f32>;
@group(0) @binding(4) var<storage, read> decay: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> output: array<f32>;

struct Params {
    start_pos:   u32,
    batch:       u32,
    key_heads:   u32,
    value_heads: u32,
    head_dim:    u32,
    scale:       f32,
}
@group(0) @binding(7) var<uniform> params: Params;

var<private> s: array<vec4<f32>, 64>;

// log(1 + exp(x)). The series keeps small results, which 1 + exp(x) would round
// away: they decide how slowly a head forgets.
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        return x;
    }
    let e = exp(x);
    if e < 0.05 {
        return e * (1.0 - e * (0.5 - e * (0.33333334 - e * (0.25 - e * 0.2))));
    }
    return log(1.0 + e);
}

@compute @workgroup_size(64)
fn graph_gated_delta_net(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = params.head_dim;
    let j = gid.x;
    let head = gid.y;
    if j >= d {
        return;
    }
    let heads = params.value_heads;
    let kd = params.key_heads * d;
    let row = 2u * kd + heads * d;
    let key_head = head % params.key_heads;
    let width = d / 4u;
    let at = (head * d + j) * width;
    if params.start_pos == 0u {
        for (var i = 0u; i < width; i = i + 1u) {
            s[i] = vec4<f32>(0.0);
        }
    } else {
        for (var i = 0u; i < width; i = i + 1u) {
            s[i] = state[at + i];
        }
    }
    let a = decay[head];
    let dt = decay[heads + head];

    for (var t = 0u; t < params.batch; t = t + 1u) {
        let q = (t * row + key_head * d) / 4u;
        let k = q + kd / 4u;
        let v = values[t * row + 2u * kd + head * d + j];
        let keep = exp(softplus(alpha[t * heads + head] + dt) * a);
        let gate = 1.0 / (1.0 + exp(-beta[t * heads + head]));

        var known = 0.0;
        for (var i = 0u; i < width; i = i + 1u) {
            s[i] *= keep;
            known += dot(s[i], unit[k + i]);
        }
        let change = (v - known) * gate;
        var sum = 0.0;
        for (var i = 0u; i < width; i = i + 1u) {
            s[i] += change * unit[k + i];
            sum += dot(s[i], unit[q + i]);
        }
        output[(t * heads + head) * d + j] = sum * params.scale;
    }

    for (var i = 0u; i < width; i = i + 1u) {
        state[at + i] = s[i];
    }
}
