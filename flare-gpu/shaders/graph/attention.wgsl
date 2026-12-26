// Attention of a batch of tokens over a window of a state buffer.
//
// Like prefill/attention.wgsl, with two differences: a query sees at most
// `window` positions, its own included, and position p is in row p % rows.
//
// src/backend/graph.rs prepends the definition of `StateElem`: f16 or f32.
//
// Bindings:
//   binding 0: q      — f32 queries [batch, num_heads, head_dim]
//   binding 1: keys   — [rows, num_kv_heads, head_dim]
//   binding 2: values — [rows, num_kv_heads, head_dim]
//   binding 3: output — f32 results, same layout as q
//   binding 4: params — uniform
//
// Dispatch: [batch, num_heads, 1]. head_dim must be a multiple of 4 and at
// most 512: beyond 256, each lane sums up two parts of the result.

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> keys: array<vec4<StateElem>>;
@group(0) @binding(2) var<storage, read> values: array<vec4<StateElem>>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;

struct Params {
    start_pos:    u32,
    num_heads:    u32,
    num_kv_heads: u32,
    head_dim:     u32,
    window:       u32,
    rows:         u32,
    scale:        f32,
}
@group(0) @binding(4) var<uniform> params: Params;

const BLOCK: u32 = 64u;
const LOWEST: f32 = -1e30;

var<workgroup> scores: array<f32, 64>;

@compute @workgroup_size(64)
fn graph_attention(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head = wid.y;
    let kv_head = head / (params.num_heads / params.num_kv_heads);
    let end = params.start_pos + wid.x + 1u;
    let count = min(end, params.window);
    // Row of the oldest visible position. count <= rows, so an index below
    // wraps at most once.
    let first = (end - count) % params.rows;

    // All offsets below are in vec4 units.
    let width = params.head_dim / 4u;
    let q_base = (wid.x * params.num_heads + head) * width;
    let stride = params.num_kv_heads * width;
    let kv_base = kv_head * width;

    var peak = LOWEST;
    var total = 0.0;
    var acc = vec4<f32>(0.0);
    var upper = vec4<f32>(0.0);

    // Softmax over blocks of 64 keys: see prefill/attention.wgsl.
    for (var block = 0u; block < count; block = block + BLOCK) {
        let key = block + lane;
        var score = LOWEST;
        if key < count {
            let at = first + key;
            let base = select(at, at - params.rows, at >= params.rows) * stride + kv_base;
            var sum = 0.0;
            for (var d = 0u; d < width; d = d + 1u) {
                sum += dot(q[q_base + d], vec4<f32>(keys[base + d]));
            }
            score = sum * params.scale;
        }
        scores[lane] = score;
        workgroupBarrier();

        var new_peak = peak;
        for (var i = 0u; i < BLOCK; i = i + 1u) {
            new_peak = max(new_peak, scores[i]);
        }
        workgroupBarrier();
        scores[lane] = select(0.0, exp(score - new_peak), key < count);
        workgroupBarrier();

        let rescale = select(exp(peak - new_peak), 0.0, block == 0u);
        peak = new_peak;
        total *= rescale;
        acc *= rescale;
        upper *= rescale;
        let used = min(BLOCK, count - block);
        for (var i = 0u; i < used; i = i + 1u) {
            total += scores[i];
        }
        if lane < width {
            for (var i = 0u; i < used; i = i + 1u) {
                let at = first + block + i;
                let row = select(at, at - params.rows, at >= params.rows);
                acc += scores[i] * vec4<f32>(values[row * stride + kv_base + lane]);
            }
        }
        if lane + BLOCK < width {
            for (var i = 0u; i < used; i = i + 1u) {
                let at = first + block + i;
                let row = select(at, at - params.rows, at >= params.rows);
                upper += scores[i] * vec4<f32>(values[row * stride + kv_base + BLOCK + lane]);
            }
        }
        workgroupBarrier();
    }

    if lane < width {
        output[q_base + lane] = acc / total;
    }
    if lane + BLOCK < width {
        output[q_base + BLOCK + lane] = upper / total;
    }
}
