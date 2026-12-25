// Causal attention of a batch of prompt tokens over the GPU KV cache.
//
// Query t of the batch has position start_pos + t and attends to every cached
// position up to and including its own. The K/V of the batch must already be in
// the cache.
//
// Keys are processed in blocks of 64 with a running softmax: the maximum score
// so far is factored out, and the partial sums are rescaled when a later block
// raises it. No score array is kept, so the context length is not limited by
// workgroup memory.
//
// src/backend/prefill.rs prepends the definition of `KvElem`, the element type
// of the KV cache: f16 where the device supports it, else f32.
//
// Bindings:
//   binding 0: q       — f32 queries [seq_len, num_heads, head_dim]
//   binding 1: k_cache — keys   [positions, num_kv_heads, head_dim]
//   binding 2: v_cache — values [positions, num_kv_heads, head_dim]
//   binding 3: output  — f32 results, same layout as q
//   binding 4: params  — uniform
//
// Dispatch: [seq_len, num_heads, 1]. head_dim must be a multiple of 4 and at
// most 256.

@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> k_cache: array<vec4<KvElem>>;
@group(0) @binding(2) var<storage, read> v_cache: array<vec4<KvElem>>;
@group(0) @binding(3) var<storage, read_write> output: array<vec4<f32>>;

struct Params {
    start_pos:    u32,
    num_heads:    u32,
    num_kv_heads: u32,
    head_dim:     u32,
    scale:        f32, // 1 / sqrt(head_dim) unless the model sets another
}
@group(0) @binding(4) var<uniform> params: Params;

const BLOCK: u32 = 64u;
const LOWEST: f32 = -1e30;

var<workgroup> scores: array<f32, 64>;

@compute @workgroup_size(64)
fn prefill_attention(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let head = wid.y;
    let kv_head = head / (params.num_heads / params.num_kv_heads);
    let attend_len = params.start_pos + wid.x + 1u;

    // All offsets below are in vec4 units.
    let width = params.head_dim / 4u;
    let q_base = (wid.x * params.num_heads + head) * width;
    let kv_stride = params.num_kv_heads * width;
    let kv_base = kv_head * width;

    var peak = LOWEST;
    var total = 0.0;
    var acc = vec4<f32>(0.0);

    for (var block = 0u; block < attend_len; block = block + BLOCK) {
        let key = block + lane;
        var score = LOWEST;
        if key < attend_len {
            let k_base = key * kv_stride + kv_base;
            var sum = 0.0;
            for (var d = 0u; d < width; d = d + 1u) {
                sum += dot(q[q_base + d], vec4<f32>(k_cache[k_base + d]));
            }
            score = sum * params.scale;
        }
        scores[lane] = score;
        workgroupBarrier();

        // Every lane derives the same new maximum from the shared scores.
        var new_peak = peak;
        for (var i = 0u; i < BLOCK; i = i + 1u) {
            new_peak = max(new_peak, scores[i]);
        }
        workgroupBarrier();
        scores[lane] = select(0.0, exp(score - new_peak), key < attend_len);
        workgroupBarrier();

        let rescale = select(exp(peak - new_peak), 0.0, block == 0u);
        peak = new_peak;
        total *= rescale;
        acc *= rescale;
        let count = min(BLOCK, attend_len - block);
        for (var i = 0u; i < count; i = i + 1u) {
            total += scores[i];
        }
        if lane < width {
            for (var i = 0u; i < count; i = i + 1u) {
                acc += scores[i] * vec4<f32>(v_cache[(block + i) * kv_stride + kv_base + lane]);
            }
        }
        workgroupBarrier();
    }

    if lane < width {
        output[q_base + lane] = acc / total;
    }
}
