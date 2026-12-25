// Four tokens per invocation, for prompts. Goes before matmul.wgsl.
// Dispatch: [ceil(num_rows / 64), ceil(batch_size / 4), 1].

const SEGMENTS: u32 = 4u;
const TOKENS: u32 = 4u;
/// Column t holds four consecutive inputs of token t.
alias Inputs = mat4x4<f32>;

fn inputs(at: u32, stride: u32) -> Inputs {
    return Inputs(vec[at], vec[at + stride], vec[at + 2u * stride], vec[at + 3u * stride]);
}

/// `total[t]` is the result for token t.
fn store(row: u32, first: u32, total: vec4<f32>) {
    for (var t = 0u; t < TOKENS; t = t + 1u) {
        if first + t < params.batch_size {
            output[(first + t) * params.num_rows + row] = total[t];
        }
    }
}
