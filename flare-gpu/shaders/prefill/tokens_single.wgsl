// One token per invocation, for decoding. Goes before matmul.wgsl.
// Dispatch: [ceil(num_rows / 16), 1, 1].
//
// One token gives a small matrix far fewer tiles than the GPU has lanes, so the
// time is that of the longest chain. Rows are therefore split into more parts
// than in tokens_batch.wgsl.

const SEGMENTS: u32 = 16u;
const TOKENS: u32 = 1u;
/// Four consecutive inputs, multiplied with their weights one by one.
alias Inputs = vec4<f32>;

fn inputs(at: u32, stride: u32) -> Inputs {
    return vec[at];
}

/// The result is the sum of the four partial ones in `total`.
fn store(row: u32, first: u32, total: vec4<f32>) {
    output[row] = dot(total, vec4<f32>(1.0));
}
