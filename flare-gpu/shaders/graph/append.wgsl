// Write a batch of rows to their positions in a state buffer.
//
// Position p is stored in row p % rows. src/backend/graph.rs prepends the
// definition of `StateElem`: f16 or f32.
//
// Bindings:
//   binding 0: input  — f32 [batch, width]
//   binding 1: state  — [rows, width]
//   binding 2: params — uniform
//
// Dispatch: [ceil(width / 64), batch, 1].

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> state: array<StateElem>;

struct Params {
    start_pos: u32,
    width:     u32,
    rows:      u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(64)
fn graph_append(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.width {
        return;
    }
    let row = (params.start_pos + gid.y) % params.rows;
    state[row * params.width + gid.x] = StateElem(input[gid.y * params.width + gid.x]);
}
