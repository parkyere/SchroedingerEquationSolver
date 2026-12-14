// Gather one x-column of the 2D lattice state into slot `slot` of a flat tap buffer.
import complex;
import dispatch;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> state;
[[vk::binding(1, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> taps;

struct Params {
    uint nx, ny, col_x, slot;
};
[[vk::binding(2, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint j = cell_index(tid);
    if (j >= params.ny) {
        return;
    }
    taps[params.slot * params.ny + j] = state[j * params.nx + params.col_x];
}
