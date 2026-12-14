// Rebuild the R32 potential IN PLACE as V_1 + V_2 (two_center module);
// half_mul reads V live, so the next step already sees the new axis.
import grid;
import two_center;
import dispatch;

[[vk::binding(0, 0)]] RWStructuredBuffer<float, Std430DataLayout> v;
[[vk::binding(1, 0)]] ConstantBuffer<TwoCenterParams, Std140DataLayout> params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = cell_index(tid);
    if (i >= params.n) {
        return;
    }
    int3 ijk = unflatten_pow2(i, int(params.nx), int(params.ny));
    float2 vv = tc_pair(params, cell_pos(ijk, params.box_min.xyz, params.cell_h.xyz));
    v[i] = vv.x + vv.y;
}
