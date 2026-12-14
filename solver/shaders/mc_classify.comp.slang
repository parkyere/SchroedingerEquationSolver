// MC tri-count pass.
// Block total via shared int atomic (order-independent sum) -> block_sums[wg]
// for the downstream scan pass.
// mc_tab from ses.mc.tables core module; layout named in mc_common.
import mc_common;

[[vk::binding(0, 0)]] StructuredBuffer<float, Std430DataLayout> den;
[[vk::binding(1, 0)]] StructuredBuffer<int, Std430DataLayout> mc_tab;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint, Std430DataLayout> block_sums;
[[vk::binding(3, 0)]] ConstantBuffer<McParams, Std140DataLayout> params;

groupshared uint s_total;

[shader("compute")]
[numthreads(kMcBlockCells, 1, 1)]
void main(uint3 grp : SV_GroupID, uint lidx : SV_GroupIndex) {
    if (lidx == 0u) {
        s_total = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    int wg = int(grp.x);
    int3 cell = mc_block_cell(grp.x, lidx, params.nblk.xyz);

    if (all(cell < (params.npts.xyz - 1))) {
        int cube = mc_classify_cube(den, cell, params.npts.xyz, params.iso);
        uint tris = uint(mc_tab[kMcCountOff + cube]);
        if (tris > 0u) {
            InterlockedAdd(s_total, tris);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lidx == 0u) {
        block_sums[wg] = s_total;
    }
}
