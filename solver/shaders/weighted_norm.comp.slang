// Fixed-order workgroup fold for weighted norm sum_i norm2(psi[i]) * weight[i].
// No atomics; host finishes summation across workgroups in double precision.
#include "reduce.slang"
import complex;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(1, 0)]] StructuredBuffer<float, Std430DataLayout> weight;
[[vk::binding(2, 0)]] RWStructuredBuffer<float, Std430DataLayout> partials;

struct Params {
    uint n, pad0, pad1, pad2;
};
[[vk::binding(3, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

groupshared float s_sum[REDUCE_LANES];

[shader("compute")]
[numthreads(REDUCE_LANES, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID,
          uint tid : SV_GroupIndex,
          uint3 grp : SV_GroupID) {
    uint stride = WorkgroupCount().x * REDUCE_LANES;
    float acc = 0.0;
    for (uint i = gid.x; i < params.n; i += stride) {
        acc += norm2(psi[i]) * weight[i];
    }
    s_sum[tid] = acc;
#define WN_FOLD(a, b) { s_sum[a] += s_sum[b]; }
    REDUCE_FOLD(WN_FOLD, tid);
    if (tid == 0u) {
        partials[grp.x] = s_sum[0];
    }
}
