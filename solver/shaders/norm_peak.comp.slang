// No-atomics fixed-order fold => bit-exact partials; host finishes in double.
// partials float2 packs (sum, max) -- not a complex number.
#include "reduce.slang"
import complex;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(2, 0)]] RWStructuredBuffer<float2, Std430DataLayout> partials;

struct Params {
    uint n;
};
[[vk::binding(1, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

groupshared float s_sum[REDUCE_LANES];
groupshared float s_max[REDUCE_LANES];

[shader("compute")]
[numthreads(REDUCE_LANES, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID,
          uint tid : SV_GroupIndex,
          uint3 grp : SV_GroupID) {
    uint stride = WorkgroupCount().x * REDUCE_LANES;
    float acc = 0.0;
    float mx = 0.0;
    for (uint i = gid.x; i < params.n; i += stride) {
        float d = norm2(psi[i]);
        acc += d;
        mx = max(mx, d);
    }
    s_sum[tid] = acc;
    s_max[tid] = mx;
#define NP_FOLD(a, b) { s_sum[a] += s_sum[b]; s_max[a] = max(s_max[a], s_max[b]); }
    REDUCE_FOLD(NP_FOLD, tid);
    if (tid == 0u) {
        partials[grp.x] = float2(s_sum[0], s_max[0]);
    }
}
