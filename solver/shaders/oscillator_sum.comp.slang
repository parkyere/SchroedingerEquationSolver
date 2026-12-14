// sum |psi|^2 q^2 and sum |psi|^2, q as in oscillator_mul; host sums
// per-workgroup partials: (position pair, wavenumber pair).
#include "reduce.slang"
import complex;
import oscillator;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(1, 0)]] ConstantBuffer<OscillatorParams, Std140DataLayout> params;
[[vk::binding(2, 0)]] RWStructuredBuffer<float2, Std430DataLayout> partials;

groupshared float2 s_acc[REDUCE_LANES];

[shader("compute")]
[numthreads(REDUCE_LANES, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID,
          uint tid : SV_GroupIndex,
          uint3 grp : SV_GroupID) {
    uint stride = WorkgroupCount().x * REDUCE_LANES;
    float2 acc = float2(0.0, 0.0);
    for (uint i = gid.x; i < params.n; i += stride) {
        float3 q = oscillator_q(params, i);
        acc += norm2(psi[i]) * float2(dot(q, q), 1.0);
    }
    s_acc[tid] = acc;
#define OS_FOLD(a, b) { s_acc[a] += s_acc[b]; }
    REDUCE_FOLD(OS_FOLD, tid);
    if (tid == 0u) {
        partials[2u * grp.x + uint(params.momentum)] = s_acc[0];
    }
}
