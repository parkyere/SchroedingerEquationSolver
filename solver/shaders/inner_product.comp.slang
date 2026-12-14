// Complex inner product <phi|psi>; one partial per workgroup, host sums them.
// Bindings: psi=0, partials=2, phi=3, std140 UBO n=1.
#include "reduce.slang"
import complex;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(3, 0)]] StructuredBuffer<Complex, Std430DataLayout> phi;
[[vk::binding(2, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> partials;

struct Params {
    uint n;
};
[[vk::binding(1, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

groupshared Complex s_sum[REDUCE_LANES];

[shader("compute")]
[numthreads(REDUCE_LANES, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID,
          uint tid : SV_GroupIndex,
          uint3 grp : SV_GroupID) {
    uint stride = WorkgroupCount().x * REDUCE_LANES;
    Complex acc = Complex(0.0, 0.0);
    for (uint i = gid.x; i < params.n; i += stride) {
        acc = acc + mul_conj(phi[i], psi[i]);
    }
    s_sum[tid] = acc;
#define IP_FOLD(a, b) { s_sum[a] = s_sum[a] + s_sum[b]; }
    REDUCE_FOLD(IP_FOLD, tid);
    if (tid == 0u) {
        partials[grp.x] = s_sum[0];
    }
}
