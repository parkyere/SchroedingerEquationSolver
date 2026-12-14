// Ehrenfest force <grad V> = sum |psi|^2 grad V of V's nuclei, each with the
// ANALYTIC gradient of its band-limited Coulomb (ses::coulomb_mean_force
// verbatim); host sums per-workgroup partials.
#include "reduce.slang"
import complex;
import grid;
import two_center;

static const uint kMaxNuclei = 16;  // = ses_vk::kMaxNuclei

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4, Std430DataLayout> partials;

struct Params {
    uint n;
    int nx;
    int ny;
    uint count;
    float4 box_min;
    float4 cell_h;  // w = h (cubic: x spacing)
    float4 nuclei[kMaxNuclei];  // xyz, w = Z
};
[[vk::binding(1, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

groupshared float4 s_acc[REDUCE_LANES];

[shader("compute")]
[numthreads(REDUCE_LANES, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID,
          uint tid : SV_GroupIndex,
          uint3 grp : SV_GroupID) {
    uint stride = WorkgroupCount().x * REDUCE_LANES;
    float4 acc = float4(0.0, 0.0, 0.0, 0.0);
    for (uint i = gid.x; i < params.n; i += stride) {
        float3 r = cell_pos(unflatten_pow2(i, params.nx, params.ny),
                            params.box_min.xyz, params.cell_h.xyz);
        float3 f = float3(0.0, 0.0, 0.0);
        for (uint a = 0u; a < params.count; ++a) {
            f += tc_force_density(r, params.nuclei[a].xyz, params.nuclei[a].w,
                                  params.cell_h.w);
        }
        acc += norm2(psi[i]) * float4(f, 0.0);
    }
    s_acc[tid] = acc;
#define NF_FOLD(a, b) { s_acc[a] += s_acc[b]; }
    REDUCE_FOLD(NF_FOLD, tid);
    if (tid == 0u) {
        partials[grp.x] = s_acc[0];
    }
}
