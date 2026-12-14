// dipole <to|r|from> = sum conj(to)*from*(x,y,z); packs 6 floats (re,im x3)/workgroup
#include "reduce.slang"
import complex;
import grid;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> fto;
[[vk::binding(3, 0)]] StructuredBuffer<Complex, Std430DataLayout> ffrom;
[[vk::binding(2, 0)]] RWStructuredBuffer<float, Std430DataLayout> partials;

struct Params {
    uint n;
    int nx;
    int ny;
    int pad0;
    float4 box_min;  // std140 vec4 pad; .xyz used
    float4 cell_h;   // .xyz
};
[[vk::binding(1, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

groupshared Complex sx[REDUCE_LANES];
groupshared Complex sy[REDUCE_LANES];
groupshared Complex sz[REDUCE_LANES];

[shader("compute")]
[numthreads(REDUCE_LANES, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID,
          uint tid : SV_GroupIndex,
          uint3 grp : SV_GroupID) {
    uint stride = WorkgroupCount().x * REDUCE_LANES;
    Complex ax = Complex(0.0, 0.0);
    Complex ay = Complex(0.0, 0.0);
    Complex az = Complex(0.0, 0.0);
    for (uint idx = gid.x; idx < params.n; idx += stride) {
        Complex c = mul_conj(fto[idx], ffrom[idx]);
        int3 ijk = unflatten_pow2(idx, params.nx, params.ny);
        float3 r = cell_pos(ijk, params.box_min.xyz, params.cell_h.xyz);
        ax = ax + c * r.x;
        ay = ay + c * r.y;
        az = az + c * r.z;
    }
    sx[tid] = ax;
    sy[tid] = ay;
    sz[tid] = az;
#define DIP_FOLD(a, b) \
    { sx[a] = sx[a] + sx[b]; sy[a] = sy[a] + sy[b]; sz[a] = sz[a] + sz[b]; }
    REDUCE_FOLD(DIP_FOLD, tid);
    if (tid == 0u) {
        uint g = grp.x;
        partials[6u * g + 0u] = sx[0].re;
        partials[6u * g + 1u] = sx[0].im;
        partials[6u * g + 2u] = sy[0].re;
        partials[6u * g + 3u] = sy[0].im;
        partials[6u * g + 4u] = sz[0].re;
        partials[6u * g + 5u] = sz[0].im;
    }
}
