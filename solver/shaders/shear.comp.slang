// One shear of the three-shear exact rotation (paramagnetic): in mixed rep
// (FFT freq_axis, real coord_axis) a coordinate shift becomes a phase multiply.
// std140 Params must match host struct field order (packing contract).
import complex;
import grid;
import vec;
import dispatch;

[[vk::binding(0, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> psi;

struct Params {
    uint n;
    int nx;
    int ny;
    int nz;
    int freq_axis;   // 0=x,1=y,2=z
    int coord_axis;
    int nf;
    float kscale;    // 2*pi / L_freq
    float cmin;
    float ch;
    float coeff;
};
[[vk::binding(1, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = cell_index(tid);
    if (idx >= params.n) {
        return;
    }
    int3 v = unflatten_pow2(idx, params.nx, params.ny);
    int f = comp(v, params.freq_axis);
    int p = comp(v, params.coord_axis);
    float kf = params.kscale * float(signed_freq(f, params.nf));
    float d = params.coeff * (params.cmin + float(p) * params.ch);
    psi[idx] = psi[idx] * cis(-kf * d);
}
