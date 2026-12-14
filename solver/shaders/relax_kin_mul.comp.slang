// Separable 1D imaginary-time kinetic weight: psi *= wx[kx] * wy[ky] * wz[kz].
import complex;
import grid;
import dispatch;

[[vk::binding(0, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(1, 0)]] StructuredBuffer<float, Std430DataLayout> wx;
[[vk::binding(2, 0)]] StructuredBuffer<float, Std430DataLayout> wy;
[[vk::binding(3, 0)]] StructuredBuffer<float, Std430DataLayout> wz;

struct Params {
    uint n;
    int nx;
    int ny;
    float pad0;
};
[[vk::binding(4, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = cell_index(tid);
    if (i >= params.n) {
        return;
    }
    int3 k = unflatten_pow2(i, params.nx, params.ny);
    float w = wx[k.x] * wy[k.y] * wz[k.z];
    psi[i] = psi[i] * w;
}
