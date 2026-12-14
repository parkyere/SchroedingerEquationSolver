// Absorbing boundary: psi *= m, m a REAL R32 per-step mask (interior 1), e.g.
// the 3D cos^2 taper to 0 at the walls or the 2D quadratic CAP exp(-w dt).
import complex;
import dispatch;

[[vk::binding(0, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(1, 0)]] StructuredBuffer<float, Std430DataLayout> m;

struct Params {
    uint n;
};
[[vk::binding(2, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = cell_index(tid);
    if (i >= params.n) {
        return;
    }
    psi[i] = psi[i] * m[i];
}
