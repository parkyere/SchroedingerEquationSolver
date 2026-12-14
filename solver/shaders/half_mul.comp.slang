// V kick: psi *= exp(i*coef*V); coef = -dt/2 (half kick) or -dt (merged pair).
import complex;
import dispatch;

[[vk::binding(0, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(1, 0)]] StructuredBuffer<float, Std430DataLayout> v;

struct Params {
    uint n;
    float coef;
};
[[vk::binding(2, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = cell_index(tid);
    if (i >= params.n) {
        return;
    }
    psi[i] = psi[i] * cis(params.coef * v[i]);
}
