// The diagonal factors of ses.oscillator3d: psi <- f psi, or psi += f |state>,
// with f(q) = e^{-decay q^2} (c0 + c . q) and q a cell's position or wavenumber.
import complex;
import dispatch;
import oscillator;

[[vk::binding(0, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(1, 0)]] ConstantBuffer<OscillatorParams, Std140DataLayout> params;
[[vk::binding(3, 0)]] StructuredBuffer<Complex, Std430DataLayout> state;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint i = cell_index(tid);
    if (i >= params.n) {
        return;
    }
    float3 q = oscillator_q(params, i);
    Complex f = exp(-params.decay * dot(q, q)) *
                (Complex(params.c0) + Complex(params.cx) * q.x +
                 Complex(params.cy) * q.y + Complex(params.cz) * q.z);
    if (params.add != 0) {
        psi[i] = psi[i] + f * state[i];
    } else {
        psi[i] = f * psi[i];
    }
}
