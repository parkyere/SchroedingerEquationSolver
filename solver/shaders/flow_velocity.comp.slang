// Bohmian velocity v = (j/rho + A)/m, j = Im(conj(psi) grad psi),
// A = (B/2) x r about the box origin (symmetric gauge, ses.magnetic).
// Read fp32 psi, NOT the fp16 display volume: fp16 breaks the v~0 cancellation of a real eigenstate.
// Central difference times kh/sin(kh): exact for waves +-k below Nyquist,
// 0 for a real state whatever its nodes.
import complex;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(1, 0)]] [[vk::image_format("rgba16f")]] RWTexture3D<float4> vel;

struct Params {
    int nx;
    int ny;
    int nz;
    int m;         // velocity-volume side (low-res)
    float hx;      // full-res cell spacing (au)
    float hy;
    float hz;
    float vmax;    // clamp the low-density blowup
    float3 box_min;
    float inv_mass;
    float3 half_b;  // B/2
};
[[vk::binding(2, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

Complex psi_at(int i, int j, int k) {
    i = clamp(i, 0, params.nx - 1);
    j = clamp(j, 0, params.ny - 1);
    k = clamp(k, 0, params.nz - 1);
    return psi[i + params.nx * (j + params.ny * k)];  // x-fastest (grid.flat)
}

// kh/sin(kh) from cos(kh); 1 where no resolvable wave matches the curvature.
float difference_gain(float cos_kh) {
    if (cos_kh <= -0.98 || cos_kh >= 1.0) {
        return 1.0;
    }
    float sin_kh = sqrt((1.0 - cos_kh) * (1.0 + cos_kh));
    return atan2(sin_kh, cos_kh) / sin_kh;
}

// Im(conj(p) dpsi/dx) / rho along one axis, faded to 0 in the vacuum.
// lo + hi = 2 cos(kh) p holds for any mix of exp(+-ikx).
float axis_velocity(Complex lo, Complex p, Complex hi, float h) {
    float inv = 0.5 / max(norm2(p), 1e-12);
    float cos_kh = mul_conj(p, hi + lo).re * inv;
    return mul_conj(p, hi - lo).im * inv / h * difference_gain(cos_kh);
}

[shader("compute")]
[numthreads(4, 4, 4)]
void main(uint3 gid : SV_DispatchThreadID) {
    int3 I = int3(gid);
    if (I.x >= params.m || I.y >= params.m || I.z >= params.m) {
        return;
    }
    // Texel I holds the full-res grid point I*s: world_to_uvw (viz_util)
    // maps that point to texel centre (I+0.5)/m for every block size s. A
    // block-centre sample (I*s + s/2) made vel_at(x) return v(x + h) per
    // axis on the 256^3 scenes (s = 2).
    int3 s = int3(params.nx / params.m, params.ny / params.m, params.nz / params.m);
    int i = I.x * s.x;
    int j = I.y * s.y;
    int k = I.z * s.z;

    Complex p = psi_at(i, j, k);
    float3 canon = float3(
        axis_velocity(psi_at(i - 1, j, k), p, psi_at(i + 1, j, k), params.hx),
        axis_velocity(psi_at(i, j - 1, k), p, psi_at(i, j + 1, k), params.hy),
        axis_velocity(psi_at(i, j, k - 1), p, psi_at(i, j, k + 1), params.hz));
    float3 r = params.box_min + float3(float(i) * params.hx, float(j) * params.hy,
                                       float(k) * params.hz);
    float3 v = (canon + cross(params.half_b, r)) * params.inv_mass;
    float sp = length(v);
    if (sp > params.vmax) {
        v *= params.vmax / sp;
    }
    vel[I] = float4(v, 0.0);
}
