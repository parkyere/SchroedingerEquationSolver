// rg16f is display-only; physics stays fp32.
import complex;
import grid;
import dispatch;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(1, 0)]] [[vk::image_format("rg16f")]] RWTexture3D<float4> img;

struct Params {
    int nx;
    int ny;
    int nz;
};
[[vk::binding(2, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    uint idx = cell_index(tid);
    if (idx >= uint(params.nx * params.ny * params.nz)) {
        return;
    }
    int3 c = unflatten_pow2(idx, params.nx, params.ny);
    img[c] = float4(psi[idx].v, 0.0, 0.0);
}
