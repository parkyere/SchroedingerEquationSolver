// Verification-only inverse of bridge_store; RG16F round-trip vs CPU fp16 round-to-nearest.
import complex;
import grid;
import dispatch;

[[vk::binding(0, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> outp;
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
    outp[idx] = Complex(img[c].xy);
}
