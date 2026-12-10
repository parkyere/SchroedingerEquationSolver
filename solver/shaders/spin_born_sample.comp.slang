// Born-sample one basis state from |c_m|^2 over the exact 2^16 register (a full
// projective z-measurement collapses to a single basis state). One workgroup of
// 256 threads, each owning a contiguous chunk of 256 amplitudes: chunk sums ->
// serial prefix -> the chunk holding threshold u*total scans for m. out_m = m.
// CONTRACT: vkcheck check_spin_measure_exact.
import complex;

[[vk::binding(0, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> state;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint, Std430DataLayout> out_m;

struct Params {
    float u;
    uint pad0, pad1, pad2;
};
[[vk::binding(2, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

groupshared float parts[256];
groupshared float offs[256];
groupshared uint chunk_last[256];
groupshared float gtotal;

[shader("compute")]
[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID) {
    uint t = gtid.x;
    uint base = t * 256u;
    float p = 0.0;
    uint last_nz = 0xffffffffu;
    for (uint k = 0u; k < 256u; ++k) {
        float w = norm2(state[base + k]);
        p += w;
        if (w > 0.0) {
            last_nz = base + k;
        }
    }
    parts[t] = p;
    chunk_last[t] = last_nz;
    GroupMemoryBarrierWithGroupSync();
    if (t == 0u) {
        float acc = 0.0;
        uint fallback_m = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            offs[i] = acc;
            acc += parts[i];
            if (parts[i] > 0.0 && chunk_last[i] != 0xffffffffu) {
                fallback_m = chunk_last[i];
            }
        }
        // Top-of-CDF fallback: highest-index basis state with positive weight,
        // never a zero-probability tail state when u rounds up to 1.0f.
        out_m[0] = fallback_m;
        gtotal = acc;
    }
    // ALL memory, not only groupshared: the default out_m[0] store above and
    // the winning chunk's store below hit the same storage-buffer word from
    // different invocations, so they must be ordered (else a data race).
    AllMemoryBarrierWithGroupSync();
    // Clamp into half-open [0, 1) in binary32 (1 - 2^-24) so a double draw
    // u < 1 that rounded to 1.0f never overshoots into fp32 round-off dust.
    float u01 = min(clamp(params.u, 0.0, 1.0), 1.0 - 5.96046448e-8);
    float thr = u01 * gtotal;
    if (parts[t] > 0.0 && offs[t] <= thr && thr < offs[t] + parts[t]) {
        float acc = offs[t];
        uint m = (last_nz != 0xffffffffu) ? last_nz : base;
        for (uint k = 0u; k < 256u; ++k) {
            float w = norm2(state[base + k]);
            acc += w;
            if (w > 0.0 && acc > thr) {
                m = base + k;
                break;
            }
        }
        out_m[0] = m;
    }
}
