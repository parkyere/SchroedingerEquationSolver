// Orbital-free angular projection: one workgroup per radial bin.
// Lane partials fold in lane order -> deterministic, not the CPU cell order:
// the projection oracle compares within tolerance.
import complex;
import ylm;
import grid;

[[vk::binding(0, 0)]] StructuredBuffer<Complex, Std430DataLayout> psi;
[[vk::binding(6, 0)]] StructuredBuffer<uint, Std430DataLayout> sorted_cell;
[[vk::binding(7, 0)]] StructuredBuffer<uint, Std430DataLayout> bin_off;
[[vk::binding(8, 0)]] RWStructuredBuffer<Complex, Std430DataLayout> g_lm;

struct Params {
    int nx;
    int ny;
    int nr;
    float h_radial;
    float4 box_min;
    float4 cell_h;
    float dv;
};
[[vk::binding(1, 0)]] ConstantBuffer<Params, Std140DataLayout> params;

static const uint kLanes = 128;
static const uint kLmax = 5;
static const uint kComps = (kLmax + 1u) * (kLmax + 1u);  // host kDepositComps
static const uint kBatch = 12;  // components folded at a time
// Thread-private accumulators stay in registers/local storage;
// only the batch being folded is groupshared (12 KiB < 16 KiB Vulkan floor).
groupshared Complex part[kLanes * kBatch];

[shader("compute")]
[numthreads(kLanes, 1, 1)]
void main(uint3 grp : SV_GroupID, uint tid : SV_GroupIndex) {
    int bin = int(grp.x);
    if (bin >= params.nr) {
        return;
    }
    float acc_re[kComps];
    float acc_im[kComps];
    for (uint c = 0u; c < kComps; ++c) {
        acc_re[c] = 0.0;
        acc_im[c] = 0.0;
    }
    uint p_beg = bin_off[bin];
    uint p_end = bin_off[bin + 1];
    uint s_beg = (bin > 0) ? bin_off[bin - 1] : 0u;
    uint nP = p_end - p_beg;
    uint nS = (bin > 0) ? (bin_off[bin] - s_beg) : 0u;
    uint total = nP + nS;
    for (uint e = tid; e < total; e += kLanes) {
        bool primary = (e < nP);
        uint cell = primary ? sorted_cell[p_beg + e] : sorted_cell[s_beg + (e - nP)];
        int3 ijk = unflatten_pow2(cell, params.nx, params.ny);
        float3 pos = cell_pos(ijk, params.box_min.xyz, params.cell_h.xyz);
        float x = pos.x;
        float y = pos.y;
        float z = pos.z;
        float r = sqrt(x * x + y * y + z * z);
        float w;
        if (primary) {
            if (bin == 0 && r < params.h_radial) {
                w = 1.0 / params.h_radial;  // origin: u[0]/h
            } else {
                float f =
                    clamp(r / params.h_radial - 1.0 - float(bin), 0.0, 1.0);
                w = (1.0 - f) / r;
            }
        } else {
            if (r < params.h_radial) {
                continue;  // no secondary partner at origin
            }
            float f =
                clamp(r / params.h_radial - 1.0 - float(bin - 1), 0.0, 1.0);
            w = f / r;
        }
        Complex pv = psi[cell] * (w * params.dv);
        for (int l = 0; l <= int(kLmax); ++l) {
            for (int m = -l; m <= l; ++m) {
                float Y = real_Ylm(l, m, x, y, z);
                int slot = l * l + (l + m);
                acc_re[slot] += Y * pv.re;
                acc_im[slot] += Y * pv.im;
            }
        }
    }
    for (uint first = 0u; first < kComps; first += kBatch) {
        for (uint c = 0u; c < kBatch; ++c) {
            part[c * kLanes + tid] = Complex(acc_re[first + c], acc_im[first + c]);
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid < kBatch) {
            Complex sum = Complex(0.0, 0.0);
            for (uint s = 0u; s < kLanes; ++s) {
                sum = sum + part[tid * kLanes + s];
            }
            g_lm[(first + tid) * uint(params.nr) + uint(bin)] = sum;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
