// sesolver_vkcheck: framework-free Vulkan verification harness.
//
// volk + VMA; kernels are the production SPIR-V embedded as C arrays
// (tools/cmake/bin2h.cmake). Each check runs a GPU kernel or ses_vk::Engine
// path against a CPU double oracle (core/ code or an inline reference).
//
// SES_VK_VALIDATION=1 enables the layers (VK_ADD_LAYER_PATH / SDK registry);
// any validation ERROR fails the run.
//
// Exit: 0 PASS, 1 FAIL, 77 SKIP (no Vulkan runtime; ctest maps 77 to SKIP).


// volk + VMA textually first: VK_*/VMA macros never cross module boundaries,
// and the early claim inoculates against GMF/textual redefinitions.
#include <volk.h>
#include "ses_vma.h"
#include <complex>

#include <phase_multiply_spv.h>
#include <scale_spv.h>
#include <norm_peak_spv.h>
#include <inner_product_spv.h>
#include <dipole_kick_spv.h>
#include <mean_force_spv.h>
#include <dipole_spv.h>
#include <pack_half_spv.h>
#include <unpack_half_spv.h>
#include <fft_line8_spv.h>
#include <fft_line64_spv.h>
#include <fft_line128_spv.h>
#include <fft_line256_spv.h>
#include <fft_line512_spv.h>
#include <spin_site_gate_spv.h>
#include <spin_bond_gate_spv.h>
#include <spin_fused_gate_spv.h>
#include <spin_permute_spv.h>
#include <spin_hamiltonian_spv.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>
import ses.vk.engine;
import ses.magnetic;
import ses.drive;
import ses.projection;
import ses.sampling;
import ses.imaginary_time;
import ses.propagator;
import ses.rotation;
import ses.radial;
import ses.grid;
import ses.vec;
import ses.fft;
import ses.marching_cubes;
import ses.field;
import ses.harmonics;
import ses.wavepacket;
import ses.potential;
import ses.observables;
import ses.rotor;
import ses.vk.engine_blobs;
import ses.emission;
import ses.spinexact;
import ses.vk.spin_engine;
import ses.lattice2d;
import ses.vk.lattice2d_engine;

namespace {

constexpr VkDescriptorType kStorage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr VkDescriptorType kUniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;

// The shared GPU-vs-oracle verdict: max |gpu - cpu| over interleaved rg32f
// against the complex double reference, tolerance riding the reference
// magnitude (formerly copy-pasted per check).
struct ErrStats {
    double max_err = 0.0;
    double max_mag = 0.0;
    // tol = abs_c + rel_c * max_mag; defaults = the engine-step envelope.
    double tol(double abs_c = 1e-4, double rel_c = 1e-5) const {
        return abs_c + rel_c * max_mag;
    }
};

template <class GpuVec, class CpuVec>
ErrStats compare_interleaved(const GpuVec& gpu, const CpuVec& cpu) {
    ErrStats s;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        s.max_err = std::max(s.max_err,
                             std::abs(gpu[2 * i] - cpu[i].real()));
        s.max_err = std::max(s.max_err,
                             std::abs(gpu[2 * i + 1] - cpu[i].imag()));
        s.max_mag = std::max(s.max_mag, std::abs(cpu[i].real()));
        s.max_mag = std::max(s.max_mag, std::abs(cpu[i].imag()));
    }
    return s;
}

std::vector<float> to_rg32f(const std::vector<std::complex<double>>& src) {
    std::vector<float> out(2 * src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[2 * i] = static_cast<float>(src[i].real());
        out[2 * i + 1] = static_cast<float>(src[i].imag());
    }
    return out;
}

// RAII teardown of a check's Vulkan objects. Declare LAST so its dtor runs
// first, while the registered kernels/buffers are still alive.
class Scope {
public:
    explicit Scope(ses_vk::DeviceContext& ctx) : ctx_(ctx) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    ~Scope() {
        arena.destroy(ctx_);
        for (auto it = kernels.rbegin(); it != kernels.rend(); ++it) {
            (*it)->destroy(ctx_);
        }
        for (auto it = buffers.rbegin(); it != buffers.rend(); ++it) {
            ctx_.destroy_buffer(*it);
        }
    }
    ses_vk::OneShot shot;
    ses_vk::DescriptorArena arena;
    std::vector<ses_vk::Kernel*> kernels;
    std::vector<ses_vk::Buffer*> buffers;

private:
    ses_vk::DeviceContext& ctx_;
};

// staging[src_off .. src_off+bytes) -> dst[0..bytes)
struct UploadCopy {
    const ses_vk::Buffer* dst;
    VkDeviceSize src_off;
    VkDeviceSize bytes;
};

void record_uploads(VkCommandBuffer cb, const ses_vk::Buffer& staging,
                    std::initializer_list<UploadCopy> copies) {
    for (const UploadCopy& c : copies) {
        const VkBufferCopy r{c.src_off, 0, c.bytes};
        vkCmdCopyBuffer(cb, staging.buf, c.dst->buf, 1, &r);
    }
    ses_vk::barrier_transfer_to_compute(cb);
}

// device src[0..bytes) -> staging[0..bytes), fenced for host reads.
void record_readback(VkCommandBuffer cb, const ses_vk::Buffer& src,
                     const ses_vk::Buffer& staging, VkDeviceSize bytes) {
    ses_vk::barrier_compute_to_transfer(cb);
    const VkBufferCopy r{0, 0, bytes};
    vkCmdCopyBuffer(cb, src.buf, staging.buf, 1, &r);
    ses_vk::barrier_transfer_to_host(cb);
}

void flush(ses_vk::DeviceContext& ctx, const ses_vk::Buffer& b) {
    vmaFlushAllocation(ctx.allocator, b.alloc, 0, VK_WHOLE_SIZE);
}

void invalidate(ses_vk::DeviceContext& ctx, const ses_vk::Buffer& b) {
    vmaInvalidateAllocation(ctx.allocator, b.alloc, 0, VK_WHOLE_SIZE);
}

// 1D dispatch sized by the ses.vk.compute contract (kWorkgroupSize /
// kFusedWorkgroup) -- no inline shader-mirror literals.
void dispatch_1d(VkCommandBuffer cb, std::uint64_t n,
                 std::uint32_t group = ses_vk::kWorkgroupSize) {
    vkCmdDispatch(cb, ses_vk::group_count(n, group), 1, 1);
}

// psi <- psi * phase vs a CPU double reference; 1e-5 abs = fp32 on O(1) values.
bool check_phase_multiply(ses_vk::DeviceContext& ctx) {
    const std::size_t n = 4096;
    std::vector<std::complex<double>> psi_d(n);
    std::vector<std::complex<double>> phase_d(n);
    std::vector<std::complex<double>> cpu(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i);
        psi_d[i] = std::complex<double>{std::sin(0.37 * x) + 0.2,
                                        std::cos(1.13 * x) - 0.1};
        phase_d[i] = std::complex<double>{std::cos(2.9 * x), std::sin(2.9 * x)};
        cpu[i] = psi_d[i] * phase_d[i];
    }
    const std::vector<float> psi_f = to_rg32f(psi_d);
    const std::vector<float> phase_f = to_rg32f(phase_d);
    const VkDeviceSize bytes = psi_f.size() * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n, pad0, pad1, pad2;
    };
    ses_vk::Kernel k;
    ses_vk::Buffer psi{}, phase{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&psi, &phase, &staging, &ubo};

    if (!k.create(ctx, k_phase_multiply_spv, k_phase_multiply_spv_size,
                  {{0, kStorage}, {1, kStorage}, {2, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &psi) ||
        !ctx.create_device_buffer(bytes, &phase) ||
        !ctx.create_host_buffer(2 * bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, psi_f.data(), bytes);
    std::memcpy(static_cast<char*>(staging.mapped) + bytes, phase_f.data(),
                bytes);
    const Params params{static_cast<std::uint32_t>(n), 0, 0, 0};
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 1, 2, 1)) return false;
    VkDescriptorSet set = s.arena.allocate(ctx, k.set_layout());
    if (set == VK_NULL_HANDLE) return false;
    s.arena.write_buffer(ctx, set, 0, kStorage, psi.buf);
    s.arena.write_buffer(ctx, set, 1, kStorage, phase.buf);
    s.arena.write_buffer(ctx, set, 2, kUniform, ubo.buf, sizeof(Params));

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging,
                   {{&psi, 0, bytes}, {&phase, bytes, bytes}});
    k.bind(s.shot.cb(), set);
    dispatch_1d(s.shot.cb(), n);
    record_readback(s.shot.cb(), psi, staging, bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, cpu).max_err;
    const bool pass = max_err < 1e-5;
    std::printf(
        "phase-multiply kernel (raw Vulkan): max |gpu - cpu| = %.3e  [%s]\n",
        max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// data <- s * data vs a CPU double reference; 1e-5 abs = fp32 on O(1) values.
bool check_scale(ses_vk::DeviceContext& ctx) {
    const std::size_t n = 4096;
    const float sc = 0.5f;
    std::vector<std::complex<double>> d0(n);
    std::vector<std::complex<double>> cpu(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i);
        d0[i] = std::complex<double>{std::sin(0.7 * x) - 0.3,
                                     std::cos(0.21 * x) + 0.4};
        cpu[i] = static_cast<double>(sc) * d0[i];
    }
    const std::vector<float> in = to_rg32f(d0);
    const VkDeviceSize bytes = in.size() * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n;
        float scale;
        float pad0, pad1;
    };
    ses_vk::Kernel k;
    ses_vk::Buffer data{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&data, &staging, &ubo};

    if (!k.create(ctx, k_scale_spv, k_scale_spv_size,
                  {{0, kStorage}, {1, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &data) ||
        !ctx.create_host_buffer(bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, in.data(), bytes);
    const Params params{static_cast<std::uint32_t>(n), sc, 0.0f, 0.0f};
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 1, 1, 1)) return false;
    VkDescriptorSet set = s.arena.allocate(ctx, k.set_layout());
    if (set == VK_NULL_HANDLE) return false;
    s.arena.write_buffer(ctx, set, 0, kStorage, data.buf);
    s.arena.write_buffer(ctx, set, 1, kUniform, ubo.buf, sizeof(Params));

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging, {{&data, 0, bytes}});
    k.bind(s.shot.cb(), set);
    dispatch_1d(s.shot.cb(), n);
    record_readback(s.shot.cb(), data, staging, bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, cpu).max_err;
    const bool pass = max_err < 1e-5;
    std::printf("scale kernel (raw Vulkan): max |gpu - cpu| = %.3e  [%s]\n",
                max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// Tree reduction of |psi|^2 -> per-workgroup (sum, max) partials, finished on
// the host, vs a CPU double sum/max. Sum tol 1e-5 looser than peak 1e-6: the
// sum accumulates fp32 rounding across the field, the peak is one value.
bool check_norm_peak(ses_vk::DeviceContext& ctx) {
    const std::size_t n = 20000;
    std::vector<std::complex<double>> psi_d(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i);
        psi_d[i] = std::complex<double>{0.5 * std::sin(0.013 * x),
                                        0.3 * std::cos(0.017 * x) + 0.1};
    }
    double cpu_sum = 0.0;
    double cpu_peak = 0.0;
    for (const std::complex<double>& z : psi_d) {
        const double d = z.real() * z.real() + z.imag() * z.imag();
        cpu_sum += d;
        cpu_peak = std::max(cpu_peak, d);
    }
    const std::vector<float> in = to_rg32f(psi_d);
    const VkDeviceSize psi_bytes = in.size() * sizeof(float);
    const int groups = 256;
    const VkDeviceSize part_bytes = 2u * groups * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n, pad0, pad1, pad2;
    };
    ses_vk::Kernel k;
    ses_vk::Buffer psi{}, partials{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&psi, &partials, &staging, &ubo};

    if (!k.create(ctx, k_norm_peak_spv, k_norm_peak_spv_size,
                  {{0, kStorage}, {1, kUniform}, {2, kStorage}})) {
        return false;
    }
    if (!ctx.create_device_buffer(psi_bytes, &psi) ||
        !ctx.create_device_buffer(part_bytes, &partials) ||
        !ctx.create_host_buffer(psi_bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, in.data(), psi_bytes);
    const Params params{static_cast<std::uint32_t>(n), 0, 0, 0};
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 1, 2, 1)) return false;
    VkDescriptorSet set = s.arena.allocate(ctx, k.set_layout());
    if (set == VK_NULL_HANDLE) return false;
    s.arena.write_buffer(ctx, set, 0, kStorage, psi.buf);
    s.arena.write_buffer(ctx, set, 1, kUniform, ubo.buf, sizeof(Params));
    s.arena.write_buffer(ctx, set, 2, kStorage, partials.buf);

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging, {{&psi, 0, psi_bytes}});
    k.bind(s.shot.cb(), set);
    vkCmdDispatch(s.shot.cb(), groups, 1, 1);
    record_readback(s.shot.cb(), partials, staging, part_bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* p = static_cast<const float*>(staging.mapped);
    double gpu_sum = 0.0;
    double gpu_peak = 0.0;
    for (int g = 0; g < groups; ++g) {
        gpu_sum += p[2 * g];
        gpu_peak = std::max(gpu_peak, static_cast<double>(p[2 * g + 1]));
    }
    const double sum_rel = std::abs(gpu_sum - cpu_sum) / cpu_sum;
    const double peak_rel = std::abs(gpu_peak - cpu_peak) / cpu_peak;
    const bool pass = sum_rel < 1e-5 && peak_rel < 1e-6;
    std::printf(
        "norm/peak reduce (raw Vulkan): rel err sum %.3e, peak %.3e  [%s]\n",
        sum_rel, peak_rel, pass ? "PASS" : "FAIL");
    return pass;
}

// <phi|psi> complex two-input reduction vs a CPU double reference (rel 1e-5).
bool check_inner_product(ses_vk::DeviceContext& ctx) {
    const std::size_t n = 20000;
    std::vector<std::complex<double>> psi_d(n);
    std::vector<std::complex<double>> phi_d(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i);
        psi_d[i] =
            std::complex<double>{std::sin(0.019 * x) + 0.1, std::cos(0.023 * x)};
        phi_d[i] =
            std::complex<double>{std::cos(0.011 * x), std::sin(0.029 * x) - 0.2};
    }
    double cpu_re = 0.0;
    double cpu_im = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double ar = phi_d[i].real();
        const double ai = phi_d[i].imag();
        const double br = psi_d[i].real();
        const double bi = psi_d[i].imag();
        cpu_re += ar * br + ai * bi;
        cpu_im += ar * bi - ai * br;
    }
    const std::vector<float> psi_f = to_rg32f(psi_d);
    const std::vector<float> phi_f = to_rg32f(phi_d);
    const VkDeviceSize bytes = psi_f.size() * sizeof(float);
    const int groups = 256;
    const VkDeviceSize part_bytes = 2u * groups * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n, pad0, pad1, pad2;
    };
    ses_vk::Kernel k;
    ses_vk::Buffer psi{}, phi{}, partials{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&psi, &phi, &partials, &staging, &ubo};

    if (!k.create(ctx, k_inner_product_spv, k_inner_product_spv_size,
                  {{0, kStorage}, {1, kUniform}, {2, kStorage}, {3, kStorage}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &psi) ||
        !ctx.create_device_buffer(bytes, &phi) ||
        !ctx.create_device_buffer(part_bytes, &partials) ||
        !ctx.create_host_buffer(2 * bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, psi_f.data(), bytes);
    std::memcpy(static_cast<char*>(staging.mapped) + bytes, phi_f.data(), bytes);
    const Params params{static_cast<std::uint32_t>(n), 0, 0, 0};
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 1, 3, 1)) return false;
    VkDescriptorSet set = s.arena.allocate(ctx, k.set_layout());
    if (set == VK_NULL_HANDLE) return false;
    s.arena.write_buffer(ctx, set, 0, kStorage, psi.buf);
    s.arena.write_buffer(ctx, set, 1, kUniform, ubo.buf, sizeof(Params));
    s.arena.write_buffer(ctx, set, 2, kStorage, partials.buf);
    s.arena.write_buffer(ctx, set, 3, kStorage, phi.buf);

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging,
                   {{&psi, 0, bytes}, {&phi, bytes, bytes}});
    k.bind(s.shot.cb(), set);
    vkCmdDispatch(s.shot.cb(), groups, 1, 1);
    record_readback(s.shot.cb(), partials, staging, part_bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* p = static_cast<const float*>(staging.mapped);
    double gpu_re = 0.0;
    double gpu_im = 0.0;
    for (int g = 0; g < groups; ++g) {
        gpu_re += p[2 * g];
        gpu_im += p[2 * g + 1];
    }
    const double mag = std::sqrt(cpu_re * cpu_re + cpu_im * cpu_im);
    const double err = std::sqrt((gpu_re - cpu_re) * (gpu_re - cpu_re) +
                                 (gpu_im - cpu_im) * (gpu_im - cpu_im));
    const double rel = (mag > 0.0) ? err / mag : err;
    const bool pass = rel < 1e-5;
    std::printf("inner-product kernel (raw Vulkan): rel err = %.3e  [%s]\n",
                rel, pass ? "PASS" : "FAIL");
    return pass;
}

// One dipole half-kick psi <- exp(-i theta axis.r) psi per grid cell, vs a
// CPU double reference; 1e-4 absolute covers fp32 trig on the phase angle.
// The geometry UBO carries vec4-padded vec3s (std140).
bool check_dipole_kick(ses_vk::DeviceContext& ctx) {
    const int nx = 8;
    const int ny = 8;
    const int nz = 8;
    const std::size_t n = static_cast<std::size_t>(nx * ny * nz);
    const double box_min[3] = {-4.0, -4.0, -4.0};
    const double cell_h[3] = {1.0, 1.1, 0.9};
    const double axis[3] = {0.3, 0.6, -0.2};
    const double theta = 0.15;

    std::vector<std::complex<double>> psi_d(n);
    std::vector<std::complex<double>> cpu(n);
    for (std::size_t idx = 0; idx < n; ++idx) {
        const double x = static_cast<double>(idx);
        psi_d[idx] = std::complex<double>{std::sin(0.13 * x) + 0.2,
                                          std::cos(0.09 * x) - 0.1};
        const int i = static_cast<int>(idx) % nx;
        const int j = (static_cast<int>(idx) / nx) % ny;
        const int kk = static_cast<int>(idx) / (nx * ny);
        const double rx = box_min[0] + i * cell_h[0];
        const double ry = box_min[1] + j * cell_h[1];
        const double rz = box_min[2] + kk * cell_h[2];
        const double ang = -theta * (axis[0] * rx + axis[1] * ry + axis[2] * rz);
        const double wr = std::cos(ang);
        const double wi = std::sin(ang);
        const double ar = psi_d[idx].real();
        const double ai = psi_d[idx].imag();
        cpu[idx] = std::complex<double>{ar * wr - ai * wi, ar * wi + ai * wr};
    }
    const std::vector<float> in = to_rg32f(psi_d);
    const VkDeviceSize bytes = in.size() * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n;
        std::int32_t nx;
        std::int32_t ny;
        float theta;
        float box_min[4];
        float cell_h[4];
        float axis[4];
    };
    Params params{};
    params.n = static_cast<std::uint32_t>(n);
    params.nx = nx;
    params.ny = ny;
    params.theta = static_cast<float>(theta);
    for (int c = 0; c < 3; ++c) {
        params.box_min[c] = static_cast<float>(box_min[c]);
        params.cell_h[c] = static_cast<float>(cell_h[c]);
        params.axis[c] = static_cast<float>(axis[c]);
    }

    ses_vk::Kernel k;
    ses_vk::Buffer psi{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&psi, &staging, &ubo};

    if (!k.create(ctx, k_dipole_kick_spv, k_dipole_kick_spv_size,
                  {{0, kStorage}, {1, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &psi) ||
        !ctx.create_host_buffer(bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, in.data(), bytes);
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 1, 1, 1)) return false;
    VkDescriptorSet set = s.arena.allocate(ctx, k.set_layout());
    if (set == VK_NULL_HANDLE) return false;
    s.arena.write_buffer(ctx, set, 0, kStorage, psi.buf);
    s.arena.write_buffer(ctx, set, 1, kUniform, ubo.buf, sizeof(Params));

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging, {{&psi, 0, bytes}});
    k.bind(s.shot.cb(), set);
    dispatch_1d(s.shot.cb(), n);
    record_readback(s.shot.cb(), psi, staging, bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, cpu).max_err;
    const bool pass = max_err < 1e-4;
    std::printf(
        "dipole-kick kernel (raw Vulkan): max |gpu - cpu| = %.3e  [%s]\n",
        max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// <grad V> = sum |psi|^2 grad V: scalar V at binding 4 (periodic central
// differences in-shader) -> vec4 partials, vs a CPU double reference
// (rel 1e-4).
bool check_mean_force(ses_vk::DeviceContext& ctx) {
    // The kernel takes periodic central differences of V in-shader, so the
    // check feeds V (not a precomputed gradient); the CPU reference matches.
    const std::uint32_t nx = 40, ny = 25, nz = 20;
    const std::size_t n = std::size_t(nx) * ny * nz;
    const double i2h[3] = {1.0 / (2.0 * 0.5), 1.0 / (2.0 * 0.4),
                           1.0 / (2.0 * 0.25)};
    std::vector<std::complex<double>> psi_d(n);
    std::vector<double> v_d(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i);
        psi_d[i] = std::complex<double>{0.4 * std::sin(0.011 * x),
                                        0.3 * std::cos(0.013 * x) + 0.05};
        const std::size_t ix = i % nx, iy = (i / nx) % ny, iz = i / (nx * ny);
        v_d[i] = std::sin(0.31 * double(ix)) * std::cos(0.17 * double(iy)) +
                 0.4 * std::sin(0.23 * double(iz)) - 0.2;
    }
    double cpu[3] = {0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t ix = i % nx, iy = (i / nx) % ny, iz = i / (nx * ny);
        const std::size_t row = iz * nx * ny + iy * nx;
        const std::size_t col = iz * nx * ny + ix;
        const std::size_t pil = iy * nx + ix;
        const double gx =
            (v_d[row + (ix + 1) % nx] - v_d[row + (ix + nx - 1) % nx]) * i2h[0];
        const double gy = (v_d[col + ((iy + 1) % ny) * nx] -
                           v_d[col + ((iy + ny - 1) % ny) * nx]) *
                          i2h[1];
        const double gz = (v_d[pil + ((iz + 1) % nz) * nx * ny] -
                           v_d[pil + ((iz + nz - 1) % nz) * nx * ny]) *
                          i2h[2];
        const double d =
            psi_d[i].real() * psi_d[i].real() + psi_d[i].imag() * psi_d[i].imag();
        cpu[0] += d * gx;
        cpu[1] += d * gy;
        cpu[2] += d * gz;
    }
    const std::vector<float> psi_f = to_rg32f(psi_d);
    std::vector<float> v_f(n);
    for (std::size_t i = 0; i < n; ++i) {
        v_f[i] = static_cast<float>(v_d[i]);
    }
    const VkDeviceSize psi_bytes = psi_f.size() * sizeof(float);
    const VkDeviceSize v_bytes = v_f.size() * sizeof(float);
    const int groups = 256;
    const VkDeviceSize part_bytes = 4u * groups * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n, nx, ny, nz;
        float inv_2h[4];
    };
    ses_vk::Kernel k;
    ses_vk::Buffer psi{}, vbuf{}, partials{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&psi, &vbuf, &partials, &staging, &ubo};

    if (!k.create(ctx, k_mean_force_spv, k_mean_force_spv_size,
                  {{0, kStorage}, {1, kUniform}, {2, kStorage}, {4, kStorage}})) {
        return false;
    }
    if (!ctx.create_device_buffer(psi_bytes, &psi) ||
        !ctx.create_device_buffer(v_bytes, &vbuf) ||
        !ctx.create_device_buffer(part_bytes, &partials) ||
        !ctx.create_host_buffer(psi_bytes + v_bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, psi_f.data(), psi_bytes);
    std::memcpy(static_cast<char*>(staging.mapped) + psi_bytes, v_f.data(),
                v_bytes);
    const Params params{static_cast<std::uint32_t>(n), nx, ny, nz,
                        {static_cast<float>(i2h[0]), static_cast<float>(i2h[1]),
                         static_cast<float>(i2h[2]), 0.0f}};
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 1, 3, 1)) return false;
    VkDescriptorSet set = s.arena.allocate(ctx, k.set_layout());
    if (set == VK_NULL_HANDLE) return false;
    s.arena.write_buffer(ctx, set, 0, kStorage, psi.buf);
    s.arena.write_buffer(ctx, set, 1, kUniform, ubo.buf, sizeof(Params));
    s.arena.write_buffer(ctx, set, 2, kStorage, partials.buf);
    s.arena.write_buffer(ctx, set, 4, kStorage, vbuf.buf);

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging,
                   {{&psi, 0, psi_bytes}, {&vbuf, psi_bytes, v_bytes}});
    k.bind(s.shot.cb(), set);
    vkCmdDispatch(s.shot.cb(), groups, 1, 1);
    record_readback(s.shot.cb(), partials, staging, part_bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* p = static_cast<const float*>(staging.mapped);
    double gpu[3] = {0.0, 0.0, 0.0};
    for (int g = 0; g < groups; ++g) {
        gpu[0] += p[4 * g + 0];
        gpu[1] += p[4 * g + 1];
        gpu[2] += p[4 * g + 2];
    }
    const double mag =
        std::sqrt(cpu[0] * cpu[0] + cpu[1] * cpu[1] + cpu[2] * cpu[2]);
    const double err = std::sqrt((gpu[0] - cpu[0]) * (gpu[0] - cpu[0]) +
                                 (gpu[1] - cpu[1]) * (gpu[1] - cpu[1]) +
                                 (gpu[2] - cpu[2]) * (gpu[2] - cpu[2]));
    const double rel = (mag > 0.0) ? err / mag : err;
    const bool pass = rel < 1e-4;
    std::printf("mean-force <grad V> (raw Vulkan): rel err = %.3e  [%s]\n", rel,
                pass ? "PASS" : "FAIL");
    return pass;
}

// <to| r |from>: three complex reductions with grid coordinates, 6 floats
// per workgroup, vs a CPU double reference (rel 1e-4).
bool check_dipole(ses_vk::DeviceContext& ctx) {
    const int nx = 8;
    const int ny = 8;
    const int nz = 8;
    const std::size_t n = static_cast<std::size_t>(nx * ny * nz);
    const double box_min[3] = {-4.0, -4.0, -4.0};
    const double cell_h[3] = {1.0, 1.1, 0.9};

    std::vector<std::complex<double>> to_d(n);
    std::vector<std::complex<double>> from_d(n);
    double cpu[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::size_t idx = 0; idx < n; ++idx) {
        const double x = static_cast<double>(idx);
        to_d[idx] =
            std::complex<double>{std::sin(0.11 * x) + 0.1, std::cos(0.07 * x)};
        from_d[idx] =
            std::complex<double>{std::cos(0.05 * x), std::sin(0.13 * x) - 0.2};
        const int i = static_cast<int>(idx) % nx;
        const int j = (static_cast<int>(idx) / nx) % ny;
        const int kk = static_cast<int>(idx) / (nx * ny);
        const double r[3] = {box_min[0] + i * cell_h[0],
                             box_min[1] + j * cell_h[1],
                             box_min[2] + kk * cell_h[2]};
        const double ar = to_d[idx].real();
        const double ai = to_d[idx].imag();
        const double br = from_d[idx].real();
        const double bi = from_d[idx].imag();
        const double c_re = ar * br + ai * bi;
        const double c_im = ar * bi - ai * br;
        for (int a = 0; a < 3; ++a) {
            cpu[2 * a + 0] += c_re * r[a];
            cpu[2 * a + 1] += c_im * r[a];
        }
    }
    const std::vector<float> to_f = to_rg32f(to_d);
    const std::vector<float> from_f = to_rg32f(from_d);
    const VkDeviceSize bytes = to_f.size() * sizeof(float);
    const int groups = 256;
    const VkDeviceSize part_bytes = 6u * groups * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n;
        std::int32_t nx;
        std::int32_t ny;
        std::int32_t pad0;
        float box_min[4];
        float cell_h[4];
    };
    Params params{};
    params.n = static_cast<std::uint32_t>(n);
    params.nx = nx;
    params.ny = ny;
    for (int c = 0; c < 3; ++c) {
        params.box_min[c] = static_cast<float>(box_min[c]);
        params.cell_h[c] = static_cast<float>(cell_h[c]);
    }

    ses_vk::Kernel k;
    ses_vk::Buffer fto{}, ffrom{}, partials{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&fto, &ffrom, &partials, &staging, &ubo};

    if (!k.create(ctx, k_dipole_spv, k_dipole_spv_size,
                  {{0, kStorage}, {1, kUniform}, {2, kStorage}, {3, kStorage}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &fto) ||
        !ctx.create_device_buffer(bytes, &ffrom) ||
        !ctx.create_device_buffer(part_bytes, &partials) ||
        !ctx.create_host_buffer(part_bytes + 2 * bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, to_f.data(), bytes);
    std::memcpy(static_cast<char*>(staging.mapped) + bytes, from_f.data(),
                bytes);
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 1, 3, 1)) return false;
    VkDescriptorSet set = s.arena.allocate(ctx, k.set_layout());
    if (set == VK_NULL_HANDLE) return false;
    s.arena.write_buffer(ctx, set, 0, kStorage, fto.buf);
    s.arena.write_buffer(ctx, set, 1, kUniform, ubo.buf, sizeof(Params));
    s.arena.write_buffer(ctx, set, 2, kStorage, partials.buf);
    s.arena.write_buffer(ctx, set, 3, kStorage, ffrom.buf);

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging,
                   {{&fto, 0, bytes}, {&ffrom, bytes, bytes}});
    k.bind(s.shot.cb(), set);
    vkCmdDispatch(s.shot.cb(), groups, 1, 1);
    record_readback(s.shot.cb(), partials, staging, part_bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* p = static_cast<const float*>(staging.mapped);
    double gpu[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int g = 0; g < groups; ++g) {
        for (int c = 0; c < 6; ++c) {
            gpu[c] += p[6 * g + c];
        }
    }
    double mag2 = 0.0;
    double err2 = 0.0;
    for (int c = 0; c < 6; ++c) {
        mag2 += cpu[c] * cpu[c];
        err2 += (gpu[c] - cpu[c]) * (gpu[c] - cpu[c]);
    }
    const double rel = (mag2 > 0.0) ? std::sqrt(err2 / mag2) : std::sqrt(err2);
    const bool pass = rel < 1e-4;
    std::printf("dipole <to|r|from> (raw Vulkan): rel err = %.3e  [%s]\n", rel,
                pass ? "PASS" : "FAIL");
    return pass;
}

// fp16 storage codec roundtrip: pack fp32 -> half, unpack half -> fp32. Two
// dispatches with an EXPLICIT compute-to-compute barrier on the half buffer
// (read-after-write hazard). Tolerance is fp16 storage precision.
bool check_fp16_roundtrip(ses_vk::DeviceContext& ctx) {
    const std::size_t n = 4096;
    std::vector<std::complex<double>> src_d(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i);
        src_d[i] = std::complex<double>{0.5 * std::sin(0.05 * x),
                                        0.5 * std::cos(0.03 * x)};
    }
    const std::vector<float> src_f = to_rg32f(src_d);
    const VkDeviceSize fp32_bytes = src_f.size() * sizeof(float);
    const VkDeviceSize half_bytes = n * sizeof(std::uint32_t);

    struct alignas(16) Params {
        std::uint32_t n, pad0, pad1, pad2;
    };
    ses_vk::Kernel pack;
    ses_vk::Kernel unpack;
    ses_vk::Buffer src{}, half{}, dst{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&pack, &unpack};
    s.buffers = {&src, &half, &dst, &staging, &ubo};

    if (!pack.create(ctx, k_pack_half_spv, k_pack_half_spv_size,
                     {{0, kStorage}, {1, kUniform}, {6, kStorage}}) ||
        !unpack.create(ctx, k_unpack_half_spv, k_unpack_half_spv_size,
                       {{0, kStorage}, {1, kUniform}, {6, kStorage}})) {
        return false;
    }
    if (!ctx.create_device_buffer(fp32_bytes, &src) ||
        !ctx.create_device_buffer(half_bytes, &half) ||
        !ctx.create_device_buffer(fp32_bytes, &dst) ||
        !ctx.create_host_buffer(fp32_bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, src_f.data(), fp32_bytes);
    const Params params{static_cast<std::uint32_t>(n), 0, 0, 0};
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 2, 4, 2)) return false;
    VkDescriptorSet pack_set = s.arena.allocate(ctx, pack.set_layout());
    VkDescriptorSet unpack_set = s.arena.allocate(ctx, unpack.set_layout());
    if (pack_set == VK_NULL_HANDLE || unpack_set == VK_NULL_HANDLE) {
        return false;
    }
    s.arena.write_buffer(ctx, pack_set, 0, kStorage, src.buf);
    s.arena.write_buffer(ctx, pack_set, 1, kUniform, ubo.buf, sizeof(Params));
    s.arena.write_buffer(ctx, pack_set, 6, kStorage, half.buf);
    s.arena.write_buffer(ctx, unpack_set, 0, kStorage, dst.buf);
    s.arena.write_buffer(ctx, unpack_set, 1, kUniform, ubo.buf, sizeof(Params));
    s.arena.write_buffer(ctx, unpack_set, 6, kStorage, half.buf);

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging, {{&src, 0, fp32_bytes}});
    pack.bind(s.shot.cb(), pack_set);
    dispatch_1d(s.shot.cb(), n);
    ses_vk::barrier_compute_to_compute(s.shot.cb());
    unpack.bind(s.shot.cb(), unpack_set);
    dispatch_1d(s.shot.cb(), n);
    record_readback(s.shot.cb(), dst, staging, fp32_bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, src_d).max_err;
    const bool pass = max_err < 5e-3;
    std::printf(
        "fp16 pack/unpack roundtrip (raw Vulkan): max |gpu - cpu| = %.3e  "
        "[%s]\n",
        max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// Radix-2 shared-memory line FFT at a baked N: forward unnormalized DFT of one
// line vs ses::fft (CPU double). Tol rides N past 256 (1e-3 at the reference):
// unnormalized magnitudes grow with N, scaling fp32 rounding.
bool check_line_fft(ses_vk::DeviceContext& ctx, int N, const unsigned char* spv,
                    std::size_t spv_size) {
    std::vector<std::complex<double>> line(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        line[static_cast<std::size_t>(i)] =
            std::complex<double>{std::sin(0.3 * i) + 0.1 * i,
                                 std::cos(0.7 * i) - 0.2};
    }
    std::vector<std::complex<double>> cpu = line;
    ses::fft(cpu);  // forward, unnormalized -- same convention as the kernel

    const std::vector<float> in = to_rg32f(line);
    const VkDeviceSize bytes = in.size() * sizeof(float);

    struct alignas(16) Params {
        std::int32_t mod_a, mul_b, mul_c, stride, n_lines, pad0, pad1, pad2;
    };
    Params params{};
    params.mod_a = N;
    params.mul_b = 1;
    params.mul_c = 0;
    params.stride = 1;
    params.n_lines = 1;

    ses_vk::Kernel k;
    ses_vk::Buffer data{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&data, &staging, &ubo};

    if (!k.create(ctx, spv, spv_size, {{0, kStorage}, {1, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &data) ||
        !ctx.create_host_buffer(bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(Params),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, in.data(), bytes);
    std::memcpy(ubo.mapped, &params, sizeof(params));
    flush(ctx, staging);
    flush(ctx, ubo);

    if (!s.arena.create(ctx, 1, 1, 1)) return false;
    VkDescriptorSet set = s.arena.allocate(ctx, k.set_layout());
    if (set == VK_NULL_HANDLE) return false;
    s.arena.write_buffer(ctx, set, 0, kStorage, data.buf);
    s.arena.write_buffer(ctx, set, 1, kUniform, ubo.buf, sizeof(Params));

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging, {{&data, 0, bytes}});
    k.bind(s.shot.cb(), set);
    vkCmdDispatch(s.shot.cb(), 1, 1, 1);  // n_lines = 1 workgroup
    record_readback(s.shot.cb(), data, staging, bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, cpu).max_err;
    const double tol = 1e-3 * std::max(1.0, N / 256.0);
    const bool pass = max_err < tol;
    std::printf("line FFT N=%d (raw Vulkan): max |gpu - cpu| = %.3e  [%s]\n", N,
                max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// The shared full-population boot: every 2^16 amplitude nonzero (stronger
// than a product boot). normalize=false keeps the raw recipe.
std::vector<std::complex<double>> test_state(std::size_t dim,
                                             bool normalize = true) {
    std::vector<std::complex<double>> c(dim);
    double nrm = 0.0;
    for (std::size_t m = 0; m < dim; ++m) {
        c[m] = std::complex<double>{std::sin(0.3 * m + 1.0),
                                    std::cos(0.17 * m) - 0.2};
        nrm += std::norm(c[m]);
    }
    if (normalize) {
        const double inv = 1.0 / std::sqrt(nrm);
        for (auto& z : c) {
            z *= inv;
        }
    }
    return c;
}

// Neel product boot (entangles under J -- the interesting regime). Unit
// Bloch vectors -> the product state is already normalized.
ses::SpinLattice neel_lattice() {
    ses::SpinLattice lat;
    lat.nx = ses::kExactSide;
    lat.ny = ses::kExactSide;
    lat.s.resize(ses::kExactSites);
    for (int y = 0; y < ses::kExactSide; ++y) {
        for (int x = 0; x < ses::kExactSide; ++x) {
            const double sgn = ((x + y) & 1) != 0 ? -1.0 : 1.0;
            lat.s[static_cast<std::size_t>(y * ses::kExactSide + x)] =
                ses::spinor_from_bloch(0.6, 0.0, sgn * 0.8);
        }
    }
    return lat;
}

// Exact 2^16 spin gates on GPU (fp32) vs ses.spinexact (fp64): a mixed site-
// rotation + Heisenberg-bond sequence, aliasing dispatches on one 65536-
// amplitude buffer with a compute-to-compute barrier between each. Both sides
// share the SAME gate coefficients (site_gate_matrix / bond_gate_params), so
// this isolates GPU index math + fp32 arithmetic.
bool check_spin_step(ses_vk::DeviceContext& ctx) {
    struct alignas(16) SiteParams {
        std::uint32_t half_n, site, pad0, pad1;
        float row0[4];  // a00.re,a00.im, a01.re,a01.im
        float row1[4];  // a10.re,a10.im, a11.re,a11.im
    };
    struct alignas(16) BondParams {
        std::uint32_t quarter_n, site_i, site_j, pad;
        float gate[4];  // phase.re,phase.im, diag.re,diag.im
        float off4[4];  // off.re,off.im, 0, 0
    };
    const std::size_t dim = ses::kExactDim;
    ses::SpinState16 cpu;
    cpu.c = test_state(dim);
    // GPU input: fp32 snapshot of the SAME pre-gate state (no re-derivation).
    const std::vector<float> in = to_rg32f(cpu.c);

    struct Gate {
        bool bond;
        int a, b;      // site (a) or bond sites (a,b)
        double param;  // angle (site) or theta (bond)
        double nx, ny, nz;
    };
    const std::vector<Gate> seq = {
        {false, 3, 0, 0.7, 0.0, 0.0, 1.0},   // Rz-ish on site 3
        {true, 5, 6, 0.25, 0, 0, 0},         // bond (5,6)
        {false, 10, 0, 0.9, 0.577, 0.577, 0.577},  // tilted axis, site 10
        {true, 1, 5, 0.25, 0, 0, 0},         // non-adjacent bond (1,5)
        {false, 0, 0, 0.4, 1.0, 0.0, 0.0},   // Rx on site 0
        {true, 0, 4, 0.25, 0, 0, 0},         // bond touching site 0
    };
    for (const Gate& g : seq) {
        if (g.bond) {
            ses::exact_bond_gate(cpu, g.a, g.b, g.param);
        } else {
            ses::exact_site_rotate(cpu, g.a, g.nx, g.ny, g.nz, g.param);
        }
    }

    const VkDeviceSize bytes = dim * 2 * sizeof(float);

    ses_vk::Kernel site_k, bond_k;
    ses_vk::Buffer data{}, staging{};
    std::vector<ses_vk::Buffer> ubos(seq.size());
    Scope s(ctx);
    s.kernels = {&site_k, &bond_k};
    s.buffers = {&data, &staging};
    for (auto& u : ubos) {
        s.buffers.push_back(&u);
    }
    if (!site_k.create(ctx, k_spin_site_gate_spv, k_spin_site_gate_spv_size,
                       {{0, kStorage}, {1, kUniform}}) ||
        !bond_k.create(ctx, k_spin_bond_gate_spv, k_spin_bond_gate_spv_size,
                       {{0, kStorage}, {1, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &data) ||
        !ctx.create_host_buffer(bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging)) {
        return false;
    }
    std::memcpy(staging.mapped, in.data(), bytes);
    flush(ctx, staging);

    const std::uint32_t half_n = static_cast<std::uint32_t>(dim / 2);
    const std::uint32_t quarter_n = static_cast<std::uint32_t>(dim / 4);
    const int ng = static_cast<int>(seq.size());
    if (!s.arena.create(ctx, ng, ng, ng)) {
        return false;
    }
    std::vector<VkDescriptorSet> sets(seq.size(), VK_NULL_HANDLE);
    for (int gi = 0; gi < ng; ++gi) {
        const Gate& g = seq[static_cast<std::size_t>(gi)];
        const std::size_t usz =
            g.bond ? sizeof(BondParams) : sizeof(SiteParams);
        if (!ctx.create_host_buffer(usz, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                    &ubos[static_cast<std::size_t>(gi)])) {
            return false;
        }
        if (g.bond) {
            const ses::BondGate bg = ses::bond_gate_params(g.param);
            BondParams bp{};
            bp.quarter_n = quarter_n;
            bp.site_i = static_cast<std::uint32_t>(g.a);
            bp.site_j = static_cast<std::uint32_t>(g.b);
            bp.gate[0] = static_cast<float>(bg.phase.real());
            bp.gate[1] = static_cast<float>(bg.phase.imag());
            bp.gate[2] = static_cast<float>(bg.diag.real());
            bp.gate[3] = static_cast<float>(bg.diag.imag());
            bp.off4[0] = static_cast<float>(bg.off.real());
            bp.off4[1] = static_cast<float>(bg.off.imag());
            std::memcpy(ubos[static_cast<std::size_t>(gi)].mapped, &bp,
                        sizeof(bp));
        } else {
            const ses::SiteGate sg =
                ses::site_gate_matrix(g.nx, g.ny, g.nz, g.param);
            SiteParams sp{};
            sp.half_n = half_n;
            sp.site = static_cast<std::uint32_t>(g.a);
            sp.row0[0] = static_cast<float>(sg.a00.real());
            sp.row0[1] = static_cast<float>(sg.a00.imag());
            sp.row0[2] = static_cast<float>(sg.a01.real());
            sp.row0[3] = static_cast<float>(sg.a01.imag());
            sp.row1[0] = static_cast<float>(sg.a10.real());
            sp.row1[1] = static_cast<float>(sg.a10.imag());
            sp.row1[2] = static_cast<float>(sg.a11.real());
            sp.row1[3] = static_cast<float>(sg.a11.imag());
            std::memcpy(ubos[static_cast<std::size_t>(gi)].mapped, &sp,
                        sizeof(sp));
        }
        flush(ctx, ubos[static_cast<std::size_t>(gi)]);
        sets[static_cast<std::size_t>(gi)] = s.arena.allocate(
            ctx, g.bond ? bond_k.set_layout() : site_k.set_layout());
        if (sets[static_cast<std::size_t>(gi)] == VK_NULL_HANDLE) {
            return false;
        }
        s.arena.write_buffer(ctx, sets[static_cast<std::size_t>(gi)], 0,
                             kStorage, data.buf);
        s.arena.write_buffer(ctx, sets[static_cast<std::size_t>(gi)], 1,
                             kUniform, ubos[static_cast<std::size_t>(gi)].buf,
                             usz);
    }

    if (!s.shot.begin(ctx)) {
        return false;
    }
    record_uploads(s.shot.cb(), staging, {{&data, 0, bytes}});
    for (int gi = 0; gi < ng; ++gi) {
        if (gi > 0) {
            ses_vk::barrier_compute_to_compute(s.shot.cb());
        }
        const Gate& g = seq[static_cast<std::size_t>(gi)];
        ses_vk::Kernel& k = g.bond ? bond_k : site_k;
        k.bind(s.shot.cb(), sets[static_cast<std::size_t>(gi)]);
        const std::uint32_t items = g.bond ? quarter_n : half_n;
        dispatch_1d(s.shot.cb(), items);
    }
    record_readback(s.shot.cb(), data, staging, bytes);
    if (!s.shot.submit_and_wait(ctx)) {
        return false;
    }
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, cpu.c).max_err;
    // fp32 unitary gates: per-amplitude error is round-off x gate count.
    const double tol = 1e-5 * static_cast<double>(seq.size()) + 1e-6;
    const bool pass = max_err < tol;
    std::printf("spin gates x%zu (raw Vulkan, 2^16): max |gpu - cpu| = %.3e "
                "(tol %.3e)  [%s]\n",
                seq.size(), max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// The full SpinEngine step orchestration over several steps vs ses::exact_step
// (fp64): tests the multi-step barrier chain and bond ordering, not just the
// isolated gates.
bool check_spin_engine_step(ses_vk::DeviceContext& ctx) {
    const double bx = 0.1, by = -0.05, bz = 0.2, jj = 0.5, dt = 0.05;
    const int steps = 40;
    const ses::SpinLattice lat = neel_lattice();
    ses::SpinState16 cpu = ses::exact_from_product(lat);
    for (int k = 0; k < steps; ++k) {
        ses::exact_step(cpu, bx, by, bz, jj, dt);
    }

    ses_vk::SpinEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin engine step: init FAIL\n");
        return false;
    }
    eng.set_params(bx, by, bz, jj, dt);
    ses::SpinState16 boot = ses::exact_from_product(lat);
    eng.upload(boot.c);
    eng.step(steps);
    eng.download_state();  // step() reads back only Bloch now; pull the full state
    const float* out = eng.state();
    const double max_err = compare_interleaved(out, cpu.c).max_err;
    double norm = 0.0;
    for (std::size_t m = 0; m < eng.dim(); ++m) {
        norm += static_cast<double>(out[2 * m]) * out[2 * m] +
                static_cast<double>(out[2 * m + 1]) * out[2 * m + 1];
    }
    eng.destroy();
    // fp32 over 40 steps: per-amplitude error stays ~1e-4.
    const bool pass = max_err < 2e-4 && std::abs(norm - 1.0) < 1e-3;
    std::printf("spin engine %d steps (raw Vulkan, 2^16): max |gpu - cpu| = "
                "%.3e, norm %.6f  [%s]\n",
                steps, max_err, norm, pass ? "PASS" : "FAIL");
    return pass;
}

// Per-site GPU Bloch reduction vs ses::exact_site_bloch (fp64) on the SAME
// state: isolates the reduce kernel (partial trace) from evolution drift.
// The state is entangled first (|<sigma>| < 1) so the partial trace is exercised.
bool check_spin_bloch(ses_vk::DeviceContext& ctx) {
    ses::SpinState16 st = ses::exact_from_product(neel_lattice());
    for (int k = 0; k < 12; ++k) {
        ses::exact_step(st, 0.1, -0.05, 0.2, 0.5, 0.05);  // entangle
    }

    ses_vk::SpinEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin bloch: init FAIL\n");
        return false;
    }
    eng.upload(st.c);  // upload folds a reduce -> bloch() reflects this state
    const float* gb = eng.bloch();
    double max_err = 0.0;
    for (int i = 0; i < ses::kExactSites; ++i) {
        const ses::Vec3d p = ses::exact_site_bloch(st, i);
        const std::size_t o = static_cast<std::size_t>(3 * i);
        max_err = std::max(max_err, std::abs(gb[o + 0] - p.x));
        max_err = std::max(max_err, std::abs(gb[o + 1] - p.y));
        max_err = std::max(max_err, std::abs(gb[o + 2] - p.z));
    }
    eng.destroy();
    // fp32 tree-sum of 2^16 terms vs fp64: absolute error stays ~1e-5.
    const bool pass = max_err < 5e-4;
    std::printf("spin bloch reduce (raw Vulkan, 16 sites): max |gpu - cpu| = "
                "%.3e  [%s]\n",
                max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU fused k-qubit gate (spin_fused_gate.comp) vs CPU ses::apply_fused, on a
// scattered k=4 window {1,4,9,14} built by fusing site.bond.site -- exercises
// the orbit gather/matmul/scatter (a verified kernel with no runtime user yet).
bool check_spin_fused_gate(ses_vk::DeviceContext& ctx) {
    struct alignas(16) FusedParams {
        std::uint32_t n_orbits, k, qpack, pad;
    };
    const std::size_t dim = ses::kExactDim;
    std::vector<ses::FusedGate> raw = {
        ses::site_fused_gate(1, 0.3, -0.4, 0.85, 0.6),
        ses::bond_fused_gate(4, 9, 0.22),
        ses::site_fused_gate(14, 0.5, -0.5, 0.7, 0.4),
    };
    const std::vector<ses::FusedGate> fused = ses::fuse_gates(raw, 4);
    if (fused.size() != 1 || fused[0].qubits.size() != 4) {
        std::printf("spin fused gate: setup FAIL\n");
        return false;
    }
    const ses::FusedGate& fg = fused[0];
    const std::size_t k = fg.qubits.size();
    const std::size_t dk = std::size_t{1} << k;

    ses::SpinState16 cpu;
    cpu.c = test_state(dim);
    const std::vector<float> in = to_rg32f(cpu.c);
    ses::apply_fused(cpu, fg);  // reference (input snapshot already taken)

    std::vector<float> gm(dk * dk * 2);
    for (std::size_t i = 0; i < dk * dk; ++i) {
        gm[2 * i] = static_cast<float>(fg.mat[i].real());
        gm[2 * i + 1] = static_cast<float>(fg.mat[i].imag());
    }
    FusedParams fp{};
    fp.n_orbits = static_cast<std::uint32_t>(dim >> k);
    fp.k = static_cast<std::uint32_t>(k);
    fp.qpack = 0;
    for (std::size_t b = 0; b < k; ++b) {
        fp.qpack |= (static_cast<std::uint32_t>(fg.qubits[b]) & 0xFu)
                    << (4u * b);
    }

    const VkDeviceSize sbytes = dim * 2 * sizeof(float);
    const VkDeviceSize gbytes = gm.size() * sizeof(float);
    ses_vk::Kernel fk;
    ses_vk::Buffer data{}, staging{}, gmat{}, ubo{};
    Scope s(ctx);
    s.kernels = {&fk};
    s.buffers = {&data, &staging, &gmat, &ubo};
    if (!fk.create(ctx, k_spin_fused_gate_spv, k_spin_fused_gate_spv_size,
                   {{0, kStorage}, {1, kStorage}, {2, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(sbytes, &data) ||
        !ctx.create_host_buffer(sbytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(gbytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                &gmat) ||
        !ctx.create_host_buffer(sizeof(FusedParams),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, in.data(), sbytes);
    flush(ctx, staging);
    std::memcpy(gmat.mapped, gm.data(), gbytes);
    flush(ctx, gmat);
    std::memcpy(ubo.mapped, &fp, sizeof(fp));
    flush(ctx, ubo);
    if (!s.arena.create(ctx, 1, 2, 1)) {
        return false;
    }
    VkDescriptorSet set = s.arena.allocate(ctx, fk.set_layout());
    if (set == VK_NULL_HANDLE) {
        return false;
    }
    s.arena.write_buffer(ctx, set, 0, kStorage, data.buf);
    s.arena.write_buffer(ctx, set, 1, kStorage, gmat.buf, gbytes);
    s.arena.write_buffer(ctx, set, 2, kUniform, ubo.buf, sizeof(FusedParams));

    if (!s.shot.begin(ctx)) {
        return false;
    }
    record_uploads(s.shot.cb(), staging, {{&data, 0, sbytes}});
    fk.bind(s.shot.cb(), set);
    dispatch_1d(s.shot.cb(), fp.n_orbits, ses_vk::kFusedWorkgroup);
    record_readback(s.shot.cb(), data, staging, sbytes);
    if (!s.shot.submit_and_wait(ctx)) {
        return false;
    }
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, cpu.c).max_err;
    const bool pass = max_err < 1e-5;
    std::printf("spin fused gate k=%zu (raw Vulkan, 2^16): max |gpu - cpu| = "
                "%.3e  [%s]\n",
                k, max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU qubit relabel (spin_permute.comp) vs CPU ses::permute_qubits, using the
// lattice transpose -- the local/global reorder pass (no runtime user yet).
bool check_spin_permute(ses_vk::DeviceContext& ctx) {
    struct alignas(16) PermParams {
        std::uint32_t n, plo, phi, n_sites;
    };
    const std::size_t dim = ses::kExactDim;
    const std::vector<int> perm = ses::lattice_transpose_perm();

    ses::SpinState16 st;
    st.c = test_state(dim, /*normalize=*/false);
    const ses::SpinState16 cpu = ses::permute_qubits(st, perm);

    const std::vector<float> in = to_rg32f(st.c);
    PermParams pp{};
    pp.n = static_cast<std::uint32_t>(dim);
    pp.n_sites = static_cast<std::uint32_t>(ses::kExactSites);
    for (int b = 0; b < 8; ++b) {
        pp.plo |= (static_cast<std::uint32_t>(perm[static_cast<std::size_t>(b)])
                   & 0xFu)
                  << (4u * static_cast<std::uint32_t>(b));
    }
    for (int b = 8; b < 16; ++b) {
        pp.phi |= (static_cast<std::uint32_t>(perm[static_cast<std::size_t>(b)])
                   & 0xFu)
                  << (4u * static_cast<std::uint32_t>(b - 8));
    }

    const VkDeviceSize bytes = dim * 2 * sizeof(float);
    ses_vk::Kernel pk;
    ses_vk::Buffer src{}, dst{}, staging{}, ubo{};
    Scope s(ctx);
    s.kernels = {&pk};
    s.buffers = {&src, &dst, &staging, &ubo};
    if (!pk.create(ctx, k_spin_permute_spv, k_spin_permute_spv_size,
                   {{0, kStorage}, {1, kStorage}, {2, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &src) ||
        !ctx.create_device_buffer(bytes, &dst) ||
        !ctx.create_host_buffer(bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(sizeof(PermParams),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, in.data(), bytes);
    flush(ctx, staging);
    std::memcpy(ubo.mapped, &pp, sizeof(pp));
    flush(ctx, ubo);
    if (!s.arena.create(ctx, 1, 2, 1)) {
        return false;
    }
    VkDescriptorSet set = s.arena.allocate(ctx, pk.set_layout());
    if (set == VK_NULL_HANDLE) {
        return false;
    }
    s.arena.write_buffer(ctx, set, 0, kStorage, src.buf);
    s.arena.write_buffer(ctx, set, 1, kStorage, dst.buf);
    s.arena.write_buffer(ctx, set, 2, kUniform, ubo.buf, sizeof(PermParams));

    if (!s.shot.begin(ctx)) {
        return false;
    }
    record_uploads(s.shot.cb(), staging, {{&src, 0, bytes}});
    pk.bind(s.shot.cb(), set);
    dispatch_1d(s.shot.cb(), pp.n);
    record_readback(s.shot.cb(), dst, staging, bytes);
    if (!s.shot.submit_and_wait(ctx)) {
        return false;
    }
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, cpu.c).max_err;
    const bool pass = max_err < 1e-6;  // exact data move, only fp32 input round-off
    std::printf("spin permute (raw Vulkan, 2^16 transpose): max |gpu - cpu| = "
                "%.3e  [%s]\n",
                max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU mean-field Heisenberg (SpinMeanFieldEngine) vs CPU ses::spinlattice_step
// over several steps, with Gilbert damping on -- checkerboard sweeps + the
// spinor<->Bloch round-trips exercised.
bool check_spin_mf(ses_vk::DeviceContext& ctx) {
    const int nx = 4, ny = 4, nsteps = 20;
    const int ns = nx * ny;
    const double bx = 0.15, by = -0.1, bz = 0.2, jj = 0.4, alpha = 0.05,
                 dt = 0.05;
    ses::SpinLattice lat;
    lat.nx = nx;
    lat.ny = ny;
    lat.s.resize(static_cast<std::size_t>(ns));
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            const double sgn = ((x + y) & 1) != 0 ? -1.0 : 1.0;
            const double a = 0.4 + 0.13 * (x + 2 * y);
            lat.s[static_cast<std::size_t>(y * nx + x)] =
                ses::spinor_from_bloch(0.6 * std::cos(a), 0.6 * std::sin(a),
                                       sgn * 0.8);
        }
    }

    ses::SpinLattice cpu = lat;
    for (int k = 0; k < nsteps; ++k) {
        ses::spinlattice_step(cpu, bx, by, bz, jj, alpha, dt);
    }
    double cb[3 * ns];
    for (int i = 0; i < ns; ++i) {
        const ses::Vec3d p =
            ses::bloch_vector(cpu.s[static_cast<std::size_t>(i)]);
        cb[3 * i] = p.x;
        cb[3 * i + 1] = p.y;
        cb[3 * i + 2] = p.z;
    }

    ses_vk::SpinMeanFieldEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin mean-field: init FAIL\n");
        return false;
    }
    eng.set_params(bx, by, bz, jj, alpha, dt);
    std::vector<std::complex<double>> up(static_cast<std::size_t>(ns)),
        dn(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) {
        up[static_cast<std::size_t>(i)] = lat.s[static_cast<std::size_t>(i)].up;
        dn[static_cast<std::size_t>(i)] = lat.s[static_cast<std::size_t>(i)].dn;
    }
    eng.upload(up, dn);
    eng.step(nsteps);
    const float* gb = eng.bloch();
    double max_err = 0.0;
    for (int i = 0; i < 3 * ns; ++i) {
        max_err = std::max(max_err, std::abs(gb[i] - cb[i]));
    }
    eng.destroy();
    // fp32 mean-field (trig + normalize per step): per-component error ~1e-4.
    const bool pass = max_err < 3e-3;
    std::printf("spin mean-field %d steps (raw Vulkan, %d sites): max |gpu - "
                "cpu| = %.3e  [%s]\n",
                nsteps, ns, max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// Batches of one submit each: a long run must not hit the fence timeout.
bool mf_step_batched(ses_vk::SpinMeanFieldEngine& eng, int nsteps) {
    constexpr int kBatch = 1000;
    for (int done = 0; done < nsteps; done += kBatch) {
        if (!eng.step(std::min(kBatch, nsteps - done))) {
            return false;
        }
    }
    return true;
}

// std::max(worst, NaN) keeps worst: a max-error verdict needs this too.
bool bloch_finite(const float* b) {
    return std::all_of(b, b + 3 * ses::kExactSites,
                       [](float v) { return std::isfinite(v); });
}

// alpha = 0: no damping branch to renormalize the spinor, so fp32 rotation
// round-off (c^2 + s^2 != 1) must not accumulate in |<sigma>|. Free Larmor
// precession (azimuth phi0 + B t) and the coupled lattice, scene time step.
bool check_spin_mf_undamped(ses_vk::DeviceContext& ctx) {
    const int ns = ses::kExactSites;
    const int nsteps = 5000;
    const double bz = 0.2, dt = 0.002;
    std::vector<std::complex<double>> up(static_cast<std::size_t>(ns)),
        dn(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) {
        const double th = 0.3 + 0.16 * i;
        const double ph = 0.7 * i;
        up[static_cast<std::size_t>(i)] = std::cos(0.5 * th);
        dn[static_cast<std::size_t>(i)] = std::polar(std::sin(0.5 * th), ph);
    }
    ses_vk::SpinMeanFieldEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin mf undamped: init FAIL\n");
        return false;
    }
    bool all_pass = true;
    for (const double jj : {0.0, 0.5}) {
        eng.set_params(0.0, 0.0, bz, jj, 0.0, dt);
        const bool ran = eng.upload(up, dn) && mf_step_batched(eng, nsteps);
        const float* b = eng.bloch();
        const bool finite = bloch_finite(b);
        double worst = 0.0;
        double lag = 0.0;  // free Larmor phase error (J = 0)
        for (int i = 0; i < ns; ++i) {
            const double x = b[3 * i], y = b[3 * i + 1], z = b[3 * i + 2];
            worst = std::max(worst,
                             std::abs(std::sqrt(x * x + y * y + z * z) - 1.0));
            if (jj == 0.0) {
                lag = std::max(lag, std::abs(std::remainder(
                                        std::atan2(y, x) - 0.7 * i -
                                            bz * nsteps * dt,
                                        2.0 * 3.141592653589793)));
            }
        }
        const bool pass = ran && finite && worst < 2e-6 && lag < 5e-4;
        std::printf("spin mf undamped %d steps (J=%.1f): ran %d, finite %d, "
                    "max ||<sigma>| - 1| = %.3e, azimuth error %.3e rad  [%s]\n",
                    nsteps, jj, ran, finite, worst, lag, pass ? "PASS" : "FAIL");
        all_pass = all_pass && pass;
    }
    eng.destroy();
    return all_pass;
}

// Damped spins NEAR the poles, J = 0, B || z: the polar angle has the closed
// form tan(theta/2) = tan(theta0/2) e^{alpha B t} (growth off +z, decay onto
// -z). A spinor rebuilt from acos(n.z) loses the transverse part below
// theta ~ 3e-4 and stalls the decay near -z at any angle of this ladder.
bool check_spin_mf_poles(ses_vk::DeviceContext& ctx) {
    const int ns = ses::kExactSites;
    const int nsteps = 5000;
    const double bz = 0.2, alpha = 0.2, dt = 0.002;
    const double theta[8] = {1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 6e-3, 1e-2, 5e-2};
    std::vector<std::complex<double>> up(static_cast<std::size_t>(ns)),
        dn(static_cast<std::size_t>(ns));
    double expect[16];
    const double grow = std::exp(alpha * bz * nsteps * dt);
    for (int i = 0; i < ns; ++i) {
        const double half = 0.5 * theta[i / 2];
        const bool north = (i & 1) == 0;
        const double u0 = north ? std::cos(half) : std::sin(half);
        const double d0 = north ? std::sin(half) : std::cos(half);
        up[static_cast<std::size_t>(i)] = u0;
        dn[static_cast<std::size_t>(i)] = std::polar(d0, 0.7 * i);
        const double t = d0 / u0 * grow;
        expect[i] = 2.0 * t / (1.0 + t * t);  // sin(theta)
    }
    ses_vk::SpinMeanFieldEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin mf poles: init FAIL\n");
        return false;
    }
    eng.set_params(0.0, 0.0, bz, 0.0, alpha, dt);
    const bool ran = eng.upload(up, dn) && mf_step_batched(eng, nsteps);
    const float* b = eng.bloch();
    const bool finite = bloch_finite(b);
    double worst[2] = {0.0, 0.0};  // relative transverse error, +z / -z
    for (int i = 0; i < ns; ++i) {
        const double perp = std::hypot(static_cast<double>(b[3 * i]),
                                       static_cast<double>(b[3 * i + 1]));
        worst[i & 1] =
            std::max(worst[i & 1], std::abs(perp / expect[i] - 1.0));
    }
    eng.destroy();
    const bool pass = ran && finite && worst[0] < 1e-2 && worst[1] < 1e-2;
    std::printf("spin mf poles %d damped steps: ran %d, finite %d, transverse "
                "rel. error +z %.3e, -z %.3e  [%s]\n",
                nsteps, ran, finite, worst[0], worst[1], pass ? "PASS" : "FAIL");
    return pass;
}

// The fp32 recurrence may stop where 2|J_k| leaves fp32 (one matvec per term),
// but the dropped tail must stay below fp32 round-off at every alpha = R dt.
bool check_spin_chebyshev_order(ses_vk::DeviceContext&) {
    bool all_pass = true;
    for (const double alpha : {1e-9, 0.6, 2.4, 9.6, 40.0, 200.0}) {
        const int full =
            static_cast<int>(std::ceil(alpha)) + ses::kChebTailPad;
        const std::vector<double> j = ses::chebyshev_bessel_j(full, alpha);
        const int k = ses_vk::chebyshev_fp32_order(j);
        double tail = 0.0;
        for (int m = k + 1; m <= full; ++m) {
            tail += 2.0 * std::abs(j[static_cast<std::size_t>(m)]);
        }
        const bool tight =
            k == 2 || 2.0 * std::abs(j[static_cast<std::size_t>(k)]) > 1e-10;
        const bool pass = k >= 2 && k <= full && tail < 0x1p-28 && tight;
        std::printf("spin chebyshev order (alpha=%.1e): %d of %d terms, "
                    "dropped tail %.3e  [%s]\n",
                    alpha, k, full, tail, pass ? "PASS" : "FAIL");
        all_pass = all_pass && pass;
    }
    return all_pass;
}

// Exact mode on a long run: the fp32-rounded Chebyshev coefficients are the
// same every frame, so the register norm drifts one way; <sigma> is an
// expectation value and must not. The +x ferromagnet (B = 0) is an
// eigenstate: every |<sigma_i>| stays exactly 1.
bool check_spin_chebyshev_long_run(ses_vk::DeviceContext& ctx) {
    const int frames = 400;
    ses::SpinLattice lat;
    lat.nx = ses::kExactSide;
    lat.ny = ses::kExactSide;
    lat.s.assign(ses::kExactSites, ses::spinor_from_bloch(1.0, 0.0, 0.0));
    ses_vk::SpinEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin chebyshev long run: init FAIL\n");
        return false;
    }
    const double dt = 0.016;  // one x1 frame
    eng.set_params(0.0, 0.0, 0.0, 0.5, dt);
    bool ran = eng.upload(ses::exact_from_product(lat).c);
    for (int k = 0; k < frames; ++k) {
        ran = ran && eng.chebyshev_step(dt);
    }
    const bool finite = bloch_finite(eng.bloch());
    double worst = 0.0;
    for (int i = 0; i < ses::kExactSites; ++i) {
        const float* b = eng.bloch() + 3 * i;
        const double x = b[0], y = b[1], z = b[2];
        worst = std::max(worst,
                         std::abs(std::sqrt(x * x + y * y + z * z) - 1.0));
    }
    ran = ran && eng.download_state();
    double norm = 0.0;
    for (std::size_t m = 0; m < 2 * eng.dim(); ++m) {
        norm += static_cast<double>(eng.state()[m]) * eng.state()[m];
    }
    eng.destroy();
    const bool pass = ran && finite && worst < 2e-6;
    std::printf("spin chebyshev %d frames (ferro eigenstate): ran %d, finite "
                "%d, max ||<sigma>| - 1| = %.3e (register norm^2 - 1 = %.3e)  "
                "[%s]\n",
                frames, ran, finite, worst, norm - 1.0, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU mean-field Born measurement vs CPU ses::spin_measure with the SAME axis
// and per-site uniform draws -- the collapse must land on the same eigenstates.
bool check_spin_mf_measure(ses_vk::DeviceContext& ctx) {
    const int nx = 4, ny = 4;
    const int ns = nx * ny;
    const double n0 = 0.36, n1 = -0.48, n2 = 0.8;  // unit axis
    ses::SpinLattice lat;
    lat.nx = nx;
    lat.ny = ny;
    lat.s.resize(static_cast<std::size_t>(ns));
    float u[ns];
    for (int i = 0; i < ns; ++i) {
        const double a = 0.3 + 0.17 * i;
        lat.s[static_cast<std::size_t>(i)] = ses::spinor_from_bloch(
            0.7 * std::cos(a), 0.7 * std::sin(a), (i & 1) ? -0.71 : 0.71);
        u[i] = static_cast<float>(std::fmod(0.13 + 0.31 * i, 1.0));
    }

    ses::SpinLattice cpu = lat;
    for (int i = 0; i < ns; ++i) {
        ses::spin_measure(cpu.s[static_cast<std::size_t>(i)], n0, n1, n2,
                          static_cast<double>(u[i]));
    }
    double cb[3 * ns];
    for (int i = 0; i < ns; ++i) {
        const ses::Vec3d p =
            ses::bloch_vector(cpu.s[static_cast<std::size_t>(i)]);
        cb[3 * i] = p.x;
        cb[3 * i + 1] = p.y;
        cb[3 * i + 2] = p.z;
    }

    ses_vk::SpinMeanFieldEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin mf measure: init FAIL\n");
        return false;
    }
    eng.set_params(0.0, 0.0, 0.0, 0.0, 0.0, 0.05);
    std::vector<std::complex<double>> up(static_cast<std::size_t>(ns)),
        dn(static_cast<std::size_t>(ns));
    for (int i = 0; i < ns; ++i) {
        up[static_cast<std::size_t>(i)] = lat.s[static_cast<std::size_t>(i)].up;
        dn[static_cast<std::size_t>(i)] = lat.s[static_cast<std::size_t>(i)].dn;
    }
    eng.upload(up, dn);
    eng.measure(n0, n1, n2, u);
    const float* gb = eng.bloch();
    double max_err = 0.0;
    for (int i = 0; i < 3 * ns; ++i) {
        max_err = std::max(max_err, std::abs(gb[i] - cb[i]));
    }
    eng.destroy();
    const bool pass = max_err < 1e-5;
    std::printf("spin mf measure (raw Vulkan, %d sites): max |gpu - cpu| = "
                "%.3e  [%s]\n",
                ns, max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU exact projective measurement (rotate n->z, Born-sample a basis state,
// collapse, rotate back). Oracle uses idempotence: a B-hat eigenstate product
// (sites 0,5 anti-aligned, rest aligned) is |m0> in the B-hat basis, so
// measuring must return m0 and leave the state unchanged.
bool check_spin_measure_exact(ses_vk::DeviceContext& ctx) {
    const double n0 = 0.36, n1 = -0.48, n2 = 0.8;  // unit axis
    ses::SpinLattice lat;
    lat.nx = ses::kExactSide;
    lat.ny = ses::kExactSide;
    lat.s.resize(ses::kExactSites);
    for (int i = 0; i < ses::kExactSites; ++i) {
        const double s = (i == 0 || i == 5) ? -1.0 : 1.0;  // bits 0,5 -> down
        lat.s[static_cast<std::size_t>(i)] =
            ses::spinor_from_bloch(s * n0, s * n1, s * n2);
    }
    ses::SpinState16 st = ses::exact_from_product(lat);
    const std::uint32_t m_expect = (1u << 0) | (1u << 5);  // = 33

    ses_vk::SpinEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin measure exact: init FAIL\n");
        return false;
    }
    eng.set_params(0.0, 0.0, 0.0, 0.0, 0.05);
    eng.upload(st.c);
    const std::optional<std::uint32_t> m = eng.measure_exact(n0, n1, n2, 0.5);
    eng.download_state();
    const float* out = eng.state();
    // Collapse fixes only the amplitudes up to a global phase, so compare
    // magnitudes (phase-invariant): the eigenstate measurement is idempotent.
    double max_err = 0.0;
    for (std::size_t k = 0; k < eng.dim(); ++k) {
        const double mag = std::hypot(out[2 * k], out[2 * k + 1]);
        max_err = std::max(max_err, std::abs(mag - std::abs(st.c[k])));
    }
    // Top-of-CDF draw: 1 - 2^-26 is in [0, 1) in double and narrows to 1.0f
    // in float, exercising the shader clamp so it collapses onto 33, never 65535u.
    constexpr double kTopU = 1.0 - (1.0 / 67108864.0);  // 1 - 2^-26
    static_assert(kTopU < 1.0 && static_cast<float>(kTopU) == 1.0f);
    eng.upload(st.c);
    const std::optional<std::uint32_t> m_top =
        eng.measure_exact(n0, n1, n2, kTopU);
    eng.download_state();
    const float* out_top = eng.state();
    double max_err_top = 0.0;
    for (std::size_t k = 0; k < eng.dim(); ++k) {
        const double mag = std::hypot(out_top[2 * k], out_top[2 * k + 1]);
        max_err_top = std::max(max_err_top, std::abs(mag - std::abs(st.c[k])));
    }
    eng.destroy();
    const bool pass = m.has_value() && *m == m_expect && max_err < 1e-4 &&
                      m_top.has_value() && *m_top == m_expect &&
                      max_err_top < 1e-4;
    std::printf("spin measure exact (raw Vulkan, 2^16): m=%u top=%u (want %u), "
                "idempotent |amp| err = %.3e / %.3e  [%s]\n",
                m.value_or(0xffffffffu), m_top.value_or(0xffffffffu), m_expect,
                max_err, max_err_top, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU sparse H*psi (spin_hamiltonian.comp) vs CPU ses::hamiltonian_apply --
// the matvec at the heart of the Chebyshev propagator.
bool check_spin_hamiltonian(ses_vk::DeviceContext& ctx) {
    struct alignas(16) HParams {
        float bx, by, bz, j;
        std::uint32_t nb, n, n_sites, pad1;
    };
    const std::size_t dim = ses::kExactDim;
    const double bx = 0.2, by = -0.1, bz = 0.3, jj = 0.4;
    ses::SpinState16 in;
    in.c = test_state(dim);
    ses::SpinState16 cpu;
    ses::hamiltonian_apply(cpu, in, bx, by, bz, jj);

    const int nb = static_cast<int>(ses::exact_bonds.size());
    std::vector<std::uint32_t> bflat(static_cast<std::size_t>(2 * nb));
    for (int k = 0; k < nb; ++k) {
        const std::size_t sk = static_cast<std::size_t>(k);
        bflat[static_cast<std::size_t>(2 * k)] =
            static_cast<std::uint32_t>(ses::exact_bonds[sk][0]);
        bflat[static_cast<std::size_t>(2 * k + 1)] =
            static_cast<std::uint32_t>(ses::exact_bonds[sk][1]);
    }
    const std::vector<float> fin = to_rg32f(in.c);
    HParams hp{};
    hp.bx = static_cast<float>(bx);
    hp.by = static_cast<float>(by);
    hp.bz = static_cast<float>(bz);
    hp.j = static_cast<float>(jj);
    hp.nb = static_cast<std::uint32_t>(nb);
    hp.n = static_cast<std::uint32_t>(dim);
    hp.n_sites = static_cast<std::uint32_t>(ses::kExactSites);

    const VkDeviceSize bytes = dim * 2 * sizeof(float);
    ses_vk::Kernel hk;
    ses_vk::Buffer inbuf{}, outbuf{}, staging{}, bondbuf{}, ubo{};
    Scope s(ctx);
    s.kernels = {&hk};
    s.buffers = {&inbuf, &outbuf, &staging, &bondbuf, &ubo};
    if (!hk.create(ctx, k_spin_hamiltonian_spv, k_spin_hamiltonian_spv_size,
                   {{0, kStorage}, {1, kStorage}, {2, kStorage},
                    {3, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &inbuf) ||
        !ctx.create_device_buffer(bytes, &outbuf) ||
        !ctx.create_host_buffer(bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging) ||
        !ctx.create_host_buffer(bflat.size() * sizeof(std::uint32_t),
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &bondbuf) ||
        !ctx.create_host_buffer(sizeof(HParams),
                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo)) {
        return false;
    }
    std::memcpy(staging.mapped, fin.data(), bytes);
    flush(ctx, staging);
    std::memcpy(bondbuf.mapped, bflat.data(),
                bflat.size() * sizeof(std::uint32_t));
    flush(ctx, bondbuf);
    std::memcpy(ubo.mapped, &hp, sizeof(hp));
    flush(ctx, ubo);
    if (!s.arena.create(ctx, 1, 3, 1)) {
        return false;
    }
    VkDescriptorSet set = s.arena.allocate(ctx, hk.set_layout());
    if (set == VK_NULL_HANDLE) {
        return false;
    }
    s.arena.write_buffer(ctx, set, 0, kStorage, inbuf.buf);
    s.arena.write_buffer(ctx, set, 1, kStorage, outbuf.buf);
    s.arena.write_buffer(ctx, set, 2, kStorage, bondbuf.buf);
    s.arena.write_buffer(ctx, set, 3, kUniform, ubo.buf, sizeof(HParams));

    if (!s.shot.begin(ctx)) {
        return false;
    }
    record_uploads(s.shot.cb(), staging, {{&inbuf, 0, bytes}});
    hk.bind(s.shot.cb(), set);
    dispatch_1d(s.shot.cb(), dim);
    record_readback(s.shot.cb(), outbuf, staging, bytes);
    if (!s.shot.submit_and_wait(ctx)) {
        return false;
    }
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const double max_err = compare_interleaved(out, cpu.c).max_err;
    const bool pass = max_err < 1e-5;
    std::printf("spin hamiltonian H*psi (raw Vulkan, 2^16): max |gpu - cpu| = "
                "%.3e  [%s]\n",
                max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU Chebyshev exp(-iH*dt) (SpinEngine::chebyshev_step) vs CPU chebyshev_evolve
// on an entangled state -- the full recurrence + coefficient orchestration.
bool check_spin_chebyshev(ses_vk::DeviceContext& ctx) {
    const double bx = 0.1, by = -0.05, bz = 0.2, jj = 0.5;
    ses::SpinState16 st = ses::exact_from_product(neel_lattice());
    for (int k = 0; k < 6; ++k) {
        ses::exact_step(st, bx, by, bz, jj, 0.05);  // entangle
    }

    ses_vk::SpinEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin chebyshev: init FAIL\n");
        return false;
    }

    double worst_err = 0.0;
    double worst_inv = 0.0;
    double worst_norm_err = 0.0;
    for (const double dt : {0.2, 0.8}) {
        ses::SpinState16 ref = st;
        ses::chebyshev_evolve(ref, bx, by, bz, jj, dt);
        eng.set_params(bx, by, bz, jj, dt);
        eng.upload(st.c);
        eng.chebyshev_step(dt);
        eng.download_state();
        const float* out = eng.state();
        worst_err = std::max(worst_err, compare_interleaved(out, ref.c).max_err);
        double norm = 0.0;
        for (std::size_t m = 0; m < eng.dim(); ++m) {
            norm += static_cast<double>(out[2 * m]) * out[2 * m] +
                    static_cast<double>(out[2 * m + 1]) * out[2 * m + 1];
        }
        worst_norm_err = std::max(worst_norm_err, std::abs(norm - 1.0));
        eng.chebyshev_step(-dt);
        eng.download_state();
        worst_inv =
            std::max(worst_inv, compare_interleaved(eng.state(), st.c).max_err);
    }
    eng.destroy();
    const bool pass =
        worst_err < 2e-3 && worst_norm_err < 1e-3 && worst_inv < 2e-3;
    std::printf("spin chebyshev exp(-iHt) (raw Vulkan, 2^16, dt=0.2,0.8): max "
                "|gpu - cpu| = %.3e, inv = %.3e, |norm - 1| = %.3e  [%s]\n",
                worst_err, worst_inv, worst_norm_err, pass ? "PASS" : "FAIL");
    return pass;
}

// 3-D forward FFT of an 8x8x8 cube: the line FFT once per axis, three
// dispatches aliasing ONE buffer with compute-to-compute barriers between
// axes -- the multi-axis orchestration at the heart of the engine's Strang
// step.
bool check_fft3(ses_vk::DeviceContext& ctx) {
    const int nx = 8;
    const int ny = 8;
    const int nz = 8;
    const ses::Grid1D ax{-4.0, 4.0, 8};
    const ses::Grid3D g{ax, ax, ax};
    ses::Field3D original{g};
    for (int i = 0; i < original.size(); ++i) {
        const double x = static_cast<double>(i);
        original.data()[static_cast<std::size_t>(i)] =
            std::complex<double>{std::sin(0.61 * x) + 0.15,
                                 std::cos(1.27 * x) - 0.2};
    }
    ses::Field3D cpu = original;
    ses::fft(cpu);  // 3-D forward, x/y/z line FFTs (same convention)

    const std::vector<float> in = to_rg32f(original.data());
    const VkDeviceSize bytes = in.size() * sizeof(float);

    struct alignas(16) AxisParams {
        std::int32_t mod_a, mul_b, mul_c, stride, n_lines, p0, p1, p2;
    };
    // {mod_a, mul_b, mul_c, stride, n_lines} per axis: the fft_line*.comp
    // line addressing, base = (l % mod_a)*mul_b + (l / mod_a)*mul_c with
    // element step = stride.
    const AxisParams axp[3] = {
        {ny * nz, nx, 0, 1, ny * nz, 0, 0, 0},       // x-lines (contiguous)
        {nx, 1, nx * ny, nx, nx * nz, 0, 0, 0},      // y-lines
        {nx * ny, 1, 0, nx * ny, nx * ny, 0, 0, 0},  // z-lines
    };

    ses_vk::Kernel k;
    ses_vk::Buffer data{}, staging{}, ubo0{}, ubo1{}, ubo2{};
    ses_vk::Buffer* ubos[3] = {&ubo0, &ubo1, &ubo2};
    Scope s(ctx);
    s.kernels = {&k};
    s.buffers = {&data, &staging, &ubo0, &ubo1, &ubo2};

    if (!k.create(ctx, k_fft_line8_spv, k_fft_line8_spv_size,
                  {{0, kStorage}, {1, kUniform}})) {
        return false;
    }
    if (!ctx.create_device_buffer(bytes, &data) ||
        !ctx.create_host_buffer(bytes,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                &staging)) {
        return false;
    }
    for (int a = 0; a < 3; ++a) {
        if (!ctx.create_host_buffer(sizeof(AxisParams),
                                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                    ubos[a])) {
            return false;
        }
        std::memcpy(ubos[a]->mapped, &axp[a], sizeof(AxisParams));
        flush(ctx, *ubos[a]);
    }
    std::memcpy(staging.mapped, in.data(), bytes);
    flush(ctx, staging);

    if (!s.arena.create(ctx, 3, 3, 3)) return false;
    VkDescriptorSet sets[3] = {};
    for (int a = 0; a < 3; ++a) {
        sets[a] = s.arena.allocate(ctx, k.set_layout());
        if (sets[a] == VK_NULL_HANDLE) return false;
        s.arena.write_buffer(ctx, sets[a], 0, kStorage, data.buf);
        s.arena.write_buffer(ctx, sets[a], 1, kUniform, ubos[a]->buf,
                             sizeof(AxisParams));
    }

    if (!s.shot.begin(ctx)) return false;
    record_uploads(s.shot.cb(), staging, {{&data, 0, bytes}});
    for (int a = 0; a < 3; ++a) {
        if (a > 0) {
            ses_vk::barrier_compute_to_compute(s.shot.cb());
        }
        k.bind(s.shot.cb(), sets[a]);
        vkCmdDispatch(s.shot.cb(), static_cast<std::uint32_t>(axp[a].n_lines),
                      1, 1);
    }
    record_readback(s.shot.cb(), data, staging, bytes);
    if (!s.shot.submit_and_wait(ctx)) return false;
    invalidate(ctx, staging);

    const float* out = static_cast<const float*>(staging.mapped);
    const ErrStats cmp = compare_interleaved(out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol(1e-3, 1e-5);
    const bool pass = max_err < tol;
    std::printf(
        "fft3 8x8x8 (raw Vulkan): max |gpu - cpu| = %.3e (tol %.3e)  [%s]\n",
        max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// 8^3 blob set = the engine registry itself (single source: engine_blobs.ixx).
ses_vk::EngineKernels engine_blobs_8() { return ses_vk::engine_blobs(8); }

// One production Strang-step check through ses_vk::Engine, 20 steps vs
// SplitOperator3D::step (CPU double oracle), covering BOTH FFT paths:
// native VkFFT (when planned) then the hand-rolled line FFT. Shared by the
// cubic, planar, and effective-mass engine checks.
bool check_engine_step_modes(ses_vk::DeviceContext& ctx, const ses::Grid3D& g,
                             const std::vector<double>& v,
                             const ses::Field3D& psi0, double dt, double mass,
                             const ses_vk::EngineKernels& blobs,
                             const char* label) {
    const ses::SplitOperator3D cpu_prop{g, v, dt, mass};
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, blobs, v, dt, psi0.data(), mass)) {
        std::printf("%s: engine init FAIL\n", label);
        return false;
    }
    ses::Field3D cpu = psi0;
    cpu_prop.step(cpu, 20);
    bool all_pass = true;
    for (int mode = 0; mode < 2; ++mode) {
        const bool want_vkfft = (mode == 0);
        engine.set_use_vkfft(want_vkfft);
        if (want_vkfft && !engine.vkfft_active()) {
            continue;  // plan unavailable: the hand-rolled pass covers it
        }
        engine.upload_state(psi0.data());
        engine.step(20);
        std::vector<float> gpu_out;
        if (!engine.readback(gpu_out)) {
            std::printf("%s: readback FAIL\n", label);
            return false;
        }
        const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
        const double tol = cmp.tol();
        const bool pass = cmp.max_err < tol;
        std::printf("%s (%s): max |gpu - cpu| = %.3e (tol %.3e)  [%s]\n", label,
                    engine.vkfft_active() ? "raw Vulkan, native VkFFT"
                                          : "raw Vulkan, line FFT",
                    cmp.max_err, tol, pass ? "PASS" : "FAIL");
        all_pass = all_pass && pass;
    }
    return all_pass;
}

// The 2D scenes' parabolic bowl on a planar grid.
std::vector<double> planar_bowl_potential(const ses::Grid3D& g) {
    std::vector<double> v(static_cast<std::size_t>(g.size()));
    for (int j = 0; j < g.y.n; ++j) {
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i);
            const double y = g.y.coord(j);
            v[static_cast<std::size_t>(g.flat(i, j, 0))] =
                0.125 * (x * x + y * y);
        }
    }
    return v;
}

// GPU ses_vk::Lattice2DEngine vs CPU ses::PeierlsLattice2D (the oracle): the
// Strang-split exact-2x2 Peierls bond sweep must match on a parabolic dot,
// both B = 0 and B != 0 (Peierls link phases exercised). fp32.
bool check_lattice2d_step(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-10.0, 10.0, 64};
    const ses::Grid3D g{axis, axis, ses::Grid1D{0.0, 2.0, 1}};
    const double w0 = 0.5;
    std::vector<double> v(static_cast<std::size_t>(g.size()));
    for (int j = 0; j < g.y.n; ++j) {
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i);
            const double y = g.y.coord(j);
            v[static_cast<std::size_t>(g.flat(i, j, 0))] =
                0.5 * w0 * w0 * (x * x + y * y);
        }
    }
    const double dt = 0.01;
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.5, 0.0, 0.0}, ses::Vec3d{2.0, 2.0, 2.0},
        ses::Vec3d{0.0, 0.3, 0.0});

    ses_vk::Lattice2DEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("lattice2d step: engine init FAIL\n");
        return false;
    }
    bool all_pass = true;
    for (double b : {0.0, 0.6}) {
        ses::PeierlsLattice2D cpu_prop{g, v, dt};
        cpu_prop.set_uniform_field(b);
        ses::Field3D cpu = psi0;
        cpu_prop.step(cpu, 20);

        if (!eng.set_lattice(g, v, dt) || !eng.set_uniform_field(b) ||
            !eng.upload(psi0.data())) {
            std::printf("lattice2d step: upload FAIL\n");
            return false;
        }
        eng.step(20);
        if (!eng.download()) {
            std::printf("lattice2d step: download FAIL\n");
            return false;
        }
        const float* out = eng.state();

        const ErrStats cmp = compare_interleaved(out, cpu.data());
        const double max_err = cmp.max_err;
        const double tol = cmp.tol(3e-4, 5e-5);
        const bool pass = max_err < tol;
        std::printf(
            "lattice2d 20 steps (B=%.1f): max |gpu - cpu| = %.3e (tol %.3e)  "
            "[%s]\n",
            b, max_err, tol, pass ? "PASS" : "FAIL");
        all_pass = all_pass && pass;
    }
    return all_pass;
}

// GPU relax vs CPU PeierlsLattice2D::relax (imaginary time + renormalize): the
// cosh/sinh sweep + norm reduce->rescale must track the oracle on a parabolic
// dot in a field. fp32.
bool check_lattice2d_relax(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-10.0, 10.0, 64};
    const ses::Grid3D g{axis, axis, ses::Grid1D{0.0, 2.0, 1}};
    const double w0 = 0.5;
    std::vector<double> v(static_cast<std::size_t>(g.size()));
    for (int j = 0; j < g.y.n; ++j) {
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i);
            const double y = g.y.coord(j);
            v[static_cast<std::size_t>(g.flat(i, j, 0))] =
                0.5 * w0 * w0 * (x * x + y * y);
        }
    }
    const double dt = 0.01;
    const double b = 0.6;
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{3.0, 3.0, 3.0},
        ses::Vec3d{0.0, 0.0, 0.0});

    ses::PeierlsLattice2D cpu_prop{g, v, dt};
    cpu_prop.set_uniform_field(b);
    ses::Field3D cpu = psi0;
    cpu_prop.relax(cpu, 30);

    ses_vk::Lattice2DEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("lattice2d relax: engine init FAIL\n");
        return false;
    }
    if (!eng.set_lattice(g, v, dt) || !eng.set_uniform_field(b) ||
        !eng.upload(psi0.data())) {
        std::printf("lattice2d relax: upload FAIL\n");
        return false;
    }
    eng.relax(30);
    if (!eng.download()) {
        std::printf("lattice2d relax: download FAIL\n");
        return false;
    }
    const float* out = eng.state();

    const ErrStats cmp = compare_interleaved(out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol(1e-3, 2e-4);
    const bool pass = max_err < tol;
    std::printf(
        "lattice2d relax 30 (B=%.1f): max |gpu - cpu| = %.3e (tol %.3e)  [%s]\n",
        b, max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU set_solenoid + set_absorber vs CPU (PeierlsLattice2D::step + per-step mask
// multiply): the localized-flux string gauge and the boundary absorber must
// match the oracle. fp32.
bool check_lattice2d_absorb_solenoid(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-8.0, 8.0, 64};
    const ses::Grid3D g{axis, axis, ses::Grid1D{0.0, 2.0, 1}};
    const std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    const double dt = 0.02;
    const double phi = 1.5707963267948966;  // pi/2
    const std::vector<double> mask = ses::absorbing_mask(g, 3.0);
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{-3.0, 0.0, 0.0}, ses::Vec3d{1.5, 1.5, 1.5},
        ses::Vec3d{2.0, 0.0, 0.0});

    ses::PeierlsLattice2D cpu_prop{g, v, dt};
    cpu_prop.set_solenoid(phi, 0.0, 0.0);
    ses::Field3D cpu = psi0;
    for (int s = 0; s < 20; ++s) {
        cpu_prop.step(cpu, 1);
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                cpu(i, j, 0) *= mask[static_cast<std::size_t>(g.flat(i, j, 0))];
            }
        }
    }

    ses_vk::Lattice2DEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("lattice2d absorb+solenoid: engine init FAIL\n");
        return false;
    }
    if (!eng.set_lattice(g, v, dt) || !eng.set_solenoid(phi, 0.0, 0.0) ||
        !eng.set_absorber(mask) || !eng.upload(psi0.data())) {
        std::printf("lattice2d absorber: upload FAIL\n");
        return false;
    }
    eng.step(20);
    if (!eng.download()) {
        std::printf("lattice2d absorber: download FAIL\n");
        return false;
    }
    const float* out = eng.state();

    const ErrStats cmp = compare_interleaved(out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol(3e-4, 5e-5);
    const bool pass = max_err < tol;
    std::printf(
        "lattice2d 20 steps (solenoid pi/2 + absorber): max |gpu - cpu| = %.3e "
        "(tol %.3e)  [%s]\n",
        max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// The cubic 8x8x8 soft-Coulomb grid.
bool check_engine_step(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{1.2, 1.2, 1.2},
        ses::Vec3d{0.0, 0.5, 0.0});
    return check_engine_step_modes(ctx, g, v, psi0, 0.02, 1.0,
                                   engine_blobs_8(), "engine 20 steps");
}

// The Strang step on a PLANAR 512x512x1 grid (the 2D scenes' shape) vs
// SplitOperator3D (CPU double oracle): the engine must accept nz = 1 with the
// z axis held at DC, on BOTH FFT paths (native VkFFT plans 2D; the hand-rolled
// fallback enumerates per-axis lines and skips the length-1 z pass).
bool check_engine_planar(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-16.0, 16.0, 512};
    const ses::Grid3D g{axis, axis, ses::Grid1D{0.0, 2.0, 1}};
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{2.0, 0.0, 1.0}, ses::Vec3d{1.5, 1.5, 1.0},
        ses::Vec3d{0.5, 0.0, 0.0});
    ses_vk::EngineKernels blobs = engine_blobs_8();
    blobs.fft = k_fft_line512_spv;
    blobs.fft_size = k_fft_line512_spv_size;
    return check_engine_step_modes(ctx, g, planar_bowl_potential(g), psi0,
                                   0.02, 1.0, blobs,
                                   "engine 20 steps 512x512x1 planar");
}

// Effective-mass real-time step: corral's Cu(111) surface state runs at
// m* = 0.38, so the GPU kinetic scales k^2 by 1/m. Same 512x512x1 planar
// harness as check_engine_planar, mass != 1 in both the CPU oracle and engine.
bool check_engine_planar_mass(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-16.0, 16.0, 512};
    const ses::Grid3D g{axis, axis, ses::Grid1D{0.0, 2.0, 1}};
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{2.0, 0.0, 1.0}, ses::Vec3d{1.5, 1.5, 1.0},
        ses::Vec3d{0.5, 0.0, 0.0});
    ses_vk::EngineKernels blobs = engine_blobs_8();
    blobs.fft = k_fft_line512_spv;
    blobs.fft_size = k_fft_line512_spv_size;
    return check_engine_step_modes(ctx, g, planar_bowl_potential(g), psi0,
                                   0.02, 0.38, blobs,
                                   "engine 20 steps 512x512x1 planar m*=0.38");
}

// step_async: identical recorded content submitted WITHOUT waiting on the
// compute queue (the app overlaps it with rendering). Two chained batches
// with the display bridge exercise the internal wait + the volume ping-pong;
// the result must match the CPU oracle like the blocking step, and the
// display view must be live after the flip.
bool check_engine_step_async(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const ses::SplitOperator3D cpu_prop{g, v, dt};
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{1.0, 0.0, 0.0},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{0.0, 0.5, 0.0});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data())) {
        std::printf("engine step_async (raw Vulkan): engine init FAIL\n");
        return false;
    }
    if (!engine.write_psi_to_volume()) {  // creates the ping-pong volumes
        std::printf("engine step_async (raw Vulkan): volume FAIL\n");
        return false;
    }
    ses::Field3D cpu = psi0;
    cpu_prop.step(cpu, 20);
    engine.step_async(10, {.bridge = true});
    engine.step_async(10, {.bridge = true});  // waits + flips internally
    engine.wait_async();
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("engine step_async (raw Vulkan): readback FAIL\n");
        return false;
    }
    const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool view_ok = engine.volume_view() != VK_NULL_HANDLE;
    const bool pass = max_err < tol && view_ok;
    std::printf(
        "engine step_async 2x10 + ping-pong (raw Vulkan): max |gpu - cpu| = "
        "%.3e (tol %.3e), display view %s  [%s]\n",
        max_err, tol, view_ok ? "live" : "NULL", pass ? "PASS" : "FAIL");
    return pass;
}

// Real absorber, per-step: step(5, absorb) vs CPU {Strang step, elementwise
// mask multiply} x5 -- the damp interleaves with every step, so absorption
// cannot depend on batch length. fp32 step tolerance.
bool check_engine_absorber(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const ses::SplitOperator3D cpu_prop{g, v, dt};
    const std::vector<double> mask = ses::absorbing_mask(g, 2.0);
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{1.0, 0.0, 0.0},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{0.0, 0.5, 0.0});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data()) ||
        !engine.set_absorber(mask)) {
        std::printf("engine absorber per-step: init FAIL\n");
        return false;
    }
    engine.step(5, {.absorb = true});
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("engine absorber per-step: readback FAIL\n");
        return false;
    }
    ses::Field3D cpu = psi0;
    for (int s = 0; s < 5; ++s) {
        cpu_prop.step(cpu, 1);
        for (std::size_t i = 0; i < cpu.data().size(); ++i) {
            cpu.data()[i] = cpu.data()[i] * std::complex<double>{mask[i], 0.0};
        }
    }
    const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool pass = max_err < tol;
    std::printf(
        "engine absorber per-step (real mask): max |gpu - cpu| = %.3e "
        "(tol %.3e)  [%s]\n",
        max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU marching cubes vs the CPU oracle at 64^3 (512 cell blocks exercise the
// scan stitching, not just one workgroup). Both sides classify the SAME
// fp32-quantized density against the SAME float-rounded iso, so the triangle
// COUNT must match exactly; GPU emits block-major, CPU row-major, so both
// meshes are canonicalized by a grid-rounded triangle key before the
// per-vertex compare (position/normal tight, colour by cyclic hue distance).
bool check_engine_marching_cubes(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-8.0, 8.0, 64};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    // Two offset lobes with opposite momenta: a lumpy surface with real
    // phase structure for the color channel.
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{2.0, 0.0, 0.0},
                                                 ses::Vec3d{1.8, 1.8, 1.8},
                                                 ses::Vec3d{0.0, 0.6, 0.0});
    const ses::Field3D lobe2 = ses::gaussian_wavepacket(
        g, ses::Vec3d{-2.0, 1.0, -1.0}, ses::Vec3d{1.4, 1.4, 1.4},
        ses::Vec3d{0.4, 0.0, 0.0});
    for (std::size_t i = 0; i < psi0.data().size(); ++i) {
        psi0.data()[i] = psi0.data()[i] + 0.8 * lobe2.data()[i];
    }
    ses::normalize(psi0);
    // fp32-quantize psi so CPU and GPU classify the identical field.
    ses::Field3D psi{g};
    for (std::size_t i = 0; i < psi0.data().size(); ++i) {
        psi.data()[i] = std::complex<double>{
            static_cast<float>(psi0.data()[i].real()),
            static_cast<float>(psi0.data()[i].imag())};
    }
    std::vector<double> den(psi.data().size());
    double peak = 0.0;
    for (std::size_t i = 0; i < psi.data().size(); ++i) {
        den[i] = static_cast<float>(std::norm(psi.data()[i]));
        peak = std::max(peak, den[i]);
    }
    const double iso = static_cast<float>(0.25 * peak);
    // Knife-edge guard: no corner within fp32 noise of iso (a 1-ulp flip
    // would desync the exact-count assertion, not the physics).
    for (double d : den) {
        if (std::abs(d - iso) < 1e-9 * peak) {
            std::printf("engine marching cubes: knife-edge iso -- adjust the "
                        "test field  [FAIL]\n");
            return false;
        }
    }

    ses_vk::EngineKernels b = engine_blobs_8();
    b.fft = k_fft_line64_spv;
    b.fft_size = k_fft_line64_spv_size;
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, b, v, 0.02, psi.data())) {
        std::printf("engine marching cubes: engine init FAIL\n");
        return false;
    }
    constexpr int kMaxTris = 200000;
    if (!engine.mc_prepare(kMaxTris)) {
        std::printf("engine marching cubes: mc_prepare FAIL\n");
        engine.destroy();
        return false;
    }
    const int gpu_tris = engine.mc_extract(iso);
    std::vector<float> gpu_v;
    if (gpu_tris < 0 || !engine.mc_read_vertices(gpu_v, gpu_tris)) {
        std::printf("engine marching cubes: extract/readback FAIL\n");
        engine.destroy();
        return false;
    }
    engine.destroy();

    const ses::Mesh cpu_mesh = ses::marching_cubes(den, g, iso);
    const std::vector<ses::Rgb> cpu_col = ses::phase_colors(cpu_mesh, psi);
    const int cpu_tris = static_cast<int>(cpu_mesh.vertices.size() / 3);

    bool pass = (gpu_tris == cpu_tris);
    double max_pos = 0.0;
    double max_nrm = 0.0;
    double max_col = 0.0;
    if (pass && gpu_tris > 0) {
        // Canonical order: sort by a triangle key rounded to a 1e-3 grid
        // (positions agree to ~1e-6, so both sides round identically). The
        // key is 12 integers (centroid + all three vertices) compared
        // lexicographically via std::array -- a VALID strict-weak-ordering,
        // unlike an abs()<eps compare (that is std::sort UB and can pair
        // triangles differently across platforms/STLs).
        const auto q = [](double x) {
            return static_cast<long long>(std::llround(x * 1000.0));
        };
        struct Key {
            std::array<long long, 12> k;
            int idx;
        };
        const auto make_key = [&q](double x0, double y0, double z0, double x1,
                                   double y1, double z1, double x2, double y2,
                                   double z2, int idx) {
            return Key{{q((x0 + x1 + x2) / 3.0), q((y0 + y1 + y2) / 3.0),
                        q((z0 + z1 + z2) / 3.0), q(x0), q(y0), q(z0), q(x1),
                        q(y1), q(z1), q(x2), q(y2), q(z2)},
                       idx};
        };
        std::vector<Key> ck(static_cast<std::size_t>(cpu_tris));
        std::vector<Key> gk(static_cast<std::size_t>(gpu_tris));
        for (int t = 0; t < cpu_tris; ++t) {
            const ses::Vec3d& a = cpu_mesh.vertices[3 * t];
            const ses::Vec3d& b2 = cpu_mesh.vertices[3 * t + 1];
            const ses::Vec3d& c = cpu_mesh.vertices[3 * t + 2];
            ck[t] = make_key(a.x, a.y, a.z, b2.x, b2.y, b2.z, c.x, c.y, c.z, t);
            const float* tv = &gpu_v[static_cast<std::size_t>(t) * 27u];
            gk[t] = make_key(tv[0], tv[1], tv[2], tv[9], tv[10], tv[11], tv[18],
                             tv[19], tv[20], t);
        }
        const auto less = [](const Key& a, const Key& b) { return a.k < b.k; };
        std::sort(ck.begin(), ck.end(), less);
        std::sort(gk.begin(), gk.end(), less);
        // Compare the HUE ANGLE recovered from RGB, cyclically: the phase
        // wheel (S=V=1) is DISCONTINUOUS in RGB at its six seams, where the
        // fp32-GPU and fp64-CPU atan2 land in adjacent sextants and a raw
        // channel diff jumps to ~1.0 (a coordinate artifact). A seam flip is
        // ~0 hue distance, a real bug is large; both sides are pure wheel
        // outputs, so the hexagon inversion below is exact.
        const auto hue01 = [](double r, double g, double b) {
            const double mx = std::max({r, g, b});
            const double mn = std::min({r, g, b});
            const double d = mx - mn;
            if (d < 1e-6) return -1.0;  // gray: wheel never emits it
            double h;
            if (mx == r) {
                h = std::fmod((g - b) / d + 6.0, 6.0);
            } else if (mx == g) {
                h = (b - r) / d + 2.0;
            } else {
                h = (r - g) / d + 4.0;
            }
            return h / 6.0;  // [0, 1)
        };
        for (int t = 0; t < cpu_tris; ++t) {
            const int ci = ck[static_cast<std::size_t>(t)].idx;
            const float* tv =
                &gpu_v[static_cast<std::size_t>(gk[static_cast<std::size_t>(t)].idx) * 27u];
            for (int vtx = 0; vtx < 3; ++vtx) {
                const ses::Vec3d& p = cpu_mesh.vertices[3 * ci + vtx];
                const ses::Vec3d& n = cpu_mesh.normals[3 * ci + vtx];
                const ses::Rgb& col = cpu_col[static_cast<std::size_t>(3 * ci + vtx)];
                const float* gv = tv + vtx * 9;
                max_pos = std::max({max_pos, std::abs(gv[0] - p.x),
                                    std::abs(gv[1] - p.y),
                                    std::abs(gv[2] - p.z)});
                max_nrm = std::max({max_nrm, std::abs(gv[3] - n.x),
                                    std::abs(gv[4] - n.y),
                                    std::abs(gv[5] - n.z)});
                const double hg = hue01(gv[6], gv[7], gv[8]);
                const double hc = hue01(col.r, col.g, col.b);
                if (hg < 0.0 || hc < 0.0) {
                    continue;  // degenerate gray (unreachable on the wheel)
                }
                double dh = std::abs(hg - hc);
                dh = std::min(dh, 1.0 - dh);  // cyclic
                max_col = std::max(max_col, dh);
            }
        }
        // max_col is now a cyclic hue distance in [0, 0.5]; 2e-2 = 7.2 deg,
        // far above fp32 seam jitter, far below any real colour bug.
        pass = max_pos < 1e-3 && max_nrm < 2e-2 && max_col < 2e-2;
    }
    std::printf(
        "engine marching cubes (raw Vulkan): tris %d vs cpu %d, max |dpos| = "
        "%.3e, |dnrm| = %.3e, cyclic dhue = %.3e  [%s]\n",
        gpu_tris, cpu_tris, max_pos, max_nrm, max_col, pass ? "PASS" : "FAIL");
    return pass;
}

#ifdef SES_HAVE_VKFFT
// Informational A/B: wall time of step(30) at 64^3, hand-rolled vs native
// VkFFT (every submission fence-waits, so wall time is honest throughput).
// No assert -- numeric parity is check_engine_step's.
bool check_native_vkfft_perf(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-8.0, 8.0, 64};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{2.0, 0.0, 0.0},
                                                 ses::Vec3d{1.5, 1.5, 1.5},
                                                 ses::Vec3d{0.0, 0.3, 0.0});
    ses_vk::EngineKernels b = engine_blobs_8();
    b.fft = k_fft_line64_spv;
    b.fft_size = k_fft_line64_spv_size;
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, b, v, 0.02, psi0.data())) {
        std::printf("native vkfft perf: engine init FAIL\n");
        return false;
    }
    if (!engine.vkfft_active()) {
        std::printf("native vkfft perf: plan unavailable -- skipped\n");
        return true;
    }
    auto time_steps = [&engine, &psi0](bool vkfft) {
        engine.set_use_vkfft(vkfft);
        engine.upload_state(psi0.data());
        engine.step(5);  // warm-up (pipelines, driver JIT)
        const auto beg = std::chrono::steady_clock::now();
        engine.step(30);
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - beg).count() /
               30.0;
    };
    const double ms_line = time_steps(false);
    const double ms_vkfft = time_steps(true);
    std::printf(
        "native vkfft perf 64^3: line FFT %.2f ms/step, VkFFT %.2f ms/step "
        "(x%.2f)  [INFO]\n",
        ms_line, ms_vkfft, ms_vkfft > 0.0 ? ms_line / ms_vkfft : 0.0);
    return true;
}
#endif  // SES_HAVE_VKFFT

// Imaginary-time relaxation through ses_vk::Engine, 50 steps on an 8x8x8
// harmonic grid vs ImaginaryTimePropagator3D::relax (per-step renormalize:
// reduce -> host -> scale).
bool check_engine_relax(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    const double dtau = 0.05;
    const ses::ImaginaryTimePropagator3D cpu_relaxer{g, v, dtau};
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, psi0.data())) {
        std::printf("relax 50 steps (raw Vulkan): engine init FAIL\n");
        return false;
    }
    if (!engine.set_relax_tables(cpu_relaxer.half_potential_weight(),
                                 cpu_relaxer.kinetic_weight(), dtau,
                                 g.cell_volume())) {
        std::printf("relax 50 steps (raw Vulkan): set_relax_tables FAIL\n");
        return false;
    }
    const ses_vk::Engine::RelaxStats stats = engine.relax_step(50);
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("relax 50 steps (raw Vulkan): readback FAIL\n");
        return false;
    }

    ses::Field3D cpu = psi0;
    cpu_relaxer.relax(cpu, 50);

    const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool pass = max_err < tol;
    std::printf(
        "relax 50 steps (raw Vulkan): max |gpu - cpu| = %.3e (tol %.3e), "
        "E~%.3f  [%s]\n",
        max_err, tol, stats.energy, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU D2h mirror-sector / single-axis parity projection, on-device state
// capture + reuse, and batched relax_step(n, &gain) parity against 1-step calls.
bool check_engine_mirror_project(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    ses::Field3D psi0{g};
    for (int i = 0; i < psi0.size(); ++i) {
        const double x = static_cast<double>(i);
        psi0.data()[static_cast<std::size_t>(i)] =
            std::complex<double>{std::sin(0.73 * x + 0.31) + 0.19,
                                 std::cos(1.13 * x - 0.47) - 0.11};
    }

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, psi0.data()) ||
        !engine.mirror_project_ready()) {
        std::printf("engine mirror project: init FAIL\n");
        return false;
    }

    double worst_proj = 0.0;
    for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
            for (int sz : {-1, 1}) {
                if (!engine.upload_state(psi0.data()) ||
                    !engine.project_mirror(sx, sy, sz)) {
                    return false;
                }
                std::vector<float> gpu_out;
                if (!engine.readback(gpu_out)) {
                    return false;
                }
                ses::Field3D cpu = psi0;
                ses::project_mirror_sector(cpu,
                                           ses::MirrorSector{sx, sy, sz, 0.0});
                worst_proj = std::max(
                    worst_proj,
                    compare_interleaved(gpu_out, cpu.data()).max_err);
            }
        }
    }
    for (int ax = 0; ax < 3; ++ax) {
        for (int sign : {-1, 1}) {
            const int sx = (ax == 0) ? sign : 0;
            const int sy = (ax == 1) ? sign : 0;
            const int sz = (ax == 2) ? sign : 0;
            if (!engine.upload_state(psi0.data()) ||
                !engine.project_mirror(sx, sy, sz)) {
                return false;
            }
            std::vector<float> gpu_out;
            if (!engine.readback(gpu_out)) {
                return false;
            }
            ses::Field3D cpu = psi0;
            ses::project_mirror_parity(cpu, ax, sign);
            worst_proj = std::max(
                worst_proj, compare_interleaved(gpu_out, cpu.data()).max_err);
        }
    }

    // On-device state capture + in-place handle reuse.
    if (!engine.upload_state(psi0.data())) {
        return false;
    }
    const int h1 = engine.capture_psi_to_state();
    if (h1 < 0) {
        return false;
    }
    ses::Field3D psi_alt = psi0;
    ses::project_mirror_sector(psi_alt, ses::MirrorSector{1, -1, 1, 0.0});
    if (!engine.upload_state(psi_alt.data())) {
        return false;
    }
    const int h2 = engine.capture_psi_to_state(h1);
    engine.copy_into_psi(h2);
    std::vector<float> cap_out;
    if (h2 != h1 || !engine.readback(cap_out)) {
        return false;
    }
    ses::normalize(psi_alt);
    const double cap_err = compare_interleaved(cap_out, psi_alt.data()).max_err;
    engine.release_state(h2);

    // Batched relax_step(5, &gain) vs 5 x relax_step(1, &gain).
    const double dtau = 0.02;
    const ses::ImaginaryTimePropagator3D cpu_relaxer{g, v, dtau};
    if (!engine.set_relax_tables(cpu_relaxer.half_potential_weight(),
                                 cpu_relaxer.kinetic_weight(), dtau,
                                 g.cell_volume())) {
        return false;
    }
    if (!engine.upload_state(psi0.data())) {
        return false;
    }
    double single_gain = 0.0;
    ses_vk::Engine::RelaxStats single_st{};
    for (int s = 0; s < 5; ++s) {
        double g1 = 0.0;
        single_st = engine.relax_step(1, &g1);
        single_gain += g1;
    }
    std::vector<float> single_out;
    if (!engine.readback(single_out)) {
        return false;
    }
    if (!engine.upload_state(psi0.data())) {
        return false;
    }
    double batch_gain = 0.0;
    const ses_vk::Engine::RelaxStats batch_st =
        engine.relax_step(5, &batch_gain);
    std::vector<float> batch_out;
    if (!engine.readback(batch_out)) {
        return false;
    }
    double batch_diff = 0.0;
    for (std::size_t i = 0; i < single_out.size(); ++i) {
        batch_diff = std::max(
            batch_diff,
            static_cast<double>(std::abs(single_out[i] - batch_out[i])));
    }
    // 3-arg 1D-separable set_relax_tables(half_w, dtau, dV) parity against 4-arg.
    const std::vector<double> half_only =
        ses::half_potential_relax_weight(v, dtau);
    if (!engine.set_relax_tables(half_only, dtau, g.cell_volume()) ||
        !engine.upload_state(psi0.data())) {
        return false;
    }
    double sep_gain = 0.0;
    const ses_vk::Engine::RelaxStats sep_st = engine.relax_step(5, &sep_gain);
    std::vector<float> sep_out;
    if (!engine.readback(sep_out)) {
        return false;
    }
    for (std::size_t i = 0; i < single_out.size(); ++i) {
        batch_diff = std::max(
            batch_diff,
            static_cast<double>(std::abs(single_out[i] - sep_out[i])));
    }
    const double gain_diff = std::max(std::abs(single_gain - batch_gain),
                                      std::abs(single_gain - sep_gain));
    const double e_diff = std::max(std::abs(single_st.energy - batch_st.energy),
                                   std::abs(single_st.energy - sep_st.energy));
    const bool pass = worst_proj < 1e-6 && cap_err < 1e-6 &&
                      batch_diff == 0.0 && gain_diff < 1e-14 && e_diff < 1e-14;
    std::printf("engine mirror/capture/batch-relax (raw Vulkan): proj=%.3e "
                "cap=%.3e batch_diff=%.3e gain_diff=%.3e  [%s]\n",
                worst_proj, cap_err, batch_diff, gain_diff,
                pass ? "PASS" : "FAIL");
    return pass;
}

// The post-collapse flush sequence the director hook uses: collapse
// (synthesize_into_psi of a sampled radial eigenstate) -> fixed ITP burst
// (transient tables, 6 steps at the production dtau 0.05) -> table release ->
// async real-time resume. Exercises the transient-table descriptor re-point
// interleaved with synthesis and step_async against the CPU double doing the
// identical sequence (tests/eigenstate_flush_test.cpp pins the physics; this
// pins the GPU path).
bool check_engine_collapse_flush(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::regularized_coulomb_potential(g, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const double dtau = 0.05;
    const ses::SplitOperator3D cpu_prop{g, v, dt};
    const ses::ImaginaryTimePropagator3D cpu_relaxer{g, v, dtau};
    ses::Field3D seed = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, dt, seed.data())) {
        std::printf("collapse flush (raw Vulkan): engine init FAIL\n");
        return false;
    }
    if (!engine.write_psi_to_volume()) {  // ping-pong volumes for the resume
        std::printf("collapse flush (raw Vulkan): volume FAIL\n");
        return false;
    }

    // Collapse target: the sampled 2s (cusp-heavy AND excited -- the hook's
    // worst case). Bare -1/r radial solve, the app's exact construction.
    const ses::RadialGrid rg{8.0, 1599};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = -1.0 / rg.r(i);
    }
    const ses::RadialState st =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 0), 1);

    if (!engine.synthesize_into_psi(st.u, 0, 0, rg.h(), rg.rmax, rg.n)) {
        std::printf("collapse flush (raw Vulkan): synthesize FAIL\n");
        return false;
    }
    if (!engine.set_relax_tables(cpu_relaxer.half_potential_weight(),
                                 cpu_relaxer.kinetic_weight(), dtau,
                                 g.cell_volume())) {
        std::printf("collapse flush (raw Vulkan): set_relax_tables FAIL\n");
        return false;
    }
    engine.relax_step(6);
    engine.release_relax_tables();
    engine.step_async(3, {.bridge = true});
    engine.wait_async();
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("collapse flush (raw Vulkan): readback FAIL\n");
        return false;
    }

    ses::Field3D cpu = ses::synthesize_orbital(g, rg, st.u, 0, 0);
    cpu_relaxer.relax(cpu, 6);
    cpu_prop.step(cpu, 3);

    const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool pass = max_err < tol;
    std::printf(
        "collapse flush 2s + 6 ITP + 3 async steps (raw Vulkan): max "
        "|gpu - cpu| = %.3e (tol %.3e)  [%s]\n",
        max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// Deflated imaginary-time relax vs ImaginaryTimePropagator3D::relax_deflated
// -- Gram-Schmidt projecting the ground state out each step so the flow
// climbs to the first excited level. Exercises create_state_buffer, the
// inner-product reduction, the axpy projection, and copy_into_psi.
bool check_engine_deflation(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    const double dtau = 0.05;
    const ses::ImaginaryTimePropagator3D cpu_relaxer{g, v, dtau};

    // CPU ground state (the deflation target) + a mixed-parity guess.
    ses::Field3D ground = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.2, 1.2, 1.2}, ses::Vec3d{});
    cpu_relaxer.relax(ground, 600);
    ses::Field3D guess = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.5, 0.0}, ses::Vec3d{1.2, 1.2, 1.2}, ses::Vec3d{});

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, guess.data())) {
        std::printf("deflation (raw Vulkan): engine init FAIL\n");
        return false;
    }
    if (!engine.set_relax_tables(cpu_relaxer.half_potential_weight(),
                                 cpu_relaxer.kinetic_weight(), dtau,
                                 g.cell_volume())) {
        std::printf("deflation (raw Vulkan): set_relax_tables FAIL\n");
        return false;
    }
    const int ground_h = engine.create_state_buffer(ground.data());
    if (ground_h < 0) {
        std::printf("deflation (raw Vulkan): create_state_buffer FAIL\n");
        return false;
    }

    // Inner-product kernel: <ground|guess> vs the CPU double reference.
    const std::complex<double> cpu_ip = ses::inner_product(ground, guess);
    const std::complex<double> gpu_ip = engine.inner_with_psi(ground_h);
    const double ip_err = std::max(std::abs(gpu_ip.real() - cpu_ip.real()),
                                   std::abs(gpu_ip.imag() - cpu_ip.imag()));
    const bool ip_ok = ip_err < 1e-6;
    std::printf("  inner-product <phi|psi> (raw Vulkan): max err %.3e  [%s]\n",
                ip_err, ip_ok ? "PASS" : "FAIL");

    // Deflated relax: 50 GPU steps vs 50 CPU steps (numeric parity).
    engine.relax_deflated_step({ground_h}, 50);
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("deflation (raw Vulkan): relax readback FAIL\n");
        return false;
    }
    ses::Field3D cpu = guess;
    cpu_relaxer.relax_deflated(cpu, {&ground}, 50);
    const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool relax_ok = max_err < tol;
    std::printf(
        "  deflated relax 50 steps (raw Vulkan): max |gpu - cpu| = %.3e "
        "(tol %.3e)  [%s]\n",
        max_err, tol, relax_ok ? "PASS" : "FAIL");

    // Excited energy estimator (reported; 8^3 too coarse to assert 5w/2).
    const ses_vk::Engine::RelaxStats stats =
        engine.relax_deflated_step({ground_h}, 550);
    std::printf(
        "  deflated energy estimator (raw Vulkan): E = %.4f (5w/2 = 2.5, "
        "coarse grid)\n",
        stats.energy);

    // copy_into_psi (quantum-jump collapse): bitwise copy of the state.
    engine.copy_into_psi(ground_h);
    std::vector<float> copied;
    if (!engine.readback(copied)) {
        std::printf("deflation (raw Vulkan): copy readback FAIL\n");
        return false;
    }
    const std::vector<float> ground_staged = to_rg32f(ground.data());
    double copy_err = 0.0;
    for (std::size_t i = 0; i < copied.size(); ++i) {
        copy_err = std::max(
            copy_err, static_cast<double>(std::abs(copied[i] - ground_staged[i])));
    }
    const bool copy_ok = copy_err == 0.0;
    std::printf("  copy_into_psi (raw Vulkan): max err %.3e  [%s]\n", copy_err,
                copy_ok ? "PASS" : "FAIL");

    const bool pass = ip_ok && relax_ok && copy_ok;
    std::printf("deflation (raw Vulkan): [%s]\n", pass ? "PASS" : "FAIL");
    return pass;
}

// The driven Strang step (dipole half-kicks around the static tables) vs
// ses.drive driven_step, with an adversarial drive: skew (non-unit)
// polarization axis, nonzero omega, nonzero start time, so every kick
// uniform (axis/box_min/cell_h/theta) is exercised, per-kick through the
// dynamic-offset UBO slots.
bool check_engine_driven(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const ses::SplitOperator3D cpu_prop{g, v, dt};
    const ses::DipoleDrive drive{ses::Vec3d{0.3, -0.2, 1.0}, 0.5, 0.6};
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{1.0, 0.0, 0.0},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{0.0, 0.5, 0.0});

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data())) {
        std::printf("driven 20 steps (raw Vulkan): engine init FAIL\n");
        return false;
    }
    engine.driven_step(drive, 1.3, dt, 20);
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("driven 20 steps (raw Vulkan): readback FAIL\n");
        return false;
    }

    ses::Field3D cpu = psi0;
    ses::driven_step(cpu, cpu_prop, drive, 1.3, 20);

    const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool pass = max_err < tol;
    std::printf(
        "driven 20 steps (raw Vulkan): max |gpu - cpu| = %.3e (tol %.3e)  "
        "[%s]\n",
        max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// Magnetic minimal coupling: the exact three-shear rotate_z vs core
// ses::rotate_z, and the full magnetic Strang step (paramagnetic rotation +
// diamagnetic potential) vs MagneticPropagator3D for a field along z and x.
bool check_engine_magnetic(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const double b = 0.5;
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.5}, ses::Vec3d{1.4, 1.4, 1.4},
        ses::Vec3d{0.0, 0.4, 0.0});

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data())) {
        std::printf("magnetic (raw Vulkan): engine init FAIL\n");
        return false;
    }

    engine.rotate_z_shear(0.6);
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("magnetic (raw Vulkan): rotate readback FAIL\n");
        return false;
    }
    ses::Field3D cpu = psi0;
    ses::rotate_z(cpu, 0.6);
    const ErrStats rot = compare_interleaved(gpu_out, cpu.data());
    const double rot_err = rot.max_err;
    const double rot_tol = rot.tol(1e-3, 1e-4);
    const bool rot_ok = rot_err < rot_tol;
    std::printf(
        "  rotate_z (three-shear, raw Vulkan): max |gpu - cpu| = %.3e "
        "(tol %.3e)  [%s]\n",
        rot_err, rot_tol, rot_ok ? "PASS" : "FAIL");

    bool step_ok = true;
    for (int fa : {2, 0}) {  // axis z then x
        const ses::MagneticPropagator3D mprop{g, v, dt, b, fa};
        engine.set_potential(mprop.effective_potential());
        engine.upload_state(psi0.data());
        engine.magnetic_step(fa, 0.5 * b * (0.5 * dt), 20);
        if (!engine.readback(gpu_out)) {
            std::printf("magnetic (raw Vulkan): step readback FAIL\n");
            return false;
        }
        ses::Field3D cpu2 = psi0;
        mprop.step(cpu2, 20);
        const ErrStats cmp = compare_interleaved(gpu_out, cpu2.data());
        const double err = cmp.max_err;
        const double tol = cmp.tol(2e-3, 1e-4);
        const bool ok = err < tol;
        std::printf(
            "  magnetic step %c (raw Vulkan): max |gpu - cpu| = %.3e "
            "(tol %.3e)  [%s]\n",
            fa == 2 ? 'z' : 'x', err, tol, ok ? "PASS" : "FAIL");
        step_ok = ok && step_ok;
    }

    const bool pass = rot_ok && step_ok;
    std::printf("magnetic (raw Vulkan): [%s]\n", pass ? "PASS" : "FAIL");
    return pass;
}

// Orbital synthesis: psi = (u(|r|)/|r|) Y_lm built on the GPU from a radial
// table, vs core synthesize_orbital, across l = 0..5 and several m.
bool check_engine_synth(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D seed = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, seed.data())) {
        std::printf("orbital synthesis (raw Vulkan): engine init FAIL\n");
        return false;
    }

    const ses::RadialGrid rg{8.0, 1599};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = 0.5 * rg.r(i) * rg.r(i);
    }
    struct SynCase {
        int l, k, m;
    };
    const SynCase cases[] = {{0, 0, 0}, {1, 0, -1}, {2, 0, 1}, {3, 0, -2},
                             {4, 0, 3}, {5, 0, 5},  {5, 0, 0}};
    double worst = 0.0;
    for (const SynCase& c : cases) {
        const ses::RadialState st =
            ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, c.l), c.k);
        const ses::Field3D cpu = ses::synthesize_orbital(g, rg, st.u, c.l, c.m);
        if (!engine.synthesize_into_psi(st.u, c.l, c.m, rg.h(), rg.rmax, rg.n)) {
            std::printf("orbital synthesis (raw Vulkan): synthesize FAIL\n");
            return false;
        }
        std::vector<float> gpu;
        if (!engine.readback(gpu)) {
            std::printf("orbital synthesis (raw Vulkan): readback FAIL\n");
            return false;
        }
        worst = std::max(worst, compare_interleaved(gpu, cpu.data()).max_err);
    }
    const bool ok = worst < 1e-4;
    std::printf(
        "orbital synthesis (u/r)Ylm (raw Vulkan): max |gpu - cpu| = %.3e  "
        "[%s]\n",
        worst, ok ? "PASS" : "FAIL");
    return ok;
}

// Engine-level mean force: enable_mean_force (in-shader periodic central
// differences of the engine's own V) + the <grad V> reduction, vs the same
// construction in CPU double on the fp64 field. Rel tolerance covers the
// fp32 psi/V narrowing.
bool check_engine_force(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{1.0, 0.3, 0.0},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, psi0.data())) {
        std::printf("mean force (raw Vulkan): engine init FAIL\n");
        return false;
    }
    if (!engine.enable_mean_force()) {
        std::printf("mean force (raw Vulkan): enable_mean_force FAIL\n");
        return false;
    }
    const ses::Vec3d gpu = engine.mean_force();

    const int n = g.x.n;
    double cpu[3] = {0.0, 0.0, 0.0};
    const double i2h[3] = {1.0 / (2.0 * g.x.spacing()),
                           1.0 / (2.0 * g.y.spacing()),
                           1.0 / (2.0 * g.z.spacing())};
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const std::size_t idx = static_cast<std::size_t>(g.flat(i, j, k));
                const double d = psi0.data()[idx].real() * psi0.data()[idx].real() +
                                 psi0.data()[idx].imag() * psi0.data()[idx].imag();
                const double gx =
                    (v[static_cast<std::size_t>(g.flat((i + 1) % n, j, k))] -
                     v[static_cast<std::size_t>(g.flat((i - 1 + n) % n, j, k))]) *
                    i2h[0];
                const double gy =
                    (v[static_cast<std::size_t>(g.flat(i, (j + 1) % n, k))] -
                     v[static_cast<std::size_t>(g.flat(i, (j - 1 + n) % n, k))]) *
                    i2h[1];
                const double gz =
                    (v[static_cast<std::size_t>(g.flat(i, j, (k + 1) % n))] -
                     v[static_cast<std::size_t>(g.flat(i, j, (k - 1 + n) % n))]) *
                    i2h[2];
                cpu[0] += d * gx;
                cpu[1] += d * gy;
                cpu[2] += d * gz;
            }
        }
    }
    const double dv = g.cell_volume();
    cpu[0] *= dv;
    cpu[1] *= dv;
    cpu[2] *= dv;
    const double mag =
        std::sqrt(cpu[0] * cpu[0] + cpu[1] * cpu[1] + cpu[2] * cpu[2]);
    const double err = std::sqrt((gpu.x - cpu[0]) * (gpu.x - cpu[0]) +
                                 (gpu.y - cpu[1]) * (gpu.y - cpu[1]) +
                                 (gpu.z - cpu[2]) * (gpu.z - cpu[2]));
    const double rel = (mag > 0.0) ? err / mag : err;
    const bool pass = rel < 1e-4;
    std::printf("engine mean force (raw Vulkan): rel err = %.3e  [%s]\n", rel,
                pass ? "PASS" : "FAIL");
    return pass;
}

// Orbital-free angular projection: GPU deposit (sorted-gather per radial
// bin) + CPU-double radial dot vs project_radial_angular, plus determinism
// (a second deposit must reproduce the amplitude bit-for-bit).
bool check_engine_project(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D seed = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, seed.data())) {
        std::printf("orbital-free projection (raw Vulkan): engine init FAIL\n");
        return false;
    }
    const ses::RadialGrid rg{8.0, 200};
    std::vector<std::vector<double>> u_by_level(2);
    for (int lev = 0; lev < 2; ++lev) {
        u_by_level[static_cast<std::size_t>(lev)].resize(
            static_cast<std::size_t>(rg.n));
        for (int i = 0; i < rg.n; ++i) {
            const double r = rg.r(i);
            u_by_level[static_cast<std::size_t>(lev)][static_cast<std::size_t>(i)] =
                (lev == 0) ? r * std::exp(-r) : r * r * std::exp(-0.5 * r);
        }
    }
    const int l_max = 5;
    const ses::RadialBinIndex idx = ses::build_radial_bin_index(g, rg);
    if (!engine.set_projection_index(idx.sorted_cell, idx.bin_off, rg.n, rg.h(),
                                     l_max)) {
        std::printf(
            "orbital-free projection (raw Vulkan): set_projection_index "
            "FAIL\n");
        return false;
    }

    ses::Field3D psi = ses::gaussian_wavepacket(g, ses::Vec3d{1.0, 0.5, -0.4},
                                                ses::Vec3d{1.7, 1.7, 1.7},
                                                ses::Vec3d{0.3, -0.2, 0.1});
    engine.upload_state(psi.data());
    const bool deposited = engine.project_psi();

    const std::vector<ses::ProjectorState> states = {
        {0, 0, 0}, {1, 1, 0}, {1, 1, 1}, {0, 2, -1}, {1, 4, 2}, {0, 5, 3}};
    const ses::RadialAngularProjection cpu =
        ses::project_radial_angular(psi, rg, u_by_level, states, l_max);
    double worst = 0.0;
    bool finite = true;  // std::max below would drop a NaN error
    for (std::size_t s = 0; s < states.size(); ++s) {
        const ses::ProjectorState& st = states[s];
        const std::complex<double> gpu = engine.project_amplitude(
            u_by_level[static_cast<std::size_t>(st.level)], st.l, st.m);
        const std::complex<double> ref =
            cpu.amp[s] * std::sqrt(cpu.norm2[static_cast<std::size_t>(s)]);
        finite = finite && std::isfinite(gpu.real()) &&
                 std::isfinite(gpu.imag());
        const double e = std::max(std::abs(gpu.real() - ref.real()),
                                  std::abs(gpu.imag() - ref.imag())) /
                         (1.0 + std::abs(ref));
        worst = std::max(worst, e);
    }
    const std::complex<double> a1 = engine.project_amplitude(u_by_level[1], 1, 0);
    const bool redeposited = engine.project_psi();
    const std::complex<double> a2 = engine.project_amplitude(u_by_level[1], 1, 0);
    const bool deterministic = redeposited && a1 == a2;

    // Near-rmax fp32 straddler: cell (7,0,0) rounds to i0=71 on CPU g.x.coord(7)
    // and to i0=72==nr (frac=0) on GPU cell_pos; weight must vanish, not jump to 1/r.
    const ses::RadialGrid rg_s{8.0, 72};
    const ses::Grid1D ax_sx{1.0 - std::ldexp(1.0, -18),
                            8.0 - 1.51 * std::ldexp(1.0, -21), 8};
    const ses::Grid1D ax_s0{0.0, 7.0, 8};
    const ses::Grid3D g_s{ax_sx, ax_s0, ax_s0};
    ses::Field3D psi_s{g_s};
    psi_s(7, 0, 0) = {1.0, 0.0};
    const std::vector<double> v_s(static_cast<std::size_t>(g_s.size()), 0.0);
    std::vector<std::vector<double>> u_s(
        1, std::vector<double>(static_cast<std::size_t>(rg_s.n), 1.0));
    ses_vk::Engine eng_s;
    bool straddler_ok = false;
    double straddler_err = 1.0;
    if (eng_s.initialize(ctx, g_s, engine_blobs_8(), v_s, 0.02, psi_s.data())) {
        const ses::RadialBinIndex idx_s = ses::build_radial_bin_index(g_s, rg_s);
        if (eng_s.set_projection_index(idx_s.sorted_cell, idx_s.bin_off, rg_s.n,
                                       rg_s.h(), 0) &&
            eng_s.project_psi()) {
            const std::complex<double> gpu_s =
                eng_s.project_amplitude(u_s[0], 0, 0);
            const ses::RadialAngularProjection cpu_s =
                ses::project_radial_angular(psi_s, rg_s, u_s, {{0, 0, 0}}, 0);
            const std::complex<double> ref_s =
                cpu_s.amp[0] * std::sqrt(cpu_s.norm2[0]);
            straddler_err =
                std::abs(gpu_s - ref_s) / g_s.cell_volume();
            straddler_ok = std::isfinite(straddler_err) && straddler_err < 1e-4;
        }
        eng_s.destroy();
    }

    const bool ok = deposited && finite && worst < 1e-3 && deterministic &&
                    straddler_ok;
    std::printf(
        "orbital-free projection <n|psi> (raw Vulkan): deposited %d, finite "
        "%d, max rel = %.3e, straddler = %.3e, deterministic = %d  [%s]\n",
        deposited ? 1 : 0, finite ? 1 : 0, worst, straddler_err,
        deterministic ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

// dipole_between from two resident states (synthesized on the GPU via
// synthesize_state -- also exercising the psi-untouched atlas path) vs the
// CPU double reduction over the same synthesized orbitals.
bool check_engine_dipole_between(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D seed = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, seed.data())) {
        std::printf("dipole_between (raw Vulkan): engine init FAIL\n");
        return false;
    }

    // Two harmonic-well eigenstates (1s-like and 2p-like) via the GPU path.
    const ses::RadialGrid rg{8.0, 1599};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = 0.5 * rg.r(i) * rg.r(i);
    }
    const ses::RadialState s0 =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 0), 0);
    const ses::RadialState p0 =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 1), 0);
    const int to_h =
        engine.synthesize_state(s0.u, 0, 0, rg.h(), rg.rmax, rg.n).handle;
    const int from_h =
        engine.synthesize_state(p0.u, 1, 0, rg.h(), rg.rmax, rg.n).handle;
    if (to_h < 0 || from_h < 0) {
        std::printf("dipole_between (raw Vulkan): synthesize_state FAIL\n");
        return false;
    }
    const ses::DipoleMatrixElement gpu = engine.dipole_between(to_h, from_h);

    ses::Field3D to_f = ses::synthesize_orbital(g, rg, s0.u, 0, 0);
    ses::Field3D from_f = ses::synthesize_orbital(g, rg, p0.u, 1, 0);
    const double dv = g.cell_volume();
    double d6[6] = {0, 0, 0, 0, 0, 0};
    const int n = g.x.n;
    for (int k = 0; k < n; ++k) {
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const std::size_t id = static_cast<std::size_t>(g.flat(i, j, k));
                const double r[3] = {g.x.xmin + i * g.x.spacing(),
                                     g.y.xmin + j * g.y.spacing(),
                                     g.z.xmin + k * g.z.spacing()};
                const double ar = to_f.data()[id].real();
                const double ai = to_f.data()[id].imag();
                const double br = from_f.data()[id].real();
                const double bi = from_f.data()[id].imag();
                const double c_re = ar * br + ai * bi;
                const double c_im = ar * bi - ai * br;
                for (int a = 0; a < 3; ++a) {
                    d6[2 * a + 0] += c_re * r[a];
                    d6[2 * a + 1] += c_im * r[a];
                }
            }
        }
    }
    const std::complex<double> cpu[3] = {
        std::complex<double>{d6[0] * dv, d6[1] * dv},
        std::complex<double>{d6[2] * dv, d6[3] * dv},
        std::complex<double>{d6[4] * dv, d6[5] * dv}};
    const std::complex<double> gv[3] = {gpu.x, gpu.y, gpu.z};
    double mag2 = 0.0;
    double err2 = 0.0;
    for (int c = 0; c < 3; ++c) {
        mag2 += cpu[c].real() * cpu[c].real() + cpu[c].imag() * cpu[c].imag();
        const double dr = gv[c].real() - cpu[c].real();
        const double di = gv[c].imag() - cpu[c].imag();
        err2 += dr * dr + di * di;
    }
    const double rel = (mag2 > 0.0) ? std::sqrt(err2 / mag2) : std::sqrt(err2);
    const bool pass = rel < 1e-4;
    std::printf("dipole_between resident states (raw Vulkan): rel err = %.3e  "
                "[%s]\n",
                rel, pass ? "PASS" : "FAIL");
    engine.release_state(from_h);
    engine.release_state(to_h);
    return pass;
}

// fp16 atlas consumers: the same eigenstate synthesized fp32-resident and
// fp16-packed must agree through the tested fp32 consumers (inner_with_psi
// and dipole_between decode fp16 to scratch on demand). Tolerance is fp16
// storage precision.
bool check_engine_fp16_consumers(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{0.5, 0.3, 0.0},
                                                 ses::Vec3d{1.4, 1.4, 1.4},
                                                 ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, psi0.data())) {
        std::printf("fp16 consumers (raw Vulkan): engine init FAIL\n");
        return false;
    }
    const ses::RadialGrid rg{8.0, 1599};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = 0.5 * rg.r(i) * rg.r(i);
    }
    const ses::RadialState s0 =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 0), 0);
    const ses::RadialState p0 =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 1), 0);
    const int s_f32 =
        engine.synthesize_state(s0.u, 0, 0, rg.h(), rg.rmax, rg.n).handle;
    const int s_f16 =
        engine.synthesize_state_half(s0.u, 0, 0, rg.h(), rg.rmax, rg.n).handle;
    const int p_f32 =
        engine.synthesize_state(p0.u, 1, 0, rg.h(), rg.rmax, rg.n).handle;
    if (s_f32 < 0 || s_f16 < 0 || p_f32 < 0) {
        std::printf("fp16 consumers (raw Vulkan): synthesize FAIL\n");
        return false;
    }

    // inner_with_psi: fp32 vs fp16 of the SAME state.
    const std::complex<double> i32 = engine.inner_with_psi(s_f32);
    const std::complex<double> i16 = engine.inner_with_psi(s_f16);
    const double inner_err = std::max(std::abs(i32.real() - i16.real()),
                                      std::abs(i32.imag() - i16.imag()));

    // dipole_between: (fp16 to | fp32 from) vs (fp32 to | fp32 from).
    const ses::DipoleMatrixElement d32 = engine.dipole_between(s_f32, p_f32);
    const ses::DipoleMatrixElement d16 = engine.dipole_between(s_f16, p_f32);
    double dip_err = 0.0;
    const std::complex<double> a[3] = {d32.x, d32.y, d32.z};
    const std::complex<double> b[3] = {d16.x, d16.y, d16.z};
    for (int c = 0; c < 3; ++c) {
        dip_err = std::max(dip_err, std::abs(a[c].real() - b[c].real()));
        dip_err = std::max(dip_err, std::abs(a[c].imag() - b[c].imag()));
    }
    const double worst = std::max(inner_err, dip_err);
    const bool pass = worst < 3e-3;  // fp16 storage precision
    std::printf(
        "fp16 atlas consumers (raw Vulkan): max |fp32 - fp16| = %.3e  [%s]\n",
        worst, pass ? "PASS" : "FAIL");
    return pass;
}

// float -> IEEE binary16 bits, round-to-nearest-even: the conversion the
// RG16F imageStore applies. Handles subnormals/inf/nan exactly.
std::uint16_t f32_to_f16_bits(float value) {
    std::uint32_t f;
    std::memcpy(&f, &value, sizeof(f));
    const std::uint32_t sign = (f >> 16) & 0x8000u;
    f &= 0x7fffffffu;
    if (f > 0x7f800000u) {  // NaN
        return static_cast<std::uint16_t>(sign | 0x7e00u);
    }
    if (f >= 0x47800000u) {  // overflow (incl. inf) -> inf
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if (f >= 0x38800000u) {  // normal half: RNE on the dropped 13 bits
        f += 0x00000fffu + ((f >> 13) & 1u);
        return static_cast<std::uint16_t>(sign | ((f - 0x38000000u) >> 13));
    }
    if (f < 0x33000000u) {  // below half of the min subnormal -> +-0
        return static_cast<std::uint16_t>(sign);
    }
    // subnormal half: h_mant = RNE(mant24 * 2^(e-126)), shift in [14, 24]
    const std::uint32_t e = f >> 23;
    const std::uint32_t shift = 126u - e;
    const std::uint32_t mant = (f & 0x7fffffu) | 0x800000u;
    const std::uint32_t halfway = 1u << (shift - 1u);
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    std::uint32_t hm = mant >> shift;
    if (rem > halfway || (rem == halfway && (hm & 1u) != 0u)) {
        ++hm;  // may carry into the min-normal encoding: correct by layout
    }
    return static_cast<std::uint16_t>(sign | hm);
}

// Exact half -> float (every binary16 value is representable in binary32).
float f16_bits_to_f32(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t em = h & 0x7fffu;
    std::uint32_t f;
    if (em >= 0x7c00u) {  // inf/nan
        f = sign | 0x7f800000u | (static_cast<std::uint32_t>(em & 0x3ffu) << 13);
    } else if (em >= 0x0400u) {  // normal: rebias exponent +112
        f = sign | ((em + 0x1c000u) << 13);
    } else if (em == 0u) {
        f = sign;
    } else {  // subnormal: em * 2^-24, exact in binary32
        const float v = static_cast<float>(em) * 5.9604644775390625e-8f;
        float r = (sign != 0u) ? -v : v;
        return r;
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// float -> binary16 bits, round-toward-zero: the OTHER conversion Vulkan
// permits for narrowing float stores (spec: RTE or RTZ, implementation's
// choice). Finite overflow clamps to max finite (RTZ never makes inf).
std::uint16_t f32_to_f16_bits_rtz(float value) {
    std::uint32_t f;
    std::memcpy(&f, &value, sizeof(f));
    const std::uint32_t sign = (f >> 16) & 0x8000u;
    f &= 0x7fffffffu;
    if (f > 0x7f800000u) {
        return static_cast<std::uint16_t>(sign | 0x7e00u);  // NaN
    }
    if (f == 0x7f800000u) {
        return static_cast<std::uint16_t>(sign | 0x7c00u);  // inf
    }
    if (f >= 0x47800000u) {
        return static_cast<std::uint16_t>(sign | 0x7bffu);  // clamp
    }
    if (f >= 0x38800000u) {  // normal half: truncate the 13 dropped bits
        return static_cast<std::uint16_t>(sign | ((f - 0x38000000u) >> 13));
    }
    if (f < 0x33800000u) {  // below the min subnormal (2^-24) -> +-0
        return static_cast<std::uint16_t>(sign);
    }
    const std::uint32_t e = f >> 23;
    const std::uint32_t shift = 126u - e;
    const std::uint32_t mant = (f & 0x7fffffu) | 0x800000u;
    return static_cast<std::uint16_t>(sign | (mant >> shift));
}

// The two spec-legal RG16F imageStore quantizations of x (fp32 side).
float f16_quantize(float x) { return f16_bits_to_f32(f32_to_f16_bits(x)); }
float f16_quantize_rtz(float x) {
    return f16_bits_to_f32(f32_to_f16_bits_rtz(x));
}

// initialize -> destroy -> initialize on the SAME Engine object: the second
// run must re-create every lazily-wired descriptor set (reset_lazy_state),
// so a step matches the CPU oracle. Without the reset the stale handles bind
// freed sets (validation error / garbage). SES_VK_VALIDATION=1 also asserts
// zero layer errors across the re-init.
bool check_engine_reinit(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const std::vector<double> mask = ses::absorbing_mask(g, 2.0);
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{1.0, 0.0, 0.0},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{0.0, 0.5, 0.0});

    // The op sequence exercises the LAZY descriptor sets reset_lazy_state
    // guards: set_absorber (damp_/pd_full_/pd_half_ sets) + write_psi_to_volume
    // (store_ ping-pong) + a fused absorb+bridge step. A step() with the
    // default absorb=false/bridge=false would touch only EAGER sets and prove
    // nothing about the reset.
    auto run = [&](ses_vk::Engine& e, int nsteps) -> bool {
        if (!e.set_absorber(mask)) {
            return false;
        }
        if (!e.write_psi_to_volume()) {
            return false;
        }
        e.step(nsteps, {.absorb = true, .bridge = true});
        return true;
    };

    // Reference: a FRESH engine that ran the sequence once -- the deterministic
    // fp32 result a correct re-init must reproduce bit-for-bit.
    ses_vk::Engine ref;
    if (!ref.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data()) ||
        !run(ref, 20)) {
        std::printf("engine reinit (raw Vulkan): reference FAIL\n");
        return false;
    }
    std::vector<float> ref_out;
    if (!ref.readback(ref_out)) {
        std::printf("engine reinit (raw Vulkan): reference readback FAIL\n");
        return false;
    }

    // Subject: run the lazy sequence, tear down, re-init, RE-run it. This
    // EXERCISES the lazy re-creation paths (a reset bug that makes cycle 2 fail
    // to re-create, or crash, surfaces here) and, under SES_VK_VALIDATION=1,
    // the layer flags a bind of a freed cycle-1 descriptor. LIMIT: with no
    // validation layer the freed-set bind is UB that VMA masks by reusing
    // cycle-1's memory for cycle-2's buffers, so the output can COINCIDE --
    // output comparison alone cannot guarantee the reset is complete; the
    // validation layer is what makes this strict.
    ses_vk::Engine sub;
    if (!sub.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data()) ||
        !run(sub, 3)) {
        std::printf("engine reinit (raw Vulkan): first cycle FAIL\n");
        return false;
    }
    sub.destroy();
    if (!sub.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data()) ||
        !run(sub, 20)) {
        std::printf("engine reinit (raw Vulkan): second cycle FAIL\n");
        return false;
    }
    std::vector<float> sub_out;
    if (!sub.readback(sub_out) || sub_out.size() != ref_out.size()) {
        std::printf("engine reinit (raw Vulkan): subject readback FAIL\n");
        return false;
    }
    double max_err = 0.0;
    for (std::size_t i = 0; i < sub_out.size(); ++i) {
        max_err = std::max(max_err, static_cast<double>(
                                        std::abs(sub_out[i] - ref_out[i])));
    }
    // Deterministic ops on one device -> bitwise equal iff every lazy set was
    // rebuilt; a stale-bind yields garbage (>> tol) or a device error.
    const double tol = 1e-6;
    const bool pass = max_err < tol && sub.volume_view() != VK_NULL_HANDLE;
    std::printf(
        "engine reinit (lazy sets: init->run->destroy->init->run vs fresh ref, "
        "raw Vulkan): max |sub - ref| = %.3e (tol %.0e)  [%s]\n",
        max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// Fused MCWF axpy vs the sequential synthesize -> add_state_into_psi chain:
// the same operator sum evaluated in one dispatch (in-register) vs three
// psi round-trips per state -- identical math, small fp32 reorder tolerance.
bool check_engine_mcwf_axpy(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{1.0, 0.0, 0.0},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, psi0.data())) {
        std::printf("mcwf_axpy (raw Vulkan): engine init FAIL\n");
        return false;
    }
    const ses::RadialGrid rg{4.0, 63};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = -1.0 / rg.r(i);
    }
    const ses::RadialState s0 =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 0), 0);
    const ses::RadialState p0 =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 1), 0);
    // A high-l tesseral term too: the shared ylm.slang table is otherwise
    // only exercised at l = 0..1 here.
    const ses::RadialState h0 =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 5), 0);
    const ses_vk::Engine::SynthResult rs =
        engine.synthesize_state(s0.u, 0, 0, rg.h(), rg.rmax, rg.n);
    const ses_vk::Engine::SynthResult rp =
        engine.synthesize_state(p0.u, 1, 0, rg.h(), rg.rmax, rg.n);
    const ses_vk::Engine::SynthResult rh =
        engine.synthesize_state(h0.u, 5, -3, rg.h(), rg.rmax, rg.n);
    const int hs = rs.handle;
    const int hp = rp.handle;
    const int hh = rh.handle;
    const double n2s = rs.norm2;
    const double n2p = rp.norm2;
    const double n2h = rh.norm2;
    if (hs < 0 || hp < 0 || hh < 0 || n2s <= 0.0 || n2p <= 0.0 ||
        n2h <= 0.0) {
        std::printf("mcwf_axpy (raw Vulkan): synthesize FAIL\n");
        return false;
    }
    // Chain path.
    engine.upload_state(psi0.data());
    engine.add_state_into_psi(hs, 0.03, -0.01);
    engine.add_state_into_psi(hp, -0.02, 0.04);
    engine.add_state_into_psi(hh, 0.015, 0.025);
    std::vector<float> chain;
    if (!engine.readback(chain)) {
        std::printf("mcwf_axpy (raw Vulkan): readback FAIL\n");
        return false;
    }
    // Fused path (same coefficients, cached-norm normalizers).
    engine.upload_state(psi0.data());
    const std::vector<ses_vk::Engine::McwfTerm> terms{
        {&s0.u, 0, 0, 0.03, -0.01, 1.0 / std::sqrt(n2s)},
        {&p0.u, 1, 0, -0.02, 0.04, 1.0 / std::sqrt(n2p)},
        {&h0.u, 5, -3, 0.015, 0.025, 1.0 / std::sqrt(n2h)},
    };
    if (!engine.mcwf_axpy(terms, rg.h(), rg.rmax, rg.n)) {
        std::printf("mcwf_axpy (raw Vulkan): fused dispatch FAIL\n");
        return false;
    }
    std::vector<float> fused;
    if (!engine.readback(fused) || fused.size() != chain.size()) {
        std::printf("mcwf_axpy (raw Vulkan): fused readback FAIL\n");
        return false;
    }
    double max_err = 0.0;
    for (std::size_t i = 0; i < chain.size(); ++i) {
        max_err = std::max(
            max_err, static_cast<double>(std::abs(fused[i] - chain[i])));
    }
    const double tol = 1e-5;  // fp32 reorder between the two evaluations

    // Near-rmax fp32 straddler: radial_u_over_r must not read slot 1 when
    // r < rmax rounds i0 = int(r / h - 1) up to n_radial (72).
    const ses::RadialGrid rg_s{8.0, 72};
    const double x_s = static_cast<double>(std::nextafter(8.0f, 0.0f));
    const ses::Grid1D ax_sx{x_s, x_s + 7.0, 8};
    const ses::Grid1D ax_s0{0.0, 7.0, 8};
    const ses::Grid3D g_s{ax_sx, ax_s0, ax_s0};
    const ses::Field3D zero_s{g_s};
    const std::vector<double> v_s(static_cast<std::size_t>(g_s.size()), 0.0);
    const std::vector<double> u_zero(static_cast<std::size_t>(rg_s.n), 0.0);
    const std::vector<double> u_poison(static_cast<std::size_t>(rg_s.n), 1000.0);
    const std::vector<ses_vk::Engine::McwfTerm> strad_terms{
        {&u_zero, 0, 0, 1.0, 0.0, 1.0},
        {&u_poison, 0, 0, 0.0, 0.0, 1.0},
    };
    ses_vk::Engine eng_s;
    double strad_leak = 1.0;
    if (eng_s.initialize(ctx, g_s, engine_blobs_8(), v_s, 0.02, zero_s.data()) &&
        eng_s.mcwf_axpy(strad_terms, rg_s.h(), rg_s.rmax, rg_s.n)) {
        std::vector<float> out_s;
        if (eng_s.readback(out_s) && out_s.size() >= 2) {
            strad_leak = std::hypot(out_s[0], out_s[1]);
        }
        eng_s.destroy();
    }

    const bool pass = max_err < tol && strad_leak == 0.0;
    std::printf(
        "mcwf_axpy fused vs chain (raw Vulkan): max |diff| = %.3e (tol "
        "%.0e), straddler leak = %.3e  [%s]\n",
        max_err, tol, strad_leak, pass ? "PASS" : "FAIL");
    return pass;
}

// SSBO -> 3D volume image bridge: copy psi into the RG16F volume via
// imageStore, read it back through an SSBO (imageLoad). The store quantizes
// to fp16 (display-only precision); Vulkan allows RTE or RTZ for narrowing
// stores, so every texel must bitwise-match one of those two fp16 encodings.
// The volume is a raw VkImage the render shell can import.
bool check_engine_bridge(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{2.0, 0.0, 0.0},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{0.0, 0.5, 0.0});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, engine_blobs_8(), v, 0.02, psi0.data())) {
        std::printf("bridge (raw Vulkan): engine init FAIL\n");
        return false;
    }
    engine.step(20);  // a non-trivial psi to copy

    std::vector<float> psi_ref;
    std::vector<float> roundtrip;
    if (!engine.readback(psi_ref) || !engine.bridge_roundtrip(roundtrip) ||
        roundtrip.size() != psi_ref.size()) {
        std::printf("bridge (raw Vulkan): roundtrip FAIL\n");
        return false;
    }
    // Oracle: every texel must be bitwise one of the two SPEC-LEGAL fp16
    // quantizations of psi (Vulkan allows RTE or RTZ for narrowing stores).
    // Counts identify what this implementation actually does.
    auto bits = [](float x) {
        std::uint32_t b;
        std::memcpy(&b, &x, sizeof(b));
        return b;
    };
    std::size_t n_illegal = 0;
    std::size_t n_rtz_only = 0;  // matched RTZ where RTE differed
    double max_quant = 0.0;      // RNE quantization scale, for the record
    for (std::size_t i = 0; i < psi_ref.size(); ++i) {
        const float rte = f16_quantize(psi_ref[i]);
        const float rtz = f16_quantize_rtz(psi_ref[i]);
        const std::uint32_t got = bits(roundtrip[i]);
        const bool is_rte = got == bits(rte);
        const bool is_rtz = got == bits(rtz);
        if (!is_rte && !is_rtz) {
            ++n_illegal;
        } else if (is_rtz && !is_rte) {
            ++n_rtz_only;
        }
        max_quant = std::max(
            max_quant, static_cast<double>(std::abs(rte - psi_ref[i])));
    }
    const bool pass = n_illegal == 0;
    std::printf(
        "bridge psi -> RG16F volume -> SSBO (raw Vulkan): %zu texel(s) "
        "outside RTE/RTZ, rtz-only %zu, quantization %.3e  [%s]\n",
        n_illegal, n_rtz_only, max_quant, pass ? "PASS" : "FAIL");
    return pass;
}

// Feature negotiation in create_device must ENABLE (not merely advertise) the
// bits the app builds on. All are supported on the Pascal floor, so all must
// read back enabled; a device that genuinely lacks one fails here loudly
// rather than faulting later when a fast path or render shader uses it.
// (shaderDemoteToHelperInvocation: SPIR-V 1.6 lowers `discard` to it.)
bool check_device_features(const ses_vk::DeviceContext& ctx) {
    const bool pass = ctx.feat_timeline_semaphore && ctx.feat_synchronization2 &&
                      ctx.feat_dynamic_rendering && ctx.feat_host_query_reset &&
                      ctx.feat_storage16 && ctx.feat_demote_to_helper;
    std::printf("device feature negotiation (Pascal floor): timeline=%d "
                "sync2=%d dynRender=%d hostQueryReset=%d storage16=%d "
                "demoteToHelper=%d  [%s]\n",
                ctx.feat_timeline_semaphore ? 1 : 0,
                ctx.feat_synchronization2 ? 1 : 0,
                ctx.feat_dynamic_rendering ? 1 : 0,
                ctx.feat_host_query_reset ? 1 : 0, ctx.feat_storage16 ? 1 : 0,
                ctx.feat_demote_to_helper ? 1 : 0, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU timestamp instrumentation. profile_step() must return a valid per-stage
// breakdown of one 256^3 propagation step with strictly-ordered stamps (both
// FFTs > 0, kick/kin >= 0, total > 0). Prints the empirical decomposition of
// the bandwidth-bound step (min-of-5, per the bench policy).
bool check_timestamp_profile(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-8.0, 8.0, 256};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{2.0, 2.0, 2.0}, ses::Vec3d{});
    ses_vk::EngineKernels b = engine_blobs_8();
    b.fft = k_fft_line256_spv;
    b.fft_size = k_fft_line256_spv_size;
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, b, v, 0.02, psi0.data())) {
        std::printf("timestamp profile 256^3: engine init FAIL\n");
        return false;
    }
    ses_vk::Engine::StepProfile best{};
    for (int i = 0; i < 5; ++i) {  // min-of-N: fastest run is the least-noised
        const ses_vk::Engine::StepProfile p = engine.profile_step();
        if (p.valid && (!best.valid || p.total_ms < best.total_ms)) {
            best = p;
        }
    }
    const bool step_pass = best.valid && best.fwd_fft_ms > 0.0 &&
                           best.inv_fft_ms > 0.0 && best.kin_mul_ms >= 0.0 &&
                           best.kick_ms >= 0.0 && best.total_ms > 0.0;
    const double fft = best.fwd_fft_ms + best.inv_fft_ms;
    std::printf(
        "timestamp profile 256^3 step (raw Vulkan): kick %.3f + fwdFFT %.3f + "
        "kin_mul %.3f + invFFT %.3f = %.3f ms (FFT pair %.0f%%)  [%s]\n",
        best.kick_ms, best.fwd_fft_ms, best.kin_mul_ms, best.inv_fft_ms,
        best.total_ms,
        best.total_ms > 0.0 ? 100.0 * fft / best.total_ms : 0.0,
        step_pass ? "PASS" : "FAIL");

    // Relax breakdown -- the imaginary step body vs the per-step norm+peak
    // reduction. Reuses this 256^3 engine with relax tables.
    const double dtau = 0.02;
    const ses::ImaginaryTimePropagator3D relaxer{g, v, dtau};
    bool relax_pass = false;
    if (engine.set_relax_tables(relaxer.half_potential_weight(),
                                relaxer.kinetic_weight(), dtau,
                                g.cell_volume())) {
        ses_vk::Engine::RelaxProfile rbest{};
        for (int i = 0; i < 5; ++i) {
            const ses_vk::Engine::RelaxProfile rp = engine.profile_relax();
            if (rp.valid && (!rbest.valid || rp.total_ms < rbest.total_ms)) {
                rbest = rp;
            }
        }
        relax_pass = rbest.valid && rbest.step_body_ms > 0.0 &&
                     rbest.norm_reduce_ms > 0.0 && rbest.total_ms > 0.0;
        std::printf(
            "timestamp profile 256^3 relax (raw Vulkan): stepBody %.3f + "
            "normReduce %.3f = %.3f ms (reduction %.0f%%)  [%s]\n",
            rbest.step_body_ms, rbest.norm_reduce_ms, rbest.total_ms,
            rbest.total_ms > 0.0 ? 100.0 * rbest.norm_reduce_ms / rbest.total_ms
                                 : 0.0,
            relax_pass ? "PASS" : "FAIL");
    } else {
        std::printf("timestamp profile 256^3 relax: set_relax_tables FAIL\n");
    }
    return step_pass && relax_pass;
}

// ---- failure-path contracts (fault-injection seam: ctx.fault) -------------
// Each fault_* check arms one fault at a time (re-arming after each is
// consumed), drives the public API and asserts (1) the failure is reported
// honestly, (2) the state is exactly what the contract promises, (3) the
// one-shot flag was consumed. An injected failure latches device_lost where
// a real one would (a refused begin does not); take_latch() reports and
// clears it (test-only) so the readback and the next check run clean.

struct FaultRig {
    ses::Grid3D g{ses::Grid1D{-4.0, 4.0, 8}, ses::Grid1D{-4.0, 4.0, 8},
                  ses::Grid1D{-4.0, 4.0, 8}};
    std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    double dt = 0.02;
    double dtau = 0.05;
    ses::ImaginaryTimePropagator3D relaxer{g, v, dtau};
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});

    bool boot(ses_vk::DeviceContext& ctx, ses_vk::Engine& e, const char* name,
              bool relax_tables) {
        if (!e.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data())) {
            std::printf("%s: engine init FAIL\n", name);
            return false;
        }
        if (relax_tables &&
            !e.set_relax_tables(relaxer.half_potential_weight(),
                                relaxer.kinetic_weight(), dtau,
                                g.cell_volume())) {
            std::printf("%s: set_relax_tables FAIL\n", name);
            return false;
        }
        return true;
    }
};

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

double norm2_interleaved(const std::vector<float>& a, double dv) {
    double s = 0.0;
    for (std::size_t i = 0; i + 1 < a.size(); i += 2) {
        s += static_cast<double>(a[i]) * a[i] +
             static_cast<double>(a[i + 1]) * a[i + 1];
    }
    return s * dv;
}

bool take_latch(ses_vk::DeviceContext& ctx) {
    const bool latched = ctx.device_lost;
    ctx.device_lost = false;
    return latched;
}

bool read_or_fail(ses_vk::Engine& e, std::vector<float>& out,
                  const char* name) {
    if (!e.readback(out)) {
        std::printf("%s: readback FAIL\n", name);
        return false;
    }
    return true;
}

// relax_step: a failed submit must yield NO stats (stale partials would fake
// energy/peak) and leave psi untouched (the batch was never submitted).
bool check_fault_relax_submit(ses_vk::DeviceContext& ctx) {
    const char* name = "fault relax submit";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, true)) {
        return false;
    }
    std::vector<float> pre;
    std::vector<float> post;
    if (!read_or_fail(e, pre, name)) {
        return false;
    }
    ctx.fault.submit_fail_after = 0;
    const ses_vk::Engine::RelaxStats st = e.relax_step(3);
    const bool consumed = ctx.fault.submit_fail_after < 0;
    ctx.fault.submit_fail_after = -1;
    const bool latched = take_latch(ctx);
    if (!read_or_fail(e, post, name)) {
        return false;
    }
    e.destroy();
    const bool untouched = same_bits(pre, post);
    const bool pass = consumed && latched && st.energy == 0.0 &&
                      st.peak == 0.0 && untouched;
    std::printf("%s (raw Vulkan): consumed %d, latched %d, stats %.3g/%.3g, "
                "psi untouched %d  [%s]\n",
                name, consumed, latched, st.energy, st.peak, untouched,
                pass ? "PASS" : "FAIL");
    return pass;
}

// record_vkfft: a failed VkFFTAppend must drop the whole batch unsubmitted
// (a step missing its FFT would corrupt psi) and latch device_lost.
bool check_fault_vkfft_batch(ses_vk::DeviceContext& ctx) {
    const char* name = "fault vkfft batch";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    if (!e.vkfft_active()) {  // the plan is made (or not) at initialize
        std::printf("%s (raw Vulkan): no native VkFFT plan  [SKIP]\n",
                    name);
        e.destroy();
        return true;
    }
    std::vector<float> pre;
    std::vector<float> post;
    if (!read_or_fail(e, pre, name)) {
        return false;
    }
    ctx.fault.vkfft = true;
    e.step(5);
    const bool consumed = !ctx.fault.vkfft;
    ctx.fault.vkfft = false;
    const bool latched = take_latch(ctx);
    if (!read_or_fail(e, post, name)) {
        return false;
    }
    e.destroy();
    const bool untouched = same_bits(pre, post);
    const bool pass = consumed && latched && untouched;
    std::printf("%s (raw Vulkan): consumed %d, latched %d, psi untouched %d  "
                "[%s]\n",
                name, consumed, latched, untouched, pass ? "PASS" : "FAIL");
    return pass;
}

// step_async: a failed begin must fall back to the blocking step -- the batch
// still runs (bitwise equal to step()) and nothing is latched.
bool check_fault_async_begin(ses_vk::DeviceContext& ctx) {
    const char* name = "fault async begin";
    FaultRig rig;
    ses_vk::Engine e;
    ses_vk::Engine ref;
    if (!rig.boot(ctx, e, name, false) || !rig.boot(ctx, ref, name, false)) {
        return false;
    }
    ctx.fault.async_begin = true;
    e.step_async(5);
    e.wait_async();
    const bool consumed = !ctx.fault.async_begin;
    ctx.fault.async_begin = false;
    const bool lost = take_latch(ctx);
    ref.step(5);
    std::vector<float> a;
    std::vector<float> b;
    if (!read_or_fail(e, a, name) || !read_or_fail(ref, b, name)) {
        return false;
    }
    e.destroy();
    ref.destroy();
    const bool equal = same_bits(a, b);
    const bool pass = consumed && !lost && equal;
    std::printf("%s (raw Vulkan): consumed %d, device_lost %d, blocking "
                "fallback bitwise %d  [%s]\n",
                name, consumed, lost, equal, pass ? "PASS" : "FAIL");
    return pass;
}

// step_async: a failed end leaves the command buffer in an unknown state --
// the batch must be dropped unsubmitted and device_lost latched.
bool check_fault_async_end(ses_vk::DeviceContext& ctx) {
    const char* name = "fault async end";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    std::vector<float> pre;
    std::vector<float> post;
    if (!read_or_fail(e, pre, name)) {
        return false;
    }
    ctx.fault.async_end = true;
    e.step_async(5);
    e.wait_async();
    const bool consumed = !ctx.fault.async_end;
    ctx.fault.async_end = false;
    const bool latched = take_latch(ctx);
    if (!read_or_fail(e, post, name)) {
        return false;
    }
    e.destroy();
    const bool untouched = same_bits(pre, post);
    const bool pass = consumed && latched && untouched;
    std::printf("%s (raw Vulkan): consumed %d, latched %d, psi untouched %d  "
                "[%s]\n",
                name, consumed, latched, untouched, pass ? "PASS" : "FAIL");
    return pass;
}

// relax_deflated_step: a failed inner product is NOT overlap 0 -- the
// projection and the renormalization must not run (psi stays the raw,
// norm-decayed body output) and no stats are reported.
bool check_fault_deflation_inner(ses_vk::DeviceContext& ctx) {
    const char* name = "fault deflation inner";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, true)) {
        return false;
    }
    ses::Field3D ground = ses::gaussian_wavepacket(
        rig.g, ses::Vec3d{}, ses::Vec3d{1.2, 1.2, 1.2}, ses::Vec3d{});
    rig.relaxer.relax(ground, 600);
    const int h = e.create_state_buffer(ground.data());
    if (h < 0) {
        std::printf("%s: create_state_buffer FAIL\n", name);
        return false;
    }
    std::vector<float> pre;
    std::vector<float> post;
    if (!read_or_fail(e, pre, name)) {
        return false;
    }
    ctx.fault.submit_fail_after = 1;  // body submit passes; <phi|psi> fails
    const ses_vk::Engine::RelaxStats st = e.relax_deflated_step({h}, 1);
    const bool consumed = ctx.fault.submit_fail_after < 0;
    ctx.fault.submit_fail_after = -1;
    const bool latched = take_latch(ctx);
    if (!read_or_fail(e, post, name)) {
        return false;
    }
    e.destroy();
    const double n2 = norm2_interleaved(post, rig.g.cell_volume());
    const bool body_ran = !same_bits(pre, post);
    const bool not_renormed = n2 < 0.999;
    const bool pass = consumed && latched && st.energy == 0.0 && body_ran &&
                      not_renormed;
    std::printf("%s (raw Vulkan): consumed %d, latched %d, stats %.3g, body "
                "ran %d, norm^2 after = %.4f (must stay < 1: no renorm)  "
                "[%s]\n",
                name, consumed, latched, st.energy, body_ran, n2,
                pass ? "PASS" : "FAIL");
    return pass;
}

// synthesize_state / synthesize_state_half: a failed submit anywhere in the
// chain (radial upload, synth, norm, scale; + fp16 pack) must not hand out a
// handle -- an unnormalized or unpacked state is not a state.
bool check_fault_synth_submit(ses_vk::DeviceContext& ctx) {
    const char* name = "fault synth submit";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    const int n_radial = 64;
    const double h_radial = 0.1;
    std::vector<double> u(static_cast<std::size_t>(n_radial));
    for (int i = 0; i < n_radial; ++i) {
        const double r = (i + 1) * h_radial;
        u[static_cast<std::size_t>(i)] = r * std::exp(-r);
    }
    bool pass = true;
    for (int half = 0; half < 2; ++half) {
        // fp32: upload, synth, norm, scale; fp16 adds the pack submit.
        const int n_submits = half != 0 ? 5 : 4;
        for (int k = 0; k < n_submits; ++k) {
            ctx.fault.submit_fail_after = k;
            const ses_vk::Engine::SynthResult r =
                half != 0 ? e.synthesize_state_half(u, 0, 0, h_radial,
                                                    n_radial * h_radial,
                                                    n_radial)
                          : e.synthesize_state(u, 0, 0, h_radial,
                                               n_radial * h_radial, n_radial);
            const bool consumed = ctx.fault.submit_fail_after < 0;
            ctx.fault.submit_fail_after = -1;
            const bool latched = take_latch(ctx);
            const bool ok = consumed && latched && r.handle < 0;
            if (!ok) {
                std::printf("%s (raw Vulkan): %s submit #%d: consumed %d, "
                            "latched %d, handle %d\n",
                            name, half != 0 ? "fp16" : "fp32", k, consumed,
                            latched, r.handle);
            }
            pass = pass && ok;
        }
    }
    e.destroy();
    std::printf("%s (raw Vulkan): every submit of the fp32 and fp16 chains "
                "refuses a handle  [%s]\n",
                name, pass ? "PASS" : "FAIL");
    return pass;
}

// step (bridge) / write_psi_to_volume: a failed submit wrote no volume, so
// the display must stay on the last completed write -- no flip onto the
// unwritten ping-pong image -- and write_psi_to_volume reports the failure.
bool check_fault_bridge_submit(ses_vk::DeviceContext& ctx) {
    const char* name = "fault bridge submit";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    if (!e.write_psi_to_volume()) {  // creates + shows the first volume
        std::printf("%s: first volume write FAIL\n", name);
        e.destroy();
        return false;
    }
    const VkImageView shown = e.volume_view();
    ses_vk::StepFlags bridge;
    bridge.bridge = true;
    ctx.fault.submit_fail_after = 0;
    e.step(1, bridge);
    const bool step_consumed = ctx.fault.submit_fail_after < 0;
    ctx.fault.submit_fail_after = -1;
    const bool step_latched = take_latch(ctx);
    const bool step_kept = e.volume_view() == shown;
    ctx.fault.submit_fail_after = 0;
    const bool write_refused = !e.write_psi_to_volume();
    const bool write_consumed = ctx.fault.submit_fail_after < 0;
    ctx.fault.submit_fail_after = -1;
    const bool write_latched = take_latch(ctx);
    const bool write_kept = e.volume_view() == shown;
    e.destroy();
    const bool pass = step_consumed && step_latched && step_kept &&
                      write_refused && write_consumed && write_latched &&
                      write_kept;
    std::printf("%s (raw Vulkan): step consumed %d latched %d kept %d; "
                "write refused %d consumed %d latched %d kept %d  [%s]\n",
                name, step_consumed, step_latched, step_kept, write_refused,
                write_consumed, write_latched, write_kept,
                pass ? "PASS" : "FAIL");
    return pass;
}

// SpinEngine::measure_exact: a failed measurement submit must report nullopt
// (0 is a valid outcome: no sentinel) and latch device_lost.
bool check_fault_spin_measure(ses_vk::DeviceContext& ctx) {
    const char* name = "fault spin measure";
    const double n0 = 0.36, n1 = -0.48, n2 = 0.8;
    ses::SpinLattice lat;
    lat.nx = ses::kExactSide;
    lat.ny = ses::kExactSide;
    lat.s.resize(ses::kExactSites);
    for (int i = 0; i < ses::kExactSites; ++i) {
        const double s = (i == 0 || i == 5) ? -1.0 : 1.0;
        lat.s[static_cast<std::size_t>(i)] =
            ses::spinor_from_bloch(s * n0, s * n1, s * n2);
    }
    const ses::SpinState16 st = ses::exact_from_product(lat);
    ses_vk::SpinEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("%s: init FAIL\n", name);
        return false;
    }
    eng.set_params(0.2, -0.1, 0.3, 0.4, 0.05);
    eng.upload(st.c);

    // Transient begin failure on the sample/collapse OneShot (after n->z
    // rotation ran): must report nullopt, stay live (!device_lost), and roll
    // state_ back from z to n so the state is uncorrupted.
    ctx.fault.begin_fail_after = 1;
    const std::optional<std::uint32_t> m_begin =
        eng.measure_exact(n0, n1, n2, 0.5);
    const bool begin_consumed = ctx.fault.begin_fail_after < 0;
    ctx.fault.begin_fail_after = -1;
    const bool begin_live = !ctx.device_lost;
    eng.download_state();
    const double rollback_err = compare_interleaved(eng.state(), st.c).max_err;
    const bool rollback_ok =
        begin_consumed && begin_live && !m_begin.has_value() &&
        rollback_err < 1e-5;

    ctx.fault.submit_fail_after = 1;  // n->z rotation passes; measurement fails
    const std::optional<std::uint32_t> m = eng.measure_exact(n0, n1, n2, 0.5);
    const bool consumed = ctx.fault.submit_fail_after < 0;
    ctx.fault.submit_fail_after = -1;
    const bool latched = take_latch(ctx);
    eng.destroy();
    const bool pass =
        rollback_ok && consumed && latched && !m.has_value();
    std::printf("%s (raw Vulkan, 2^16): rollback %d (err %.3e), consumed %d, "
                "latched %d, outcome %s  [%s]\n",
                name, rollback_ok ? 1 : 0, rollback_err, consumed, latched,
                m.has_value() ? "value" : "nullopt", pass ? "PASS" : "FAIL");
    return pass;
}

// A batch entry point must REPORT a batch that never ran: a refused begin
// latches nothing, so the return value is the caller's only signal.
template <typename Op>
bool reports_faults(ses_vk::DeviceContext& ctx, const char* what, Op&& op) {
    ctx.fault.begin = true;
    const bool begin_refused = !op();
    const bool begin_ok =
        begin_refused && !ctx.fault.begin && !take_latch(ctx);
    ctx.fault.begin = false;
    ctx.fault.submit_fail_after = 0;
    const bool submit_refused = !op();
    const bool submit_consumed = ctx.fault.submit_fail_after < 0;
    ctx.fault.submit_fail_after = -1;
    const bool submit_ok = submit_refused && submit_consumed && take_latch(ctx);
    const bool runs = op();
    const bool pass = begin_ok && submit_ok && runs;
    std::printf("fault %s (raw Vulkan): begin reported %d, submit reported %d, "
                "healthy call %d  [%s]\n",
                what, begin_ok, submit_ok, runs, pass ? "PASS" : "FAIL");
    return pass;
}

bool check_fault_lattice2d_batch(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-10.0, 10.0, 64};
    const ses::Grid3D g{axis, axis, ses::Grid1D{0.0, 2.0, 1}};
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.5, 0.0, 0.0}, ses::Vec3d{2.0, 2.0, 2.0},
        ses::Vec3d{0.0, 0.3, 0.0});
    ses_vk::Lattice2DEngine eng;
    if (!eng.initialize(ctx) ||
        !eng.set_lattice(g, planar_bowl_potential(g), 0.01) ||
        !eng.upload(psi0.data())) {
        std::printf("fault lattice2d batch: setup FAIL\n");
        return false;
    }
    const bool step = reports_faults(ctx, "lattice2d step",
                                     [&] { return eng.step(2); });
    const bool relax = reports_faults(ctx, "lattice2d relax",
                                      [&] { return eng.relax(2); });
    eng.destroy();
    return step && relax;
}

// No lattice built: step/relax must refuse BEFORE recording, or they dispatch
// through sets that were never wired (after a failed resize: freed buffers).
// The armed begin fault keeps a missing guard off the device and shows it.
bool check_lattice2d_unprepared(ses_vk::DeviceContext& ctx) {
    ses_vk::Lattice2DEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("lattice2d unprepared: init FAIL\n");
        return false;
    }
    ctx.fault.begin = true;
    const bool step_refused = !eng.step(1) && ctx.fault.begin;
    ctx.fault.begin = true;
    const bool relax_refused = !eng.relax(1) && ctx.fault.begin;
    ctx.fault.begin = false;
    eng.destroy();
    const bool pass = step_refused && relax_refused;
    std::printf("lattice2d unprepared (raw Vulkan): refused before recording: "
                "step %d, relax %d  [%s]\n",
                step_refused, relax_refused, pass ? "PASS" : "FAIL");
    return pass;
}

bool check_fault_spin_batch(ses_vk::DeviceContext& ctx) {
    const ses::SpinState16 st = ses::exact_from_product(neel_lattice());
    ses_vk::SpinEngine ex;
    ses_vk::SpinMeanFieldEngine mf;
    if (!ex.initialize(ctx) || !mf.initialize(ctx)) {
        std::printf("fault spin batch: init FAIL\n");
        return false;
    }
    ex.set_params(0.1, -0.05, 0.2, 0.5, 0.016);
    mf.set_params(0.1, -0.05, 0.2, 0.5, 0.05, 0.002);
    const std::vector<std::complex<double>> up(ses::kExactSites, 0.6);
    const std::vector<std::complex<double>> dn(ses::kExactSites, 0.8);
    const std::vector<float> u(ses::kExactSites, 0.5f);
    bool pass = reports_faults(ctx, "spin upload",
                               [&] { return ex.upload(st.c); });
    pass = reports_faults(ctx, "spin step", [&] { return ex.step(1); }) && pass;
    pass = reports_faults(ctx, "spin chebyshev_step",
                          [&] { return ex.chebyshev_step(0.016); }) &&
           pass;
    pass = reports_faults(ctx, "spin download_state",
                          [&] { return ex.download_state(); }) &&
           pass;
    pass = reports_faults(ctx, "spin mf upload",
                          [&] { return mf.upload(up, dn); }) &&
           pass;
    pass = reports_faults(ctx, "spin mf step", [&] { return mf.step(2); }) &&
           pass;
    pass = reports_faults(ctx, "spin mf measure",
                          [&] { return mf.measure(0.0, 0.0, 1.0, u.data()); }) &&
           pass;
    const std::vector<std::complex<double>> short_state(3);
    const bool sized = !ex.upload(short_state) && !mf.upload(short_state, dn);
    ex.destroy();
    mf.destroy();
    if (!sized) {
        std::printf("fault spin batch: short state accepted  [FAIL]\n");
    }
    return pass && sized;
}

// project_psi: a failed deposit reports false and leaves no amplitude to read
// (NaN, never the previous deposit's): no index, a refused begin (no latch),
// the project seam (waits through other one-shots for the deposit's begin),
// a failed submit (latched). The next deposit reads the same amplitude again.
bool check_fault_project_psi(ses_vk::DeviceContext& ctx) {
    const char* name = "fault project_psi";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    const ses::RadialGrid rg{8.0, 200};
    std::vector<double> u(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        const double r = rg.r(i);
        u[static_cast<std::size_t>(i)] = r * std::exp(-r);
    }
    const auto unread = [&e, &u] {
        const std::complex<double> a = e.project_amplitude(u, 0, 0);
        return std::isnan(a.real()) && std::isnan(a.imag());
    };
    const bool no_index = !e.project_psi() && unread();
    const ses::RadialBinIndex idx = ses::build_radial_bin_index(rig.g, rg);
    if (!e.set_projection_index(idx.sorted_cell, idx.bin_off, rg.n, rg.h(),
                                1)) {
        std::printf("%s: set_projection_index FAIL\n", name);
        e.destroy();
        return false;
    }
    const bool first = e.project_psi();
    const std::complex<double> a0 = e.project_amplitude(u, 0, 0);
    const bool read = first && std::isfinite(a0.real()) &&
                      std::isfinite(a0.imag()) && std::abs(a0) > 0.0;

    ctx.fault.begin = true;
    const bool begin_refused = !e.project_psi();
    const bool begin_consumed = !ctx.fault.begin;
    ctx.fault.begin = false;
    const bool begin_latched = take_latch(ctx);
    const bool begin_unread = unread();

    ctx.fault.project = true;
    const ses_vk::Engine::NormPeak np = e.norm_and_peak();
    const bool seam_waited = np.ok && ctx.fault.project && !ctx.fault.begin;
    const bool seam_refused = !e.project_psi();
    const bool seam_consumed = !ctx.fault.project && !ctx.fault.begin;
    ctx.fault.project = false;
    ctx.fault.begin = false;
    const bool seam_latched = take_latch(ctx);
    const bool seam_unread = unread();

    ctx.fault.submit_fail_after = 0;
    const bool submit_refused = !e.project_psi();
    const bool submit_consumed = ctx.fault.submit_fail_after < 0;
    ctx.fault.submit_fail_after = -1;
    const bool submit_latched = take_latch(ctx);
    const bool submit_unread = unread();

    const bool again = e.project_psi();
    const std::complex<double> a1 = e.project_amplitude(u, 0, 0);
    e.destroy();
    const bool same = again && a1 == a0;
    const bool pass = no_index && read && begin_refused && begin_consumed &&
                      !begin_latched && begin_unread && seam_waited &&
                      seam_refused && seam_consumed && !seam_latched &&
                      seam_unread && submit_refused && submit_consumed &&
                      submit_latched && submit_unread && same;
    std::printf("%s (raw Vulkan): no index refused+unread %d; read %d; begin "
                "refused %d consumed %d latched %d unread %d; seam waited %d "
                "refused %d consumed %d latched %d unread %d; submit refused "
                "%d consumed %d latched %d unread %d; next deposit same %d  "
                "[%s]\n",
                name, no_index, read, begin_refused, begin_consumed,
                begin_latched, begin_unread, seam_waited, seam_refused,
                seam_consumed, seam_latched, seam_unread, submit_refused,
                submit_consumed, submit_latched, submit_unread, same,
                pass ? "PASS" : "FAIL");
    return pass;
}

// project_psi: a deposit is read only under the index it was made on and only
// while the engine lives -- a new index and destroy() each leave every
// amplitude NaN until the next deposit.
bool check_project_psi_invalidate(ses_vk::DeviceContext& ctx) {
    const char* name = "project_psi invalidate";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    const ses::RadialGrid rg{8.0, 200};
    std::vector<double> u(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        const double r = rg.r(i);
        u[static_cast<std::size_t>(i)] = r * std::exp(-r);
    }
    const auto unread = [&e, &u] {
        const std::complex<double> a = e.project_amplitude(u, 0, 0);
        return std::isnan(a.real()) && std::isnan(a.imag());
    };
    const ses::RadialBinIndex idx = ses::build_radial_bin_index(rig.g, rg);
    const auto index = [&e, &idx, &rg] {
        return e.set_projection_index(idx.sorted_cell, idx.bin_off, rg.n,
                                      rg.h(), 1);
    };
    if (!index()) {
        std::printf("%s: set_projection_index FAIL\n", name);
        e.destroy();
        return false;
    }
    const bool first = e.project_psi();
    const std::complex<double> a0 = e.project_amplitude(u, 0, 0);
    const bool read = first && std::isfinite(a0.real()) &&
                      std::isfinite(a0.imag()) && std::abs(a0) > 0.0;

    const bool reindexed = index();
    const bool reindex_unread = unread();
    const bool again = e.project_psi();
    const std::complex<double> a1 = e.project_amplitude(u, 0, 0);
    const bool same = again && a1 == a0;

    e.destroy();
    const bool destroy_unread = unread();
    const bool pass =
        read && reindexed && reindex_unread && same && destroy_unread;
    std::printf("%s (raw Vulkan): read %d; new index %d unread %d; next "
                "deposit same %d; destroyed unread %d  [%s]\n",
                name, read, reindexed, reindex_unread, same, destroy_unread,
                pass ? "PASS" : "FAIL");
    return pass;
}

// Lattice2DEngine::set_lattice: a wrong-size potential must be refused without
// mutating the lattice -- the next steps equal an engine that never saw it.
bool check_lattice2d_size_guard(ses_vk::DeviceContext& ctx) {
    const char* name = "lattice2d size guard";
    const ses::Grid1D axis{-10.0, 10.0, 64};
    const ses::Grid3D g{axis, axis, ses::Grid1D{0.0, 2.0, 1}};
    const std::vector<double> v = planar_bowl_potential(g);
    const double dt = 0.01;
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.5, 0.0, 0.0}, ses::Vec3d{2.0, 2.0, 2.0},
        ses::Vec3d{0.0, 0.3, 0.0});
    ses_vk::Lattice2DEngine a;
    ses_vk::Lattice2DEngine b;
    if (!a.initialize(ctx) || !b.initialize(ctx)) {
        std::printf("%s: init FAIL\n", name);
        return false;
    }
    const bool built = a.set_lattice(g, v, dt) && b.set_lattice(g, v, dt);
    if (!built) {
        // No lattice: step() below would dispatch through sets never wired.
        std::printf("%s: set_lattice FAIL\n", name);
        return false;
    }
    const bool sent = a.upload(psi0.data()) && b.upload(psi0.data());
    const std::vector<double> wrong(v.size() * 2, 0.0);  // size mismatch
    const bool refused = !a.set_lattice(g, wrong, dt);  // must be refused
    const bool still_ready = refused && a.ready();
    a.step(5);
    b.step(5);
    const bool got_a = a.download();
    const bool got_b = b.download();
    const std::size_t n = static_cast<std::size_t>(g.size()) * 2;
    const bool equal = sent && got_a && got_b &&
                       std::equal(a.state(), a.state() + n, b.state());
    a.destroy();
    b.destroy();
    const bool pass = still_ready && equal;
    std::printf("%s (raw Vulkan): ready %d, 5 steps bitwise equal %d  [%s]\n",
                name, still_ready, equal, pass ? "PASS" : "FAIL");
    return pass;
}


// ---- H2+ Ehrenfest rotor kernels (CPU oracle: ses.rotor / ses.emission) ---

struct RotorRig {
    ses::Grid3D g{ses::Grid1D{-8.0, 8.0, 64}, ses::Grid1D{-8.0, 8.0, 64},
                  ses::Grid1D{-8.0, 8.0, 64}};
    double R = 2.0;
    // Generic tilt: nuclei off the grid points (no lattice-symmetric shortcuts).
    ses::Vec3d n = ses::normalized(ses::Vec3d{0.61, 0.13, 0.78});
    double dt = 0.01;
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{0.3, -0.2, 0.2}, ses::Vec3d{1.0, 1.0, 1.0}, ses::Vec3d{});

    std::vector<ses::Vec3d> centers() const {
        return {(0.5 * R) * n, (-0.5 * R) * n};
    }
    bool boot(ses_vk::DeviceContext& ctx, ses_vk::Engine& e, const char* name) {
        ses::normalize(psi0);
        const std::vector<double> flat(static_cast<std::size_t>(g.size()), 0.0);
        if (!e.initialize(ctx, g, ses_vk::engine_blobs(64), flat, dt,
                          psi0.data())) {
            std::printf("%s: engine init FAIL\n", name);
            return false;
        }
        return true;
    }
};

double rel_err(ses::Vec3d got, ses::Vec3d want) {
    const double m = ses::length(want);
    const double e = ses::length(got - want);
    return m > 0.0 ? e / m : e;
}

// set_two_center_potential: the engine boots on a FLAT potential; after the
// GPU rebuild, 20 real-time steps must match the CPU split-operator built
// from ses::regularized_coulomb_potential at the same tilted axis.
bool check_engine_two_center_potential(ses_vk::DeviceContext& ctx) {
    const char* name = "engine two-center potential";
    RotorRig rig;
    ses_vk::Engine engine;
    if (!rig.boot(ctx, engine, name)) {
        return false;
    }
    if (!engine.set_two_center_potential(rig.R, rig.n)) {
        std::printf("%s (raw Vulkan): set_two_center_potential FAIL\n", name);
        return false;
    }
    engine.step(20);
    std::vector<float> gpu;
    if (!engine.readback(gpu)) {
        std::printf("%s (raw Vulkan): readback FAIL\n", name);
        return false;
    }
    engine.destroy();
    const std::vector<double> v =
        ses::regularized_coulomb_potential(rig.g, 1.0, rig.centers());
    const ses::SplitOperator3D prop{rig.g, v, rig.dt};
    ses::Field3D cpu = rig.psi0;
    prop.step(cpu, 20);
    const ErrStats cmp = compare_interleaved(gpu, cpu.data());
    const double tol = cmp.tol();
    const bool pass = cmp.max_err < tol;
    std::printf("%s (raw Vulkan): 20 steps max |gpu - cpu| = %.3e (tol %.3e)  "
                "[%s]\n",
                name, cmp.max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// two_center_forces: per-nucleus <psi| grad V_k |psi> vs the CPU analytic
// ses::coulomb_mean_force (the exact -dE/dc of the lattice energy), and the
// derived torque vs ses::rotor_torque (the -dE/dtheta-validated core).
bool check_engine_two_center_forces(ses_vk::DeviceContext& ctx) {
    const char* name = "engine two-center forces";
    RotorRig rig;
    ses_vk::Engine engine;
    if (!rig.boot(ctx, engine, name)) {
        return false;
    }
    const ses_vk::Engine::NuclearForces f =
        engine.two_center_forces(rig.R, rig.n);
    engine.destroy();
    if (!f.ok) {
        std::printf("%s (raw Vulkan): two_center_forces FAIL\n", name);
        return false;
    }
    const ses::Vec3d c1 =
        ses::coulomb_mean_force(rig.psi0, (0.5 * rig.R) * rig.n, 1.0);
    const ses::Vec3d c2 =
        ses::coulomb_mean_force(rig.psi0, (-0.5 * rig.R) * rig.n, 1.0);
    const ses::Vec3d tau_gpu = (0.5 * rig.R) * ses::cross(rig.n, f.f1 - f.f2);
    const ses::Vec3d tau_cpu = ses::rotor_torque(rig.psi0, rig.R, rig.n);
    const double r1 = rel_err(f.f1, c1);
    const double r2 = rel_err(f.f2, c2);
    const double rt = rel_err(tau_gpu, tau_cpu);
    const bool pass = r1 < 1e-4 && r2 < 1e-4 && rt < 1e-4;
    std::printf("%s (raw Vulkan): rel err F1 %.3e, F2 %.3e, torque %.3e  [%s]\n",
                name, r1, r2, rt, pass ? "PASS" : "FAIL");
    return pass;
}

// Direct V parity: the GPU-built two-center potential read back cell by cell
// against the CPU builder (float32 Si: ~1e-6 Ha; the step contract above
// would only notice ~1e-3).
bool check_engine_two_center_potential_values(ses_vk::DeviceContext& ctx) {
    const char* name = "engine two-center potential values";
    RotorRig rig;
    ses_vk::Engine engine;
    if (!rig.boot(ctx, engine, name)) {
        return false;
    }
    std::vector<float> gpu;
    if (!engine.set_two_center_potential(rig.R, rig.n) ||
        !engine.readback_potential(gpu)) {
        std::printf("%s (raw Vulkan): build/readback FAIL\n", name);
        return false;
    }
    engine.destroy();
    const std::vector<double> cpu =
        ses::regularized_coulomb_potential(rig.g, 1.0, rig.centers());
    if (gpu.size() != cpu.size()) {  // before the loop indexes gpu[i]
        std::printf("%s (raw Vulkan): readback size %zu != %zu  [FAIL]\n",
                    name, gpu.size(), cpu.size());
        return false;
    }
    double max_err = 0.0;
    double max_mag = 0.0;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(gpu[i]) - cpu[i]));
        max_mag = std::max(max_mag, std::abs(cpu[i]));
    }
    const double tol = 2e-5;  // abs, Ha; |V| <= 2/h = 8 here, float32 Si ~1e-6
    const bool pass = max_err < tol;
    std::printf("%s (raw Vulkan): max |V_gpu - V_cpu| = %.3e Ha (|V| <= %.2f, "
                "tol %.1e)  [%s]\n",
                name, max_err, max_mag, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// Rotating batch: with a two-center SCHEDULE armed, the batch rebuilds V at
// every kick from the scheduled axes (boundary-sampled Strang: half V(n_0),
// [drift, full V(n_k)], drift, half V(n_N)); afterwards V stays at n_N. Oracle
// = the CPU kick/drift primitives composed the same way, then two frozen
// steps at n_N.
bool check_engine_two_center_rotating_batch(ses_vk::DeviceContext& ctx) {
    const char* name = "engine two-center rotating batch";
    RotorRig rig;
    ses_vk::Engine engine;
    if (!rig.boot(ctx, engine, name)) {
        return false;
    }
    const int n = 8;
    const double dth = 0.02;  // rad per step about x-hat
    std::vector<ses::Vec3d> axes;
    ses::RigidRotor rot{rig.n, ses::Vec3d{1.0, 0.0, 0.0}, 1.0 / dth};
    for (int k = 0; k < n; ++k) {
        ses::rotor_step(rot, ses::Vec3d{}, rig.dt);  // |omega| dt = dth
        axes.push_back(rot.n);
    }
    if (!engine.set_two_center_potential(rig.R, rig.n) ||
        !engine.set_two_center_schedule(rig.R, axes)) {
        std::printf("%s (raw Vulkan): schedule FAIL\n", name);
        return false;
    }
    engine.step(n);
    engine.step(2);  // frozen at n_N
    std::vector<float> gpu;
    if (!engine.readback(gpu)) {
        std::printf("%s (raw Vulkan): readback FAIL\n", name);
        return false;
    }
    engine.destroy();
    auto potential = [&](ses::Vec3d ax) {
        return ses::regularized_coulomb_potential(
            rig.g, 1.0, std::vector<ses::Vec3d>{(0.5 * rig.R) * ax,
                                                (-0.5 * rig.R) * ax});
    };
    const ses::SplitOperator3D prop{rig.g, potential(rig.n), rig.dt};
    ses::Field3D cpu = rig.psi0;
    prop.kick(cpu, potential(rig.n), 0.5 * rig.dt);
    for (int k = 0; k < n; ++k) {
        prop.drift(cpu);
        prop.kick(cpu, potential(axes[static_cast<std::size_t>(k)]),
                  k + 1 < n ? rig.dt : 0.5 * rig.dt);
    }
    const ses::SplitOperator3D frozen{rig.g, potential(axes.back()), rig.dt};
    frozen.step(cpu, 2);
    const ErrStats cmp = compare_interleaved(gpu, cpu.data());
    const double tol = cmp.tol();
    const bool pass = cmp.max_err < tol;
    std::printf("%s (raw Vulkan): 8 turning + 2 frozen steps max |gpu - cpu| = "
                "%.3e (tol %.3e)  [%s]\n",
                name, cmp.max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// Batched Lattice2DEngine::step_and_tap_column must reproduce step-by-step
// step(1) + download() bitwise on both the tapped column history and final psi.
bool check_lattice2d_column_tap(ses_vk::DeviceContext& ctx) {
    const ses::Grid3D g{ses::Grid1D{-6.0, 6.0, 32},
                        ses::Grid1D{-6.0, 6.0, 32},
                        ses::Grid1D{-1.0, 1.0, 1}};
    std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    for (int j = 0; j < 32; ++j) {
        for (int i = 14; i <= 16; ++i) {
            if (std::abs(j - 16) <= 2) {
                v[static_cast<std::size_t>(j * 32 + i)] = 8.0;
            }
        }
    }
    const std::vector<double> mask = ses::quadratic_cap_mask(g, 1.5, 2.0, 0.02);
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{-2.5, 0.2, 0.0}, ses::Vec3d{1.1, 1.4, 1.0},
        ses::Vec3d{1.5, 0.0, 0.0});
    constexpr int kSteps = 12;
    constexpr int kCol = 24;

    ses_vk::Lattice2DEngine ref;
    ses_vk::Lattice2DEngine bat;
    if (!ref.initialize(ctx) || !ref.set_lattice(g, v, 0.02) ||
        !ref.set_solenoid(0.7, 0.0, 0.0) || !ref.set_absorber(mask) ||
        !ref.upload(psi0.data()) ||
        !bat.initialize(ctx) || !bat.set_lattice(g, v, 0.02) ||
        !bat.set_solenoid(0.7, 0.0, 0.0) || !bat.set_absorber(mask) ||
        !bat.upload(psi0.data())) {
        std::printf("lattice2d column tap: setup FAIL\n");
        return false;
    }

    std::vector<float> ref_taps(static_cast<std::size_t>(kSteps * 32 * 2));
    for (int s = 0; s < kSteps; ++s) {
        ref.step(1);
        if (!ref.download()) {
            return false;
        }
        const float* st = ref.state();
        for (int j = 0; j < 32; ++j) {
            ref_taps[static_cast<std::size_t>((s * 32 + j) * 2)] =
                st[(j * 32 + kCol) * 2];
            ref_taps[static_cast<std::size_t>((s * 32 + j) * 2 + 1)] =
                st[(j * 32 + kCol) * 2 + 1];
        }
    }
    std::vector<float> bat_taps;
    if (!bat.step_and_tap_column(kSteps, kCol, bat_taps)) {
        std::printf("lattice2d column tap: batch FAIL\n");
        return false;
    }
    const bool taps_eq = (bat_taps.size() == ref_taps.size()) &&
                         std::memcmp(bat_taps.data(), ref_taps.data(),
                                     ref_taps.size() * sizeof(float)) == 0;
    const bool state_eq =
        std::memcmp(bat.state(), ref.state(),
                    static_cast<std::size_t>(g.size()) * 2u * sizeof(float)) ==
        0;
    const bool pass = taps_eq && state_eq;
    std::printf("lattice2d batched column tap (raw Vulkan): taps_bitwise=%d "
                "state_bitwise=%d  [%s]\n",
                taps_eq ? 1 : 0, state_eq ? 1 : 0, pass ? "PASS" : "FAIL");
    return pass;
}

// Batched Engine::step_and_tally must match the CPU double SplitOperator3D +
// pre-absorber CAP flux tally oracle on a planar 64x64x1 scattering grid.
bool check_engine_weighted_tally(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D ax{-8.0, 8.0, 64};
    const ses::Grid3D g{ax, ax, ses::Grid1D{-1.0, 1.0, 1}};
    constexpr double kDt = 0.03;
    constexpr double kWallHi = 0.5;
    std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    for (int j = 0; j < 64; ++j) {
        for (int i = 0; i < 64; ++i) {
            const double x = g.x.coord(i);
            const double y = g.y.coord(j);
            if (x >= 0.0 && x <= kWallHi && std::abs(y) > 2.0) {
                v[static_cast<std::size_t>(j * 64 + i)] = 12.0;
            }
        }
    }
    const std::vector<double> cap = ses::quadratic_cap_mask(g, 2.5, 3.0, kDt);
    const double cell = g.cell_volume();
    std::vector<double> tally_w(cap.size(), 0.0);
    for (int j = 0; j < 64; ++j) {
        for (int i = 0; i < 64; ++i) {
            const std::size_t c = static_cast<std::size_t>(j * 64 + i);
            if (cap[c] < 1.0 && g.x.coord(i) > kWallHi) {
                tally_w[c] = (1.0 - cap[c] * cap[c]) * cell;
            }
        }
    }
    ses::Field3D cpu = ses::gaussian_wavepacket(
        g, ses::Vec3d{-2.5, 0.0, 0.0}, ses::Vec3d{1.1, 2.2, 1.0},
        ses::Vec3d{3.5, 0.0, 0.0});
    ses_vk::Engine eng;
    ses_vk::Engine eng_split;
    if (!eng.initialize(ctx, g, ses_vk::engine_blobs(64), v, kDt, cpu.data()) ||
        !eng.set_absorber(cap) || !eng.set_tally_weights(tally_w) ||
        !eng_split.initialize(ctx, g, ses_vk::engine_blobs(64), v, kDt,
                              cpu.data()) ||
        !eng_split.set_absorber(cap) || !eng_split.set_tally_weights(tally_w)) {
        std::printf("engine weighted tally: setup FAIL\n");
        return false;
    }

    constexpr int kSteps = 120;
    double gpu_tally = 0.0;
    std::vector<float> gpu_psi;
    double split_a = 0.0;
    double split_b = 0.0;
    std::vector<float> split_psi;
    if (!eng.step_and_tally(kSteps, {.absorb = true}, &gpu_tally) ||
        !eng.readback(gpu_psi) ||
        !eng_split.step_and_tally(50, {.absorb = true}, &split_a) ||
        !eng_split.step_and_tally(kSteps - 50, {.absorb = true}, &split_b) ||
        !eng_split.readback(split_psi)) {
        std::printf("engine weighted tally: step_and_tally FAIL\n");
        return false;
    }
    const double split_diff = std::abs(gpu_tally - (split_a + split_b));
    const bool split_psi_eq = (gpu_psi == split_psi);

    const ses::SplitOperator3D prop{g, v, kDt};
    double cpu_tally = 0.0;
    for (int s = 0; s < kSteps; ++s) {
        prop.step(cpu, 1);
        for (std::size_t c = 0; c < cap.size(); ++c) {
            if (tally_w[c] > 0.0) {
                cpu_tally += std::norm(cpu.data()[c]) * tally_w[c];
            }
            cpu.data()[c] *= cap[c];
        }
    }
    const ErrStats cmp = compare_interleaved(gpu_psi.data(), cpu.data());
    const double tally_err = std::abs(gpu_tally - cpu_tally);
    const bool pass = cmp.max_err < cmp.tol(2e-4, 5e-5) && tally_err < 1e-4 &&
                      cpu_tally > 0.1 && split_diff <= 1e-12 && split_psi_eq;
    std::printf("engine batched weighted tally (raw Vulkan): tally=%.6f vs "
                "cpu=%.6f (|diff|=%.2e), split_diff=%.2e, psi_eq=%d, "
                "psi |diff|=%.2e  [%s]\n",
                gpu_tally, cpu_tally, tally_err, split_diff,
                split_psi_eq ? 1 : 0, cmp.max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// Fixed-size reductions read back more bytes than a tiny grid's field: they
// must fit the staging buffer, or they overwrite its neighbours (the engine's
// own UBOs), and the next step propagates garbage.
bool check_engine_small_grid_readback(ses_vk::DeviceContext& ctx) {
    const char* name = "engine small-grid readback";
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const double dt = 0.02;
    const auto step_err = [&](const ses::Grid3D& g, auto&& reduce) {
        const std::vector<double> v =
            ses::harmonic_potential(g, 1.0, ses::Vec3d{});
        ses::Field3D cpu = ses::gaussian_wavepacket(
            g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{1.2, 1.2, 1.2},
            ses::Vec3d{0.0, 0.5, 0.0});
        ses_vk::Engine e;
        std::vector<float> gpu;
        if (!e.initialize(ctx, g, engine_blobs_8(), v, dt, cpu.data()) ||
            !reduce(e)) {
            return 1e9;
        }
        e.step(20);
        if (!e.readback(gpu)) {
            return 1e9;
        }
        ses::SplitOperator3D{g, v, dt}.step(cpu, 20);
        return compare_interleaved(gpu, cpu.data()).max_err;
    };
    const double planar = step_err(
        ses::Grid3D{axis, axis, ses::Grid1D{-1.0, 1.0, 1}},
        [](ses_vk::Engine& e) { return e.norm_and_peak().ok; });
    const double cubic = step_err(
        ses::Grid3D{axis, axis, axis}, [](ses_vk::Engine& e) {
            return e.two_center_forces(2.0, ses::Vec3d{0.0, 0.0, 1.0}).ok;
        });
    const bool pass = planar < 1e-4 && cubic < 1e-4;
    std::printf("%s (raw Vulkan): 20 steps after the reduction, 8x8x1 err "
                "%.3e, 8^3 err %.3e  [%s]\n",
                name, planar, cubic, pass ? "PASS" : "FAIL");
    return pass;
}

// A refused staging regrow must leave the old staging buffer usable: the
// fixed-size reductions do not regrow it themselves.
bool check_fault_staging_regrow(ses_vk::DeviceContext& ctx) {
    const char* name = "fault staging regrow";
    if (ctx.validation_active) {
        std::printf("%s: the refused allocation is itself a validation error "
                    "-- skipped\n", name);
        return true;
    }
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false) || !e.mc_prepare(16)) {
        std::printf("%s: setup FAIL\n", name);
        return false;
    }
    const double before = e.norm_and_peak().sum;
    std::vector<float> sink;
    // 108 B per triangle x 2^31: no host heap holds it.
    const bool refused =
        !e.mc_read_vertices(sink, std::numeric_limits<int>::max());
    std::printf("%s: regrow refused %d\n", name, refused);
    std::fflush(stdout);
    const ses_vk::Engine::NormPeak np = e.norm_and_peak();
    const bool pass = refused && np.ok && np.sum == before;
    std::printf("%s (raw Vulkan): norm %.6f -> %.6f  [%s]\n", name, before,
                np.sum, pass ? "PASS" : "FAIL");
    return pass;
}

// dV belongs to the grid: the fused renormalization (baked at initialize) and
// every host readout must agree whatever the relax-table caller passes.
bool check_engine_relax_cell_volume(ses_vk::DeviceContext& ctx) {
    const char* name = "engine relax cell volume";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    const double before = e.norm_and_peak().sum;
    const double wrong_dv = 2.0 * rig.g.cell_volume();
    if (!e.set_relax_tables(rig.relaxer.half_potential_weight(), rig.dtau,
                            wrong_dv)) {
        std::printf("%s: set_relax_tables FAIL\n", name);
        return false;
    }
    const double after = e.norm_and_peak().sum;
    e.relax_step(3);
    const double relaxed = e.norm_and_peak().sum;
    const bool pass = after == before && std::abs(relaxed - 1.0) < 1e-5;
    std::printf("%s (raw Vulkan): norm %.6f -> %.6f, after relax %.6f  [%s]\n",
                name, before, after, relaxed, pass ? "PASS" : "FAIL");
    return pass;
}

// scale / add_state_into_psi: a refused begin does not latch device_lost, so
// the return value is the only witness. relax_deflated_step({h}, 1) opens five
// one-shots (body, <phi|psi>, subtract, norm, scale): whichever is refused,
// no stats.
bool check_fault_psi_ops_begin(ses_vk::DeviceContext& ctx) {
    const char* name = "fault psi ops begin";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, true)) {
        return false;
    }
    const int h = e.create_state_buffer(rig.psi0.data());
    if (h < 0) {
        std::printf("%s: create_state_buffer FAIL\n", name);
        return false;
    }
    ctx.fault.begin = true;
    const bool scale_failed = !e.scale(2.0f);
    ctx.fault.begin = true;
    const bool add_failed = !e.add_state_into_psi(h, 0.5, 0.0);
    const bool bad_handle = !e.add_state_into_psi(-1, 0.5, 0.0);
    const bool ran = e.add_state_into_psi(h, 0.5, 0.0) && e.scale(0.5f);

    constexpr int kOneShots = 5;
    int silent = 0;
    for (int nth = 0; nth < kOneShots; ++nth) {
        ctx.fault.begin_fail_after = nth;
        const ses_vk::Engine::RelaxStats st = e.relax_deflated_step({h}, 1);
        const bool consumed = ctx.fault.begin_fail_after < 0;
        ctx.fault.begin_fail_after = -1;
        if (!consumed || st.energy != 0.0 || st.peak != 0.0) {
            std::printf("%s: refused one-shot #%d still reports %.3g/%.3g\n",
                        name, nth, st.energy, st.peak);
            ++silent;
        }
    }
    const bool latched = take_latch(ctx);
    const bool pass = scale_failed && add_failed && bad_handle && ran &&
                      silent == 0 && !latched;
    std::printf("%s (raw Vulkan): scale %d, add %d, bad handle %d reported; "
                "clean calls %d; deflated relax silent on %d of %d  [%s]\n",
                name, scale_failed, add_failed, bad_handle, ran, silent,
                kOneShots, pass ? "PASS" : "FAIL");
    return pass;
}

// Flow velocity under B: v(B) - v(0) = (B x r)/2 (symmetric gauge about the
// box origin, ses.magnetic), scaled by 1/m. Differences of two read-backs, so
// the contract does not depend on the gradient stencil.
bool check_engine_flow_velocity_b(ses_vk::DeviceContext& ctx) {
    const char* name = "engine flow velocity B";
    const ses::Grid3D g{ses::Grid1D{-4.0, 4.0, 8}, ses::Grid1D{-3.0, 5.0, 8},
                        ses::Grid1D{-6.0, 2.0, 8}};
    const std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{0.5, 1.0, -2.0}, ses::Vec3d{2.0, 2.0, 2.0},
        ses::Vec3d{0.3, -0.4, 0.2});
    constexpr double kB = 0.2;
    constexpr double kTol = 2e-3;  // two rgba16f quantizations of |v| < 2
    bool pass = true;
    for (const double mass : {1.0, 2.0}) {
        ses_vk::Engine e;
        if (!e.initialize(ctx, g, engine_blobs_8(), v, 0.02, psi0.data(),
                          mass)) {
            std::printf("%s: engine init FAIL\n", name);
            return false;
        }
        const auto read = [&](std::vector<std::uint16_t>& out) {
            return e.write_psi_to_volume() && e.readback_flow_velocity(out) &&
                   out.size() == 4 * static_cast<std::size_t>(g.size());
        };
        std::vector<std::uint16_t> v0;
        std::vector<std::uint16_t> vb;
        if (!read(v0)) {
            std::printf("%s: readback FAIL\n", name);
            return false;
        }
        const std::size_t center = 4 * static_cast<std::size_t>(g.flat(4, 4, 4));
        const double carrier = f16_bits_to_f32(v0[center]);  // ~ k_x / m
        double max_err = 0.0;
        double max_a = 0.0;
        for (const ses::Vec3d b : {ses::Vec3d{kB, 0.0, 0.0},
                                   ses::Vec3d{0.0, kB, 0.0},
                                   ses::Vec3d{0.0, 0.0, -kB}}) {
            e.set_flow_magnetic_field(b);
            if (!read(vb)) {
                std::printf("%s: readback FAIL\n", name);
                return false;
            }
            for (int k = 0; k < 8; ++k) {
                for (int j = 0; j < 8; ++j) {
                    for (int i = 0; i < 8; ++i) {
                        const ses::Vec3d r{g.x.coord(i), g.y.coord(j),
                                           g.z.coord(k)};
                        const ses::Vec3d a = (0.5 / mass) * ses::cross(b, r);
                        const double want[3] = {a.x, a.y, a.z};
                        const std::size_t o =
                            4 * static_cast<std::size_t>(g.flat(i, j, k));
                        for (std::size_t c = 0; c < 3; ++c) {
                            const double dv = f16_bits_to_f32(vb[o + c]) -
                                              f16_bits_to_f32(v0[o + c]);
                            max_err = std::max(max_err, std::abs(dv - want[c]));
                            max_a = std::max(max_a, std::abs(want[c]));
                        }
                    }
                }
            }
        }
        e.set_flow_magnetic_field(ses::Vec3d{});
        const bool restored = read(vb) && vb == v0;
        const bool ok = max_err < kTol && restored &&
                        carrier > 0.2 / mass && carrier < 0.31 / mass;
        std::printf("%s (raw Vulkan): m=%.0f max |dv - (B x r)/2m| = %.3e "
                    "(|A/m| up to %.3f), B=0 restored %d, v_x(center) %.3f  "
                    "[%s]\n",
                    name, mass, max_err, max_a, restored, carrier,
                    ok ? "PASS" : "FAIL");
        pass = ok && pass;
    }
    return pass;
}

// The driven batch with the absorber: interior kicks, potential half-kicks and
// the mask are all position-diagonal, so any merging must reproduce the CPU
// step sequence, and a batch must equal its one-step pieces.
bool check_engine_driven_absorb(ses_vk::DeviceContext& ctx) {
    const char* name = "engine driven absorb";
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const double t0 = 1.3;
    constexpr int kSteps = 20;
    const ses::SplitOperator3D cpu_prop{g, v, dt};
    const std::vector<double> mask = ses::quadratic_cap_mask(g, 1.5, 3.0, dt);
    const ses::DipoleDrive drive{ses::Vec3d{0.3, -0.2, 1.0}, 0.5, 0.6};
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{1.2, 1.2, 1.2},
        ses::Vec3d{0.0, 0.5, 0.0});
    ses::Field3D cpu = psi0;
    for (int s = 0; s < kSteps; ++s) {
        ses::driven_step(cpu, cpu_prop, drive, t0 + s * dt, 1);
        for (std::size_t c = 0; c < mask.size(); ++c) {
            cpu.data()[c] *= mask[c];
        }
    }
    bool pass = true;
    for (const int batch : {kSteps, 1}) {
        ses_vk::Engine e;
        if (!e.initialize(ctx, g, engine_blobs_8(), v, dt, psi0.data()) ||
            !e.set_absorber(mask)) {
            std::printf("%s: setup FAIL\n", name);
            return false;
        }
        for (int s = 0; s < kSteps; s += batch) {
            e.driven_step(drive, t0 + s * dt, dt, batch, {.absorb = true});
        }
        std::vector<float> gpu;
        if (!e.readback(gpu)) {
            std::printf("%s: readback FAIL\n", name);
            return false;
        }
        const ErrStats cmp = compare_interleaved(gpu, cpu.data());
        const bool ok = cmp.max_err < 1e-5;
        std::printf("%s (raw Vulkan): batches of %d, max |gpu - cpu| = %.3e "
                    "(tol 1e-5)  [%s]\n",
                    name, batch, cmp.max_err, ok ? "PASS" : "FAIL");
        pass = ok && pass;
    }
    return pass;
}

// Flow velocity of a plane wave = k/m at every resolvable k (sin(kh)/h folds
// back past kh = pi/2); a real state with a node between two cells stays at
// rest (the pi phase jump across the node is not momentum).
bool check_engine_flow_velocity_plane_wave(ses_vk::DeviceContext& ctx) {
    const char* name = "engine flow velocity plane wave";
    FaultRig rig;  // h = 1
    const double q = 2.0 * 3.14159265358979323846 / 8.0;
    const ses::Vec3d k0{3.0 * q, 0.0, -2.0 * q};  // |k| = 2.83 < the 3.0 clamp
    ses::Field3D wave = rig.psi0;
    ses::Field3D node = rig.psi0;
    for (int k = 0; k < 8; ++k) {
        for (int j = 0; j < 8; ++j) {
            for (int i = 0; i < 8; ++i) {
                const ses::Vec3d r{rig.g.x.coord(i), rig.g.y.coord(j),
                                   rig.g.z.coord(k)};
                const std::size_t c =
                    static_cast<std::size_t>(rig.g.flat(i, j, k));
                wave.data()[c] = 0.05 * std::polar(1.0, ses::dot(k0, r));
                node.data()[c] = 0.1 * (r.x + 0.5) *
                                 std::exp(-0.1 * ses::dot(r, r));
            }
        }
    }
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    // Interior cells only: the stencil is one-sided at the box faces.
    const auto max_err = [&](const ses::Field3D& psi, const ses::Vec3d& want) {
        std::vector<std::uint16_t> v;
        if (!e.upload_state(psi.data()) || !e.write_psi_to_volume() ||
            !e.readback_flow_velocity(v)) {
            return 1e9;
        }
        const double w[3] = {want.x, want.y, want.z};
        double worst = 0.0;
        for (int k = 1; k < 7; ++k) {
            for (int j = 1; j < 7; ++j) {
                for (int i = 1; i < 7; ++i) {
                    const std::size_t o =
                        4 * static_cast<std::size_t>(rig.g.flat(i, j, k));
                    for (std::size_t c = 0; c < 3; ++c) {
                        worst = std::max(
                            worst, std::abs(f16_bits_to_f32(v[o + c]) - w[c]));
                    }
                }
            }
        }
        return worst;
    };
    const double wave_err = max_err(wave, k0);
    const double node_err = max_err(node, ses::Vec3d{});
    const bool pass = wave_err < 2e-3 && node_err < 1e-6;
    std::printf("%s (raw Vulkan): kh = (2.36, 0, -1.57) max |v - k| = %.3e; "
                "real state with a node max |v| = %.3e  [%s]\n",
                name, wave_err, node_err, pass ? "PASS" : "FAIL");
    return pass;
}

// Interfering waves with nodes closer than two cells: the Bohmian velocity of
// a + b reflected wave, zero for a real state even when both links cross a
// node, and the carrier k next to an exact zero of the amplitude.
bool check_engine_flow_velocity_nodes(ses_vk::DeviceContext& ctx) {
    const char* name = "engine flow velocity nodes";
    FaultRig rig;  // h = 1
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    const double k = 0.75 * 3.14159265358979323846;
    constexpr double kR = 0.1;  // every |v| below the 3.0 clamp
    const std::complex<double> phase = std::polar(0.05, 0.7);
    // Largest |v - (want(x), 0, 0)| of psi(x) over the interior cells.
    const auto max_err = [&](const auto& psi, const auto& want) {
        ses::Field3D f = rig.psi0;
        for (int c = 0; c < rig.g.size(); ++c) {
            f.data()[static_cast<std::size_t>(c)] =
                phase * psi(rig.g.x.coord(c % 8));
        }
        std::vector<std::uint16_t> v;
        if (!e.upload_state(f.data()) || !e.write_psi_to_volume() ||
            !e.readback_flow_velocity(v)) {
            return 1e9;
        }
        double worst = 0.0;
        for (int i = 1; i < 7; ++i) {
            const std::size_t o =
                4 * static_cast<std::size_t>(rig.g.flat(i, 4, 4));
            worst = std::max({worst,
                              std::abs(f16_bits_to_f32(v[o]) -
                                       want(rig.g.x.coord(i))),
                              std::abs(double{f16_bits_to_f32(v[o + 1])}),
                              std::abs(double{f16_bits_to_f32(v[o + 2])})});
        }
        return worst;
    };
    const double real_err = max_err(
        [&](double x) { return std::complex<double>{std::cos(k * x + 0.4)}; },
        [](double) { return 0.0; });
    const double reflected_err = max_err(
        [&](double x) {
            return std::polar(1.0, k * x) + std::polar(kR, -k * x);
        },
        [&](double x) {
            return k * (1.0 - kR * kR) /
                   (1.0 + kR * kR + 2.0 * kR * std::cos(2.0 * k * x));
        });
    const double zero_err = max_err(
        [](double x) { return 0.3 * x * std::polar(1.0, x); },
        [](double x) { return x == 0.0 ? 0.0 : 1.0; });
    const bool pass =
        real_err < 3e-3 && reflected_err < 3e-3 && zero_err < 3e-3;
    std::printf("%s (raw Vulkan): max |v - want| real standing wave %.3e, "
                "0.1 reflected %.3e, beside a zero %.3e  [%s]\n",
                name, real_err, reflected_err, zero_err,
                pass ? "PASS" : "FAIL");
    return pass;
}

// set_relax_tables(half_w, kin_w): the operator relaxed is the one given, a
// uniform factor included; a table the 1D kernel cannot represent is refused.
bool check_engine_relax_kin_table(ses_vk::DeviceContext& ctx) {
    const char* name = "engine relax kinetic table";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, true)) {
        return false;
    }
    const std::vector<double>& half_w = rig.relaxer.half_potential_weight();
    const std::vector<double>& kin_w = rig.relaxer.kinetic_weight();
    const double dv = rig.g.cell_volume();
    const double e_ref = e.relax_step(5).energy;

    constexpr double kFactor = 0.9;
    std::vector<double> scaled = kin_w;
    for (double& w : scaled) {
        w *= kFactor;
    }
    const bool scaled_ok = e.set_relax_tables(half_w, scaled, rig.dtau, dv) &&
                           e.upload_state(rig.psi0.data());
    const double shift = e.relax_step(5).energy - e_ref;
    const double want = -std::log(kFactor) / rig.dtau;

    const std::vector<double> k1 = ses::wavenumbers(rig.g.x);
    std::vector<double> relativistic(kin_w.size());
    for (int k = 0; k < 8; ++k) {
        for (int j = 0; j < 8; ++j) {
            for (int i = 0; i < 8; ++i) {
                const ses::Vec3d q{k1[static_cast<std::size_t>(i)],
                                   k1[static_cast<std::size_t>(j)],
                                   k1[static_cast<std::size_t>(k)]};
                relativistic[static_cast<std::size_t>(rig.g.flat(i, j, k))] =
                    std::exp(-rig.dtau *
                             (std::sqrt(1.0 + ses::dot(q, q)) - 1.0));
            }
        }
    }
    const bool refused =
        !e.set_relax_tables(half_w, relativistic, rig.dtau, dv) &&
        !e.relax_tables_ready();
    const bool pass =
        scaled_ok && std::abs(shift - want) < 1e-4 && refused;
    std::printf("%s (raw Vulkan): 0.9 x table shifts E by %.5f (want %.5f), "
                "non-separable table refused %d  [%s]\n",
                name, shift, want, refused, pass ? "PASS" : "FAIL");
    return pass;
}

// set_projection_index: a CSR that points outside sorted_cell or the grid is
// refused, and the index already in place keeps working.
bool check_engine_projection_index_guard(ses_vk::DeviceContext& ctx) {
    const char* name = "engine projection index guard";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    const ses::RadialGrid rg{8.0, 200};
    const ses::RadialBinIndex good = ses::build_radial_bin_index(rig.g, rg);
    const auto accepts = [&](const ses::RadialBinIndex& idx) {
        return e.set_projection_index(idx.sorted_cell, idx.bin_off, rg.n,
                                      rg.h(), 1);
    };
    const bool accepted = accepts(good);
    ses::RadialBinIndex first = good;
    first.bin_off.front() = 1;
    ses::RadialBinIndex falling = good;
    falling.bin_off[100] = falling.bin_off[99] - 1;
    ses::RadialBinIndex beyond = good;
    beyond.bin_off.back() += 1;
    ses::RadialBinIndex off_grid = good;
    off_grid.sorted_cell.back() = static_cast<std::uint32_t>(rig.g.size());
    const bool refused[] = {!accepts(first), !accepts(falling),
                            !accepts(beyond), !accepts(off_grid)};
    const bool kept = e.project_psi();
    const bool pass = accepted && refused[0] && refused[1] && refused[2] &&
                      refused[3] && kept;
    std::printf("%s (raw Vulkan): good index %d; refused: bin_off[0] %d, "
                "decreasing %d, past sorted_cell %d, cell off the grid %d; "
                "old index kept %d  [%s]\n",
                name, accepted, refused[0], refused[1], refused[2], refused[3],
                kept, pass ? "PASS" : "FAIL");
    return pass;
}

// synthesize_*: a radial table shorter than n_radial, or one without a
// positive finite norm, yields no state.
bool check_engine_synth_guard(ses_vk::DeviceContext& ctx) {
    const char* name = "engine synth guard";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    constexpr int kRadial = 64;
    const double h = 0.1;
    std::vector<double> u(kRadial);
    for (int i = 0; i < kRadial; ++i) {
        const double r = (i + 1) * h;
        u[static_cast<std::size_t>(i)] = r * std::exp(-r);
    }
    const auto made = [&](const std::vector<double>& table) {
        const ses_vk::Engine::SynthResult full =
            e.synthesize_state(table, 0, 0, h, kRadial * h, kRadial);
        const ses_vk::Engine::SynthResult half =
            e.synthesize_state_half(table, 0, 0, h, kRadial * h, kRadial);
        return (full.handle >= 0 ? 1 : 0) + (half.handle >= 0 ? 1 : 0);
    };
    const int good = made(u);
    const int brief = made({u.begin(), u.end() - 1});
    const int zero = made(std::vector<double>(kRadial, 0.0));
    const int nan = made(std::vector<double>(
        kRadial, std::numeric_limits<double>::quiet_NaN()));
    const bool pass = good == 2 && brief == 0 && zero == 0 && nan == 0;
    std::printf("%s (raw Vulkan): states made from a good table %d, short %d, "
                "zero %d, NaN %d  [%s]\n",
                name, good, brief, zero, nan, pass ? "PASS" : "FAIL");
    return pass;
}

// ensure_volume: a refused begin leaves no half-built volume, and the retry
// builds and displays a correct one.
bool check_fault_volume_begin(ses_vk::DeviceContext& ctx) {
    const char* name = "fault volume begin";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    int refused = 0;
    for (int attempt = 0; attempt < 3; ++attempt) {
        ctx.fault.begin = true;
        refused += !e.write_psi_to_volume() &&
                           e.volume_view() == VK_NULL_HANDLE
                       ? 1
                       : 0;
    }
    std::vector<float> texels;
    const bool built = e.bridge_roundtrip(texels);
    const double err =
        built ? compare_interleaved(texels, rig.psi0.data()).max_err : 1e9;
    const bool pass = refused == 3 && err < 1e-3;
    std::printf("%s (raw Vulkan): refused %d of 3, then max |volume - psi| = "
                "%.3e  [%s]\n",
                name, refused, err, pass ? "PASS" : "FAIL");
    return pass;
}

}  // namespace

int main() {
    const char* env = std::getenv("SES_VK_VALIDATION");
    const bool want_validation = (env != nullptr && env[0] == '1');

    ses_vk::DeviceContext ctx;
    const ses_vk::Boot boot = ctx.create(want_validation);
    if (boot == ses_vk::Boot::no_driver) {
        std::printf("vkcheck: no Vulkan runtime/device -- SKIP\n");
        return 77;
    }
    if (boot != ses_vk::Boot::ok) {
        std::fprintf(stderr, "vkcheck: device bootstrap failed\n");
        return 1;
    }
    std::printf("vkcheck: device '%s'%s\n", ctx.device_name,
                ctx.validation_active ? " [validation ON]" : "");

    struct Check {
        const char* name;
        bool (*fn)(ses_vk::DeviceContext&);
    };
    // Historical run order; a FAIL echoes the check's name so a truncated log
    // still identifies the casualty.
    static const Check kChecks[] = {
        {"device_features",
         [](ses_vk::DeviceContext& c) { return check_device_features(c); }},
        {"phase_multiply", check_phase_multiply},
        {"scale", check_scale},
        {"norm_peak", check_norm_peak},
        {"inner_product", check_inner_product},
        {"dipole_kick", check_dipole_kick},
        {"mean_force", check_mean_force},
        {"dipole", check_dipole},
        {"fp16_roundtrip", check_fp16_roundtrip},
        {"line_fft_64",
         [](ses_vk::DeviceContext& c) {
             return check_line_fft(c, 64, k_fft_line64_spv,
                                   k_fft_line64_spv_size);
         }},
        {"line_fft_128",
         [](ses_vk::DeviceContext& c) {
             return check_line_fft(c, 128, k_fft_line128_spv,
                                   k_fft_line128_spv_size);
         }},
        {"line_fft_256",
         [](ses_vk::DeviceContext& c) {
             return check_line_fft(c, 256, k_fft_line256_spv,
                                   k_fft_line256_spv_size);
         }},
        {"line_fft_512",
         [](ses_vk::DeviceContext& c) {
             return check_line_fft(c, 512, k_fft_line512_spv,
                                   k_fft_line512_spv_size);
         }},
        {"fft3", check_fft3},
        {"spin_step", check_spin_step},
        {"spin_engine_step", check_spin_engine_step},
        {"spin_bloch", check_spin_bloch},
        {"spin_fused_gate", check_spin_fused_gate},
        {"spin_permute", check_spin_permute},
        {"spin_mf", check_spin_mf},
        {"spin_mf_undamped", check_spin_mf_undamped},
        {"spin_mf_poles", check_spin_mf_poles},
        {"spin_mf_measure", check_spin_mf_measure},
        {"spin_measure_exact", check_spin_measure_exact},
        {"spin_hamiltonian", check_spin_hamiltonian},
        {"spin_chebyshev", check_spin_chebyshev},
        {"spin_chebyshev_order", check_spin_chebyshev_order},
        {"spin_chebyshev_long_run", check_spin_chebyshev_long_run},
        {"lattice2d_step", check_lattice2d_step},
        {"lattice2d_relax", check_lattice2d_relax},
        {"lattice2d_absorb_solenoid", check_lattice2d_absorb_solenoid},
        {"lattice2d_column_tap", check_lattice2d_column_tap},
        {"engine_step", check_engine_step},
        {"engine_planar", check_engine_planar},
        {"engine_planar_mass", check_engine_planar_mass},
        {"engine_absorber", check_engine_absorber},
        {"engine_weighted_tally", check_engine_weighted_tally},
        {"engine_relax", check_engine_relax},
        {"engine_relax_cell_volume", check_engine_relax_cell_volume},
        {"engine_relax_kin_table", check_engine_relax_kin_table},
        {"engine_driven", check_engine_driven},
        {"engine_driven_absorb", check_engine_driven_absorb},
        {"engine_magnetic", check_engine_magnetic},
        {"engine_deflation", check_engine_deflation},
        {"engine_synth", check_engine_synth},
        {"engine_synth_guard", check_engine_synth_guard},
        {"engine_force", check_engine_force},
        {"engine_project", check_engine_project},
        {"engine_projection_index_guard", check_engine_projection_index_guard},
        {"engine_dipole_between", check_engine_dipole_between},
        {"engine_fp16_consumers", check_engine_fp16_consumers},
        {"engine_mcwf_axpy", check_engine_mcwf_axpy},
        {"engine_reinit", check_engine_reinit},
        {"engine_small_grid_readback", check_engine_small_grid_readback},
        {"engine_marching_cubes", check_engine_marching_cubes},
        {"engine_bridge", check_engine_bridge},
        {"engine_flow_velocity_b", check_engine_flow_velocity_b},
        {"engine_flow_velocity_plane_wave", check_engine_flow_velocity_plane_wave},
        {"engine_flow_velocity_nodes", check_engine_flow_velocity_nodes},
        {"engine_step_async", check_engine_step_async},
        {"engine_collapse_flush", check_engine_collapse_flush},
        {"engine_mirror_project", check_engine_mirror_project},
        {"engine_two_center_potential", check_engine_two_center_potential},
        {"engine_two_center_forces", check_engine_two_center_forces},
        {"engine_two_center_potential_values",
         check_engine_two_center_potential_values},
        {"engine_two_center_rotating_batch",
         check_engine_two_center_rotating_batch},
#ifdef SES_HAVE_VKFFT
        {"native_vkfft_perf", check_native_vkfft_perf},
#endif
        {"timestamp_profile", check_timestamp_profile},
        // Failure-path contracts LAST: a latched device_lost is cleared
        // before the next check.
        {"fault_relax_submit", check_fault_relax_submit},
        {"fault_vkfft_batch", check_fault_vkfft_batch},
        {"fault_async_begin", check_fault_async_begin},
        {"fault_async_end", check_fault_async_end},
        {"fault_deflation_inner", check_fault_deflation_inner},
        {"fault_psi_ops_begin", check_fault_psi_ops_begin},
        {"fault_synth_submit", check_fault_synth_submit},
        {"fault_bridge_submit", check_fault_bridge_submit},
        {"fault_volume_begin", check_fault_volume_begin},
        {"fault_spin_measure", check_fault_spin_measure},
        {"fault_lattice2d_batch", check_fault_lattice2d_batch},
        {"lattice2d_unprepared", check_lattice2d_unprepared},
        {"fault_spin_batch", check_fault_spin_batch},
        {"fault_project_psi", check_fault_project_psi},
        {"project_psi_invalidate", check_project_psi_invalidate},
        {"lattice2d_size_guard", check_lattice2d_size_guard},
        {"fault_staging_regrow", check_fault_staging_regrow},
    };

    int failures = 0;
    for (const Check& c : kChecks) {
        if (!c.fn(ctx)) {
            std::fprintf(stderr, "vkcheck: %s FAILED\n", c.name);
            ++failures;
        }
    }

    const int verrs = ctx.validation_errors.load();
    if (ctx.validation_active && verrs != 0) {
        std::fprintf(stderr, "vkcheck: %d validation error(s)  [FAIL]\n", verrs);
        ++failures;
    }
    if (failures == 0) {
        std::printf("vkcheck: all checks PASS\n");
        return 0;
    }
    std::fprintf(stderr, "vkcheck: %d check(s) FAILED\n", failures);
    return 1;
}
