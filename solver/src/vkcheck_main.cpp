// sesolver_vkcheck: framework-free Vulkan verification harness.
//
// volk + VMA; kernels are the production SPIR-V embedded as C arrays
// (tools/cmake/bin2h.cmake). Each check runs a GPU kernel or ses_vk::Engine
// path against a CPU double oracle (core/ code or an inline reference).
//
// SES_VK_VALIDATION=1 enables the layers (VK_ADD_LAYER_PATH / SDK registry);
// any validation ERROR fails the run, and so does a missing layer.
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
#include <weighted_norm_spv.h>
#include <dipole_kick_spv.h>
#include <mean_force_spv.h>
#include <dipole_spv.h>
#include <spin_site_gate_spv.h>
#include <spin_bond_gate_spv.h>
#include <spin_fused_gate_spv.h>
#include <spin_permute_spv.h>
#include <spin_hamiltonian_spv.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <utility>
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
import ses.oscillator3d;
import ses.spinexact;
import ses.vk.spin_engine;
import ses.lattice2d;
import ses.vk.lattice2d_engine;

namespace {

// A build without VkFFT skips its checks; a failed PLAN in a build with it does
// not excuse timestamp_profile.
#ifdef SES_HAVE_VKFFT
constexpr bool kBuiltWithVkFFT = true;
#else
constexpr bool kBuiltWithVkFFT = false;
#endif

constexpr VkDescriptorType kStorage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr VkDescriptorType kUniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr VkDescriptorType kStorageImage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

// Raw reduction dispatches: a lane strides kReduceGroups * 256 cells, so every
// check below has >= 4 terms per lane (the engine's 256 groups reach that only
// from 64^3 up).
constexpr std::uint32_t kReduceGroups = 4;

// The shared GPU-vs-oracle verdict: max |gpu - cpu| over interleaved rg32f
// against the complex double reference, tolerance riding the reference
// magnitude.
struct ErrStats {
    double max_err = 0.0;
    double max_mag = 0.0;
    // fp32 envelope of the step/relax/FFT checks; measured max_err <= 1.2e-5
    // (20..120 steps, Quadro P5000).
    double tol() const { return 1e-4 + 1e-5 * max_mag; }
};

// Running max |err|; a NaN/inf pins it at inf (std::max would drop a NaN).
double worst_of(double worst, double err) {
    return std::isfinite(err) ? std::max(worst, std::abs(err))
                              : std::numeric_limits<double>::infinity();
}

template <class A, class B>
double max_abs_diff(const A& a, const B& b, std::size_t n) {
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        worst = worst_of(worst, static_cast<double>(a[i]) -
                                    static_cast<double>(b[i]));
    }
    return worst;
}

// Bitwise equal (+0 != -0); a field holding a NaN is never a match.
bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size_bytes()) == 0 &&
           std::none_of(a.begin(), a.end(),
                        [](float x) { return std::isnan(x); });
}

template <class GpuVec, class CpuVec>
ErrStats compare_interleaved(const GpuVec& gpu, const CpuVec& cpu) {
    ErrStats s;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        s.max_err = worst_of(s.max_err, gpu[2 * i] - cpu[i].real());
        s.max_err = worst_of(s.max_err, gpu[2 * i + 1] - cpu[i].imag());
        s.max_mag = std::max(s.max_mag, std::abs(cpu[i].real()));
        s.max_mag = std::max(s.max_mag, std::abs(cpu[i].imag()));
    }
    return s;
}

double rel_err(ses::Vec3d got, ses::Vec3d want) {
    const double m = ses::length(want);
    const double e = ses::length(got - want);
    return m > 0.0 ? e / m : e;
}

double rel_err(const ses::DipoleMatrixElement& got,
               const ses::DipoleMatrixElement& want) {
    const ses::DipoleMatrixElement d{got.x - want.x, got.y - want.y,
                                     got.z - want.z};
    return std::sqrt(ses::dipole_strength_sq(d) /
                     ses::dipole_strength_sq(want));
}

// The verdict of a setup step that died: names it, returns false.
bool fail(const char* check, const char* step) {
    std::printf("%s: %s FAIL\n", check, step);
    return false;
}

bool read_or_fail(ses_vk::Engine& e, std::vector<float>& out,
                  const char* name) {
    return e.readback(out) || fail(name, "readback");
}

std::vector<float> to_rg32f(const std::vector<std::complex<double>>& src) {
    std::vector<float> out(2 * src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        out[2 * i] = static_cast<float>(src[i].real());
        out[2 * i + 1] = static_cast<float>(src[i].imag());
    }
    return out;
}

// Raw-kernel rig: staged inputs -> passes in order, a compute barrier between
// them -> readback of one slot. Any failed step leaves run() empty.
class KernelFixture {
public:
    struct Bind {
        std::uint32_t binding;
        int slot;
    };

    explicit KernelFixture(ses_vk::DeviceContext& ctx) : ctx_(ctx) {}
    KernelFixture(const KernelFixture&) = delete;
    KernelFixture& operator=(const KernelFixture&) = delete;
    ~KernelFixture() {
        if (ctx_.device_lost) {
            vkDeviceWaitIdle(ctx_.device);  // a timed-out batch may still run
        }
        arena_.destroy(ctx_);
        for (Pass& p : passes_) {
            p.kernel.destroy(ctx_);
        }
        for (Slot& s : slots_) {
            ctx_.destroy_buffer(&s.buf);
            ctx_.destroy_buffer(&s.staging);
        }
        ctx_.destroy_buffer(&readback_);
    }

    // Device-local storage buffer, contents undefined.
    int storage(VkDeviceSize bytes) {
        Slot& s = slots_.emplace_back();
        s.type = kStorage;
        s.bytes = bytes;
        ok_ = ok_ && ctx_.create_device_buffer(bytes, &s.buf);
        return last_slot();
    }

    template <class T>
    int input(const std::vector<T>& data) {
        const int id = storage(data.size() * sizeof(T));
        Slot& s = slots_.back();
        ok_ = ok_ && host_filled(data.data(), s.bytes,
                                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &s.staging);
        return id;
    }

    template <class P>
    int uniform(const P& params) {
        Slot& s = slots_.emplace_back();
        s.type = kUniform;
        s.bytes = sizeof(P);
        ok_ = ok_ && host_filled(&params, s.bytes,
                                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &s.buf);
        return last_slot();
    }

    // Another owner's image, resting in SHADER_READ_ONLY_OPTIMAL: borrowed in
    // GENERAL for the passes, handed back as found.
    int borrowed_image(VkImage img, VkImageView view) {
        Slot& s = slots_.emplace_back();
        s.type = kStorageImage;
        s.img = img;
        s.view = view;
        ok_ = ok_ && img != VK_NULL_HANDLE && view != VK_NULL_HANDLE;
        return last_slot();
    }

    template <std::size_t N>
    void pass(std::span<const unsigned char> spv, const Bind (&binds)[N],
              std::uint32_t groups) {
        Pass& p = passes_.emplace_back();
        p.binds.assign(binds, binds + N);
        p.groups = groups;
        [&]<std::size_t... I>(std::index_sequence<I...>) {
            ok_ = ok_ && p.kernel.create(
                             ctx_, spv,
                             {{binds[I].binding, slot(binds[I].slot).type}...});
        }(std::make_index_sequence<N>{});
    }

    [[nodiscard]] std::vector<float> run(int out) {
        const VkDeviceSize bytes = slot(out).bytes;
        ses_vk::OneShot shot;
        if (!ok_ ||
            !ctx_.create_host_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     &readback_) ||
            !write_sets() || !shot.begin(ctx_)) {
            return {};
        }
        const VkCommandBuffer cb = shot.cb();
        for (const Slot& s : slots_) {
            if (s.staging.buf != VK_NULL_HANDLE) {
                const VkBufferCopy all{0, 0, s.bytes};
                vkCmdCopyBuffer(cb, s.staging.buf, s.buf.buf, 1, &all);
            }
        }
        ses_vk::barrier_transfer_to_compute(cb);
        move_images(cb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_LAYOUT_GENERAL);
        for (std::size_t i = 0; i < passes_.size(); ++i) {
            if (i > 0) {
                ses_vk::barrier_compute_to_compute(cb);
            }
            passes_[i].kernel.bind(cb, passes_[i].set);
            ses_vk::dispatch_rows(cb, passes_[i].groups);
        }
        move_images(cb, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        ses_vk::barrier_compute_to_transfer(cb);
        const VkBufferCopy all{0, 0, bytes};
        vkCmdCopyBuffer(cb, slot(out).buf.buf, readback_.buf, 1, &all);
        ses_vk::barrier_transfer_to_host(cb);
        if (!shot.submit_and_wait(ctx_)) {
            return {};
        }
        vmaInvalidateAllocation(ctx_.allocator, readback_.alloc, 0,
                                VK_WHOLE_SIZE);
        const float* p = static_cast<const float*>(readback_.mapped);
        return std::vector<float>(p, p + bytes / sizeof(float));
    }

private:
    struct Slot {
        ses_vk::Buffer buf;
        ses_vk::Buffer staging;
        VkImage img = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkDescriptorType type = kStorage;
        VkDeviceSize bytes = 0;
    };
    struct Pass {
        ses_vk::Kernel kernel;
        std::vector<Bind> binds;
        std::uint32_t groups = 0;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    int last_slot() const { return static_cast<int>(slots_.size()) - 1; }
    const Slot& slot(int i) const {
        return slots_[static_cast<std::size_t>(i)];
    }

    void move_images(VkCommandBuffer cb, VkImageLayout from, VkImageLayout to) {
        constexpr VkPipelineStageFlags2 kStage =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        constexpr VkAccessFlags2 kAccess =
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        for (const Slot& s : slots_) {
            if (s.img != VK_NULL_HANDLE) {
                ses_vk::image_layout_barrier(cb, s.img, from, to, kStage,
                                             kAccess, kStage, kAccess);
            }
        }
    }

    bool host_filled(const void* src, VkDeviceSize bytes,
                     VkBufferUsageFlags usage, ses_vk::Buffer* out) {
        if (!ctx_.create_host_buffer(bytes, usage, out)) {
            return false;
        }
        std::memcpy(out->mapped, src, bytes);
        vmaFlushAllocation(ctx_.allocator, out->alloc, 0, VK_WHOLE_SIZE);
        return true;
    }

    bool write_sets() {
        std::uint32_t n_storage = 0;
        std::uint32_t n_uniform = 0;
        std::uint32_t n_image = 0;
        for (const Pass& p : passes_) {
            for (const Bind& b : p.binds) {
                const VkDescriptorType type = slot(b.slot).type;
                n_storage += type == kStorage;
                n_uniform += type == kUniform;
                n_image += type == kStorageImage;
            }
        }
        if (!arena_.create(ctx_, static_cast<std::uint32_t>(passes_.size()),
                           n_storage, n_uniform, 0, n_image)) {
            return false;
        }
        for (Pass& p : passes_) {
            p.set = arena_.allocate(ctx_, p.kernel.set_layout());
            if (p.set == VK_NULL_HANDLE) {
                return false;
            }
            for (const Bind& b : p.binds) {
                const Slot& s = slot(b.slot);
                if (s.type == kStorageImage) {
                    arena_.write_image(ctx_, p.set, b.binding, s.view);
                    continue;
                }
                arena_.write_buffer(ctx_, p.set, b.binding, s.type, s.buf.buf,
                                    s.bytes);
            }
        }
        return true;
    }

    ses_vk::DeviceContext& ctx_;
    ses_vk::DescriptorArena arena_;
    std::vector<Slot> slots_;
    std::deque<Pass> passes_;  // Kernel does not move
    ses_vk::Buffer readback_;
    bool ok_ = true;
};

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

    struct alignas(16) Params {
        std::uint32_t n, pad0, pad1, pad2;
    };
    KernelFixture fx(ctx);
    const int psi = fx.input(psi_f);
    const int phase = fx.input(phase_f);
    const int ubo = fx.uniform(Params{static_cast<std::uint32_t>(n), 0, 0, 0});
    fx.pass(k_phase_multiply_spv,
            {{0, psi}, {1, phase}, {2, ubo}}, ses_vk::group_count(n));
    const std::vector<float> out = fx.run(psi);
    if (out.empty()) return false;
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

    struct alignas(16) Params {
        std::uint32_t n;
        float scale;
        float pad0, pad1;
    };
    KernelFixture fx(ctx);
    const int data = fx.input(in);
    const int ubo =
        fx.uniform(Params{static_cast<std::uint32_t>(n), sc, 0.0f, 0.0f});
    fx.pass(k_scale_spv, {{0, data}, {1, ubo}},
            ses_vk::group_count(n));
    const std::vector<float> out = fx.run(data);
    if (out.empty()) return false;
    const double max_err = compare_interleaved(out, cpu).max_err;
    const bool pass = max_err < 1e-5;
    std::printf("scale kernel (raw Vulkan): max |gpu - cpu| = %.3e  [%s]\n",
                max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// Past one row of workgroups (cell_index): every element is visited once, and
// the overfull last row stops at n.
bool check_dispatch_rows(ses_vk::DeviceContext& ctx) {
    const std::size_t n =
        std::size_t{ses_vk::kRowGroups} * ses_vk::kWorkgroupSize + 1000;
    const std::size_t tail = 4096;
    std::vector<float> in(2 * (n + tail));
    for (std::size_t i = 0; i < in.size(); ++i) {
        in[i] = static_cast<float>(i % 1021 + 1);
    }
    struct alignas(16) Params {
        std::uint32_t n;
        float scale;
        float pad0, pad1;
    };
    KernelFixture fx(ctx);
    const int data = fx.input(in);
    const int ubo =
        fx.uniform(Params{static_cast<std::uint32_t>(n), 2.0f, 0.0f, 0.0f});
    fx.pass(k_scale_spv, {{0, data}, {1, ubo}}, ses_vk::group_count(n));
    const std::vector<float> out = fx.run(data);
    if (out.empty()) return false;
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        wrong += out[i] != (i < 2 * n ? 2.0f : 1.0f) * in[i];
    }
    const bool pass = wrong == 0;
    std::printf("dispatch rows (raw Vulkan): %zu cells in %u workgroups, %zu "
                "wrong values  [%s]\n",
                n, ses_vk::group_count(n), wrong, pass ? "PASS" : "FAIL");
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
    const VkDeviceSize part_bytes = 2u * kReduceGroups * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n, pad0, pad1, pad2;
    };
    KernelFixture fx(ctx);
    const int psi = fx.input(in);
    const int ubo = fx.uniform(Params{static_cast<std::uint32_t>(n), 0, 0, 0});
    const int partials = fx.storage(part_bytes);
    fx.pass(k_norm_peak_spv,
            {{0, psi}, {1, ubo}, {2, partials}}, kReduceGroups);
    const std::vector<float> p = fx.run(partials);
    if (p.empty()) return false;
    double gpu_sum = 0.0;
    double gpu_peak = 0.0;
    for (std::size_t i = 0; i < p.size(); i += 2) {
        gpu_sum += p[i];
        gpu_peak = worst_of(gpu_peak, p[i + 1]);
    }
    const double sum_rel = std::abs(gpu_sum - cpu_sum) / cpu_sum;
    const double peak_rel = std::abs(gpu_peak - cpu_peak) / cpu_peak;
    const bool pass = sum_rel < 1e-5 && peak_rel < 1e-6;
    std::printf(
        "norm/peak reduce (raw Vulkan): rel err sum %.3e, peak %.3e  [%s]\n",
        sum_rel, peak_rel, pass ? "PASS" : "FAIL");
    return pass;
}

// sum |psi|^2 w, the CAP-tally reduction, vs a CPU double reference (rel 1e-5).
bool check_weighted_norm(ses_vk::DeviceContext& ctx) {
    const std::size_t n = 20000;
    std::vector<std::complex<double>> psi_d(n);
    std::vector<float> w(n);
    double cpu = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(i);
        psi_d[i] = std::complex<double>{0.5 * std::sin(0.013 * x),
                                        0.3 * std::cos(0.017 * x) + 0.1};
        w[i] = static_cast<float>(0.6 + 0.5 * std::sin(0.007 * x));
        cpu += std::norm(psi_d[i]) * w[i];
    }

    struct alignas(16) Params {
        std::uint32_t n, pad0, pad1, pad2;
    };
    KernelFixture fx(ctx);
    const int psi = fx.input(to_rg32f(psi_d));
    const int weight = fx.input(w);
    const int partials = fx.storage(kReduceGroups * sizeof(float));
    const int ubo = fx.uniform(Params{static_cast<std::uint32_t>(n), 0, 0, 0});
    fx.pass(k_weighted_norm_spv,
            {{0, psi}, {1, weight}, {2, partials}, {3, ubo}}, kReduceGroups);
    const std::vector<float> p = fx.run(partials);
    if (p.empty()) return false;
    double gpu = 0.0;
    for (const float x : p) {
        gpu += x;
    }
    const double rel = std::abs(gpu - cpu) / cpu;
    const bool pass = rel < 1e-5;
    std::printf("weighted-norm kernel (raw Vulkan): rel err = %.3e  [%s]\n",
                rel, pass ? "PASS" : "FAIL");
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
    std::complex<double> cpu{};
    for (std::size_t i = 0; i < n; ++i) {
        cpu += std::conj(phi_d[i]) * psi_d[i];
    }
    const std::vector<float> psi_f = to_rg32f(psi_d);
    const std::vector<float> phi_f = to_rg32f(phi_d);
    const VkDeviceSize part_bytes = 2u * kReduceGroups * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n, pad0, pad1, pad2;
    };
    KernelFixture fx(ctx);
    const int psi = fx.input(psi_f);
    const int phi = fx.input(phi_f);
    const int ubo = fx.uniform(Params{static_cast<std::uint32_t>(n), 0, 0, 0});
    const int partials = fx.storage(part_bytes);
    fx.pass(k_inner_product_spv,
            {{0, psi}, {1, ubo}, {2, partials}, {3, phi}}, kReduceGroups);
    const std::vector<float> p = fx.run(partials);
    if (p.empty()) return false;
    std::complex<double> gpu{};
    for (std::size_t i = 0; i < p.size(); i += 2) {
        gpu += std::complex<double>{p[i], p[i + 1]};
    }
    const double rel = std::abs(gpu - cpu) / std::abs(cpu);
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

    KernelFixture fx(ctx);
    const int psi = fx.input(in);
    const int ubo = fx.uniform(params);
    fx.pass(k_dipole_kick_spv, {{0, psi}, {1, ubo}},
            ses_vk::group_count(n));
    const std::vector<float> out = fx.run(psi);
    if (out.empty()) return false;
    const double max_err = compare_interleaved(out, cpu).max_err;
    const bool pass = max_err < 1e-4;
    std::printf(
        "dipole-kick kernel (raw Vulkan): max |gpu - cpu| = %.3e  [%s]\n",
        max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// <grad V> = sum |psi|^2 grad V: scalar V at binding 4 (periodic central
// differences in-shader) -> vec4 partials, vs ses::mean_potential_gradient
// (rel 1e-4).
bool check_mean_force(ses_vk::DeviceContext& ctx) {
    const ses::Grid3D g{ses::Grid1D{0.0, 20.0, 40}, ses::Grid1D{0.0, 10.0, 25},
                        ses::Grid1D{0.0, 5.0, 20}};
    const std::size_t n = static_cast<std::size_t>(g.size());
    ses::Field3D psi_d{g};
    std::vector<double> v_d(n);
    ses::for_each_cell(g, [&](int i, int j, int k, int c) {
        psi_d.data()[static_cast<std::size_t>(c)] = {
            0.4 * std::sin(0.011 * c), 0.3 * std::cos(0.013 * c) + 0.05};
        v_d[static_cast<std::size_t>(c)] =
            std::sin(0.31 * i) * std::cos(0.17 * j) +
            0.4 * std::sin(0.23 * k) - 0.2;
    });
    const std::vector<float> psi_f = to_rg32f(psi_d.data());
    std::vector<float> v_f(n);
    for (std::size_t i = 0; i < n; ++i) {
        v_f[i] = static_cast<float>(v_d[i]);
    }
    const VkDeviceSize part_bytes = 4u * kReduceGroups * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n, nx, ny, nz;
        float inv_2h[4];
    };
    KernelFixture fx(ctx);
    const int psi = fx.input(psi_f);
    const int vbuf = fx.input(v_f);
    const auto inv_2h = [](const ses::Grid1D& a) {
        return static_cast<float>(1.0 / (2.0 * a.spacing()));
    };
    const int ubo = fx.uniform(
        Params{static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(g.x.n),
               static_cast<std::uint32_t>(g.y.n),
               static_cast<std::uint32_t>(g.z.n),
               {inv_2h(g.x), inv_2h(g.y), inv_2h(g.z), 0.0f}});
    const int partials = fx.storage(part_bytes);
    fx.pass(k_mean_force_spv,
            {{0, psi}, {1, ubo}, {2, partials}, {4, vbuf}}, kReduceGroups);
    const std::vector<float> p = fx.run(partials);
    if (p.empty()) return false;
    ses::Vec3d gpu{};
    for (std::size_t i = 0; i < p.size(); i += 4) {
        gpu = gpu + ses::Vec3d{p[i], p[i + 1], p[i + 2]};
    }
    const double rel = rel_err(g.cell_volume() * gpu,
                               ses::mean_potential_gradient(psi_d, v_d, g));
    const bool pass = rel < 1e-4;
    std::printf("mean-force <grad V> (raw Vulkan): rel err = %.3e  [%s]\n", rel,
                pass ? "PASS" : "FAIL");
    return pass;
}

// <to| r |from>: three complex reductions with grid coordinates, 6 floats
// per workgroup, vs ses::dipole_matrix_element (rel 1e-4).
bool check_dipole(ses_vk::DeviceContext& ctx) {
    const ses::Grid3D g{ses::Grid1D{-4.0, 4.0, 16}, ses::Grid1D{-4.0, 4.8, 16},
                        ses::Grid1D{-4.0, 3.2, 16}};
    ses::Field3D to_d{g};
    ses::Field3D from_d{g};
    for (std::size_t i = 0; i < to_d.data().size(); ++i) {
        const double x = static_cast<double>(i);
        to_d.data()[i] = {std::sin(0.11 * x) + 0.1, std::cos(0.07 * x)};
        from_d.data()[i] = {std::cos(0.05 * x), std::sin(0.13 * x) - 0.2};
    }
    const std::vector<float> to_f = to_rg32f(to_d.data());
    const std::vector<float> from_f = to_rg32f(from_d.data());
    const VkDeviceSize part_bytes = 6u * kReduceGroups * sizeof(float);

    struct alignas(16) Params {
        std::uint32_t n;
        std::int32_t nx;
        std::int32_t ny;
        std::int32_t pad0;
        float box_min[4];
        float cell_h[4];
    };
    const auto f32 = [](double x) { return static_cast<float>(x); };
    const Params params{
        static_cast<std::uint32_t>(g.size()), g.x.n, g.y.n, 0,
        {f32(g.x.xmin), f32(g.y.xmin), f32(g.z.xmin), 0.0f},
        {f32(g.x.spacing()), f32(g.y.spacing()), f32(g.z.spacing()), 0.0f}};

    KernelFixture fx(ctx);
    const int to = fx.input(to_f);
    const int from = fx.input(from_f);
    const int ubo = fx.uniform(params);
    const int partials = fx.storage(part_bytes);
    fx.pass(k_dipole_spv,
            {{0, to}, {1, ubo}, {2, partials}, {3, from}}, kReduceGroups);
    const std::vector<float> p = fx.run(partials);
    if (p.empty()) return false;
    const double dv = g.cell_volume();
    ses::DipoleMatrixElement gpu{};
    for (std::size_t i = 0; i < p.size(); i += 6) {
        gpu.x += dv * std::complex<double>{p[i], p[i + 1]};
        gpu.y += dv * std::complex<double>{p[i + 2], p[i + 3]};
        gpu.z += dv * std::complex<double>{p[i + 4], p[i + 5]};
    }
    const double rel = rel_err(gpu, ses::dipole_matrix_element(to_d, from_d));
    const bool pass = rel < 1e-4;
    std::printf("dipole <to|r|from> (raw Vulkan): rel err = %.3e  [%s]\n", rel,
                pass ? "PASS" : "FAIL");
    return pass;
}

// Radix-2 shared-memory line FFT at a baked N: forward unnormalized DFT of one
// line vs ses::fft (CPU double). Broadband input of O(1) samples, tol 1e-6 of
// the largest bin (~ N / 2): fp32 rounding scales with it.
bool line_fft_matches(ses_vk::DeviceContext& ctx, int N) {
    std::vector<std::complex<double>> line(static_cast<std::size_t>(N));
    for (int i = 0; i < N; ++i) {
        line[static_cast<std::size_t>(i)] =
            std::complex<double>{std::sin(0.3 * i) + static_cast<double>(i) / N,
                                 std::cos(0.7 * i) - 0.2};
    }
    std::vector<std::complex<double>> cpu = line;
    ses::fft(cpu);  // forward, unnormalized -- same convention as the kernel

    const std::vector<float> in = to_rg32f(line);

    struct alignas(16) Params {
        std::int32_t mod_a, mul_b, mul_c, stride, n_lines, pad0, pad1, pad2;
    };
    Params params{};
    params.mod_a = N;
    params.mul_b = 1;
    params.mul_c = 0;
    params.stride = 1;
    params.n_lines = 1;

    KernelFixture fx(ctx);
    const int data = fx.input(in);
    const int ubo = fx.uniform(params);
    const ses_vk::EngineKernels blobs = ses_vk::engine_blobs(N);
    fx.pass(blobs.fft, {{0, data}, {1, ubo}}, 1);  // one line
    const std::vector<float> out = fx.run(data);
    if (out.empty()) return false;
    const ErrStats cmp = compare_interleaved(out, cpu);
    const double tol = 1e-6 * cmp.max_mag;
    const bool pass = cmp.max_err < tol;
    std::printf("line FFT N=%d (raw Vulkan): max |gpu - cpu| = %.3e (tol %.3e)"
                "  [%s]\n",
                N, cmp.max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

bool check_line_fft(ses_vk::DeviceContext& ctx) {
    bool pass = true;
    for (const int n : {64, 128, 256, 512}) {
        pass = line_fft_matches(ctx, n) && pass;
    }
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

// The app reads only bloch(), never state(): the 48 floats a SpinEngine call
// refreshed vs ses::exact_site_bloch of the CPU state. fp32 tree-sum of 2^16
// terms: ~1e-5.
constexpr double kBlochTol = 5e-4;

double bloch_err(const float* gb, const ses::SpinState16& ref) {
    double worst = 0.0;
    for (int i = 0; i < ses::kExactSites; ++i) {
        const ses::Vec3d p = ses::exact_site_bloch(ref, i);
        const std::size_t o = static_cast<std::size_t>(3 * i);
        worst = worst_of(worst, gb[o + 0] - p.x);
        worst = worst_of(worst, gb[o + 1] - p.y);
        worst = worst_of(worst, gb[o + 2] - p.z);
    }
    return worst;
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

    KernelFixture fx(ctx);
    const int data = fx.input(in);
    for (const Gate& g : seq) {
        if (g.bond) {
            const ses::BondGate bg = ses::bond_gate_params(g.param);
            BondParams bp{};
            bp.quarter_n = static_cast<std::uint32_t>(dim / 4);
            bp.site_i = static_cast<std::uint32_t>(g.a);
            bp.site_j = static_cast<std::uint32_t>(g.b);
            bp.gate[0] = static_cast<float>(bg.phase.real());
            bp.gate[1] = static_cast<float>(bg.phase.imag());
            bp.gate[2] = static_cast<float>(bg.diag.real());
            bp.gate[3] = static_cast<float>(bg.diag.imag());
            bp.off4[0] = static_cast<float>(bg.off.real());
            bp.off4[1] = static_cast<float>(bg.off.imag());
            fx.pass(k_spin_bond_gate_spv, {{0, data}, {1, fx.uniform(bp)}},
                    ses_vk::group_count(bp.quarter_n));
        } else {
            const ses::SiteGate sg =
                ses::site_gate_matrix(g.nx, g.ny, g.nz, g.param);
            SiteParams sp{};
            sp.half_n = static_cast<std::uint32_t>(dim / 2);
            sp.site = static_cast<std::uint32_t>(g.a);
            sp.row0[0] = static_cast<float>(sg.a00.real());
            sp.row0[1] = static_cast<float>(sg.a00.imag());
            sp.row0[2] = static_cast<float>(sg.a01.real());
            sp.row0[3] = static_cast<float>(sg.a01.imag());
            sp.row1[0] = static_cast<float>(sg.a10.real());
            sp.row1[1] = static_cast<float>(sg.a10.imag());
            sp.row1[2] = static_cast<float>(sg.a11.real());
            sp.row1[3] = static_cast<float>(sg.a11.imag());
            fx.pass(k_spin_site_gate_spv, {{0, data}, {1, fx.uniform(sp)}},
                    ses_vk::group_count(sp.half_n));
        }
    }
    const std::vector<float> out = fx.run(data);
    if (out.empty()) return false;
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
    if (!eng.upload(boot.c) || !eng.step(steps)) {
        return fail("spin engine step", "batch");
    }
    const double b_err = bloch_err(eng.bloch(), cpu);
    // step() reads back only Bloch
    if (!eng.download_state()) {
        return fail("spin engine step", "download");
    }
    const float* out = eng.state();
    const double max_err = compare_interleaved(out, cpu.c).max_err;
    double norm = 0.0;
    for (std::size_t m = 0; m < eng.dim(); ++m) {
        norm += static_cast<double>(out[2 * m]) * out[2 * m] +
                static_cast<double>(out[2 * m + 1]) * out[2 * m + 1];
    }
    eng.destroy();
    // fp32 over 40 steps: per-amplitude error stays ~1e-4.
    const bool pass = max_err < 2e-4 && std::abs(norm - 1.0) < 1e-3 &&
                      b_err < kBlochTol;
    std::printf("spin engine %d steps (raw Vulkan, 2^16): max |gpu - cpu| = "
                "%.3e, norm %.6f, bloch %.3e  [%s]\n",
                steps, max_err, norm, b_err, pass ? "PASS" : "FAIL");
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
    // upload folds a reduce -> bloch() reflects this state
    if (!eng.upload(st.c)) {
        return fail("spin bloch", "upload");
    }
    const double max_err = bloch_err(eng.bloch(), st);
    eng.destroy();
    const bool pass = max_err < kBlochTol;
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

    KernelFixture fx(ctx);
    const int data = fx.input(in);
    const int gmat = fx.input(gm);
    const int ubo = fx.uniform(fp);
    fx.pass(k_spin_fused_gate_spv, {{0, data}, {1, gmat}, {2, ubo}},
            ses_vk::group_count(fp.n_orbits, ses_vk::kFusedWorkgroup));
    const std::vector<float> out = fx.run(data);
    if (out.empty()) return false;
    const double max_err = compare_interleaved(out, cpu.c).max_err;
    const bool pass = max_err < 1e-5;
    std::printf("spin fused gate k=%zu (raw Vulkan, 2^16): max |gpu - cpu| = "
                "%.3e  [%s]\n",
                k, max_err, pass ? "PASS" : "FAIL");
    return pass;
}

// GPU qubit relabel (spin_permute.comp) vs CPU ses::permute_qubits -- the
// local/global reorder pass (no runtime user yet). The transpose is its own
// inverse; only the 3-cycle tells perm from perm^-1.
bool check_spin_permute(ses_vk::DeviceContext& ctx) {
    struct alignas(16) PermParams {
        std::uint32_t n, plo, phi, n_sites;
    };
    const std::size_t dim = ses::kExactDim;
    const std::vector<int> transpose = ses::lattice_transpose_perm();
    std::vector<int> cycled = transpose;  // sites 0, 5, 10 are fixed by it
    cycled[0] = 5;
    cycled[5] = 10;
    cycled[10] = 0;

    ses::SpinState16 st;
    st.c = test_state(dim, /*normalize=*/false);
    const std::vector<float> in = to_rg32f(st.c);

    struct Case {
        const char* label;
        std::vector<int> perm;
    };
    const Case cases[] = {{"transpose", transpose},
                          {"transpose + 3-cycle", cycled}};
    bool all_pass = true;
    for (const Case& c : cases) {
        const ses::SpinState16 cpu = ses::permute_qubits(st, c.perm);
        PermParams pp{};
        pp.n = static_cast<std::uint32_t>(dim);
        pp.n_sites = static_cast<std::uint32_t>(ses::kExactSites);
        for (std::uint32_t b = 0; b < pp.n_sites; ++b) {
            const std::uint32_t to = static_cast<std::uint32_t>(c.perm[b]) & 0xFu;
            (b < 8 ? pp.plo : pp.phi) |= to << (4u * (b % 8u));
        }

        KernelFixture fx(ctx);
        const int src = fx.input(in);
        const int dst = fx.storage(in.size() * sizeof(float));
        const int ubo = fx.uniform(pp);
        fx.pass(k_spin_permute_spv,
                {{0, src}, {1, dst}, {2, ubo}}, ses_vk::group_count(pp.n));
        const std::vector<float> out = fx.run(dst);
        if (out.empty()) return false;
        const double max_err = compare_interleaved(out, cpu.c).max_err;
        const bool pass = max_err < 1e-6;  // exact data move, fp32 input round-off
        std::printf("spin permute (raw Vulkan, 2^16 %s): max |gpu - cpu| = "
                    "%.3e  [%s]\n",
                    c.label, max_err, pass ? "PASS" : "FAIL");
        all_pass = all_pass && pass;
    }
    return all_pass;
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
    if (!eng.upload(up, dn) || !eng.step(nsteps)) {
        return fail("spin mean-field", "batch");
    }
    const float* gb = eng.bloch();
    const double max_err = max_abs_diff(gb, cb, 3 * ns);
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
        const int full = ses::chebyshev_order(alpha);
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
    if (!eng.upload(up, dn) || !eng.measure(n0, n1, n2, u)) {
        return fail("spin mf measure", "measure");
    }
    const double max_err = max_abs_diff(eng.bloch(), cb, 3 * ns);
    // B = J = alpha = 0: a step only re-reads bloch() from the stored spinors,
    // so this sees whether the collapse reached them.
    if (!eng.step(1)) {
        return fail("spin mf measure", "idle step");
    }
    const double stored_err = max_abs_diff(eng.bloch(), cb, 3 * ns);
    eng.destroy();
    const bool pass = max_err < 1e-5 && stored_err < 1e-5;
    std::printf("spin mf measure (raw Vulkan, %d sites): max |gpu - cpu| = "
                "%.3e, after an idle step %.3e  [%s]\n",
                ns, max_err, stored_err, pass ? "PASS" : "FAIL");
    return pass;
}

// Product state |m> of the n-axis basis: site i is -n where bit i is set.
ses::SpinState16 axis_basis_state(ses::Vec3d n, std::uint32_t m) {
    ses::SpinLattice lat;
    lat.nx = ses::kExactSide;
    lat.ny = ses::kExactSide;
    lat.s.resize(ses::kExactSites);
    for (int i = 0; i < ses::kExactSites; ++i) {
        const double s = ((m >> i) & 1u) != 0 ? -1.0 : 1.0;
        lat.s[static_cast<std::size_t>(i)] =
            ses::spinor_from_bloch(s * n.x, s * n.y, s * n.z);
    }
    return ses::exact_from_product(lat);
}

// GPU exact projective measurement (rotate n->z, Born-sample a basis state,
// collapse, rotate back). An n-basis product |33> must come back unchanged;
// an entangled superposition of n-basis products must land on the one whose
// CDF interval holds u. States compare up to a global phase.
bool check_spin_measure_exact(ses_vk::DeviceContext& ctx) {
    const ses::Vec3d n{0.36, -0.48, 0.8};  // unit axis
    const std::uint32_t m_expect = 33;
    const ses::SpinState16 st = axis_basis_state(n, m_expect);

    // CDF {0.15, 0.35, 0.75, 1}: 300 and 301 share one 256-amplitude chunk of
    // the sampler, 40000 is the mode.
    struct Branch {
        std::uint32_t m;
        double weight;
        double u;  // a draw inside its CDF interval
    };
    constexpr Branch kBranches[] = {{300, 0.15, 0.07},
                                    {301, 0.20, 0.25},
                                    {40000, 0.40, 0.55},
                                    {65534, 0.25, 0.90}};
    ses::SpinState16 mixed;
    mixed.c.assign(ses::kExactDim, {});
    for (const Branch& b : kBranches) {
        const std::complex<double> w =
            std::polar(std::sqrt(b.weight), 0.7 * static_cast<double>(b.m % 7));
        const ses::SpinState16 s = axis_basis_state(n, b.m);
        for (std::size_t k = 0; k < s.c.size(); ++k) {
            mixed.c[k] += w * s.c[k];
        }
    }

    ses_vk::SpinEngine eng;
    if (!eng.initialize(ctx)) {
        std::printf("spin measure exact: init FAIL\n");
        return false;
    }
    eng.set_params(0.0, 0.0, 0.0, 0.0, 0.05);
    const auto lands_on = [&](const ses::SpinState16& in, double u,
                              std::uint32_t want) {
        const ses::SpinState16 ref = axis_basis_state(n, want);
        if (!eng.upload(in.c)) {
            return fail("spin measure exact", "upload");
        }
        const std::optional<std::uint32_t> m =
            eng.measure_exact(n.x, n.y, n.z, u);
        const double b_err = bloch_err(eng.bloch(), ref);
        if (!eng.download_state()) {
            return fail("spin measure exact", "download");
        }
        const float* out = eng.state();
        double amp_err = 0.0;
        std::complex<double> ov{};
        for (std::size_t k = 0; k < eng.dim(); ++k) {
            const std::complex<double> z{out[2 * k], out[2 * k + 1]};
            amp_err = worst_of(amp_err, std::abs(z) - std::abs(ref.c[k]));
            ov += std::conj(ref.c[k]) * z;
        }
        const bool ok = m.has_value() && *m == want && amp_err < 1e-4 &&
                        std::abs(ov) > 1.0 - 1e-4 && b_err < kBlochTol;
        std::printf("spin measure exact (raw Vulkan, 2^16): u=%.2f m=%u (want "
                    "%u), |amp| err = %.3e, 1 - |overlap| = %.3e, bloch %.3e  "
                    "[%s]\n",
                    u, m.value_or(0xffffffffu), want, amp_err,
                    1.0 - std::abs(ov), b_err, ok ? "PASS" : "FAIL");
        return ok;
    };
    // Top-of-CDF draw: 1 - 2^-26 is in [0, 1) in double and narrows to 1.0f
    // in float, exercising the shader clamp so it collapses onto 33, never 65535u.
    constexpr double kTopU = 1.0 - (1.0 / 67108864.0);  // 1 - 2^-26
    static_assert(kTopU < 1.0 && static_cast<float>(kTopU) == 1.0f);
    bool pass = lands_on(st, 0.5, m_expect);
    pass = lands_on(st, kTopU, m_expect) && pass;
    for (const Branch& b : kBranches) {
        pass = lands_on(mixed, b.u, b.m) && pass;
    }
    eng.destroy();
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

    KernelFixture fx(ctx);
    const int psi = fx.input(fin);
    const int hpsi = fx.storage(fin.size() * sizeof(float));
    const int bonds = fx.input(bflat);
    const int ubo = fx.uniform(hp);
    fx.pass(k_spin_hamiltonian_spv, {{0, psi}, {1, hpsi}, {2, bonds}, {3, ubo}},
            ses_vk::group_count(dim));
    const std::vector<float> out = fx.run(hpsi);
    if (out.empty()) return false;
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
    double worst_bloch = 0.0;
    for (const double dt : {0.2, 0.8}) {
        ses::SpinState16 ref = st;
        ses::chebyshev_evolve(ref, bx, by, bz, jj, dt);
        eng.set_params(bx, by, bz, jj, dt);
        if (!eng.upload(st.c) || !eng.chebyshev_step(dt) ||
            !eng.download_state()) {
            return fail("spin chebyshev", "forward batch");
        }
        worst_bloch = worst_of(worst_bloch, bloch_err(eng.bloch(), ref));
        const float* out = eng.state();
        worst_err = std::max(worst_err, compare_interleaved(out, ref.c).max_err);
        double norm = 0.0;
        for (std::size_t m = 0; m < eng.dim(); ++m) {
            norm += static_cast<double>(out[2 * m]) * out[2 * m] +
                    static_cast<double>(out[2 * m + 1]) * out[2 * m + 1];
        }
        worst_norm_err = worst_of(worst_norm_err, norm - 1.0);
        if (!eng.chebyshev_step(-dt) || !eng.download_state()) {
            return fail("spin chebyshev", "inverse batch");
        }
        worst_bloch = worst_of(worst_bloch, bloch_err(eng.bloch(), st));
        worst_inv =
            std::max(worst_inv, compare_interleaved(eng.state(), st.c).max_err);
    }
    eng.destroy();
    const bool pass =
        worst_err < 2e-3 && worst_norm_err < 1e-3 && worst_inv < 2e-3 &&
        worst_bloch < kBlochTol;
    std::printf("spin chebyshev exp(-iHt) (raw Vulkan, 2^16, dt=0.2,0.8): max "
                "|gpu - cpu| = %.3e, inv = %.3e, |norm - 1| = %.3e, bloch "
                "%.3e  [%s]\n",
                worst_err, worst_inv, worst_norm_err, worst_bloch,
                pass ? "PASS" : "FAIL");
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

    KernelFixture fx(ctx);
    const int data = fx.input(in);
    const ses_vk::EngineKernels blobs = ses_vk::engine_blobs(nx);
    for (const AxisParams& ax_params : axp) {
        fx.pass(blobs.fft, {{0, data}, {1, fx.uniform(ax_params)}},
                static_cast<std::uint32_t>(ax_params.n_lines));
    }
    const std::vector<float> out = fx.run(data);
    if (out.empty()) return false;
    const ErrStats cmp = compare_interleaved(out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool pass = max_err < tol;
    std::printf(
        "fft3 8x8x8 (raw Vulkan): max |gpu - cpu| = %.3e (tol %.3e)  [%s]\n",
        max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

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
            std::printf("%s: no native VkFFT plan, line FFT only  [SKIP]\n",
                        label);
            continue;
        }
        if (!engine.upload_state(psi0.data())) {
            return fail(label, "upload");
        }
        if (!engine.step(20)) {
            return fail(label, "step");
        }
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
    const std::vector<double> v = planar_bowl_potential(g);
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
        if (!eng.step(20) || !eng.download()) {
            std::printf("lattice2d step: download FAIL\n");
            return false;
        }
        const float* out = eng.state();

        const ErrStats cmp = compare_interleaved(out, cpu.data());
        const double max_err = cmp.max_err;
        const double tol = cmp.tol();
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
    const std::vector<double> v = planar_bowl_potential(g);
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
    if (!eng.relax(30) || !eng.download()) {
        std::printf("lattice2d relax: download FAIL\n");
        return false;
    }
    const float* out = eng.state();

    const ErrStats cmp = compare_interleaved(out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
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
    if (!eng.step(20) || !eng.download()) {
        std::printf("lattice2d absorber: download FAIL\n");
        return false;
    }
    const float* out = eng.state();

    const ErrStats cmp = compare_interleaved(out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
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
                                   ses_vk::engine_blobs(8), "engine 20 steps");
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
    return check_engine_step_modes(ctx, g, planar_bowl_potential(g), psi0,
                                   0.02, 1.0, ses_vk::engine_blobs(g.x.n),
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
    return check_engine_step_modes(ctx, g, planar_bowl_potential(g), psi0,
                                   0.02, 0.38, ses_vk::engine_blobs(g.x.n),
                                   "engine 20 steps 512x512x1 planar m*=0.38");
}

// step_async: identical recorded content submitted WITHOUT waiting on the
// compute queue (the app overlaps it with rendering). Two chained batches
// with the display bridge exercise the internal wait + the volume ping-pong;
// the result must match the CPU oracle like the blocking step, and the
// display view must flip once per COMPLETED batch, never for one in flight.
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
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data())) {
        std::printf("engine step_async (raw Vulkan): engine init FAIL\n");
        return false;
    }
    if (!engine.write_psi_to_volume()) {  // creates the ping-pong volumes
        std::printf("engine step_async (raw Vulkan): volume FAIL\n");
        return false;
    }
    ses::Field3D cpu = psi0;
    cpu_prop.step(cpu, 20);
    const VkImageView first = engine.volume_view();
    const bool sent = engine.step_async(10, {.bridge = true});
    const bool held = engine.volume_view() == first;
    const bool ran =
        engine.step_async(10, {.bridge = true}) && sent;  // waits + flips
    const bool flipped = engine.volume_view() != first;
    engine.wait_async();
    const bool flipped_back = engine.volume_view() == first;
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("engine step_async (raw Vulkan): readback FAIL\n");
        return false;
    }
    const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool view_ok = held && flipped && flipped_back;
    const bool pass = ran && max_err < tol && view_ok;
    std::printf(
        "engine step_async 2x10 + ping-pong (raw Vulkan): max |gpu - cpu| = "
        "%.3e (tol %.3e), display view held %d flipped %d back %d  [%s]\n",
        max_err, tol, held, flipped, flipped_back, pass ? "PASS" : "FAIL");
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
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data()) ||
        !engine.set_absorber(mask)) {
        std::printf("engine absorber per-step: init FAIL\n");
        return false;
    }
    std::vector<float> gpu_out;
    if (!engine.step(5, {.absorb = true}) || !engine.readback(gpu_out)) {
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

// mc_scan's indirect buffer: the VkDrawIndirectCommand the renderer draws
// (words 0..3), then the raw and the clamped triangle totals.
std::optional<std::array<std::uint32_t, 6>> read_mc_draw(
    ses_vk::DeviceContext& ctx, const ses_vk::Engine& e) {
    ses_vk::Buffer host{};
    std::optional<std::array<std::uint32_t, 6>> draw;
    constexpr VkDeviceSize kBytes = sizeof(*draw);
    if (ctx.create_host_buffer(kBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                               &host) &&
        ses_vk::copy_sync(ctx, e.mc_indirect_buffer(), host.buf, kBytes,
                          ses_vk::CopyDir::to_host)) {
        vmaInvalidateAllocation(ctx.allocator, host.alloc, 0, VK_WHOLE_SIZE);
        std::memcpy(&draw.emplace(), host.mapped, kBytes);
    }
    ctx.destroy_buffer(&host);
    return draw;
}

// GPU marching cubes vs the CPU oracle on an n^3 grid. Both sides classify the
// SAME fp32-quantized density against the SAME float-rounded iso, so the
// triangle COUNT must match exactly; GPU emits block-major, CPU row-major, so
// both meshes are canonicalized by a grid-rounded triangle key before the
// per-vertex compare (position/normal tight, colour by cyclic hue distance).
bool mc_matches_cpu(ses_vk::DeviceContext& ctx, int n) {
    const ses::Grid1D axis{-8.0, 8.0, n};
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

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(n), v, 0.02,
                           psi.data())) {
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
    const auto draw = read_mc_draw(ctx, engine);
    if (gpu_tris < 0 || !draw || !engine.mc_read_vertices(gpu_v, gpu_tris)) {
        std::printf("engine marching cubes: extract/readback FAIL\n");
        engine.destroy();
        return false;
    }
    // A cap below the surface keeps a clean prefix of the full extraction.
    const int cap = gpu_tris / 2;
    std::vector<float> cut_v;
    const bool cut_ok =
        cap > 0 && engine.mc_prepare(cap) && engine.mc_extract(iso) == cap &&
        engine.mc_read_vertices(cut_v, cap) &&
        same_bits(cut_v, std::span(gpu_v).first(cut_v.size()));
    const auto cut_draw = read_mc_draw(ctx, engine);
    engine.destroy();
    const auto tris = static_cast<std::uint32_t>(gpu_tris);
    const auto kept = static_cast<std::uint32_t>(cap);
    const bool draw_ok =
        *draw == std::array<std::uint32_t, 6>{3 * tris, 1, 0, 0, tris, tris} &&
        cut_draw.has_value() &&
        *cut_draw ==
            std::array<std::uint32_t, 6>{3 * kept, 1, 0, 0, tris, kept};

    const ses::Mesh cpu_mesh = ses::marching_cubes(den, g, iso);
    const std::vector<ses::Rgb> cpu_col = ses::phase_colors(cpu_mesh, psi);
    const int cpu_tris = static_cast<int>(cpu_mesh.vertices.size() / 3);

    bool pass = (gpu_tris == cpu_tris);
    double max_pos = 0.0;
    double max_nrm = 0.0;
    double max_col = 0.0;
    double max_sv = 0.0;  // off the S = V = 1 wheel: |max - 1|, |min|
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
        // Hue distance is cyclic: raw RGB jumps by ~1 at the wheel's six seams,
        // where fp32 and fp64 atan2 land in adjacent sextants. S = V = 1 on
        // both sides makes the hexagon inversion exact.
        const auto hue01 = [](double r, double g, double b) {
            const double mx = std::max({r, g, b});
            const double mn = std::min({r, g, b});
            const double d = mx - mn;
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
                const ses::Vec3d& nc = cpu_mesh.normals[3 * ci + vtx];
                const ses::Rgb& col = cpu_col[static_cast<std::size_t>(3 * ci + vtx)];
                const float* gv = tv + vtx * 9;
                const double p_ref[3] = {p.x, p.y, p.z};
                const double n_ref[3] = {nc.x, nc.y, nc.z};
                max_pos = worst_of(max_pos, max_abs_diff(gv, p_ref, 3));
                max_nrm = worst_of(max_nrm, max_abs_diff(gv + 3, n_ref, 3));
                max_sv = worst_of(max_sv, std::max({gv[6], gv[7], gv[8]}) - 1.0);
                max_sv = worst_of(max_sv, std::min({gv[6], gv[7], gv[8]}));
                const double dh = std::abs(hue01(gv[6], gv[7], gv[8]) -
                                           hue01(col.r, col.g, col.b));
                max_col = worst_of(max_col, std::min(dh, 1.0 - dh));  // cyclic
            }
        }
        // Cyclic hue distance in [0, 0.5]. A nearest-sample or half-cell slip
        // of the phase lookup moves it ~1e-2 on this field.
        pass = max_pos < 1e-3 && max_nrm < 2e-2 && max_col < 1e-3 &&
               max_sv < 1e-5;
    }
    pass = pass && draw_ok && cut_ok;
    std::printf(
        "engine marching cubes %d^3 (raw Vulkan): tris %d vs cpu %d, max "
        "|dpos| = %.3e, |dnrm| = %.3e, cyclic dhue = %.3e, off-wheel %.1e, "
        "draw args %d, capped prefix %d  [%s]\n",
        n, gpu_tris, cpu_tris, max_pos, max_nrm, max_col, max_sv,
        draw_ok ? 1 : 0, cut_ok ? 1 : 0, pass ? "PASS" : "FAIL");
    return pass;
}

// 64^3 = 512 cell blocks, one per mc_scan lane; 128^3 = 4096, four per lane
// (the running sum inside a lane's chunk).
bool check_engine_marching_cubes(ses_vk::DeviceContext& ctx) {
    const bool one_per_lane = mc_matches_cpu(ctx, 64);
    const bool chunked = mc_matches_cpu(ctx, 128);
    return one_per_lane && chunked;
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
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(g.x.n), v, 0.02, psi0.data())) {
        std::printf("native vkfft perf: engine init FAIL\n");
        return false;
    }
    if (!engine.vkfft_active()) {
        std::printf("native vkfft perf: plan unavailable  [SKIP]\n");
        return true;
    }
    bool ran = true;
    auto time_steps = [&engine, &psi0, &ran](bool vkfft) {
        engine.set_use_vkfft(vkfft);
        // warm-up (pipelines, driver JIT)
        ran = engine.upload_state(psi0.data()) && engine.step(5) && ran;
        const auto beg = std::chrono::steady_clock::now();
        ran = engine.step(30) && ran;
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
    return ran;
}
#endif  // SES_HAVE_VKFFT

// CPU twin of RelaxStats and the log gain. The propagator hides its renorm, so
// the Strang body is replayed from its tables: N = sum |psi|^2 dV before the
// renorm, E = -ln N / (2 dtau), peak = max |psi|^2 / N, gain = sum ln(N) / 2.
struct CpuRelaxStats {
    double energy = 0.0;
    double peak = 0.0;
    double gain = 0.0;
};

CpuRelaxStats cpu_relax_stats(const ses::ImaginaryTimePropagator3D& relaxer,
                              ses::Field3D psi, double dtau, int nsteps) {
    const std::vector<double>& half_v = relaxer.half_potential_weight();
    const std::vector<double>& kin = relaxer.kinetic_weight();
    std::vector<std::complex<double>>& a = psi.data();
    const auto mul = [&a](const std::vector<double>& w) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            a[i] *= w[i];
        }
    };
    CpuRelaxStats out;
    for (int s = 0; s < nsteps; ++s) {
        mul(half_v);
        ses::fft(psi);
        mul(kin);
        ses::ifft(psi);
        mul(half_v);
        double sum = 0.0;
        double peak = 0.0;
        for (const std::complex<double>& z : a) {
            sum += std::norm(z);
            peak = std::max(peak, std::norm(z));
        }
        const double n2 = sum * psi.grid().cell_volume();
        out.energy = -std::log(n2) / (2.0 * dtau);
        out.peak = peak / n2;
        out.gain += 0.5 * std::log(n2);
        for (std::complex<double>& z : a) {
            z /= std::sqrt(n2);
        }
    }
    return out;
}

// Imaginary-time relaxation through ses_vk::Engine, 50 steps on an 8x8x8
// harmonic grid vs ImaginaryTimePropagator3D::relax (per-step renormalize:
// reduce -> host -> scale), psi and the reported stats.
bool check_engine_relax(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-3.2, 3.2, 8};  // dV != 1
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    const double dtau = 0.05;
    const ses::ImaginaryTimePropagator3D cpu_relaxer{g, v, dtau};
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, psi0.data())) {
        std::printf("relax 50 steps (raw Vulkan): engine init FAIL\n");
        return false;
    }
    if (!engine.set_relax_tables(cpu_relaxer.half_potential_weight(),
                                 cpu_relaxer.kinetic_weight(), dtau,
                                 g.cell_volume())) {
        std::printf("relax 50 steps (raw Vulkan): set_relax_tables FAIL\n");
        return false;
    }
    double gain = 0.0;
    const ses_vk::Engine::RelaxStats stats = engine.relax_step(50, &gain);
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
    const CpuRelaxStats want = cpu_relax_stats(cpu_relaxer, psi0, dtau, 50);
    const double e_err = std::abs(stats.energy - want.energy);
    const double p_err = std::abs(stats.peak - want.peak);
    const double g_err = std::abs(gain - want.gain);
    const bool pass =
        max_err < tol && e_err < 1e-5 && p_err < 1e-5 && g_err < 1e-5;
    std::printf(
        "relax 50 steps (raw Vulkan): max |gpu - cpu| = %.3e (tol %.3e), "
        "E = %.5f (|dE| %.1e), |dpeak| %.1e, log gain %.5f (|d| %.1e)  [%s]\n",
        max_err, tol, stats.energy, e_err, p_err, gain, g_err,
        pass ? "PASS" : "FAIL");
    return pass;
}

// GPU D2h mirror-sector / single-axis parity projection, on-device state
// capture + reuse, and batched relax_step(n, &gain) parity against 1-step calls.
bool check_engine_mirror_project(ses_vk::DeviceContext& ctx) {
    const char* name = "engine mirror project";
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
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, psi0.data()) ||
        !engine.mirror_project_ready()) {
        return fail(name, "init");
    }

    double worst_proj = 0.0;
    for (int sx : {-1, 1}) {
        for (int sy : {-1, 1}) {
            for (int sz : {-1, 1}) {
                if (!engine.upload_state(psi0.data()) ||
                    !engine.project_mirror(sx, sy, sz)) {
                    return fail(name, "project_mirror");
                }
                std::vector<float> gpu_out;
                if (!read_or_fail(engine, gpu_out, name)) {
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
                return fail(name, "project_mirror");
            }
            std::vector<float> gpu_out;
            if (!read_or_fail(engine, gpu_out, name)) {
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
        return fail(name, "upload psi0");
    }
    const int h1 = engine.capture_psi_to_state();
    if (h1 < 0) {
        return fail(name, "capture_psi_to_state");
    }
    ses::Field3D psi_alt = psi0;
    ses::project_mirror_sector(psi_alt, ses::MirrorSector{1, -1, 1, 0.0});
    if (!engine.upload_state(psi_alt.data())) {
        return fail(name, "upload psi_alt");
    }
    const int h2 = engine.capture_psi_to_state(h1);
    if (h2 != h1) {
        return fail(name, "capture handle reuse");
    }
    if (!engine.copy_into_psi(h2)) {
        return fail(name, "copy_into_psi");
    }
    std::vector<float> cap_out;
    if (!read_or_fail(engine, cap_out, name)) {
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
        return fail(name, "set_relax_tables");
    }
    if (!engine.upload_state(psi0.data())) {
        return fail(name, "upload psi0");
    }
    double single_gain = 0.0;
    ses_vk::Engine::RelaxStats single_st{};
    for (int s = 0; s < 5; ++s) {
        double g1 = 0.0;
        single_st = engine.relax_step(1, &g1);
        single_gain += g1;
    }
    std::vector<float> single_out;
    if (!read_or_fail(engine, single_out, name)) {
        return false;
    }
    if (!engine.upload_state(psi0.data())) {
        return fail(name, "upload psi0");
    }
    double batch_gain = 0.0;
    const ses_vk::Engine::RelaxStats batch_st =
        engine.relax_step(5, &batch_gain);
    std::vector<float> batch_out;
    if (!read_or_fail(engine, batch_out, name)) {
        return false;
    }
    double batch_diff =
        max_abs_diff(single_out, batch_out, single_out.size());
    // 3-arg 1D-separable set_relax_tables(half_w, dtau, dV) parity against 4-arg.
    const std::vector<double> half_only =
        ses::half_potential_relax_weight(v, dtau);
    if (!engine.set_relax_tables(half_only, dtau, g.cell_volume()) ||
        !engine.upload_state(psi0.data())) {
        return fail(name, "separable set_relax_tables");
    }
    double sep_gain = 0.0;
    const ses_vk::Engine::RelaxStats sep_st = engine.relax_step(5, &sep_gain);
    std::vector<float> sep_out;
    if (!read_or_fail(engine, sep_out, name)) {
        return false;
    }
    batch_diff = worst_of(
        batch_diff, max_abs_diff(single_out, sep_out, single_out.size()));
    const double gain_diff = worst_of(std::abs(single_gain - batch_gain),
                                      single_gain - sep_gain);
    const double e_diff = worst_of(std::abs(single_st.energy - batch_st.energy),
                                   single_st.energy - sep_st.energy);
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
// async real-time resume -> a second burst, whose fresh tables re-point the
// existing descriptor sets. Against the CPU double doing the identical
// sequence (tests/eigenstate_flush_test.cpp pins the physics; this pins the
// GPU path).
bool check_engine_collapse_flush(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::regularized_coulomb_potential(g, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const double dtau = 0.05;
    const ses::SplitOperator3D cpu_prop{g, v, dt};
    const double dtau2 = 0.02;
    const ses::ImaginaryTimePropagator3D cpu_relaxer{g, v, dtau};
    const ses::ImaginaryTimePropagator3D cpu_relaxer2{g, v, dtau2};
    ses::Field3D seed = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, seed.data())) {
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
    // Same-sized buffers claim the freed memory (half V, then kx, ky, kz), so a
    // set left on the old tables cannot find the new ones there.
    const VkDeviceSize axis_bytes =
        static_cast<VkDeviceSize>(axis.n) * sizeof(float);
    ses_vk::Buffer claimed[4]{};
    bool claim_ok =
        ctx.create_device_buffer(v.size() * sizeof(float), &claimed[0]);
    for (int a = 1; a < 4; ++a) {
        claim_ok = claim_ok && ctx.create_device_buffer(axis_bytes, &claimed[a]);
    }
    const bool stepped = engine.step_async(3, {.bridge = true});
    engine.wait_async();
    const bool second_ok =
        claim_ok && stepped &&
        engine.set_relax_tables(cpu_relaxer2.half_potential_weight(),
                                cpu_relaxer2.kinetic_weight(), dtau2,
                                g.cell_volume());
    for (ses_vk::Buffer& b : claimed) {
        ctx.destroy_buffer(&b);
    }
    if (!second_ok) {
        std::printf("collapse flush (raw Vulkan): second tables FAIL\n");
        return false;
    }
    engine.relax_step(6);
    engine.release_relax_tables();
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("collapse flush (raw Vulkan): readback FAIL\n");
        return false;
    }

    ses::Field3D cpu = ses::synthesize_orbital(g, rg, st.u, 0, 0);
    cpu_relaxer.relax(cpu, 6);
    cpu_prop.step(cpu, 3);
    cpu_relaxer2.relax(cpu, 6);

    const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
    const double max_err = cmp.max_err;
    const double tol = cmp.tol();
    const bool pass = max_err < tol;
    std::printf(
        "collapse flush 2s + 6 ITP + 3 async + 6 ITP steps (raw Vulkan): max "
        "|gpu - cpu| = %.3e (tol %.3e)  [%s]\n",
        max_err, tol, pass ? "PASS" : "FAIL");
    return pass;
}

// Deflated imaginary-time relax vs ImaginaryTimePropagator3D::relax_deflated
// -- Gram-Schmidt projecting the ground state out each step so the flow
// climbs to the first excited level. Exercises create_state_buffer, the
// inner-product reduction, the axpy projection, and copy_into_psi.
bool check_engine_deflation(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-3.2, 3.2, 8};  // dV != 1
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
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, guess.data())) {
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
    const double ip_err = worst_of(std::abs(gpu_ip.real() - cpu_ip.real()),
                                   gpu_ip.imag() - cpu_ip.imag());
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

    // Converged (e^{-2 w tau} ~ 3e-7): the norm loss of one more CPU step is
    // the excited energy.
    const ses_vk::Engine::RelaxStats stats =
        engine.relax_deflated_step({ground_h}, 100);
    cpu_relaxer.relax_deflated(cpu, {&ground}, 100);
    const double want_e = cpu_relax_stats(cpu_relaxer, cpu, dtau, 1).energy;
    const double e_err = std::abs(stats.energy - want_e);
    const bool energy_ok = e_err < 1e-5;
    std::printf(
        "  deflated energy estimator (raw Vulkan): E = %.5f (5w/2 = 2.5, "
        "coarse grid), |dE| %.1e  [%s]\n",
        stats.energy, e_err, energy_ok ? "PASS" : "FAIL");

    // copy_into_psi (quantum-jump collapse): bitwise copy of the state.
    std::vector<float> copied;
    if (!engine.copy_into_psi(ground_h) || !engine.readback(copied)) {
        std::printf("deflation (raw Vulkan): copy readback FAIL\n");
        return false;
    }
    const std::vector<float> ground_staged = to_rg32f(ground.data());
    const double copy_err = max_abs_diff(copied, ground_staged, copied.size());
    const bool copy_ok = copy_err == 0.0;
    std::printf("  copy_into_psi (raw Vulkan): max err %.3e  [%s]\n", copy_err,
                copy_ok ? "PASS" : "FAIL");

    const bool pass = ip_ok && relax_ok && energy_ok && copy_ok;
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
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data())) {
        std::printf("driven 20 steps (raw Vulkan): engine init FAIL\n");
        return false;
    }
    std::vector<float> gpu_out;
    if (!engine.driven_step(drive, 1.3, dt, 20) || !engine.readback(gpu_out)) {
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
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data())) {
        std::printf("magnetic (raw Vulkan): engine init FAIL\n");
        return false;
    }

    if (!engine.rotate_z_shear(0.6)) {
        return fail("magnetic (raw Vulkan)", "rotate");
    }
    std::vector<float> gpu_out;
    if (!engine.readback(gpu_out)) {
        std::printf("magnetic (raw Vulkan): rotate readback FAIL\n");
        return false;
    }
    ses::Field3D cpu = psi0;
    ses::rotate_z(cpu, 0.6);
    const ErrStats rot = compare_interleaved(gpu_out, cpu.data());
    const double rot_err = rot.max_err;
    const double rot_tol = rot.tol();
    const bool rot_ok = rot_err < rot_tol;
    std::printf(
        "  rotate_z (three-shear, raw Vulkan): max |gpu - cpu| = %.3e "
        "(tol %.3e)  [%s]\n",
        rot_err, rot_tol, rot_ok ? "PASS" : "FAIL");

    bool step_ok = true;
    for (int fa : {2, 0}) {  // axis z then x
        const ses::MagneticPropagator3D mprop{g, v, dt, b, fa};
        if (!engine.set_potential(mprop.effective_potential()) ||
            !engine.upload_state(psi0.data())) {
            return fail("magnetic (raw Vulkan)", "upload");
        }
        if (!engine.magnetic_step(fa, 0.5 * b * (0.5 * dt), 20) ||
            !engine.readback(gpu_out)) {
            std::printf("magnetic (raw Vulkan): step readback FAIL\n");
            return false;
        }
        ses::Field3D cpu2 = psi0;
        mprop.step(cpu2, 20);
        const ErrStats cmp = compare_interleaved(gpu_out, cpu2.data());
        const double err = cmp.max_err;
        const double tol = cmp.tol();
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

// magnetic_step with the mask, as recorded: R(a) (S M R(2a))^(n-1) S R(a) M.
// At a = 0.05 a missing, doubled or misplaced mask is >= 1.2e-3 off.
bool check_engine_magnetic_absorb(ses_vk::DeviceContext& ctx) {
    const char* name = "engine magnetic absorb";
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    const double dt = 0.02;
    const double half_angle = 0.05;
    const int steps = 20;
    const std::vector<double> mask = ses::absorbing_mask(g, 2.0);
    const ses::SplitOperator3D strang{g, v, dt};
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.5}, ses::Vec3d{1.4, 1.4, 1.4},
        ses::Vec3d{0.0, 0.4, 0.0});
    const auto damp = [&mask](ses::Field3D& f) {
        for (std::size_t i = 0; i < mask.size(); ++i) {
            f.data()[i] *= mask[i];
        }
    };

    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data()) ||
        !engine.set_absorber(mask)) {
        return fail(name, "setup");
    }
    bool all_pass = true;
    for (const int fa : {2, 0}) {  // field along z then x
        std::vector<float> gpu_out;
        if (!engine.upload_state(psi0.data()) ||
            !engine.magnetic_step(fa, half_angle, steps, {.absorb = true}) ||
            !engine.readback(gpu_out)) {
            return fail(name, "batch");
        }
        ses::Field3D cpu = psi0;
        ses::rotate_axis(cpu, fa, half_angle);
        for (int s = 0; s < steps; ++s) {
            strang.step(cpu, 1);
            if (s + 1 < steps) {
                damp(cpu);
                ses::rotate_axis(cpu, fa, 2.0 * half_angle);
            } else {
                ses::rotate_axis(cpu, fa, half_angle);
                damp(cpu);
            }
        }
        const ErrStats cmp = compare_interleaved(gpu_out, cpu.data());
        const bool pass = cmp.max_err < cmp.tol();
        std::printf("%s %c (raw Vulkan): max |gpu - cpu| = %.3e (tol %.3e)  "
                    "[%s]\n",
                    name, fa == 2 ? 'z' : 'x', cmp.max_err, cmp.tol(),
                    pass ? "PASS" : "FAIL");
        all_pass = all_pass && pass;
    }
    return all_pass;
}

// Orbital synthesis: psi = (u(|r|)/|r|) Y_lm built on the GPU from a radial
// table, vs core synthesize_orbital, for every (l, m) of the ylm.slang table
// (each entry is its own hand-copied polynomial). Both sides normalize: a
// constant factor is check_engine_project's to see.
bool check_engine_synth(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-3.2, 3.2, 8};  // dV != 1
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D seed = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, seed.data())) {
        std::printf("orbital synthesis (raw Vulkan): engine init FAIL\n");
        return false;
    }

    const ses::RadialGrid rg{8.0, 1599};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = 0.5 * rg.r(i) * rg.r(i);
    }
    double worst = 0.0;
    for (int l = 0; l <= 5; ++l) {
        const ses::RadialState st =
            ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, l), 0);
        for (int m = -l; m <= l; ++m) {
            const ses::Field3D cpu = ses::synthesize_orbital(g, rg, st.u, l, m);
            if (!engine.synthesize_into_psi(st.u, l, m, rg.h(), rg.rmax,
                                            rg.n)) {
                std::printf("orbital synthesis (raw Vulkan): synthesize FAIL\n");
                return false;
            }
            std::vector<float> gpu;
            if (!engine.readback(gpu)) {
                std::printf("orbital synthesis (raw Vulkan): readback FAIL\n");
                return false;
            }
            worst = worst_of(worst, compare_interleaved(gpu, cpu.data()).max_err);
        }
    }
    const bool ok = worst < 1e-4;
    std::printf(
        "orbital synthesis (u/r)Ylm (raw Vulkan): max |gpu - cpu| = %.3e  "
        "[%s]\n",
        worst, ok ? "PASS" : "FAIL");
    return ok;
}

// Engine-level mean force: enable_mean_force (in-shader periodic central
// differences of the engine's own V) + the <grad V> reduction, vs
// ses::mean_potential_gradient on the fp64 field. Rel tolerance covers the
// fp32 psi/V narrowing. Per component, off-center on all three axes and with
// three spacings: each inv_2h[] entry has its own nonzero witness.
bool check_engine_force(ses_vk::DeviceContext& ctx) {
    const ses::Grid3D g{ses::Grid1D{-4.0, 4.0, 8}, ses::Grid1D{-4.8, 4.8, 8},
                        ses::Grid1D{-3.2, 3.2, 8}};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{1.0, 0.3, -0.6},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, psi0.data())) {
        std::printf("mean force (raw Vulkan): engine init FAIL\n");
        return false;
    }
    if (!engine.enable_mean_force()) {
        std::printf("mean force (raw Vulkan): enable_mean_force FAIL\n");
        return false;
    }
    const ses::Vec3d gpu = engine.mean_force().value_or(ses::Vec3d{});
    const ses::Vec3d cpu = ses::mean_potential_gradient(psi0, v, g);
    double rel = worst_of(0.0, gpu.x / cpu.x - 1.0);
    rel = worst_of(rel, gpu.y / cpu.y - 1.0);
    rel = worst_of(rel, gpu.z / cpu.z - 1.0);
    const bool pass = rel < 1e-4;
    std::printf("engine mean force (raw Vulkan): <grad V> = (%.4f, %.4f, %.4f),"
                " worst component rel err = %.3e  [%s]\n",
                cpu.x, cpu.y, cpu.z, rel, pass ? "PASS" : "FAIL");
    return pass;
}

// mean_force(nuclei): the analytic pull of as many nuclei as it takes, unequal
// and of both signs, the first ON a cell (r = 0), against
// ses::coulomb_mean_force. The engine's own V is 0: the kernel must not read
// it. One nucleus too many is refused.
bool check_engine_nuclear_force(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D ax{-20.0, 20.0, 64};
    const ses::Grid3D g{ax, ax, ax};
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{0.7, -0.4, 0.3}, ses::Vec3d{1.3, 1.1, 1.6},
        ses::Vec3d{0.5, 0.0, -0.8});
    std::vector<ses::Nucleus> nuclei{{{ax.coord(33), ax.coord(31), 0.0}, 1.0}};
    for (int i = 1; i <= static_cast<int>(ses_vk::kMaxNuclei); ++i) {
        nuclei.push_back({{0.35 * i * std::cos(2.4 * i),
                           0.35 * i * std::sin(2.4 * i), 0.3 * i - 2.0},
                          (i % 3 == 0 ? -0.5 : 1.0) * (1 + i % 4)});
    }
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(64),
                           std::vector<double>(psi0.data().size(), 0.0), 0.02,
                           psi0.data()) ||
        !engine.enable_mean_force()) {
        std::printf("engine nuclear force (raw Vulkan): setup FAIL\n");
        return false;
    }
    const bool refused = !engine.mean_force(nuclei);
    nuclei.pop_back();
    const std::optional<ses::Vec3d> gpu = engine.mean_force(nuclei);
    const ses::Vec3d cpu = ses::coulomb_mean_force(psi0, nuclei);
    const double rel = gpu ? rel_err(*gpu, cpu) : 1.0;
    const bool pass = refused && rel < 1e-5;
    std::printf("engine nuclear force (raw Vulkan): %zu nuclei, <grad V> = "
                "(%.4f, %.4f, %.4f), rel err = %.3e, one more refused %d  [%s]\n",
                nuclei.size(), cpu.x, cpu.y, cpu.z, rel, refused ? 1 : 0,
                pass ? "PASS" : "FAIL");
    return pass;
}

// mean_quanta, damp_quanta (one step, and a long theta split in several) and
// lower_quantum_from against ses.oscillator3d, on either FFT: a lopsided packet,
// a box of three lengths, w != 1, a complex direction. Reading <N> gives psi
// back; a dead handle and the projection seam touch nothing.
bool check_engine_oscillator(ses_vk::DeviceContext& ctx) {
    const char* name = "engine oscillator (raw Vulkan)";
    constexpr double kOmega = 0.4;
    constexpr double kLong = 4.0;
    const ses::Grid3D g{ses::Grid1D{-12.0, 12.0, 64},
                        ses::Grid1D{-11.0, 13.0, 64},
                        ses::Grid1D{-10.0, 11.0, 64}};
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.1, -0.7, 0.9}, ses::Vec3d{1.3, 1.1, 1.6},
        ses::Vec3d{0.5, -0.3, 0.8});
    const ses::Field3D state = ses::gaussian_wavepacket(
        g, ses::Vec3d{-0.6, 1.2, 0.4}, ses::Vec3d{1.5, 1.2, 1.0},
        ses::Vec3d{-0.2, 0.7, 0.4});
    const ses::DipoleMatrixElement c{{0.5, 0.1}, {-0.3, 0.6}, {0.2, -0.4}};
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(64),
                           std::vector<double>(psi0.data().size(), 0.0), 0.02,
                           psi0.data())) {
        return fail(name, "init");
    }
    const int handle = engine.create_state_buffer(state.data());
    if (handle < 0 || ses::quanta_damping(g, kOmega, kLong).steps < 2) {
        return fail(name, "setup");
    }
    const double n = ses::mean_quanta(psi0, kOmega);
    ses::Field3D damped = psi0;
    ses::damp_quanta(damped, kOmega, 0.3);
    ses::Field3D long_damped = psi0;
    ses::damp_quanta(long_damped, kOmega, kLong);
    ses::Field3D lowered = state;
    ses::lower_quantum(lowered, kOmega, c);

    bool pass = true;
    for (const bool vkfft : {false, true}) {
        engine.set_use_vkfft(vkfft);
        std::vector<float> out;
        // Worst |gpu - want| over want's largest value.
        const auto off = [&](const ses::Field3D& want) {
            if (!engine.readback(out)) {
                return std::numeric_limits<double>::infinity();
            }
            const ErrStats s = compare_interleaved(out, want.data());
            return s.max_err / s.max_mag;
        };
        if (!engine.upload_state(psi0.data())) {
            return fail(name, "upload");
        }
        const double n_err = worst_of(
            0.0, engine.mean_quanta(kOmega).value_or(std::nan("")) - n);
        double worst = off(psi0);
        bool ran = engine.damp_quanta(kOmega, 0.3);
        worst = worst_of(worst, off(damped));
        ran = engine.upload_state(psi0.data()) &&
              engine.damp_quanta(kOmega, kLong) && ran;
        worst = worst_of(worst, off(long_damped));
        ran = engine.lower_quantum_from(handle, kOmega, c) && ran;
        worst = worst_of(worst, off(lowered));

        ctx.fault.project = true;
        const bool refused = !engine.mean_quanta(kOmega) &&
                             !ctx.fault.project &&
                             !engine.lower_quantum_from(handle + 1, kOmega, c);
        worst = worst_of(worst, off(lowered));
        const bool ok = ran && refused && n_err < 1e-6 && worst < 1e-5;
        std::printf("%s: %s: <N> = %.6f, |gpu - cpu| = %.1e; damped, long "
                    "damped, lowered: worst rel err = %.2e, refusals %d  [%s]\n",
                    name, vkfft ? "VkFFT" : "line FFT", n, n_err, worst,
                    refused ? 1 : 0, ok ? "PASS" : "FAIL");
        pass = pass && ok;
    }
    return pass;
}

// Cell (1,0,0) sits within fp32 rounding of rmax: r = nextafter(8.0f, 0), where
// i0 = int(r / h - 1) is 59 in fp64 but 60 == n_radial in fp32. Its radial
// weight is ~0, never 1/r. Cell (0,0,0) is an ordinary bin at r ~ 7.
// Why 60: fl(h) is 5.6e-8 short of h, nearly r's own 6.0e-8 from rmax, so an
// inexact GPU division still rounds r / h up to 61 (72 never did on the P5000).
struct StraddlerRig {
    static constexpr int kCell = 1;
    ses::RadialGrid rg{8.0, 60};
    ses::Grid3D g;

    StraddlerRig() {
        const double x = static_cast<double>(std::nextafter(8.0f, 0.0f));
        const ses::Grid1D ax{0.0, 7.0, 8};
        g = ses::Grid3D{ses::Grid1D{x - 1.0, x + 7.0, 8}, ax, ax};
    }
    bool straddles() const {
        const double r = g.x.coord(kCell);
        const float rf = static_cast<float>(r);
        const float hf = static_cast<float>(rg.h());
        return r < rg.rmax && static_cast<int>(r / rg.h() - 1.0) == rg.n - 1 &&
               static_cast<int>(rf / hf - 1.0f) == rg.n;
    }
};

// Orbital-free angular projection: GPU deposit (sorted-gather per radial
// bin) + CPU-double radial dot vs project_radial_angular for every (l, m) of
// the ylm.slang table, plus determinism (a second deposit must reproduce the
// amplitude bit-for-bit).
bool check_engine_project(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-3.2, 3.2, 8};  // dV != 1
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D seed = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, seed.data())) {
        std::printf("orbital-free projection (raw Vulkan): engine init FAIL\n");
        return false;
    }
    const int l_max = 5;
    std::vector<ses::ProjectorState> states;
    for (int lev = 0; lev < 2; ++lev) {
        for (int l = 0; l <= l_max; ++l) {
            for (int m = -l; m <= l; ++m) {
                states.push_back({lev, l, m});
            }
        }
    }
    const ses::Field3D psi = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.5, -0.4}, ses::Vec3d{1.7, 1.7, 1.7},
        ses::Vec3d{0.3, -0.2, 0.1});
    bool deposited = engine.upload_state(psi.data());
    bool deterministic = true;
    int fullest = 0;
    // Relative to the amplitude itself: no component may hide behind a big one.
    double worst = 0.0;
    double smallest = std::numeric_limits<double>::infinity();
    // 200 shells hold fewer cells each than the kernel has lanes; 8 hold more.
    for (const int shells : {200, 8}) {
        const ses::RadialGrid rg{8.0, shells};
        std::vector<std::vector<double>> u_by_level(2);
        for (int i = 0; i < rg.n; ++i) {
            const double r = rg.r(i);
            u_by_level[0].push_back(r * std::exp(-r));
            u_by_level[1].push_back(r * r * std::exp(-0.5 * r));
        }
        const ses::RadialBinIndex idx = ses::build_radial_bin_index(g, rg);
        for (std::size_t b = 1; b < idx.bin_off.size(); ++b) {
            fullest = std::max(fullest, static_cast<int>(idx.bin_off[b] -
                                                         idx.bin_off[b - 1]));
        }
        if (!engine.set_projection_index(idx.sorted_cell, idx.bin_off, rg.n,
                                         rg.h(), l_max)) {
            std::printf(
                "orbital-free projection (raw Vulkan): set_projection_index "
                "FAIL\n");
            return false;
        }
        deposited = deposited && engine.project_psi();
        const ses::RadialAngularProjection cpu =
            ses::project_radial_angular(psi, rg, u_by_level, states, l_max);
        for (std::size_t s = 0; s < states.size(); ++s) {
            const ses::ProjectorState& st = states[s];
            const std::complex<double> gpu = engine.project_amplitude(
                u_by_level[static_cast<std::size_t>(st.level)], st.l, st.m);
            const std::complex<double> ref =
                cpu.amp[s] * std::sqrt(cpu.norm2[s]);
            worst = worst_of(worst, std::abs(gpu - ref) / std::abs(ref));
            smallest = std::min(smallest, std::abs(ref));
        }
        const std::complex<double> a1 =
            engine.project_amplitude(u_by_level[1], 1, 0);
        const bool redeposited = engine.project_psi();
        const std::complex<double> a2 =
            engine.project_amplitude(u_by_level[1], 1, 0);
        deterministic = deterministic && redeposited && a1 == a2;
    }

    const StraddlerRig rig_s;
    const ses::RadialGrid& rg_s = rig_s.rg;
    const ses::Grid3D& g_s = rig_s.g;
    ses::Field3D psi_s{g_s};
    psi_s(StraddlerRig::kCell, 0, 0) = {1.0, 0.0};
    const std::vector<double> v_s(static_cast<std::size_t>(g_s.size()), 0.0);
    std::vector<std::vector<double>> u_s(
        1, std::vector<double>(static_cast<std::size_t>(rg_s.n), 1.0));
    ses_vk::Engine eng_s;
    bool straddler_ok = false;
    double straddler_err = 1.0;
    if (eng_s.initialize(ctx, g_s, ses_vk::engine_blobs(8), v_s, 0.02, psi_s.data())) {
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

    const bool straddles = rig_s.straddles();
    const bool ok = deposited && worst < 1e-3 && deterministic && straddles &&
                    straddler_ok && fullest > 2 * 64;  // three gather rounds
    std::printf(
        "orbital-free projection <n|psi> (raw Vulkan): deposited %d, max rel = "
        "%.3e over %zu (smallest |amp| %.1e, fullest shell %d cells), "
        "straddler = %.3e (straddles %d), deterministic = %d  [%s]\n",
        deposited ? 1 : 0, worst, 2 * states.size(), smallest, fullest,
        straddler_err, straddles ? 1 : 0, deterministic ? 1 : 0,
        ok ? "PASS" : "FAIL");
    return ok;
}

// dipole_between from two resident states (synthesized on the GPU via
// synthesize_state -- also exercising the psi-untouched atlas path) vs
// ses::dipole_matrix_element over the same synthesized orbitals.
bool check_engine_dipole_between(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-3.2, 3.2, 8};  // dV != 1
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D seed = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.5, 1.5, 1.5}, ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, seed.data())) {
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

    const double rel = rel_err(
        gpu, ses::dipole_matrix_element(
                 ses::synthesize_orbital(g, rg, s0.u, 0, 0),
                 ses::synthesize_orbital(g, rg, p0.u, 1, 0)));
    const bool pass = rel < 1e-4;
    std::printf("dipole_between resident states (raw Vulkan): rel err = %.3e  "
                "[%s]\n",
                rel, pass ? "PASS" : "FAIL");
    engine.release_state(from_h);
    engine.release_state(to_h);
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
// run must re-create every lazily-wired descriptor set (destroy() resets the
// whole EngineSession), so a step matches the CPU oracle. Without the reset the stale handles bind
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

    // absorb + bridge touch the LAZY sets; a default step only EAGER ones.
    auto run = [&](ses_vk::Engine& e, int nsteps) -> bool {
        if (!e.set_absorber(mask)) {
            return fail("engine reinit", "set_absorber");
        }
        if (!e.write_psi_to_volume()) {
            return fail("engine reinit", "write_psi_to_volume");
        }
        const VkImageView shown = e.volume_view();
        if (!e.step(nsteps, {.absorb = true, .bridge = true})) {
            return fail("engine reinit", "step");
        }
        return e.volume_view() != shown || fail("engine reinit", "bridge flip");
    };

    // Reference: a FRESH engine that ran the sequence once -- the deterministic
    // fp32 result a correct re-init must reproduce bit-for-bit.
    ses_vk::Engine ref;
    if (!ref.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data()) ||
        !run(ref, 20)) {
        std::printf("engine reinit (raw Vulkan): reference FAIL\n");
        return false;
    }
    std::vector<float> ref_out;
    if (!ref.readback(ref_out)) {
        std::printf("engine reinit (raw Vulkan): reference readback FAIL\n");
        return false;
    }

    // LIMIT: without the validation layer a stale bind can coincide (VMA hands
    // cycle 2 the memory of cycle 1).
    ses_vk::Engine sub;
    if (!sub.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data()) ||
        !run(sub, 3)) {
        std::printf("engine reinit (raw Vulkan): first cycle FAIL\n");
        return false;
    }
    sub.destroy();
    if (!sub.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data()) ||
        !run(sub, 20)) {
        std::printf("engine reinit (raw Vulkan): second cycle FAIL\n");
        return false;
    }
    std::vector<float> sub_out;
    if (!sub.readback(sub_out) || sub_out.size() != ref_out.size()) {
        std::printf("engine reinit (raw Vulkan): subject readback FAIL\n");
        return false;
    }
    // Deterministic ops on one device -> bitwise equal iff every lazy set was
    // rebuilt; a stale-bind yields garbage or a device error.
    const bool pass = same_bits(sub_out, ref_out);
    std::printf(
        "engine reinit (lazy sets: init->run->destroy->init->run vs fresh ref, "
        "raw Vulkan): max |sub - ref| = %.3e (bitwise)  [%s]\n",
        max_abs_diff(sub_out, ref_out, sub_out.size()), pass ? "PASS" : "FAIL");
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
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, psi0.data())) {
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
    // High l too; both paths share ylm.slang, so this is parity, not an oracle.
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
    if (hs < 0 || hp < 0 || hh < 0 || !(n2s > 0.0) || !(n2p > 0.0) ||
        !(n2h > 0.0)) {
        std::printf("mcwf_axpy (raw Vulkan): synthesize FAIL\n");
        return false;
    }
    // Chain path.
    if (!engine.upload_state(psi0.data())) {
        return fail("mcwf_axpy (raw Vulkan)", "upload");
    }
    if (!engine.add_state_into_psi(hs, 0.03, -0.01) ||
        !engine.add_state_into_psi(hp, -0.02, 0.04) ||
        !engine.add_state_into_psi(hh, 0.015, 0.025)) {
        return fail("mcwf_axpy (raw Vulkan)", "add_state_into_psi");
    }
    std::vector<float> chain;
    if (!engine.readback(chain)) {
        std::printf("mcwf_axpy (raw Vulkan): readback FAIL\n");
        return false;
    }
    // Fused path (same coefficients, cached-norm normalizers).
    if (!engine.upload_state(psi0.data())) {
        return fail("mcwf_axpy (raw Vulkan)", "upload");
    }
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
    const double max_err = max_abs_diff(fused, chain, chain.size());
    const double tol = 1e-5;  // fp32 reorder between the two evaluations

    // Near-rmax fp32 straddler: radial_u_over_r must not read slot 1 when
    // r < rmax rounds i0 = int(r / h - 1) up to n_radial.
    const StraddlerRig rig_s;
    const ses::RadialGrid& rg_s = rig_s.rg;
    const ses::Grid3D& g_s = rig_s.g;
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
    if (eng_s.initialize(ctx, g_s, ses_vk::engine_blobs(8), v_s, 0.02, zero_s.data()) &&
        eng_s.mcwf_axpy(strad_terms, rg_s.h(), rg_s.rmax, rg_s.n)) {
        std::vector<float> out_s;
        constexpr std::size_t kAt = 2 * StraddlerRig::kCell;
        if (eng_s.readback(out_s) && out_s.size() >= kAt + 2) {
            strad_leak = std::hypot(out_s[kAt], out_s[kAt + 1]);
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

// psi against its RG16F texels. Vulkan allows RTE or RTZ for narrowing stores:
// a texel outside both is illegal; rtz_only tells which one the driver does.
struct QuantStats {
    std::size_t illegal = 0;
    std::size_t rtz_only = 0;
    double max_quant = 0.0;
};

QuantStats match_quantized(const std::vector<float>& psi,
                           const std::vector<float>& texels) {
    const auto bits = [](float x) { return std::bit_cast<std::uint32_t>(x); };
    QuantStats q;
    if (texels.size() != psi.size()) {
        q.illegal = psi.size();
        return q;
    }
    for (std::size_t i = 0; i < psi.size(); ++i) {
        const float rte = f16_quantize(psi[i]);
        const bool is_rte = bits(texels[i]) == bits(rte);
        const bool is_rtz = bits(texels[i]) == bits(f16_quantize_rtz(psi[i]));
        q.illegal += !is_rte && !is_rtz;
        q.rtz_only += is_rtz && !is_rte;
        q.max_quant = std::max(
            q.max_quant, static_cast<double>(std::abs(rte - psi[i])));
    }
    return q;
}

// Texels of the DISPLAYED volume; empty when there is none.
std::vector<float> read_display_volume(ses_vk::DeviceContext& ctx,
                                       ses_vk::Engine& engine,
                                       const ses::Grid3D& g) {
    struct alignas(16) Params {
        std::int32_t nx, ny, nz, pad0;
    };
    const std::size_t n = static_cast<std::size_t>(g.size());
    const ses_vk::EngineKernels blobs = ses_vk::engine_blobs(g.x.n);
    KernelFixture fx(ctx);
    const int texels = fx.storage(2 * n * sizeof(float));
    const int img =
        fx.borrowed_image(engine.volume_image(), engine.volume_view());
    const int ubo = fx.uniform(Params{g.x.n, g.y.n, g.z.n, 0});
    fx.pass(blobs.bridge_load,
            {{0, texels}, {1, img}, {2, ubo}}, ses_vk::group_count(n));
    return fx.run(texels);
}

// psi -> RG16F display volume, both writers: write_psi_to_volume and the bridge
// tail of a step batch, which must flip the display onto a volume holding the
// psi AFTER the batch.
bool check_engine_bridge(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-4.0, 4.0, 8};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v =
        ses::soft_coulomb_potential(g, 1.0, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{2.0, 0.0, 0.0},
                                                 ses::Vec3d{1.2, 1.2, 1.2},
                                                 ses::Vec3d{0.0, 0.5, 0.0});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, psi0.data())) {
        std::printf("bridge (raw Vulkan): engine init FAIL\n");
        return false;
    }
    std::vector<float> psi_ref;
    if (!engine.step(20) ||  // a non-trivial psi to copy
        !engine.readback(psi_ref) || !engine.write_psi_to_volume()) {
        std::printf("bridge (raw Vulkan): write FAIL\n");
        return false;
    }
    const QuantStats direct =
        match_quantized(psi_ref, read_display_volume(ctx, engine, g));

    const VkImageView before = engine.volume_view();
    const bool stepped = engine.step(5, {.bridge = true});
    const bool flipped = engine.volume_view() != before;
    if (!stepped || !engine.readback(psi_ref)) {
        std::printf("bridge (raw Vulkan): tail readback FAIL\n");
        return false;
    }
    const QuantStats tail =
        match_quantized(psi_ref, read_display_volume(ctx, engine, g));

    const bool pass = direct.illegal == 0 && flipped && tail.illegal == 0;
    std::printf(
        "bridge psi -> RG16F volume -> SSBO (raw Vulkan): %zu texel(s) "
        "outside RTE/RTZ, rtz-only %zu, quantization %.3e; step tail flipped "
        "%d, %zu outside  [%s]\n",
        direct.illegal, direct.rtz_only, direct.max_quant, flipped,
        tail.illegal, pass ? "PASS" : "FAIL");
    return pass;
}

// The feat_* flags are create_device's support query, and it asks for exactly
// what they say: Vulkan cannot read the enabled set back. A device without one
// fails here, not later at a barrier, a render pass or a stage timing.
bool check_device_features(ses_vk::DeviceContext& ctx) {
    const bool pass = ctx.feat_synchronization2 && ctx.feat_dynamic_rendering &&
                      ctx.feat_host_query_reset;
    std::printf("device feature negotiation: sync2=%d dynRender=%d "
                "hostQueryReset=%d  [%s]\n",
                ctx.feat_synchronization2 ? 1 : 0,
                ctx.feat_dynamic_rendering ? 1 : 0,
                ctx.feat_host_query_reset ? 1 : 0, pass ? "PASS" : "FAIL");
    return pass;
}

// Stamp deltas are mod 2^valid_bits: a swapped pair reads as hours, never < 0.
bool stamps_in_order(double total_ms, std::initializer_list<double> stages_ms) {
    return total_ms > 0.0 && total_ms < 1e4 && std::max(stages_ms) <= total_ms;
}

// GPU timestamp instrumentation. profile_step() must return a valid per-stage
// breakdown of one 256^3 propagation step with ordered stamps and both FFTs > 0. Prints the empirical decomposition of
// the bandwidth-bound step (min-of-5, per the bench policy).
bool check_timestamp_profile(ses_vk::DeviceContext& ctx) {
    const ses::Grid1D axis{-8.0, 8.0, 256};
    const ses::Grid3D g{axis, axis, axis};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{1.0, 0.0, 0.0}, ses::Vec3d{2.0, 2.0, 2.0}, ses::Vec3d{});
    ses_vk::Engine engine;
    if (!engine.initialize(ctx, g, ses_vk::engine_blobs(g.x.n), v, 0.02, psi0.data())) {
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
    const bool step_pass =
        best.valid && best.fwd_fft_ms > 0.0 && best.inv_fft_ms > 0.0 &&
        stamps_in_order(best.total_ms, {best.kick_ms, best.fwd_fft_ms,
                                        best.kin_mul_ms, best.inv_fft_ms});
    const double fft = best.fwd_fft_ms + best.inv_fft_ms;
    std::printf(
        "timestamp profile 256^3 step (raw Vulkan): kick %.3f + fwdFFT %.3f + "
        "kin_mul %.3f + invFFT %.3f = %.3f ms (FFT pair %.0f%%)  [%s]\n",
        best.kick_ms, best.fwd_fft_ms, best.kin_mul_ms, best.inv_fft_ms,
        best.total_ms,
        best.total_ms > 0.0 ? 100.0 * fft / best.total_ms : 0.0,
        !kBuiltWithVkFFT ? "SKIP" : step_pass ? "PASS" : "FAIL");

    // 256 terms per lane, the production depth of the shared reduction loop.
    double cpu_sum = 0.0;
    double cpu_peak = 0.0;
    for (const std::complex<double>& z : psi0.data()) {
        cpu_sum += std::norm(z);
        cpu_peak = std::max(cpu_peak, std::norm(z));
    }
    cpu_sum *= g.cell_volume();
    const ses_vk::Engine::NormPeak np = engine.norm_and_peak();
    const double sum_rel = std::abs(np.sum - cpu_sum) / cpu_sum;
    const double peak_rel = std::abs(np.peak - cpu_peak) / cpu_peak;
    const bool reduce_pass = np.ok && sum_rel < 1e-5 && peak_rel < 1e-6;
    std::printf("norm/peak 256^3 (raw Vulkan): rel err sum %.3e, peak %.3e  "
                "[%s]\n",
                sum_rel, peak_rel, reduce_pass ? "PASS" : "FAIL");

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
                     rbest.norm_reduce_ms > 0.0 &&
                     stamps_in_order(rbest.total_ms, {rbest.step_body_ms,
                                                      rbest.norm_reduce_ms});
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
    return (step_pass || !kBuiltWithVkFFT) && reduce_pass && relax_pass;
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

    // fused_renorm = false leaves the engine its two-submit renorm.
    bool boot(ses_vk::DeviceContext& ctx, ses_vk::Engine& e, const char* name,
              bool relax_tables, bool fused_renorm = true) {
        auto blobs = ses_vk::engine_blobs(8);
        if (!fused_renorm) {
            blobs.norm_finalize = {};
        }
        if (!e.initialize(ctx, g, blobs, v, dt, psi0.data())) {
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

// relax_step: a failed submit must yield NO stats (stale partials would fake
// energy/peak) and leave psi untouched (the batch was never submitted).
bool check_fault_relax_submit(ses_vk::DeviceContext& ctx) {
    const char* name = "fault relax submit";
    FaultRig rig;
    const auto refused = [&](const char* what, bool fused_renorm) {
        ses_vk::Engine e;
        std::vector<float> pre;
        std::vector<float> post;
        if (!rig.boot(ctx, e, name, true, fused_renorm) ||
            !read_or_fail(e, pre, name)) {
            return false;
        }
        e.relax_step(1);  // partials of a step that ran: the stale ones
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
        const bool untouched = same_bits(pre, post);
        const bool ok = consumed && latched && st.energy == 0.0 &&
                        st.peak == 0.0 && untouched;
        std::printf("%s, %s renorm (raw Vulkan): consumed %d, latched %d, "
                    "stats %.3g/%.3g, psi untouched %d  [%s]\n",
                    name, what, consumed, latched, st.energy, st.peak,
                    untouched, ok ? "PASS" : "FAIL");
        return ok;
    };
    const bool fused = refused("fused", true);
    return refused("two-submit", false) && fused;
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
    if (!read_or_fail(e, pre, name)) {
        return false;
    }
    const auto dropped = [&](const char* what, auto&& batch) {
        ctx.fault.vkfft = true;
        const bool refused = !batch();
        e.wait_async();
        const bool consumed = !ctx.fault.vkfft;
        ctx.fault.vkfft = false;
        const bool latched = take_latch(ctx);
        std::vector<float> post;
        if (!read_or_fail(e, post, name)) {
            return false;
        }
        const bool untouched = same_bits(pre, post);
        const bool ok = consumed && refused && latched && untouched;
        std::printf("%s, %s (raw Vulkan): consumed %d, refused %d, latched "
                    "%d, psi untouched %d  [%s]\n",
                    name, what, consumed, refused, latched, untouched,
                    ok ? "PASS" : "FAIL");
        return ok;
    };
    const bool blocking = dropped("step", [&] { return e.step(5); });
    return dropped("step_async", [&] { return e.step_async(5); }) && blocking;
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
    const bool ran = e.step_async(5);
    e.wait_async();
    const bool consumed = !ctx.fault.async_begin;
    ctx.fault.async_begin = false;
    const bool lost = take_latch(ctx);
    const bool ref_ran = ref.step(5);
    std::vector<float> a;
    std::vector<float> b;
    if (!read_or_fail(e, a, name) || !read_or_fail(ref, b, name)) {
        return false;
    }
    e.destroy();
    ref.destroy();
    const bool equal = ran && ref_ran && same_bits(a, b);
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
    const bool refused = !e.step_async(5);
    e.wait_async();
    const bool consumed = !ctx.fault.async_end;
    ctx.fault.async_end = false;
    const bool latched = take_latch(ctx);
    if (!read_or_fail(e, post, name)) {
        return false;
    }
    e.destroy();
    const bool untouched = same_bits(pre, post);
    const bool pass = consumed && refused && latched && untouched;
    std::printf("%s (raw Vulkan): consumed %d, refused %d, latched %d, psi "
                "untouched %d  [%s]\n",
                name, consumed, refused, latched, untouched,
                pass ? "PASS" : "FAIL");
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
    // The body's one passes; <phi|psi>'s fails. A refused begin latches nothing,
    // so only the returned false keeps the renormalization out.
    using Injector = ses_vk::DeviceContext::FaultInjector;
    const auto refused = [&](const char* what, int Injector::* fail_after,
                             bool latches) {
        std::vector<float> pre;
        std::vector<float> post;
        if (!read_or_fail(e, pre, name)) {
            return false;
        }
        ctx.fault.*fail_after = 1;
        const ses_vk::Engine::RelaxStats st = e.relax_deflated_step({h}, 1);
        const bool consumed = ctx.fault.*fail_after < 0;
        ctx.fault.*fail_after = -1;
        const bool latched = take_latch(ctx);
        if (!read_or_fail(e, post, name)) {
            return false;
        }
        const double n2 = norm2_interleaved(post, rig.g.cell_volume());
        const bool body_ran = !same_bits(pre, post);
        const bool ok = consumed && latched == latches && st.energy == 0.0 &&
                        body_ran && n2 < 0.999;
        std::printf("%s, %s (raw Vulkan): consumed %d, latched %d, stats "
                    "%.3g, body ran %d, norm^2 after = %.4f (must stay < 1: "
                    "no renorm)  [%s]\n",
                    name, what, consumed, latched, st.energy, body_ran, n2,
                    ok ? "PASS" : "FAIL");
        return ok;
    };
    const bool submit = refused("submit", &Injector::submit_fail_after, true);
    return refused("begin", &Injector::begin_fail_after, false) && submit;
}

// synthesize_state: a failed submit anywhere in the chain (radial upload,
// synth, norm, scale) must not hand out a handle -- an unnormalized state is
// not a state.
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
    constexpr int kSubmits = 4;  // upload, synth, norm, scale
    for (int k = 0; k < kSubmits; ++k) {
        ctx.fault.submit_fail_after = k;
        const ses_vk::Engine::SynthResult r = e.synthesize_state(
            u, 0, 0, h_radial, n_radial * h_radial, n_radial);
        const bool consumed = ctx.fault.submit_fail_after < 0;
        ctx.fault.submit_fail_after = -1;
        const bool latched = take_latch(ctx);
        const bool ok = consumed && latched && r.handle < 0;
        if (!ok) {
            std::printf("%s (raw Vulkan): submit #%d: consumed %d, latched %d, "
                        "handle %d\n",
                        name, k, consumed, latched, r.handle);
        }
        pass = pass && ok;
    }
    e.destroy();
    std::printf("%s (raw Vulkan): every submit of the chain refuses a handle  "
                "[%s]\n",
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
    const bool step_refused = !e.step(1, bridge);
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
    const bool pass = step_refused && step_consumed && step_latched &&
                      step_kept && write_refused && write_consumed && write_latched &&
                      write_kept;
    std::printf("%s (raw Vulkan): step refused %d consumed %d latched %d kept "
                "%d; write refused %d consumed %d latched %d kept %d  [%s]\n",
                name, step_refused, step_consumed, step_latched, step_kept,
                write_refused, write_consumed, write_latched, write_kept,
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
    if (!eng.upload(st.c)) {
        return fail(name, "upload");
    }

    // Transient begin failure on the sample/collapse OneShot (after n->z
    // rotation ran): must report nullopt, stay live (!device_lost), and roll
    // state_ back from z to n so the state is uncorrupted.
    ctx.fault.begin_fail_after = 1;
    const std::optional<std::uint32_t> m_begin =
        eng.measure_exact(n0, n1, n2, 0.5);
    const bool begin_consumed = ctx.fault.begin_fail_after < 0;
    ctx.fault.begin_fail_after = -1;
    const bool begin_live = !ctx.device_lost;
    const double rollback_err =
        eng.download_state() ? compare_interleaved(eng.state(), st.c).max_err
                             : 1e9;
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
    std::array<float, ses_vk::SpinMeanFieldEngine::kSites> u{};
    u.fill(0.5f);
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
                          [&] { return mf.measure(0.0, 0.0, 1.0, u); }) &&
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
    const bool got_a = a.step(5) && a.download();
    const bool got_b = b.step(5) && b.download();
    const std::size_t n = static_cast<std::size_t>(g.size()) * 2;
    const bool equal = sent && got_a && got_b &&
                       same_bits({a.state(), n}, {b.state(), n});
    a.destroy();
    b.destroy();
    const bool pass = still_ready && equal;
    std::printf("%s (raw Vulkan): ready %d, 5 steps bitwise equal %d  [%s]\n",
                name, still_ready, equal, pass ? "PASS" : "FAIL");
    return pass;
}


// ---- H2+ Ehrenfest rotor kernels (CPU oracle: ses.potential / ses.rotor) ---

// Nuclei off the grid points (no lattice-symmetric shortcuts), and both ON a
// cell at R = 2, as the scene boots: the kernels' r = 0 branches.
constexpr ses::Vec3d kTilted{0.61, 0.13, 0.78};
constexpr ses::Vec3d kOnGrid{0.0, 0.0, 1.0};

struct RotorRig {
    ses::Grid3D g{ses::Grid1D{-8.0, 8.0, 64}, ses::Grid1D{-8.0, 8.0, 64},
                  ses::Grid1D{-8.0, 8.0, 64}};
    double R = 2.0;
    ses::Vec3d n;
    double dt = 0.01;
    ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{0.3, -0.2, 0.2}, ses::Vec3d{1.0, 1.0, 1.0}, ses::Vec3d{});

    explicit RotorRig(ses::Vec3d axis = kTilted) : n(ses::normalized(axis)) {}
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
    std::vector<float> gpu;
    if (!engine.step(20) || !engine.readback(gpu)) {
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
bool two_center_forces_match(ses_vk::DeviceContext& ctx, const char* name,
                             ses::Vec3d axis) {
    RotorRig rig{axis};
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

bool check_engine_two_center_forces(ses_vk::DeviceContext& ctx) {
    const bool tilted =
        two_center_forces_match(ctx, "engine two-center forces", kTilted);
    const bool on_grid = two_center_forces_match(
        ctx, "engine two-center forces, nuclei on cells", kOnGrid);
    return tilted && on_grid;
}

// Direct V parity: the GPU-built two-center potential read back cell by cell
// against the CPU builder (float32 Si: ~1e-6 Ha; the step contract above
// would only notice ~1e-3).
bool two_center_potential_matches(ses_vk::DeviceContext& ctx, const char* name,
                                  ses::Vec3d axis) {
    RotorRig rig{axis};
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
    const double max_err = max_abs_diff(gpu, cpu, cpu.size());
    double max_mag = 0.0;
    for (double vc : cpu) {
        max_mag = std::max(max_mag, std::abs(vc));
    }
    const double tol = 2e-5;  // abs, Ha; |V| <= 2/h + 1/R, float32 Si ~1e-6
    const bool pass = max_err < tol;
    std::printf("%s (raw Vulkan): max |V_gpu - V_cpu| = %.3e Ha (|V| <= %.2f, "
                "tol %.1e)  [%s]\n",
                name, max_err, max_mag, tol, pass ? "PASS" : "FAIL");
    return pass;
}

bool check_engine_two_center_potential_values(ses_vk::DeviceContext& ctx) {
    const bool tilted = two_center_potential_matches(
        ctx, "engine two-center potential values", kTilted);
    const bool on_grid = two_center_potential_matches(
        ctx, "engine two-center potential values, nuclei on cells", kOnGrid);
    return tilted && on_grid;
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
    const double dth = 0.02;  // rad per step
    const ses::Vec3d L =
        ses::normalized(ses::cross(rig.n, ses::Vec3d{1.0, 0.0, 0.0}));
    std::vector<ses::Vec3d> axes;
    ses::RigidRotor rot{rig.n, L, rig.dt / dth};  // |omega| dt = dth
    for (int k = 0; k < n; ++k) {
        ses::rotor_step(rot, ses::Vec3d{}, rig.dt);
        axes.push_back(rot.n);
    }
    const double swept =
        std::atan2(ses::length(ses::cross(rig.n, axes.back())),
                   ses::dot(rig.n, axes.back()));
    if (std::abs(swept - n * dth) > 1e-9) {
        std::printf("%s: the rig sweeps %.4f rad, not %.4f  [FAIL]\n", name,
                    swept, n * dth);
        return false;
    }
    if (!engine.set_two_center_potential(rig.R, rig.n) ||
        !engine.set_two_center_schedule(rig.R, axes)) {
        std::printf("%s (raw Vulkan): schedule FAIL\n", name);
        return false;
    }
    std::vector<float> gpu;
    if (!engine.step(n) || !engine.step(2) ||  // frozen at n_N
        !engine.readback(gpu)) {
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
    const char* name = "lattice2d column tap";
    const ses::Grid3D g{ses::Grid1D{-6.0, 6.0, 32},
                        ses::Grid1D{-6.0, 6.0, 32},
                        ses::Grid1D{-1.0, 1.0, 1}};
    std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    for (int j = 0; j < g.y.n; ++j) {
        for (int i = 14; i <= 16; ++i) {
            if (std::abs(j - 16) <= 2) {
                v[static_cast<std::size_t>(g.flat(i, j, 0))] = 8.0;
            }
        }
    }
    constexpr double kDt = 0.02;
    constexpr double kFlux = 0.7;
    const std::vector<double> mask = ses::quadratic_cap_mask(g, 1.5, 2.0, kDt);
    const ses::Field3D psi0 = ses::gaussian_wavepacket(
        g, ses::Vec3d{-2.5, 0.2, 0.0}, ses::Vec3d{1.1, 1.4, 1.0},
        ses::Vec3d{1.5, 0.0, 0.0});
    constexpr int kSteps = 12;
    constexpr int kCol = 24;

    const auto setup = [&](ses_vk::Lattice2DEngine& e) {
        return e.initialize(ctx) && e.set_lattice(g, v, kDt) &&
               e.set_solenoid(kFlux, 0.0, 0.0) && e.set_absorber(mask) &&
               e.upload(psi0.data());
    };
    ses_vk::Lattice2DEngine ref;
    ses_vk::Lattice2DEngine bat;
    if (!setup(ref) || !setup(bat)) {
        return fail(name, "setup");
    }

    std::vector<float> ref_taps;
    for (int s = 0; s < kSteps; ++s) {
        if (!ref.step(1) || !ref.download()) {
            return fail(name, "reference step");
        }
        for (int j = 0; j < g.y.n; ++j) {
            const float* z = ref.state() + 2 * g.flat(kCol, j, 0);
            ref_taps.insert(ref_taps.end(), z, z + 2);
        }
    }
    std::vector<float> bat_taps;
    if (!bat.step_and_tap_column(kSteps, kCol, bat_taps)) {
        return fail(name, "step_and_tap_column");
    }
    const std::size_t n = 2 * static_cast<std::size_t>(g.size());
    const bool taps_eq = same_bits(bat_taps, ref_taps);
    const bool state_eq = same_bits({bat.state(), n}, {ref.state(), n});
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
    ses::for_each_cell(g, [&](int i, int j, int, int c) {
        const double x = g.x.coord(i);
        if (x >= 0.0 && x <= kWallHi && std::abs(g.y.coord(j)) > 2.0) {
            v[static_cast<std::size_t>(c)] = 12.0;
        }
    });
    const std::vector<double> cap = ses::quadratic_cap_mask(g, 2.5, 3.0, kDt);
    const double cell = g.cell_volume();
    std::vector<double> tally_w(cap.size(), 0.0);
    ses::for_each_cell(g, [&](int i, int, int, int flat) {
        const std::size_t c = static_cast<std::size_t>(flat);
        if (cap[c] < 1.0 && g.x.coord(i) > kWallHi) {
            tally_w[c] = (1.0 - cap[c] * cap[c]) * cell;
        }
    });
    ses::Field3D cpu = ses::gaussian_wavepacket(
        g, ses::Vec3d{-2.5, 0.0, 0.0}, ses::Vec3d{1.1, 2.2, 1.0},
        ses::Vec3d{3.5, 0.0, 0.0});
    const auto setup = [&](ses_vk::Engine& e) {
        return e.initialize(ctx, g, ses_vk::engine_blobs(g.x.n), v, kDt,
                            cpu.data()) &&
               e.set_absorber(cap) && e.set_tally_weights(tally_w);
    };
    ses_vk::Engine eng;
    ses_vk::Engine eng_split;
    if (!setup(eng) || !setup(eng_split)) {
        std::printf("engine weighted tally: setup FAIL\n");
        return false;
    }

    constexpr int kSteps = 120;
    constexpr int kSplit = 50;
    double gpu_tally = 0.0;
    std::vector<float> gpu_psi;
    double split_a = 0.0;
    double split_b = 0.0;
    std::vector<float> split_psi;
    if (!eng.step_and_tally(kSteps, {.absorb = true}, &gpu_tally) ||
        !eng.readback(gpu_psi) ||
        !eng_split.step_and_tally(kSplit, {.absorb = true}, &split_a) ||
        !eng_split.step_and_tally(kSteps - kSplit, {.absorb = true}, &split_b) ||
        !eng_split.readback(split_psi)) {
        std::printf("engine weighted tally: step_and_tally FAIL\n");
        return false;
    }
    const double split_diff = std::abs(gpu_tally - (split_a + split_b));
    const bool split_psi_eq = same_bits(gpu_psi, split_psi);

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
    const bool pass = cmp.max_err < cmp.tol() && tally_err < 1e-4 &&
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
        if (!e.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, cpu.data()) ||
            !reduce(e)) {
            return 1e9;
        }
        if (!e.step(20) || !e.readback(gpu)) {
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

// Blocking step batches: a refused begin latches nothing, so false is the only
// sign that psi did not move; the same call then runs.
bool check_fault_step_begin(ses_vk::DeviceContext& ctx) {
    const char* name = "fault step begin";
    FaultRig rig;
    ses_vk::Engine e;
    if (!rig.boot(ctx, e, name, false)) {
        return false;
    }
    const auto survives = [&](const char* what, auto&& batch) {
        std::vector<float> before;
        std::vector<float> after;
        std::vector<float> moved;
        if (!read_or_fail(e, before, name)) {
            return false;
        }
        ctx.fault.begin = true;
        const bool refused = !batch();
        const bool consumed = !ctx.fault.begin;
        ctx.fault.begin = false;
        const bool latched = take_latch(ctx);
        if (!read_or_fail(e, after, name)) {
            return false;
        }
        const bool kept = same_bits(before, after);
        const bool ran = batch();
        if (!read_or_fail(e, moved, name)) {
            return false;
        }
        const bool pass = refused && consumed && !latched && kept && ran &&
                          !same_bits(after, moved);
        std::printf("%s %s (raw Vulkan): refused %d, consumed %d, latched %d, "
                    "psi kept %d, then ran %d  [%s]\n",
                    name, what, refused, consumed, latched, kept, ran,
                    pass ? "PASS" : "FAIL");
        return pass;
    };
    const ses::DipoleDrive drive{ses::Vec3d{0.3, -0.2, 1.0}, 0.5, 0.6};
    bool pass = survives("step", [&] { return e.step(1); });
    pass = survives("driven_step",
                    [&] { return e.driven_step(drive, 0.0, rig.dt, 1); }) &&
           pass;
    pass = survives("magnetic_step",
                    [&] { return e.magnetic_step(2, 0.05, 1); }) &&
           pass;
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
        if (!e.initialize(ctx, g, ses_vk::engine_blobs(8), v, 0.02, psi0.data(),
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
                            max_err = worst_of(max_err, dv - want[c]);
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
        if (!e.initialize(ctx, g, ses_vk::engine_blobs(8), v, dt, psi0.data()) ||
            !e.set_absorber(mask)) {
            std::printf("%s: setup FAIL\n", name);
            return false;
        }
        bool ran = true;
        for (int s = 0; s < kSteps; s += batch) {
            ran = ran && e.driven_step(drive, t0 + s * dt, dt, batch,
                                       {.absorb = true});
        }
        std::vector<float> gpu;
        if (!ran || !e.readback(gpu)) {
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
        return e.synthesize_state(table, 0, 0, h, kRadial * h, kRadial).handle >=
               0;
    };
    const bool good = made(u);
    const bool brief = made({u.begin(), u.end() - 1});
    const bool zero = made(std::vector<double>(kRadial, 0.0));
    const bool nan = made(std::vector<double>(
        kRadial, std::numeric_limits<double>::quiet_NaN()));
    const bool pass = good && !brief && !zero && !nan;
    std::printf("%s (raw Vulkan): state made from a good table %d, short %d, "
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
    if (e.write_psi_to_volume()) {
        texels = read_display_volume(ctx, e, rig.g);
    }
    const double err = texels.empty()
                           ? 1e9
                           : compare_interleaved(texels, rig.psi0.data()).max_err;
    const bool pass = refused == 3 && err < 1e-3;
    std::printf("%s (raw Vulkan): refused %d of 3, then max |volume - psi| = "
                "%.3e  [%s]\n",
                name, refused, err, pass ? "PASS" : "FAIL");
    return pass;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // a crash must not eat the log
    const char* env = std::getenv("SES_VK_VALIDATION");
    const bool want_validation = (env != nullptr && env[0] == '1');

    ses_vk::DeviceContext ctx;
    const ses_vk::Boot boot = ctx.create(want_validation);
    if (boot == ses_vk::Boot::no_driver) {
        std::printf("vkcheck: no Vulkan runtime/device -- SKIP\n");
        return 77;
    }
    if (boot != ses_vk::Boot::ok) {
        std::printf("vkcheck: device bootstrap failed\n");
        return 1;
    }
    std::printf("vkcheck: device '%s'%s\n", ctx.device_name,
                ctx.validation_active ? " [validation ON]" : "");

    struct Check {
        const char* name;
        bool (*fn)(ses_vk::DeviceContext&);
    };
    // Historical run order; each name is printed before its check runs, so a
    // truncated log ends with the casualty.
    static const Check kChecks[] = {
        {"device_features", check_device_features},
        {"phase_multiply", check_phase_multiply},
        {"scale", check_scale},
        {"dispatch_rows", check_dispatch_rows},
        {"norm_peak", check_norm_peak},
        {"weighted_norm", check_weighted_norm},
        {"inner_product", check_inner_product},
        {"dipole_kick", check_dipole_kick},
        {"mean_force", check_mean_force},
        {"dipole", check_dipole},
        {"line_fft", check_line_fft},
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
        {"engine_magnetic_absorb", check_engine_magnetic_absorb},
        {"engine_deflation", check_engine_deflation},
        {"engine_synth", check_engine_synth},
        {"engine_synth_guard", check_engine_synth_guard},
        {"engine_force", check_engine_force},
        {"engine_nuclear_force", check_engine_nuclear_force},
        {"engine_oscillator", check_engine_oscillator},
        {"engine_project", check_engine_project},
        {"engine_projection_index_guard", check_engine_projection_index_guard},
        {"engine_dipole_between", check_engine_dipole_between},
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
        {"fault_step_begin", check_fault_step_begin},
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
        std::printf("-- %s\n", c.name);
        if (!c.fn(ctx)) {
            std::printf("vkcheck: %s FAILED\n", c.name);
            ++failures;
        }
    }

    if (want_validation &&
        (!ctx.validation_active || ctx.messenger == VK_NULL_HANDLE)) {
        std::printf("vkcheck: SES_VK_VALIDATION=1 but no layer or no messenger: "
                    "validation errors go uncounted  [FAIL]\n");
        ++failures;
    }
    // Leaked objects are reported by vkDestroyDevice: destroy before counting.
    ctx.destroy();
    const int verrs = ctx.validation_errors.load();
    if (ctx.validation_active && verrs != 0) {
        std::printf("vkcheck: %d validation error(s)  [FAIL]\n", verrs);
        ++failures;
    }
    if (failures == 0) {
        std::printf("vkcheck: all checks PASS\n");
        return 0;
    }
    std::printf("vkcheck: %d check(s) FAILED\n", failures);
    return 1;
}
