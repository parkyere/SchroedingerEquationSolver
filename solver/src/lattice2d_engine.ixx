module;
#include <volk.h>
#include "ses_vma.h"
#include <phase_multiply_spv.h>
#include <lat2d_sweep_x_spv.h>
#include <lat2d_sweep_y_spv.h>
#include <norm_peak_spv.h>
#include <norm_finalize_spv.h>
#include <scale_buf_spv.h>
#include <damp_mul_spv.h>
#include <lat2d_col_tap_spv.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <source_location>
#include <vector>
export module ses.vk.lattice2d_engine;
export import ses.vk.device;
export import ses.vk.compute;
import ses.grid;
// volk/VMA textually first: VK_*/VMA macros never cross module boundaries.


// GPU port of ses::PeierlsLattice2D: the Strang-split exact-2x2 Peierls bond
// sweep, one compute dispatch per (phase / sweep_x / sweep_y) with a
// compute-to-compute barrier between every dispatch (all alias state_ in place).
// relax() adds cosh/sinh imaginary-time sweeps + a fused norm reduce->rescale
// (norm_peak/norm_finalize/scale_buf). fp32 mirror of the double CPU oracle,
// compared within tolerance (not bitwise).
// CONTRACT: vkcheck check_lattice2d_step / check_lattice2d_relax.


export namespace ses_vk {

class Lattice2DEngine {
public:
    Lattice2DEngine() = default;
    Lattice2DEngine(const Lattice2DEngine&) = delete;
    Lattice2DEngine& operator=(const Lattice2DEngine&) = delete;
    ~Lattice2DEngine() { destroy(); }

    // false => caller stays on CPU.
    [[nodiscard]] bool initialize(DeviceContext& ctx) {
        ctx_ = &ctx;
        const std::initializer_list<BindingDesc> ssb_ssb_ubo = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}};
        const std::initializer_list<BindingDesc> ssb_ubo_ssb = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}};
        if (!phase_k_.create(ctx, k_phase_multiply_spv,
                             k_phase_multiply_spv_size, ssb_ssb_ubo) ||
            !sweepx_k_.create(ctx, k_lat2d_sweep_x_spv, k_lat2d_sweep_x_spv_size,
                              ssb_ssb_ubo) ||
            !sweepy_k_.create(ctx, k_lat2d_sweep_y_spv, k_lat2d_sweep_y_spv_size,
                              ssb_ssb_ubo) ||
            !normpeak_k_.create(ctx, k_norm_peak_spv, k_norm_peak_spv_size,
                                ssb_ubo_ssb) ||
            !normfinal_k_.create(ctx, k_norm_finalize_spv,
                                 k_norm_finalize_spv_size, ssb_ubo_ssb) ||
            !scalebuf_k_.create(ctx, k_scale_buf_spv, k_scale_buf_spv_size,
                                ssb_ubo_ssb) ||
            !damp_k_.create(ctx, k_damp_mul_spv, k_damp_mul_spv_size,
                            ssb_ssb_ubo) ||
            !tap_k_.create(ctx, k_lat2d_col_tap_spv, k_lat2d_col_tap_spv_size,
                           {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC}})) {
            return false;
        }
        // 15 sets (RT: phase+2sx+2sy; IT: phase+2sx+2sy; 3 norm; damp; tap); headroom.
        if (!arena_.create(ctx, 24, 64, 32, 2)) {
            return false;
        }
        ready_ = true;
        return true;
    }

    void destroy() {
        if (ctx_ == nullptr) {
            return;
        }
        if (ctx_->device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(ctx_->device);
        }
        reset_sets();
        arena_.destroy(*ctx_);
        phase_k_.destroy(*ctx_);
        sweepx_k_.destroy(*ctx_);
        sweepy_k_.destroy(*ctx_);
        normpeak_k_.destroy(*ctx_);
        normfinal_k_.destroy(*ctx_);
        scalebuf_k_.destroy(*ctx_);
        damp_k_.destroy(*ctx_);
        tap_k_.destroy(*ctx_);
        free_lattice();
        ctx_ = nullptr;
        ready_ = false;
    }

    bool ready() const { return ready_ && n_cells_ > 0; }
    // A failed submit or copy latches this on the shared context; every later
    // call here is then a silent no-op, so the caller must leave the GPU path.
    bool device_lost() const { return ctx_ != nullptr && ctx_->device_lost; }

    // (Re)build all lattice-sized buffers + the Strang coefficients for a grid,
    // on-site potential, and dt. Links default to 1 (set_uniform_field adds a
    // field). Safe to call repeatedly (dt / potential changes).
    //
    // The setters below return whether the device now holds what was asked
    // for. False = it does not: a refused size leaves the old lattice ready;
    // a failed allocation on a resize leaves no lattice at all (ready()
    // false); a refused upload leaves old tables, links or mask -- or, after
    // a resize, ones never written. The caller's CPU propagator has the new
    // values, so the caller must leave the GPU path rather than step the two
    // apart.
    [[nodiscard]] bool set_lattice(const ses::Grid3D& g,
                                   const std::vector<double>& potential,
                                   double dt) {
        if (g.x.n <= 0 || g.y.n <= 0 || g.z.n != 1 ||
            static_cast<std::size_t>(g.x.n) * static_cast<std::size_t>(g.y.n) !=
                potential.size()) {
            return false;
        }
        g_ = g;
        nx_ = g.x.n;
        ny_ = g.y.n;
        const int cells = nx_ * ny_;
        const double tx = 0.5 / (g.x.spacing() * g.x.spacing());
        const double ty = 0.5 / (g.y.spacing() * g.y.spacing());
        bool ok = true;
        if (cells != n_cells_) {
            free_lattice();
            n_cells_ = cells;
            if (!alloc_lattice(cells)) {
                free_lattice();  // reclaim the partial alloc; also zeroes n_cells_
                return false;
            }
            if (!allocate_sets()) {
                free_lattice();
                return false;
            }
            const std::vector<std::complex<double>> ones(
                static_cast<std::size_t>(cells), std::complex<double>{1.0, 0.0});
            ok = upload_complex(link_x_, ones) && ok;
            ok = upload_complex(link_y_, ones) && ok;
        }
        // On-site tables: real-time e^{-i e0 dt/2}, imag-time e^{-e0 dt/2}.
        std::vector<std::complex<double>> hv_rt(static_cast<std::size_t>(cells));
        std::vector<std::complex<double>> hv_it(static_cast<std::size_t>(cells));
        for (int idx = 0; idx < cells; ++idx) {
            const double e0 = potential[static_cast<std::size_t>(idx)] +
                              2.0 * tx + 2.0 * ty;
            hv_rt[static_cast<std::size_t>(idx)] = std::complex<double>{
                std::cos(-0.5 * e0 * dt), std::sin(-0.5 * e0 * dt)};
            hv_it[static_cast<std::size_t>(idx)] =
                std::complex<double>{std::exp(-0.5 * e0 * dt), 0.0};
        }
        ok = upload_complex(hv_rt_, hv_rt) && ok;
        ok = upload_complex(hv_it_, hv_it) && ok;

        const NParams np{static_cast<std::uint32_t>(cells), 0, 0, 0};
        write_ubo(*ctx_, phase_ubo_, &np, sizeof(np));
        write_ubo(*ctx_, np_ubo_, &np, sizeof(np));
        write_ubo(*ctx_, sc_ubo_, &np, sizeof(np));
        const NFParams nf{kGroups, static_cast<float>(g.cell_volume()), 0.0f,
                          0.0f};
        write_ubo(*ctx_, nf_ubo_, &nf, sizeof(nf));
        // Real-time bonds: c = cos(t dt/2), mix = i sin(t dt/2); y-odd = full dt.
        write_sweep(sx_ubo_[0], 0, std::cos(tx * 0.5 * dt),
                    {0.0, std::sin(tx * 0.5 * dt)});
        write_sweep(sx_ubo_[1], 1, std::cos(tx * 0.5 * dt),
                    {0.0, std::sin(tx * 0.5 * dt)});
        write_sweep(sy_ubo_[0], 0, std::cos(ty * 0.5 * dt),
                    {0.0, std::sin(ty * 0.5 * dt)});
        write_sweep(sy_ubo_[1], 1, std::cos(ty * dt), {0.0, std::sin(ty * dt)});
        // Imag-time bonds: c = cosh, mix = sinh (real).
        write_sweep(sx_it_ubo_[0], 0, std::cosh(tx * 0.5 * dt),
                    {std::sinh(tx * 0.5 * dt), 0.0});
        write_sweep(sx_it_ubo_[1], 1, std::cosh(tx * 0.5 * dt),
                    {std::sinh(tx * 0.5 * dt), 0.0});
        write_sweep(sy_it_ubo_[0], 0, std::cosh(ty * 0.5 * dt),
                    {std::sinh(ty * 0.5 * dt), 0.0});
        write_sweep(sy_it_ubo_[1], 1, std::cosh(ty * dt),
                    {std::sinh(ty * dt), 0.0});
        return ok;
    }

    // Uniform field B along z (Landau gauge A_x = B y): x-links of row j carry
    // e^{-i B hx y_j}, anchored at y = 0. Mirrors PeierlsLattice2D. link_y = 1.
    [[nodiscard]] bool set_uniform_field(double b) {
        if (n_cells_ == 0) {
            return false;
        }
        const double bh = b * g_.x.spacing();
        std::vector<std::complex<double>> lx(static_cast<std::size_t>(n_cells_));
        for (int j = 0; j < ny_; ++j) {
            const double th = -bh * g_.y.coord(j);
            const std::complex<double> u{std::cos(th), std::sin(th)};
            for (int i = 0; i < nx_; ++i) {
                lx[static_cast<std::size_t>(j * nx_ + i)] = u;
            }
        }
        return upload_complex(link_x_, lx);
    }

    // Localized flux (double-slit solenoid) via the string gauge: x-links on one
    // column above/below (is,js) carry e^{-+i phi}. Mirrors PeierlsLattice2D.
    [[nodiscard]] bool set_solenoid(double phi, double xs, double ys,
                                    bool cut_up = true) {
        if (n_cells_ == 0) {
            return false;
        }
        std::vector<std::complex<double>> lx(static_cast<std::size_t>(n_cells_),
                                             std::complex<double>{1.0, 0.0});
        int is = -1;
        for (int i = 0; i + 1 < nx_; ++i) {
            if (g_.x.coord(i) <= xs && xs < g_.x.coord(i + 1)) {
                is = i;
            }
        }
        int js = -1;
        for (int j = 0; j + 1 < ny_; ++j) {
            if (g_.y.coord(j) <= ys && ys < g_.y.coord(j + 1)) {
                js = j;
            }
        }
        if (is >= 0 && js >= 0) {
            const std::complex<double> up{std::cos(phi), -std::sin(phi)};
            const std::complex<double> dn{std::cos(phi), std::sin(phi)};
            if (cut_up) {
                for (int j = js + 1; j < ny_; ++j) {
                    lx[static_cast<std::size_t>(j * nx_ + is)] = up;
                }
            } else {
                for (int j = 0; j <= js; ++j) {
                    lx[static_cast<std::size_t>(j * nx_ + is)] = dn;
                }
            }
        }
        return upload_complex(link_x_, lx);
    }

    // Real per-step absorbing mask (interior 1; a cos^2 taper or a quadratic
    // CAP exp(-w dt), which is not 0 at the walls) applied after each
    // real-time step. Empty / not-called => no absorber. Not used during relax.
    [[nodiscard]] bool set_absorber(const std::vector<double>& mask) {
        if (n_cells_ == 0 || static_cast<int>(mask.size()) != n_cells_) {
            return false;
        }
        if (!upload_real(mask_, mask)) {
            return false;  // has_absorber_ as it was: no mask that never arrived
        }
        has_absorber_ = true;
        return true;
    }
    void clear_absorber() { has_absorber_ = false; }

    // Same size contract as set_absorber: a larger psi would write past the
    // staging mapping and copy past state_. False = the device still holds
    // the state it had: the caller must not step and read THAT back as the
    // psi it meant to send.
    [[nodiscard]] bool upload(const std::vector<std::complex<double>>& psi) {
        if (n_cells_ == 0 || static_cast<int>(psi.size()) != n_cells_) {
            return false;
        }
        return upload_complex(state_, psi);
    }

    // state_ -> host; caller reads state() as interleaved re/im fp32.
    // False = nothing was copied: state() then still shows whatever went
    // through the staging buffer LAST -- the previous download, or an upload
    // of psi, of the link phases or of the absorber mask (they share it). A
    // caller must not read state() after a false.
    [[nodiscard]] bool download() {
        if (n_cells_ == 0) {
            return false;
        }
        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(n_cells_) * 2 * sizeof(float);
        if (!copy_sync(*ctx_, state_.buf, staging_.buf, bytes,
                       CopyDir::to_host)) {
            return false;
        }
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        return true;
    }

    const float* state() const {
        return static_cast<const float*>(staging_.mapped);
    }

    // n real-time Strang steps in one submit; leaves state_ GPU-resident.
    // False = the batch did not complete (a refused begin latches no
    // device_lost): the caller must not advance its clock.
    bool step(int n) {
        if (n_cells_ == 0) {
            return false;
        }
        if (n <= 0) {
            return true;
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        VkCommandBuffer cb = shot.cb();
        for (int s = 0; s < n; ++s) {
            palindrome(cb, phase_set_, sx_set_, sy_set_);
            if (has_absorber_) {
                damp_k_.bind(cb, damp_set_);
                vkCmdDispatch(cb, cell_groups(), 1, 1);
                barrier_compute_to_compute(cb);
            }
        }
        return shot.submit_and_wait(*ctx_);
    }

    // Run `nsteps` real-time steps in batched command buffers, tapping column
    // `col_x` (ny interleaved re/im floats per step) after each step's optional
    // absorber pass, and downloading the final `state_` into `state()` at the
    // end of the batch (eliminating per-step PCIe full-field downloads).
    [[nodiscard]] bool step_and_tap_column(int nsteps, int col_x,
                                           std::vector<float>& out_taps) {
        if (n_cells_ == 0 || col_x < 0 || col_x >= nx_) {
            return false;
        }
        if (nsteps <= 0) {
            out_taps.clear();
            return download();
        }
        if (!ensure_tap_buffers()) {
            return false;
        }
        out_taps.resize(static_cast<std::size_t>(nsteps) *
                        static_cast<std::size_t>(ny_) * 2u);
        const std::uint32_t tap_groups =
            group_count(static_cast<std::uint64_t>(ny_));
        const VkDeviceSize col_bytes =
            static_cast<VkDeviceSize>(ny_) * 2u * sizeof(float);
        const VkDeviceSize state_bytes =
            static_cast<VkDeviceSize>(n_cells_) * 2u * sizeof(float);
        int done = 0;
        while (done < nsteps) {
            const int m = std::min(nsteps - done, kMaxTapSteps);
            char* ubo_base = static_cast<char*>(tap_dyn_ubo_.mapped);
            for (int s = 0; s < m; ++s) {
                const TapParams tp{static_cast<std::uint32_t>(nx_),
                                   static_cast<std::uint32_t>(ny_),
                                   static_cast<std::uint32_t>(col_x),
                                   static_cast<std::uint32_t>(s)};
                std::memcpy(ubo_base + static_cast<std::size_t>(s) * kTapSlot,
                            &tp, sizeof(tp));
            }
            vmaFlushAllocation(ctx_->allocator, tap_dyn_ubo_.alloc, 0,
                               static_cast<VkDeviceSize>(m) * kTapSlot);

            OneShot shot;
            if (!shot.begin_compute(*ctx_)) {
                return false;
            }
            VkCommandBuffer cb = shot.cb();
            for (int s = 0; s < m; ++s) {
                palindrome(cb, phase_set_, sx_set_, sy_set_);
                if (has_absorber_) {
                    damp_k_.bind(cb, damp_set_);
                    vkCmdDispatch(cb, cell_groups(), 1, 1);
                    barrier_compute_to_compute(cb);
                }
                tap_k_.bind(cb, tap_set_,
                            static_cast<std::uint32_t>(s) * kTapSlot);
                vkCmdDispatch(cb, tap_groups, 1, 1);
                barrier_compute_to_compute(cb);
            }
            const VkDeviceSize chunk_bytes =
                static_cast<VkDeviceSize>(m) * col_bytes;
            barrier_compute_to_transfer(cb);
            const VkBufferCopy tap_cp{0, 0, chunk_bytes};
            vkCmdCopyBuffer(cb, tap_dev_.buf, tap_host_.buf, 1, &tap_cp);
            const bool last_chunk = (done + m == nsteps);
            if (last_chunk) {
                const VkBufferCopy st_cp{0, 0, state_bytes};
                vkCmdCopyBuffer(cb, state_.buf, staging_.buf, 1, &st_cp);
            }
            barrier_transfer_to_host(cb);
            if (!shot.submit_and_wait(*ctx_)) {
                return false;
            }
            vmaInvalidateAllocation(ctx_->allocator, tap_host_.alloc, 0,
                                    chunk_bytes);
            if (last_chunk) {
                vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                        VK_WHOLE_SIZE);
            }
            std::memcpy(out_taps.data() +
                            static_cast<std::size_t>(done) *
                                static_cast<std::size_t>(ny_) * 2u,
                        tap_host_.mapped,
                        static_cast<std::size_t>(chunk_bytes));
            done += m;
        }
        return true;
    }

    // n imaginary-time steps, each renormalized to <psi|psi> = 1 (cell measure).
    // Same return contract as step().
    bool relax(int n) {
        if (n_cells_ == 0) {
            return false;
        }
        if (n <= 0) {
            return true;
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        VkCommandBuffer cb = shot.cb();
        const std::uint32_t groups = cell_groups();
        for (int s = 0; s < n; ++s) {
            palindrome(cb, phase_it_set_, sx_it_set_, sy_it_set_);
            normpeak_k_.bind(cb, normpeak_set_);
            vkCmdDispatch(cb, kGroups, 1, 1);
            barrier_compute_to_compute(cb);
            normfinal_k_.bind(cb, normfinal_set_);
            vkCmdDispatch(cb, 1, 1, 1);
            barrier_compute_to_compute(cb);
            scalebuf_k_.bind(cb, scale_set_);
            vkCmdDispatch(cb, groups, 1, 1);
            barrier_compute_to_compute(cb);
        }
        return shot.submit_and_wait(*ctx_);
    }

private:
    static constexpr std::uint32_t kGroups = 256;
    static_assert(kGroups <= 256,
                  "norm_finalize.comp folds the partials in ONE 256-lane group");

    static constexpr int kMaxTapSteps = 256;
    static constexpr std::uint32_t kTapSlot = 256;  // >= max minUniformBufferOffsetAlignment

    struct TapParams {
        std::uint32_t nx, ny, col_x, slot;
    };

    struct NParams {
        std::uint32_t n, pad0, pad1, pad2;
    };
    struct NFParams {
        std::uint32_t ngroups;
        float cell_volume, pad0, pad1;
    };
    struct SweepParams {
        std::uint32_t nx, ny, parity;
        float c;
        float mix_re, mix_im, pad0, pad1;
    };

    std::uint32_t cell_groups() const {
        return group_count(static_cast<std::uint64_t>(n_cells_));
    }

    // One Strang palindrome: (1/2)V . Bx . By(full) . Bx . (1/2)V, with a
    // compute-to-compute barrier between every dispatch (state aliased in place).
    void palindrome(VkCommandBuffer cb, VkDescriptorSet phase_set,
                    const VkDescriptorSet* sx, const VkDescriptorSet* sy) {
        const std::uint32_t groups = cell_groups();
        auto go = [&](const Kernel& k, VkDescriptorSet set) {
            k.bind(cb, set);
            vkCmdDispatch(cb, groups, 1, 1);
            barrier_compute_to_compute(cb);
        };
        go(phase_k_, phase_set);
        go(sweepx_k_, sx[0]);
        go(sweepx_k_, sx[1]);
        go(sweepy_k_, sy[0]);
        go(sweepy_k_, sy[1]);
        go(sweepy_k_, sy[0]);
        go(sweepx_k_, sx[1]);
        go(sweepx_k_, sx[0]);
        go(phase_k_, phase_set);
    }

    void write_sweep(Buffer& b, std::uint32_t parity, double c,
                     std::complex<double> mix) {
        SweepParams sp{static_cast<std::uint32_t>(nx_),
                       static_cast<std::uint32_t>(ny_),
                       parity,
                       static_cast<float>(c),
                       static_cast<float>(mix.real()),
                       static_cast<float>(mix.imag()),
                       0.0f,
                       0.0f};
        write_ubo(*ctx_, b, &sp, sizeof(sp));
    }

    // Pack into staging via `pack`, flush, then staged copy to `dst`.
    // Returns whether the copy reached the device. loc: the public setter, so
    // a failure names the table that did not arrive.
    template <typename Pack>
    bool upload_packed(Buffer& dst, VkDeviceSize bytes, std::source_location loc,
                       Pack&& pack) {
        if (staging_.mapped == nullptr) {
            return false;  // alloc_lattice failed: nothing to write into
        }
        pack(static_cast<float*>(staging_.mapped));
        vmaFlushAllocation(ctx_->allocator, staging_.alloc, 0, VK_WHOLE_SIZE);
        return copy_sync(*ctx_, staging_.buf, dst.buf, bytes,
                         CopyDir::to_device, loc);
    }

    bool upload_complex(
        Buffer& dst, const std::vector<std::complex<double>>& src,
        std::source_location loc = std::source_location::current()) {
        return upload_packed(dst,
                      static_cast<VkDeviceSize>(src.size()) * 2 * sizeof(float),
                      loc,
                      [&src](float* p) {
                          for (std::size_t i = 0; i < src.size(); ++i) {
                              p[2 * i] = static_cast<float>(src[i].real());
                              p[2 * i + 1] = static_cast<float>(src[i].imag());
                          }
                      });
    }

    bool upload_real(
        Buffer& dst, const std::vector<double>& src,
        std::source_location loc = std::source_location::current()) {
        return upload_packed(dst, static_cast<VkDeviceSize>(src.size()) * sizeof(float),
                      loc,
                      [&src](float* p) {
                          for (std::size_t i = 0; i < src.size(); ++i) {
                              p[i] = static_cast<float>(src[i]);
                          }
                      });
    }

    bool alloc_lattice(int cells) {
        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(cells) * 2 * sizeof(float);
        const VkBufferUsageFlags ubo = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        return ctx_->create_device_buffer(bytes, &state_) &&
               ctx_->create_device_buffer(bytes, &link_x_) &&
               ctx_->create_device_buffer(bytes, &link_y_) &&
               ctx_->create_device_buffer(bytes, &hv_rt_) &&
               ctx_->create_device_buffer(bytes, &hv_it_) &&
               ctx_->create_device_buffer(2 * kGroups * sizeof(float),
                                          &partials_) &&
               ctx_->create_device_buffer(sizeof(float), &renorm_) &&
               ctx_->create_device_buffer(
                   static_cast<VkDeviceSize>(cells) * sizeof(float), &mask_) &&
               ctx_->create_host_buffer(bytes,
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                        &staging_) &&
               ctx_->create_host_buffer(sizeof(NParams), ubo, &phase_ubo_) &&
               ctx_->create_host_buffer(sizeof(NParams), ubo, &np_ubo_) &&
               ctx_->create_host_buffer(sizeof(NFParams), ubo, &nf_ubo_) &&
               ctx_->create_host_buffer(sizeof(NParams), ubo, &sc_ubo_) &&
               ctx_->create_host_buffer(sizeof(SweepParams), ubo, &sx_ubo_[0]) &&
               ctx_->create_host_buffer(sizeof(SweepParams), ubo, &sx_ubo_[1]) &&
               ctx_->create_host_buffer(sizeof(SweepParams), ubo, &sy_ubo_[0]) &&
               ctx_->create_host_buffer(sizeof(SweepParams), ubo, &sy_ubo_[1]) &&
               ctx_->create_host_buffer(sizeof(SweepParams), ubo,
                                        &sx_it_ubo_[0]) &&
               ctx_->create_host_buffer(sizeof(SweepParams), ubo,
                                        &sx_it_ubo_[1]) &&
               ctx_->create_host_buffer(sizeof(SweepParams), ubo,
                                        &sy_it_ubo_[0]) &&
               ctx_->create_host_buffer(sizeof(SweepParams), ubo,
                                        &sy_it_ubo_[1]);
    }

    void reset_sets() {
        phase_set_ = VK_NULL_HANDLE;
        phase_it_set_ = VK_NULL_HANDLE;
        sx_set_[0] = sx_set_[1] = VK_NULL_HANDLE;
        sy_set_[0] = sy_set_[1] = VK_NULL_HANDLE;
        sx_it_set_[0] = sx_it_set_[1] = VK_NULL_HANDLE;
        sy_it_set_[0] = sy_it_set_[1] = VK_NULL_HANDLE;
        normpeak_set_ = VK_NULL_HANDLE;
        normfinal_set_ = VK_NULL_HANDLE;
        scale_set_ = VK_NULL_HANDLE;
        damp_set_ = VK_NULL_HANDLE;
        tap_set_ = VK_NULL_HANDLE;
    }

    bool ensure_tap_buffers() {
        const VkDeviceSize tap_bytes =
            static_cast<VkDeviceSize>(kMaxTapSteps) *
            static_cast<VkDeviceSize>(ny_) * 2u * sizeof(float);
        if (tap_dev_.buf == VK_NULL_HANDLE || tap_ny_ != ny_) {
            ctx_->destroy_buffer(&tap_dev_);
            ctx_->destroy_buffer(&tap_host_);
            tap_ny_ = 0;
            if (!ctx_->create_device_buffer(tap_bytes, &tap_dev_) ||
                !ctx_->create_host_buffer(tap_bytes,
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                          &tap_host_)) {
                ctx_->destroy_buffer(&tap_dev_);
                ctx_->destroy_buffer(&tap_host_);
                return false;
            }
            tap_ny_ = ny_;
        }
        if (tap_dyn_ubo_.buf == VK_NULL_HANDLE &&
            !ctx_->create_host_buffer(
                static_cast<VkDeviceSize>(kMaxTapSteps) * kTapSlot,
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &tap_dyn_ubo_)) {
            return false;
        }
        if (tap_set_ == VK_NULL_HANDLE) {
            tap_set_ = arena_.allocate(*ctx_, tap_k_.set_layout());
            if (tap_set_ == VK_NULL_HANDLE) {
                return false;
            }
        }
        arena_.write_buffer(*ctx_, tap_set_, 0,
                            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, state_.buf);
        arena_.write_buffer(*ctx_, tap_set_, 1,
                            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, tap_dev_.buf);
        arena_.write_buffer(*ctx_, tap_set_, 2,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                            tap_dyn_ubo_.buf, sizeof(TapParams));
        return true;
    }

    bool allocate_sets() {
        if (phase_set_ == VK_NULL_HANDLE) {
            phase_set_ = arena_.allocate(*ctx_, phase_k_.set_layout());
            phase_it_set_ = arena_.allocate(*ctx_, phase_k_.set_layout());
            for (int p = 0; p < 2; ++p) {
                sx_set_[p] = arena_.allocate(*ctx_, sweepx_k_.set_layout());
                sy_set_[p] = arena_.allocate(*ctx_, sweepy_k_.set_layout());
                sx_it_set_[p] = arena_.allocate(*ctx_, sweepx_k_.set_layout());
                sy_it_set_[p] = arena_.allocate(*ctx_, sweepy_k_.set_layout());
            }
            normpeak_set_ = arena_.allocate(*ctx_, normpeak_k_.set_layout());
            normfinal_set_ = arena_.allocate(*ctx_, normfinal_k_.set_layout());
            scale_set_ = arena_.allocate(*ctx_, scalebuf_k_.set_layout());
            damp_set_ = arena_.allocate(*ctx_, damp_k_.set_layout());
            if (phase_set_ == VK_NULL_HANDLE ||
                phase_it_set_ == VK_NULL_HANDLE ||
                sx_set_[0] == VK_NULL_HANDLE || sx_set_[1] == VK_NULL_HANDLE ||
                sy_set_[0] == VK_NULL_HANDLE || sy_set_[1] == VK_NULL_HANDLE ||
                sx_it_set_[0] == VK_NULL_HANDLE ||
                sx_it_set_[1] == VK_NULL_HANDLE ||
                sy_it_set_[0] == VK_NULL_HANDLE ||
                sy_it_set_[1] == VK_NULL_HANDLE ||
                normpeak_set_ == VK_NULL_HANDLE ||
                normfinal_set_ == VK_NULL_HANDLE ||
                scale_set_ == VK_NULL_HANDLE || damp_set_ == VK_NULL_HANDLE) {
                reset_sets();
                return false;
            }
        }
        write3(phase_set_, hv_rt_.buf, phase_ubo_.buf, sizeof(NParams));
        write3(phase_it_set_, hv_it_.buf, phase_ubo_.buf, sizeof(NParams));
        for (int p = 0; p < 2; ++p) {
            const std::size_t pi = static_cast<std::size_t>(p);
            write3(sx_set_[p], link_x_.buf, sx_ubo_[pi].buf, sizeof(SweepParams));
            write3(sy_set_[p], link_y_.buf, sy_ubo_[pi].buf, sizeof(SweepParams));
            write3(sx_it_set_[p], link_x_.buf, sx_it_ubo_[pi].buf,
                   sizeof(SweepParams));
            write3(sy_it_set_[p], link_y_.buf, sy_it_ubo_[pi].buf,
                   sizeof(SweepParams));
        }
        write_reduce(normpeak_set_, state_.buf, np_ubo_.buf, sizeof(NParams),
                     partials_.buf);
        write_reduce(normfinal_set_, partials_.buf, nf_ubo_.buf, sizeof(NFParams),
                     renorm_.buf);
        write_reduce(scale_set_, state_.buf, sc_ubo_.buf, sizeof(NParams),
                     renorm_.buf);
        write3(damp_set_, mask_.buf, np_ubo_.buf, sizeof(NParams));
        return true;
    }

    // 3-binding sweep/phase layout: 0 = state (RW), 1 = aux SSBO, 2 = params UBO.
    void write3(VkDescriptorSet set, VkBuffer aux, VkBuffer ubo,
                VkDeviceSize ubo_bytes) {
        arena_.write_buffer(*ctx_, set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            state_.buf);
        arena_.write_buffer(*ctx_, set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            aux);
        arena_.write_buffer(*ctx_, set, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                            ubo, ubo_bytes);
    }

    // norm-chain layout: 0 = data SSBO, 1 = params UBO, 2 = aux SSBO.
    void write_reduce(VkDescriptorSet set, VkBuffer data, VkBuffer ubo,
                      VkDeviceSize ubo_bytes, VkBuffer aux) {
        arena_.write_buffer(*ctx_, set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            data);
        arena_.write_buffer(*ctx_, set, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                            ubo, ubo_bytes);
        arena_.write_buffer(*ctx_, set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            aux);
    }

    // Unconditional: destroy_buffer is null-safe, so a PARTIAL alloc_lattice
    // failure is reclaimed too (the old n_cells_ guard leaked it forever).
    void free_lattice() {
        for (Buffer* b : {&state_, &link_x_, &link_y_, &hv_rt_, &hv_it_,
                          &partials_, &renorm_, &mask_, &staging_, &phase_ubo_,
                          &np_ubo_, &nf_ubo_, &sc_ubo_, &sx_ubo_[0], &sx_ubo_[1],
                          &sy_ubo_[0], &sy_ubo_[1], &sx_it_ubo_[0],
                          &sx_it_ubo_[1], &sy_it_ubo_[0], &sy_it_ubo_[1],
                          &tap_dev_, &tap_host_, &tap_dyn_ubo_}) {
            ctx_->destroy_buffer(b);
        }
        tap_ny_ = 0;
        has_absorber_ = false;
        n_cells_ = 0;
    }

    DeviceContext* ctx_ = nullptr;
    ses::Grid3D g_ {};
    bool ready_ = false;
    int nx_ = 0;
    int ny_ = 0;
    int n_cells_ = 0;

    Kernel phase_k_;
    Kernel sweepx_k_;
    Kernel sweepy_k_;
    Kernel normpeak_k_;
    Kernel normfinal_k_;
    Kernel scalebuf_k_;
    Kernel damp_k_;
    Kernel tap_k_;
    DescriptorArena arena_;
    bool has_absorber_ = false;
    int tap_ny_ = 0;

    Buffer state_;
    Buffer link_x_;
    Buffer link_y_;
    Buffer hv_rt_;
    Buffer hv_it_;
    Buffer partials_;
    Buffer renorm_;
    Buffer mask_;
    Buffer staging_;
    Buffer phase_ubo_;
    Buffer np_ubo_;
    Buffer nf_ubo_;
    Buffer sc_ubo_;
    Buffer sx_ubo_[2];
    Buffer sy_ubo_[2];
    Buffer sx_it_ubo_[2];
    Buffer sy_it_ubo_[2];
    Buffer tap_dev_;
    Buffer tap_host_;
    Buffer tap_dyn_ubo_;

    VkDescriptorSet phase_set_ = VK_NULL_HANDLE;
    VkDescriptorSet phase_it_set_ = VK_NULL_HANDLE;
    VkDescriptorSet sx_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet sy_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet sx_it_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet sy_it_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet normpeak_set_ = VK_NULL_HANDLE;
    VkDescriptorSet normfinal_set_ = VK_NULL_HANDLE;
    VkDescriptorSet scale_set_ = VK_NULL_HANDLE;
    VkDescriptorSet damp_set_ = VK_NULL_HANDLE;
    VkDescriptorSet tap_set_ = VK_NULL_HANDLE;
};

}  // namespace ses_vk
