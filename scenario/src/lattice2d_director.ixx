module;
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <volk.h>
export module ses.scenario.lattice2d_director;
export import ses.scenario;
export import ses.field;
export import ses.grid;
export import ses.lattice2d;
import ses.heightfield;
import ses.vk.lattice2d_engine;


// 2D lattice base (corral/qdot/billiard/qpc/carpet). Physics on one z-plane
// (nz=1), replicated into the display slab. Stepping is per scene: qdot drives
// this base's ses_vk::Lattice2DEngine (a port of the CPU PeierlsLattice2D)
// when a device is present; corral/billiard/qpc own a ses_vk::Engine; carpet
// steps on the CPU. gpu_ok()=false stays: the RENDER path is the CPU-built
// heightfield/slab, not the 3D volume; only the propagator moved to the GPU.
// volk.h textually first: VK_* macros never cross module boundaries.


export namespace ses_shell {

class Lattice2DDirectorBase : public ScenarioDirector {
public:
    // ---- lifecycle ----
    const ses::Grid3D& grid() const override { return disp_grid_; }
    void init_compute(ses_vk::DeviceContext& ctx, bool device_ok,
                      std::int64_t /*free_vram*/) override {
        compute_attempted_ = true;
        gpu_lattice_ok_ = device_ok && gpu_.initialize(ctx);
        on_gpu_ready();  // derived pushes its potential + field
    }
    void release_gpu() override {
        gpu_.destroy();
        gpu_lattice_ok_ = false;
        gpu_psi_dirty_ = true;
    }
    bool compute_attempted() const override { return compute_attempted_; }
    bool gpu_ok() const override { return false; }

    // ---- per-frame ----
    void run_frame() override {
        if (pending_steps_ > 0) {
            const int n = pending_steps_;
            pending_steps_ = 0;
            do_steps(n);
            display_changed_ = true;
            vol_dirty_ = true;
            staging_dirty_ = true;
        }
        if (staging_dirty_) {
            staging_dirty_ = false;
            rebuild_display();
        }
        if (++frames_ % 10 == 0) {
            title_dirty_ = true;
        }
    }
    void tick() override {
        if (steps_frozen()) {
            pending_steps_ = 0;
            return;
        }
        const int per_tick =
            is_relaxing() ? steps_per_tick() : steps_per_tick() * time_scale_;
        pending_steps_ = pending_after_tick(pending_steps_, per_tick);
    }

    // ---- controls ----
    void do_set_real_time() override {}
    void measure_now() override {}
    void toggle_view_mode() override {}  // cloud-only scenes

    bool solving() const override { return false; }
    bool scene_ready() const override { return true; }
    void set_time_scale(int scale) override {
        time_scale_ = clamp_time_scale(scale);
    }
    int time_scale() const override { return time_scale_; }
    double sim_time() const override { return sim_time_; }

    // ---- display ----
    bool cloud() const override { return true; }
    double peak() const override { return peak_; }
    VkImageView psi_volume_view() override { return VK_NULL_HANDLE; }
    float next_flash_intensity() override { return 0.0f; }
    bool take_volume_written() override {
        return std::exchange(display_changed_, false);
    }
    bool take_volume_dirty() override {
        return std::exchange(vol_dirty_, false);
    }
    bool take_mesh_dirty() override {
        return std::exchange(mesh_dirty_, false);
    }
    void mark_display_dirty() override {
        display_changed_ = true;
        vol_dirty_ = true;
    }
    bool take_title_dirty() override {
        return std::exchange(title_dirty_, false);
    }
    const std::vector<float>& psi_staging() const override {
        return staging_;
    }
    const ses::Mesh& mesh() const override { return hf_.mesh; }
    const std::vector<ses::Rgb>& colors() const override {
        return hf_.colors;
    }

    int marker_count() const override { return 0; }

    double default_camera_azimuth() const override { return 0.0; }
    double default_camera_elevation() const override { return 0.0; }

protected:
    Lattice2DDirectorBase(double box, int n, int nz, double z_half)
        : phys_grid_{ses::Grid1D{-box, box, n}, ses::Grid1D{-box, box, n},
                     ses::Grid1D{-1.0, 1.0, 1}},
          disp_grid_{ses::Grid1D{-box, box, n}, ses::Grid1D{-box, box, n},
                     ses::Grid1D{-z_half, z_half, nz}},
          nz_(nz),
          psi_{phys_grid_} {}

    virtual void do_steps(int n) = 0;
    virtual int steps_per_tick() const { return 8; }
    virtual bool is_relaxing() const { return false; }
    virtual bool steps_frozen() const { return false; }
    int steps_per_tick_x1() const override { return steps_per_tick(); }
    virtual void rebuild_display() { rebuild_staging(); }

    // ---- GPU propagator seam (derived route do_steps here when active) ----
    // Only a built lattice takes the propagation (else CPU), and a refused
    // lattice or field leaves the seam for good: the device would step the
    // old one while prop_ has the new.
    // Not after a device loss: the engine's calls turn into no-ops and psi_
    // (the last good download) would be replayed forever -- the CPU resumes.
    bool gpu_active() const {
        return gpu_lattice_ok_ && gpu_.ready() && !gpu_.device_lost();
    }
    virtual void on_gpu_ready() {}  // push potential + field once the device is up
    void gpu_set_lattice(const std::vector<double>& v, double dt) {
        if (gpu_lattice_ok_) {
            if (!gpu_.set_lattice(phys_grid_, v, dt)) {
                gpu_lattice_ok_ = false;
            }
            gpu_psi_dirty_ = true;
        }
    }
    void gpu_set_field(double b) {
        if (gpu_lattice_ok_ && !gpu_.set_uniform_field(b)) {
            gpu_lattice_ok_ = false;
        }
    }
    // Call after any CPU-side edit of psi_ so the next step re-uploads it.
    void gpu_mark_dirty() { gpu_psi_dirty_ = true; }
    // False = the engine did not deliver: psi_ is untouched (still the state
    // before the batch), the GPU path is left for good, and the caller runs
    // the batch on the CPU.
    [[nodiscard]] bool gpu_step(int n) {
        if (!gpu_sync_up()) {
            return false;
        }
        gpu_.step(n);
        return gpu_sync_down();
    }
    [[nodiscard]] bool gpu_relax(int n) {
        if (!gpu_sync_up()) {
            return false;
        }
        gpu_.relax(n);
        return gpu_sync_down();
    }

    void mark_fired() {
        sim_time_ = 0.0;
        pending_steps_ = 0;
        display_changed_ = true;
        vol_dirty_ = true;
        staging_dirty_ = true;
        title_dirty_ = true;
    }

    void track_peak() {
        const int n = phys_grid_.x.n;
        double pk = 0.0;
        for (int j = 0; j < phys_grid_.y.n; ++j) {
            for (int i = 0; i < n; ++i) {
                pk = std::max(pk, std::norm(psi_(i, j, 0)));
            }
        }
        peak_ = std::max(pk, kPeakDecay * peak_);
    }

    void rebuild_staging() { pack_plane_staging(psi_.data(), nz_, staging_); }

    // STM surface path: the normalizer snaps to the first observed max then
    // kPeakDecay-decays (decay-only boots ~100x high and blacks the relief
    // out; the base peak_ decays too slow to reach the ~1e-2 relax scale).
    void rebuild_surface(const ses::Field3D& f, double surf_h, int stride,
                         double amp_eps = 0.0) {
        double cur = 0.0;
        for (int j = 0; j < phys_grid_.y.n; ++j) {
            for (int i = 0; i < phys_grid_.x.n; ++i) {
                cur = std::max(cur, std::norm(f(i, j, 0)));
            }
        }
        disp_peak_ = disp_peak_ <= 0.0
                         ? cur
                         : std::max(cur, kPeakDecay * disp_peak_);
        if (disp_peak_ > 0.0) {
            ses::heightfield_surface(f, surf_h, disp_peak_, hf_, hf_scratch_,
                                     stride, amp_eps);
            mesh_dirty_ = true;
        }
    }


    ses::Grid3D phys_grid_;
    ses::Grid3D disp_grid_;
    int nz_;
    ses::Field3D psi_;
    std::vector<float> staging_;
    ses::Heightfield hf_;          // surface scenes; empty for cloud scenes
    ses::HeightfieldScratch hf_scratch_;
    bool mesh_dirty_ = false;
    double disp_peak_ = 0.0;       // surface height normalizer
    double peak_ = 1.0;
    double sim_time_ = 0.0;
    int pending_steps_ = 0;
    int time_scale_ = 1;
    std::uint64_t frames_ = 0;
    bool display_changed_ = true;
    bool vol_dirty_ = true;
    bool staging_dirty_ = true;
    bool title_dirty_ = true;
    bool compute_attempted_ = false;
    ses_vk::Lattice2DEngine gpu_;
    bool gpu_lattice_ok_ = false;
    bool gpu_psi_dirty_ = true;

private:
    // psi_ is GPU-resident during evolution; upload only after a CPU edit,
    // download once per gpu_step/gpu_relax batch for the CPU-built
    // heightfield display + energy.
    // A refused upload leaves the device on the OLD state: nothing may be
    // stepped and read back from it as if it were psi_.
    bool gpu_sync_up() {
        if (!gpu_psi_dirty_) {
            return true;
        }
        if (!gpu_.upload(psi_.data())) {
            gpu_lattice_ok_ = false;
            return false;
        }
        gpu_psi_dirty_ = false;
        return true;
    }
    // A download that did not happen leaves state() showing the staging
    // buffer's last use -- an upload of psi, of the link phases or of the
    // mask -- so it is never unpacked.
    bool gpu_sync_down() {
        if (!gpu_.download()) {
            gpu_lattice_ok_ = false;
            return false;
        }
        unpack_interleaved(gpu_.state(), psi_.data());
        return true;
    }
};

}  // namespace ses_shell
