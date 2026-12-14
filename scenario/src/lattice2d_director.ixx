module;
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>
#include <volk.h>
export module ses.scenario.lattice2d_director;
export import ses.scenario;
export import ses.field;
export import ses.grid;
export import ses.lattice2d;
import ses.fft;
import ses.heightfield;
import ses.spectral;

// 2D lattice base (corral/qdot/billiard/qpc/carpet): physics on one z-plane
// (nz = 1), display = CPU-built heightfield, hence gpu_ok() = false even when a
// PlanarEngine steps psi.
// volk.h textually first: VK_* macros never cross module boundaries.

export namespace ses_shell {

// Ladder refusals (landau2d, qdot2d). The band top is 4 / h^2; the
// central-difference a-dag stops tracking the oscillator far below it.
constexpr double kLadderCeilH2 = 0.30;      // <H> h^2 of a raised state
constexpr double kLadderMaxTail = 2e-5;     // its band_tail
constexpr double kLadderMinQuantum = 0.05;  // x omega, least a down-jump removes
constexpr double kLadderVanishNorm2 = 1e-6;  // |a psi|^2 of the lowest level

// Share of a plane state's probability past |q| h = pi / 2, where the central
// difference sin(q h) / h turns over; q = KINETIC momentum along x or along y.
// A_x = b y, A_y = 0 as in ses::landau_ladder: k_x and y commute, so each row
// only shifts its k_x.
inline double band_tail(const ses::Field3D& psi, double b) {
    const ses::Grid3D& g = psi.grid();
    const auto share_past = [](const ses::Grid1D& along, int lines,
                               auto&& sample, auto&& gauge) {
        const std::vector<double> k = ses::wavenumbers(along);
        const std::vector<std::complex<double>> tw = ses::fft_twiddles(k.size());
        const double zone = 2.0 * std::numbers::pi / along.spacing();
        std::vector<std::complex<double>> f(k.size());
        double tail = 0.0;
        double all = 0.0;
        for (int line = 0; line < lines; ++line) {
            for (int i = 0; i < along.n; ++i) {
                f[static_cast<std::size_t>(i)] = sample(i, line);
            }
            ses::fft(f.data(), f.size(), tw.data());
            const double a = gauge(line);
            for (std::size_t i = 0; i < f.size(); ++i) {
                const double w = std::norm(f[i]);
                all += w;
                if (std::abs(std::remainder(k[i] - a, zone)) > 0.25 * zone) {
                    tail += w;
                }
            }
        }
        return all > 0.0 ? tail / all : 0.0;
    };
    return share_past(
               g.x, g.y.n, [&](int i, int j) { return psi(i, j, 0); },
               [&](int j) { return b * g.y.coord(j); }) +
           share_past(
               g.y, g.x.n, [&](int j, int i) { return psi(i, j, 0); },
               [](int) { return 0.0; });
}

struct LadderBounds {
    double omega;    // dot w0 or cyclotron B
    double b = 0.0;  // field of the gauge the state is in
    double r_max;
};

// May an oscillator of frequency omega (dot w0, cyclotron B) keep this raised
// state? Energy below the ceiling, turning point + two ground widths within
// r_max, and no band-edge noise: a-dag multiplies round-off there by
// ~1 / (h sqrt(omega)) per rung (an fp32 state is lost after 7-9), and <H>
// shows it only once the state is spoiled.
inline bool rung_fits_lattice(const ses::Field3D& raised, double energy,
                              const LadderBounds& to) {
    const double h = raised.grid().x.spacing();
    const double ceiling = kLadderCeilH2 / (h * h);
    const double reach =
        std::sqrt(2.0 * energy) / to.omega + 2.0 / std::sqrt(to.omega);
    return energy <= ceiling && reach <= to.r_max &&
           band_tail(raised, to.b) <= kLadderMaxTail;
}

// A plane state on a GPU propagator (ses_vk::Engine or Lattice2DEngine). psi on
// the CPU is always the last good state: at the first call the device refuses,
// the scene leaves it for good and the CPU propagator resumes from psi -- unless
// the device is lost: the shell halts, so the batch and the clock end there.
template <class EngineT>
class PlanarEngine {
public:
    EngineT engine;
    bool active = false;
    bool dirty = true;  // psi edited on the CPU since the last upload
    bool lost = false;  // left because the device is

    void adopt(bool holds_scene) {
        active = holds_scene;
        dirty = true;
        if (!holds_scene) {
            leave();
        }
    }
    void leave() {
        lost = lost || engine.device_lost();
        engine.destroy();
        active = false;
        dirty = true;
    }
    // push() mirrors a CPU-side change; refused = the device kept the old one.
    template <class Push>
    void update(Push&& push) {
        if (active && !push()) {
            leave();
        }
    }
    // psi on the device, ready to step. After a device loss the engine calls
    // are no-ops: stepping on would replay the last download forever.
    [[nodiscard]] bool sync_up(const ses::Field3D& psi) {
        if (!active) {
            return false;
        }
        if (engine.device_lost() || (dirty && !upload(psi))) {
            leave();
            return false;
        }
        dirty = false;
        return true;
    }
    // batch() advances the device state (false = refused), then psi = result.
    // False = psi is untouched: the caller runs the batch on the CPU (if !lost).
    template <class Batch>
    [[nodiscard]] bool run(ses::Field3D& psi, Batch&& batch) {
        if (!sync_up(psi)) {
            return false;
        }
        if (!batch() || !download(psi)) {
            leave();
            return false;
        }
        return true;
    }

private:
    bool upload(const ses::Field3D& psi) {
        if constexpr (requires { engine.upload_state(psi.data()); }) {
            return engine.upload_state(psi.data());
        } else {
            return engine.upload(psi.data());
        }
    }
    // A refused download leaves its buffer at an older use: never unpack it.
    bool download(ses::Field3D& psi) {
        if constexpr (requires { engine.readback(scratch_); }) {
            if (!engine.readback(scratch_)) {
                return false;
            }
            unpack_interleaved(scratch_.data(), psi.data());
        } else {
            if (!engine.download()) {
                return false;
            }
            unpack_interleaved(engine.state(), psi.data());
        }
        return true;
    }

    std::vector<float> scratch_;
};

class Lattice2DDirectorBase : public ScenarioDirector {
public:
    // ---- lifecycle ----
    const ses::Grid3D& grid() const override { return disp_grid_; }
    void init_compute(ses_vk::DeviceContext& ctx, bool device_ok) final {
        compute_attempted_ = true;
        do_init_compute(ctx, device_ok);
    }
    void release_gpu() override {}
    bool compute_attempted() const override { return compute_attempted_; }
    bool gpu_ok() const override { return false; }

    // ---- per-frame ----
    void run_frame() override {
        if (pending_steps_ > 0) {
            const int n = pending_steps_;
            pending_steps_ = 0;
            do_steps(n);
            mark_state_edited();
        }
        if (dirt_.staging_dirty) {
            dirt_.staging_dirty = false;
            rebuild_display();
        }
        if (++frames_ % 10 == 0) {
            dirt_.title_dirty = true;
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
    void toggle_view_mode() override {}  // surface-only scenes

    bool solving() const override { return false; }
    bool scene_ready() const override { return true; }
    double sim_time() const override { return sim_time_; }

    // ---- display ----
    bool cloud() const override { return false; }
    double peak() const override { return 1.0; }  // clouds only
    VkImageView psi_volume_view() override { return VK_NULL_HANDLE; }
    float next_flash_intensity() override { return 0.0f; }
    bool take_volume_written() override {
        return dirt_.take_volume_written();
    }
    bool take_volume_dirty() override { return dirt_.take_volume_dirty(); }
    bool take_mesh_dirty() override {
        return std::exchange(mesh_dirty_, false);
    }
    void mark_display_dirty() override { dirt_.mark_display(); }
    bool take_title_dirty() override { return dirt_.take_title_dirty(); }
    const std::vector<float>& psi_staging() const override {
        return no_staging_;
    }
    const ses::Mesh& mesh() const override { return hf_.mesh; }
    const std::vector<ses::Rgb>& colors() const override {
        return hf_.colors;
    }

    int marker_count() const override { return 0; }

    // Tilted so the height relief reads (face-on hides it).
    double default_camera_azimuth() const override { return 0.35; }
    double default_camera_elevation() const override { return 0.95; }

protected:
    Lattice2DDirectorBase(double box, int n, int nz, double z_half)
        : phys_grid_{ses::Grid1D{-box, box, n}, ses::Grid1D{-box, box, n},
                     ses::Grid1D{-1.0, 1.0, 1}},
          disp_grid_{ses::Grid1D{-box, box, n}, ses::Grid1D{-box, box, n},
                     ses::Grid1D{-z_half, z_half, nz}},
          psi_{phys_grid_} {}

    virtual void do_init_compute(ses_vk::DeviceContext& /*ctx*/,
                                 bool /*device_ok*/) {}
    virtual void do_steps(int n) = 0;
    virtual int steps_per_tick() const { return 8; }
    virtual bool is_relaxing() const { return false; }
    virtual bool steps_frozen() const { return false; }
    int steps_per_tick_x1() const override { return steps_per_tick(); }
    virtual void rebuild_display() = 0;

    void mark_state_edited() {
        dirt_.mark_display();
        dirt_.staging_dirty = true;
    }
    void mark_fired() {
        sim_time_ = 0.0;
        pending_steps_ = 0;
        dirt_.mark_all_dirty();
    }

    // STM surface path: the normalizer snaps to the first observed max then
    // kPeakDecay-decays (decay-only boots ~100x high and blacks the relief
    // out).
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
        ses::heightfield_surface(f, surf_h, disp_peak_, hf_, hf_scratch_,
                                 stride, amp_eps);
        mesh_dirty_ = true;
    }

    ses::Grid3D phys_grid_;
    ses::Grid3D disp_grid_;
    ses::Field3D psi_;
    std::vector<float> no_staging_;
    ses::Heightfield hf_;
    ses::HeightfieldScratch hf_scratch_;
    bool mesh_dirty_ = false;
    double disp_peak_ = 0.0;       // surface height normalizer
    double sim_time_ = 0.0;
    int pending_steps_ = 0;
    std::uint64_t frames_ = 0;
    DisplayFlags dirt_;
    bool compute_attempted_ = false;
};

}  // namespace ses_shell
