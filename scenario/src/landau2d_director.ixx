module;
#include <numbers>
#include <cstddef>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <volk.h>
export module ses.scenario.landau2d_director;
export import ses.scenario;
export import ses.field;
export import ses.grid;
export import ses.lattice2d;
import ses.parallel;
import ses.potential;
import ses.scenario.lattice2d_director;
import ses.vk.lattice2d_engine;
import ses.wavepacket;


// Landau/cyclotron: 2D electron, uniform B||z. Peierls lattice,
// A_x = +B y gauge (gauge-exact), CCW orbit about the origin.


export namespace ses_shell {

constexpr double kLd2dBox = 30.0;
constexpr int kLd2dN = 512;
constexpr int kLd2dNz = 4;
constexpr double kLd2dZHalf = 2.0;
// dt=0.0025 holds the 256^2 bond angle tx*dt/2 at 512^2 (Trotter knob);
// StepsPerTick x4 offsets the dt cut to hold the visual pace.
constexpr double kLd2dDt = 0.0025;
constexpr double kLd2dB = 0.4;
constexpr double kLd2dBMin = 0.15;
constexpr double kLd2dBMax = 1.2;
constexpr double kLd2dK0 = 1.5;
constexpr double kLd2dK0Min = 0.5;
constexpr double kLd2dK0Max = 2.5;
constexpr double kLd2dSigma = 2.0;
constexpr double kLd2dEdgeW = 4.0;  // open-plane absorber frame width (Bohr)
constexpr int kLd2dStepsPerTick = 32;
constexpr int kLd2dChunk = 8;  // steps per trail point
constexpr int kLd2dTrailCap = 2400;  // 48 au > one orbit at kLd2dBMin

class Landau2DDirector final : public ScenarioDirector, public LandauApi {
public:
    Landau2DDirector()
        : phys_grid_{ses::Grid1D{-kLd2dBox, kLd2dBox, kLd2dN},
                     ses::Grid1D{-kLd2dBox, kLd2dBox, kLd2dN},
                     ses::Grid1D{-1.0, 1.0, 1}},
          disp_grid_{ses::Grid1D{-kLd2dBox, kLd2dBox, kLd2dN},
                     ses::Grid1D{-kLd2dBox, kLd2dBox, kLd2dN},
                     ses::Grid1D{-kLd2dZHalf, kLd2dZHalf, kLd2dNz}},
          psi_{phys_grid_} {
        rebuild_prop();
        fire();
    }

    LandauApi* landau() override { return this; }

    // ---- LandauApi ----
    void set_field(double b) override {
        b_ = std::clamp(b, kLd2dBMin, kLd2dBMax);
        prop_->set_uniform_field(b_);
        gpu_.update([&] { return gpu_.engine.set_uniform_field(b_); });
        fire();
    }
    double field() const override { return b_; }
    void set_k0(double k0) override {
        k0_ = std::clamp(k0, kLd2dK0Min, kLd2dK0Max);
        fire();
    }
    double k0() const override { return k0_; }
    void refire() override { fire(); }
    double omega_c() const override { return b_; }
    double radius_pred() const override { return k0_ / b_; }
    double orbit_x() const override { return mean_[0]; }
    double orbit_y() const override { return mean_[1]; }
    double mean_n() const override { return energy_ / b_ - 0.5; }
    double antipode_dist() const override { return antipode_dist_; }
    double closure_dist() const override { return closure_dist_; }
    // a-dag / a, renormalized: one quantum on a Landau level, a state-dependent
    // step of <n> on a packet. A jump invalidates the old orbit records.
    // CONTRACT: lattice2d LandauLadder test.
    bool ladder(bool up) override {
        ses::Field3D next = ses::landau_ladder(
            psi_, b_, up ? ses::Rung::Raise : ses::Rung::Lower);
        if (ses::norm_sq(next) < kLadderVanishNorm2) {
            return false;  // a|lowest> = 0: refuse the down-jump
        }
        ses::normalize(next);
        const double e_next = prop_->energy(next);
        // Down: nothing to remove once a|psi> ~ psi (a coherent orbit).
        // CONTRACT: landau2d_director_test.
        const bool refused =
            up ? !rung_fits_lattice(next, e_next,
                                    {.omega = b_,
                                     .b = b_,
                                     .r_max = kLd2dBox - kLd2dEdgeW})
               : energy_ - e_next < kLadderMinQuantum * b_;
        if (refused) {
            return false;
        }
        psi_ = std::move(next);
        gpu_.dirty = true;
        peak_ = 0.0;  // a new state: measure() snaps the normalizer to it
        measure();
        energy_ = e_next;
        trail_.clear();
        push_trail();
        antipode_dist_ = -1.0;
        closure_dist_ = -1.0;
        crossings_armed_ = false;
        dirt_.mark_all_dirty();
        return true;
    }

    // ---- lifecycle ----
    const ses::Grid3D& grid() const override { return disp_grid_; }
    // prop_ stays for the link-resolved energy and as the fallback.
    void init_compute(ses_vk::DeviceContext& ctx, bool device_ok) override {
        compute_attempted_ = true;
        gpu_.adopt(device_ok && gpu_.engine.initialize(ctx) &&
                   gpu_.engine.set_lattice(
                       phys_grid_,
                       std::vector<double>(
                           static_cast<std::size_t>(phys_grid_.size()), 0.0),
                       kLd2dDt) &&
                   gpu_.engine.set_uniform_field(b_) &&
                   gpu_.engine.set_absorber(mask_));
        if (gpu_.active) {
            gpu_.dirty = !gpu_.engine.upload(psi_.data());
        }
    }
    void release_gpu() override { gpu_.leave(); }
    bool steps_on_gpu() const override { return gpu_.active; }
    bool compute_attempted() const override { return compute_attempted_; }
    bool gpu_ok() const override { return false; }

    // ---- per-frame ----
    void run_frame() override {
        if (pending_steps_ > 0) {
            int n = pending_steps_;
            pending_steps_ = 0;
            // Chunked: trail + crossing records, finer than a x16 batch.
            while (n > 0) {
                const int chunk = std::min(n, kLd2dChunk);
                if (!gpu_.run(psi_,
                              [&] { return gpu_.engine.step(chunk); })) {
                    if (gpu_.lost) {
                        return;
                    }
                    // Mask after EVERY step, like the GPU path.
                    for (int s = 0; s < chunk; ++s) {
                        prop_->step(psi_, 1);
                        ses::parallel_for(
                            static_cast<int>(mask_.size()), [&](int c) {
                                psi_.data()[static_cast<std::size_t>(c)] *=
                                    mask_[static_cast<std::size_t>(c)];
                            });
                    }
                }
                // The contained orbit never reaches the absorber, so the GPU
                // norm stays ~1: only the display/measure copy is normalized.
                ses::normalize(psi_);
                sim_time_ += chunk * kLd2dDt;
                n -= chunk;
                measure();
                push_trail();
                record_crossings();
            }
            energy_ = prop_->energy(psi_);
            dirt_.mark_display();
            dirt_.staging_dirty = true;
        }
        if (dirt_.staging_dirty) {
            dirt_.staging_dirty = false;
            pack_plane_staging(psi_.data(), kLd2dNz, staging_);
        }
        if (++frames_ % 10 == 0) {
            dirt_.title_dirty = true;
        }
    }
    void tick() override {
        const int per_tick = kLd2dStepsPerTick * time_scale_;
        pending_steps_ = pending_after_tick(pending_steps_, per_tick);
    }

    // ---- controls ----
    void do_set_real_time() override {}
    void reset_simulation() override { fire(); }
    void measure_now() override {}
    void toggle_view_mode() override {}
    bool handle_key(char key) override {
        switch (key) {
        case '2':
            fire();
            return true;
        case '3':
            return ladder(true);
        case '4':
            return ladder(false);
        default:
            return false;
        }
    }

    bool solving() const override { return false; }
    bool scene_ready() const override { return true; }
    double sim_time() const override { return sim_time_; }
    double sim_dt() const override { return kLd2dDt; }
    int steps_per_tick_x1() const override { return kLd2dStepsPerTick; }

    // ---- display ----
    bool cloud() const override { return true; }
    double peak() const override { return peak_; }
    VkImageView psi_volume_view() override { return VK_NULL_HANDLE; }
    float next_flash_intensity() override { return 0.0f; }
    bool take_volume_written() override {
        return dirt_.take_volume_written();
    }
    bool take_volume_dirty() override { return dirt_.take_volume_dirty(); }
    bool take_mesh_dirty() override { return false; }
    void mark_display_dirty() override { dirt_.mark_display(); }
    bool take_title_dirty() override { return dirt_.take_title_dirty(); }
    const std::vector<float>& psi_staging() const override {
        return staging_;
    }
    const ses::Mesh& mesh() const override { return no_mesh_; }
    const std::vector<ses::Rgb>& colors() const override {
        return no_colors_;
    }
    std::string title_text() override {
        const double pi = std::numbers::pi;
        return strf(
            "Landau levels / cyclotron (2D lattice, uniform B)  |  t = {:.1f} "
            "au  B = {:.2f}  k0 = {:.2f}  r = {:.2f} (pred {:.2f})  T = {:.1f}  "
            "<n> = {:.1f}  keys: 2 refire / 3 up / 4 down",
            sim_time_, b_, k0_,
            std::hypot(mean_[0], mean_[1]),
            radius_pred(), 2.0 * pi / b_, mean_n());
    }

    int marker_count() const override { return 0; }

    int overlay_curve_count() const override { return 2; }
    OverlayCurve overlay_curve(int i) const override {
        if (i == 0) {
            return {.xyz = orbit_curve_.data(),
                    .count = static_cast<int>(orbit_curve_.size() / 3),
                    .r = 1.0f, .g = 0.70f, .b = 0.20f, .a = 0.9f};
        }
        return {.xyz = trail_.data(),
                .count = static_cast<int>(trail_.size() / 3),
                .a = 0.9f};
    }

    double default_camera_azimuth() const override { return 0.0; }
    double default_camera_elevation() const override { return 0.0; }
    double default_camera_distance() const override { return 95.0; }

private:
    void rebuild_prop() {
        const std::vector<double> zero(
            static_cast<std::size_t>(phys_grid_.size()), 0.0);
        prop_ = std::make_unique<ses::PeierlsLattice2D>(phys_grid_, zero,
                                                        kLd2dDt);
        prop_->set_uniform_field(b_);
        // Open plane, not a torus: the frame absorbs, each chunk renormalizes.
        mask_ = ses::absorbing_mask(phys_grid_, kLd2dEdgeW);
    }

    // Launch on the y=0 row (mechanical = canonical momentum in this gauge),
    // tangentially -> orbit circles the origin.
    void fire() {
        psi_ = ses::gaussian_wavepacket(
            phys_grid_, ses::Vec3d{radius_pred(), 0.0, 0.0},
            ses::Vec3d{kLd2dSigma, kLd2dSigma, 1.0}, ses::Vec3d{0.0, k0_, 0.0});
        sim_time_ = 0.0;
        pending_steps_ = 0;
        antipode_dist_ = -1.0;
        closure_dist_ = -1.0;
        crossings_armed_ = true;
        trail_.clear();
        peak_ = 0.0;  // a fresh packet: measure() snaps the normalizer to it
        measure();
        energy_ = prop_->energy(psi_);
        push_trail();
        rebuild_orbit_overlay();
        gpu_.dirty = true;
        dirt_.mark_all_dirty();
    }

    // Centroid + display normalizer (kPeakDecay rule) in one pass.
    void measure() {
        double mx = 0.0;
        double my = 0.0;
        double den = 0.0;
        double pk = 0.0;
        for (int j = 0; j < kLd2dN; ++j) {
            for (int i = 0; i < kLd2dN; ++i) {
                const double w = std::norm(psi_(i, j, 0));
                pk = std::max(pk, w);
                mx += phys_grid_.x.coord(i) * w;
                my += phys_grid_.y.coord(j) * w;
                den += w;
            }
        }
        mean_[0] = mx / den;
        mean_[1] = my / den;
        peak_ = std::max(pk, kPeakDecay * peak_);
    }

    void record_crossings() {
        if (!crossings_armed_) {
            return;
        }
        const double pi = std::numbers::pi;
        const double period = 2.0 * pi / b_;
        const double r = radius_pred();
        if (antipode_dist_ < 0.0 && sim_time_ >= 0.5 * period) {
            antipode_dist_ = std::hypot(mean_[0] + r, mean_[1]);
        }
        if (closure_dist_ < 0.0 && sim_time_ >= period) {
            closure_dist_ = std::hypot(mean_[0] - r, mean_[1]);
        }
    }

    void push_trail() {
        trail_.push_back(static_cast<float>(mean_[0]));
        trail_.push_back(static_cast<float>(mean_[1]));
        trail_.push_back(0.0f);
        if (trail_.size() > 3 * kLd2dTrailCap) {
            trail_.erase(trail_.begin(), trail_.begin() + 3);
        }
    }

    void rebuild_orbit_overlay() {
        const double pi = std::numbers::pi;
        orbit_curve_.clear();
        auto put = [&](double x, double y) {
            orbit_curve_.push_back(static_cast<float>(x));
            orbit_curve_.push_back(static_cast<float>(y));
            orbit_curve_.push_back(0.0f);
        };
        const double r = radius_pred();
        for (int t = 0; t <= 64; ++t) {
            const double th = 2.0 * pi * t / 64.0;
            put(r * std::cos(th), r * std::sin(th));
        }
        // Center cross, retraced from the circle's seam.
        put(-0.8, 0.0);
        put(0.8, 0.0);
        put(0.0, 0.0);
        put(0.0, -0.8);
        put(0.0, 0.8);
    }

    ses::Grid3D phys_grid_;
    ses::Grid3D disp_grid_;
    ses::Field3D psi_;
    std::vector<double> mask_;  // open-plane absorber frame
    std::unique_ptr<ses::PeierlsLattice2D> prop_;  // CPU: links/energy + fallback
    PlanarEngine<ses_vk::Lattice2DEngine> gpu_;    // GPU Peierls propagator
    std::vector<float> staging_;
    std::vector<float> orbit_curve_;
    std::vector<float> trail_;
    double b_ = kLd2dB;
    double k0_ = kLd2dK0;
    std::array<double, 2> mean_{};  // <x>, <y>
    double antipode_dist_ = -1.0;
    double closure_dist_ = -1.0;
    bool crossings_armed_ = false;  // launched orbit only, not a laddered state
    double energy_ = 0.0;  // <H> of psi_, per batch (mean_n)
    double peak_ = 1.0;
    double sim_time_ = 0.0;
    int pending_steps_ = 0;
    std::uint64_t frames_ = 0;
    DisplayFlags dirt_;
    bool compute_attempted_ = false;

    ses::Mesh no_mesh_;
    std::vector<ses::Rgb> no_colors_;
};

}  // namespace ses_shell
