module;
#include <numbers>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <string>
#include <utility>
#include <vector>
export module ses.scenario.qpc2d_director;
export import ses.scenario.lattice2d_director;
import ses.potential;
import ses.propagator;
import ses.field;
import ses.vk.engine_blobs;
import ses.wavepacket;


// Quantum point contact: transmission staircase vs gap width.
// CONTRACT: tests/qpc2d_test.cpp + --selftest-qpc2d.


export namespace ses_shell {

// Wall height (0..1) at distance ay from the axis of a gap of width w:
// half-cosine lip on the edges (raw corners -> Gibbs fringes).
inline double qpc_wall_fraction(double ay, double w, double lip) {
    if (ay < 0.5 * w) {
        return 0.0;
    }
    if (ay < 0.5 * w + lip) {
        const double t = (ay - 0.5 * w) / lip;
        const double s = std::sin(0.5 * std::numbers::pi * t);
        return s * s;
    }
    return 1.0;
}

// Even transverse modes of the gap below energy e (Sturm: the zeros of the even
// solution at e). The lip widens the gap: floor(w k0 / pi) opens 0.72 bohr late.
inline int qpc_even_channels(double w, double v0, double lip, double e) {
    constexpr double h = 0.01;
    const auto curvature = [&](double y) {
        return 2.0 * h * h * (v0 * qpc_wall_fraction(y, w, lip) - e);
    };
    double prev = 1.0;
    double cur = 1.0 + 0.5 * curvature(0.0);
    int zeros = 0;
    const int n = static_cast<int>((0.5 * w + lip + 2.0) / h);
    for (int i = 1; i < n; ++i) {
        const double next = (2.0 + curvature(i * h)) * cur - prev;
        if ((next < 0.0) != (cur < 0.0)) {
            ++zeros;
        }
        prev = cur;
        cur = next;
    }
    return zeros;
}

inline std::vector<double> qpc_potential(const ses::Grid3D& g, double w,
                                         double wall_lo, double wall_hi,
                                         double v0, double lip) {
    std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    for (int j = 0; j < g.y.n; ++j) {
        const double f = qpc_wall_fraction(std::abs(g.y.coord(j)), w, lip);
        if (f <= 0.0) {
            continue;
        }
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i);
            if (x >= wall_lo && x <= wall_hi) {
                v[static_cast<std::size_t>(g.flat(i, j, 0))] = v0 * f;
            }
        }
    }
    return v;
}

constexpr double kQp2dBox = 30.0;
constexpr int kQp2dN = 512;
constexpr int kQp2dNz = 4;
constexpr double kQp2dZHalf = 2.0;
constexpr double kQp2dDt = 0.01;
constexpr double kQp2dK0 = 1.0;      // even modes open at w = 2.42, 8.70
constexpr double kQp2dWallLo = 0.0;
constexpr double kQp2dWallHi = 1.5;
constexpr double kQp2dWallV = 40.0;
constexpr double kQp2dLip = 0.8;
constexpr double kQp2dGap = 4.5;     // boot: one channel open
constexpr double kQp2dGapMin = 1.0;
constexpr double kQp2dGapMax = 10.0;
constexpr double kQp2dLaunchX = -18.0;
constexpr double kQp2dSigX = 4.0;
constexpr double kQp2dSigY = 10.0;   // WIDE front, even in y: feeds the odd n only
constexpr double kQp2dCapW = 5.0;
constexpr double kQp2dCapW0 = 4.0;
constexpr int kQp2dStepsPerTick = 16;
constexpr double kQp2dSurfH = 6.0;
constexpr int kQp2dMeshStride = 1;

class Qpc2DDirector final : public Lattice2DDirectorBase, public QpcApi {
public:
    Qpc2DDirector()
        : Lattice2DDirectorBase(kQp2dBox, kQp2dN, kQp2dNz, kQp2dZHalf) {
        cap_ = ses::quadratic_cap_mask(phys_grid_, kQp2dCapW, kQp2dCapW0,
                                       kQp2dDt);
        tally_w_ = build_tally_weights();
        rebuild_prop();
        fire();
    }

    void release_gpu() override { gpu_.leave(); }
    bool steps_on_gpu() const override { return gpu_.active; }

    QpcApi* qpc() override { return this; }

    // ---- QpcApi ----
    void set_gap(double w) override {
        gap_ = std::clamp(w, kQp2dGapMin, kQp2dGapMax);
        rebuild_prop();
        fire();
    }
    double gap() const override { return gap_; }
    void fire() override {
        psi_ = ses::gaussian_wavepacket(
            phys_grid_, ses::Vec3d{kQp2dLaunchX, 0.0, 0.0},
            ses::Vec3d{kQp2dSigX, kQp2dSigY, 1.0},
            ses::Vec3d{kQp2dK0, 0.0, 0.0});
        transmitted_ = 0.0;
        disp_peak_ = 0.0;
        gpu_.dirty = true;
        mark_fired();
    }
    double transmitted() const override { return transmitted_; }
    int open_channels() const override {
        return qpc_even_channels(gap_, kQp2dWallV, kQp2dLip,
                                 0.5 * kQp2dK0 * kQp2dK0);
    }

    void reset_simulation() override { fire(); }

    bool handle_key(char key) override {
        if (key == '2') {
            fire();
            return true;
        }
        return false;
    }

    double sim_dt() const override { return kQp2dDt; }
    int steps_per_tick() const override { return kQp2dStepsPerTick; }

    // ---- STM-style surface display ----
    double default_camera_distance() const override { return 110.0; }

    int overlay_curve_count() const override { return 1; }
    OverlayCurve overlay_curve(int /*i*/) const override {
        return {.xyz = wall_curve_.data(),
                .count = static_cast<int>(wall_curve_.size() / 3),
                .r = 1.0f, .g = 0.30f, .b = 0.25f, .a = 0.55f,
                .fill = true};
    }

    std::string title_text() override {
        return strf(
            "Quantum point contact  |  t = {:.1f} au  gap = {:.1f} "
            "(lambda/2 = {:.2f}, even channels {})  transmitted {:.1f}%  "
            "keys: 2 fire",
            sim_time_, gap_, std::numbers::pi / kQp2dK0,
            open_channels(), 100.0 * transmitted_);
    }

protected:
    // B = 0 spectral scene: the split-operator Engine at nz = 1 (VkFFT 2D).
    void do_init_compute(ses_vk::DeviceContext& ctx, bool device_ok) override {
        gpu_.adopt(device_ok &&
                   gpu_.engine.initialize(ctx, phys_grid_,
                                          ses_vk::engine_blobs(kQp2dN), v_,
                                          kQp2dDt, psi_.data()) &&
                   gpu_.engine.set_absorber(cap_) &&
                   gpu_.engine.set_tally_weights(tally_w_));
        gpu_.dirty = false;  // initialize() uploaded the current psi_
    }

    void rebuild_display() override {
        rebuild_surface(psi_, kQp2dSurfH, kQp2dMeshStride);
    }

    // transmitted_ = what the CAP right of the wall takes, tallied before each
    // damping; one readback per batch.
    void do_steps(int n) override {
        double gained = 0.0;
        if (gpu_.run(psi_, [&] {
                return gpu_.engine.step_and_tally(n, {.absorb = true},
                                                  &gained);
            })) {
            transmitted_ += gained;
        } else if (gpu_.lost) {
            return;
        } else {
            for (int s = 0; s < n; ++s) {
                prop_->step(psi_, 1);
                apply_cap_and_tally();
            }
        }
        sim_time_ += n * kQp2dDt;
    }

private:
    std::vector<double> build_tally_weights() const {
        const double cell = phys_grid_.cell_volume();
        std::vector<double> w(cap_.size(), 0.0);
        for (int j = 0; j < kQp2dN; ++j) {
            const std::size_t row = static_cast<std::size_t>(j) * kQp2dN;
            for (int i = 0; i < kQp2dN; ++i) {
                const std::size_t c = row + static_cast<std::size_t>(i);
                const double m = cap_[c];
                if (m < 1.0 && phys_grid_.x.coord(i) > kQp2dWallHi) {
                    w[c] = (1.0 - m * m) * cell;
                }
            }
        }
        return w;
    }
    void apply_cap_and_tally() {
        double gained = 0.0;
        for (std::size_t c = 0; c < cap_.size(); ++c) {
            gained += std::norm(psi_.data()[c]) * tally_w_[c];
            psi_.data()[c] *= cap_[c];
        }
        transmitted_ += gained;
    }

    void rebuild_prop() {
        v_ = qpc_potential(phys_grid_, gap_, kQp2dWallLo, kQp2dWallHi,
                           kQp2dWallV, kQp2dLip);
        prop_ = std::make_unique<ses::SplitOperator3D>(phys_grid_, v_,
                                                       kQp2dDt);
        gpu_.update([&] { return gpu_.engine.set_potential(v_); });
        wall_curve_.clear();
        strip_wall_quad(wall_curve_, kQp2dWallLo, kQp2dWallHi, -kQp2dBox,
                        -0.5 * gap_);
        strip_wall_quad(wall_curve_, kQp2dWallLo, kQp2dWallHi, 0.5 * gap_,
                        kQp2dBox);
    }

    std::vector<double> v_;
    std::vector<double> cap_;
    std::vector<double> tally_w_;  // share of |psi|^2 the right CAP takes per step
    std::unique_ptr<ses::SplitOperator3D> prop_;  // CPU fallback
    PlanarEngine<ses_vk::Engine> gpu_;            // planar split-operator
    std::vector<float> wall_curve_;
    double gap_ = kQp2dGap;
    double transmitted_ = 0.0;
};

}  // namespace ses_shell
