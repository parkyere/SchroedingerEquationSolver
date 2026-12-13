module;
#include <numbers>
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>
export module ses.scenario.qdot2d_director;
export import ses.scenario.lattice2d_director;
import ses.parallel;


// Fock-Darwin 2D quantum dot: parabolic well + uniform B along z.


export namespace ses_shell {

constexpr double kQd2dBox = 20.0;
constexpr int kQd2dN = 512;
constexpr int kQd2dNz = 4;
constexpr double kQd2dZHalf = 2.0;
// dt ~ h^2 (landau rule); at 512^2 dt = 0.01 biases relax +0.22 Ha off the FD ground (Trotter) -> 0.0025 matches the 256^2 ground.
constexpr double kQd2dDt = 0.0025;
constexpr double kQd2dW0 = 0.5;
constexpr double kQd2dW0Min = 0.2;
constexpr double kQd2dW0Max = 1.0;
constexpr double kQd2dB = 0.6;
constexpr double kQd2dBMax = 1.2;
constexpr double kQd2dDisplace = 4.0;
constexpr double kQd2dSeedSigma = 3.0;  // relax seed exp(-r^2 / (4 sigma^2))
constexpr double kQd2dConvTol = 1e-8;
constexpr int kQd2dTrailCap = 900;
constexpr double kQd2dSurfH = 6.0;
constexpr int kQd2dMeshStride = 1;
// Crop the surface mesh to the |psi|^2 >= eps*peak box: the dot fills only a
// few bohr of the +-20 box, so this cuts the 512^2 triangle count ~20x+.
constexpr double kQd2dSurfEps = 1e-4;
constexpr double kQd2dEScale = 0.5;
constexpr double kQd2dParaTop = 11.0;
constexpr int kQd2dParaRings = 14;
constexpr int kQd2dParaSegs = 48;

class Qdot2DDirector final : public Lattice2DDirectorBase, public QdotApi {
public:
    Qdot2DDirector()
        : Lattice2DDirectorBase(kQd2dBox, kQd2dN, kQd2dNz, kQd2dZHalf) {
        rebuild_prop();
        relax_ground();
    }

    QdotApi* qdot() override { return this; }

    // ---- QdotApi ----
    void set_omega0(double w0) override {
        w0_ = std::clamp(w0, kQd2dW0Min, kQd2dW0Max);
        rebuild_prop();
        relax_ground();
    }
    double omega0() const override { return w0_; }
    void set_field(double b) override {
        b_ = std::clamp(b, 0.0, kQd2dBMax);
        prop_->set_uniform_field(b_);
        gpu_set_field(b_);
        relax_ground();
    }
    double field() const override { return b_; }
    void relax_ground() override {
        grabbing_ = false;
        note_.clear();
        ses::parallel_for(kQd2dN, [&](int j) {
            const double y = phys_grid_.y.coord(j);
            for (int i = 0; i < kQd2dN; ++i) {
                const double x = phys_grid_.x.coord(i);
                psi_(i, j, 0) =
                    std::exp(-((x - 1.0) * (x - 1.0) + y * y) /
                             (4.0 * kQd2dSeedSigma * kQd2dSeedSigma));
            }
        });
        ses::normalize(psi_);
        gpu_mark_dirty();
        relaxing_ = true;
        conv_streak_ = 0;
        relax_poll_steps_ = 0;
        last_e_ = 1e30;
        trail_.clear();
        mark_fired();
    }
    bool relaxing() const override { return relaxing_; }
    double energy_meas() const override { return prop_->energy(psi_); }
    double energy_pred() const override {
        return std::sqrt(w0_ * w0_ + 0.25 * b_ * b_);
    }
    void fire_displaced() override {
        grabbing_ = false;
        note_.clear();
        relaxing_ = false;
        const int di = static_cast<int>(kQd2dDisplace /
                                        phys_grid_.x.spacing() +
                                        0.5);
        ses::Field3D shifted{phys_grid_};
        for (int j = 0; j < kQd2dN; ++j) {
            for (int i = 0; i < kQd2dN; ++i) {
                const int src = i - di;
                shifted(i, j, 0) =
                    src >= 0 && src < kQd2dN ? psi_(src, j, 0) : 0.0;
            }
        }
        ses::normalize(shifted);
        psi_ = std::move(shifted);
        gpu_mark_dirty();
        trail_.clear();
        spec_dirty_ = true;
        mark_fired();
    }

    // Refuse at B != 0: lattice gauge is not the symmetric gauge the circular ladder needs.
    // CONTRACT: tests/ho2d_test.cpp
    bool ho_ladder(bool up) override {
        if (relaxing_) {
            return false;
        }
        if (b_ != 0.0) {
            note_ = "ladder needs B = 0 (gauge)";
            title_dirty_ = true;
            return false;
        }
        ses::Field3D next = ses::ho2d_ladder(
            psi_, w0_, up ? ses::Rung::Raise : ses::Rung::Lower);
        // Energy, not the norm: the relaxed ground leaves a ~1e-5 residual of
        // band-edge noise. A coherent packet (a|alpha> = alpha|alpha>) has no
        // quantum to remove either.
        if (ses::norm_sq(next) < 1e-6 ||
            (!up && prop_->energy(psi_) - prop_->energy(next) < 0.05 * w0_)) {
            note_ = "no quantum to remove: refused";
            title_dirty_ = true;
            return false;
        }
        ses::normalize(next);
        psi_ = std::move(next);
        gpu_mark_dirty();
        note_.clear();
        trail_.clear();
        staging_dirty_ = true;
        display_changed_ = true;
        title_dirty_ = true;
        spec_dirty_ = true;
        return true;
    }

    void random_packet() override {
        grabbing_ = false;
        note_.clear();
        relaxing_ = false;
        std::uniform_real_distribution<double> ang(0.0,
                                                   2.0 * std::numbers::pi);
        std::uniform_real_distribution<double> rad(2.0, 5.0);
        std::uniform_real_distribution<double> kick(0.0, 2.0 * w0_);
        const double th = ang(rng_);
        const double r0 = rad(rng_);
        const double x0 = r0 * std::cos(th);
        const double y0 = r0 * std::sin(th);
        const double kth = ang(rng_);
        const double kk = kick(rng_);
        const double kx = kk * std::cos(kth);
        const double ky = kk * std::sin(kth);
        const double om = energy_pred();
        ses::parallel_for(kQd2dN, [&](int j) {
            const double yy = phys_grid_.y.coord(j);
            const double y = yy - y0;
            for (int i = 0; i < kQd2dN; ++i) {
                const double xx = phys_grid_.x.coord(i);
                const double x = xx - x0;
                const double ph = kx * xx + ky * yy;  // the drawn kick
                psi_(i, j, 0) = std::exp(-0.5 * om * (x * x + y * y)) *
                                std::polar(1.0, ph + rest_phase(xx, yy, x0, y0));
            }
        });
        ses::normalize(psi_);
        gpu_mark_dirty();
        note_.clear();
        trail_.clear();
        disp_peak_ = 0.0;
        spec_dirty_ = true;
        mark_fired();
    }

    // ---- interactive grab ----
    // Release keeps whatever update_grab last blended into psi_ (no recompute).
    void begin_grab(double x, double y) override {
        relaxing_ = false;
        relax_poll_steps_ = 0;
        pending_steps_ = 0;
        grab_x_ = std::clamp(x, -kQd2dBox, kQd2dBox);
        grab_y_ = std::clamp(y, -kQd2dBox, kQd2dBox);
        grab_base_ = psi_;
        // The gather target is fixed while held: built once here, not on
        // every mouse-motion event.
        const double om = energy_pred();
        ses::parallel_for(kQd2dN, [&](int j) {
            const double yy = phys_grid_.y.coord(j);
            const double dy = yy - grab_y_;
            for (int i = 0; i < kQd2dN; ++i) {
                const double xx = phys_grid_.x.coord(i);
                const double dx = xx - grab_x_;
                grab_gath_(i, j, 0) =
                    std::exp(-0.5 * om * (dx * dx + dy * dy)) *
                    std::polar(1.0, rest_phase(xx, yy, grab_x_, grab_y_));
            }
        });
        ses::normalize(grab_gath_);
        grabbing_ = true;
        note_ = "grabbed";
        title_dirty_ = true;
    }
    void update_grab(double strength) override {
        if (!grabbing_) {
            return;
        }
        const double s = std::clamp(strength, 0.0, 1.0);
        for (std::size_t c = 0; c < psi_.data().size(); ++c) {
            psi_.data()[c] =
                (1.0 - s) * grab_base_.data()[c] + s * grab_gath_.data()[c];
        }
        ses::normalize(psi_);
        staging_dirty_ = true;
        display_changed_ = true;
    }
    void end_grab() override {
        if (!grabbing_) {
            return;
        }
        grabbing_ = false;
        gpu_mark_dirty();  // grab blended into psi_ on the CPU; re-upload
        note_.clear();
        trail_.clear();
        title_dirty_ = true;
        spec_dirty_ = true;
    }
    bool grabbing() const override { return grabbing_; }

    // Fock-Darwin decomposition strip; lazy (unitary evolution preserves weights).
    // CONTRACT: tests/ho_spectrum_test.cpp
    int spectrum_count() override {
        ensure_spectrum();
        return static_cast<int>(spec_.size());
    }
    double spectrum_ev(int i) override {
        ensure_spectrum();
        return strip_entry(spec_, i).first * kHaToEv;
    }
    double spectrum_weight(int i) override {
        ensure_spectrum();
        return strip_entry(spec_, i).second;
    }

    void reset_simulation() override { relax_ground(); }

    void do_set_real_time() override {
        if (grabbing_) {
            end_grab();
        }
        if (relaxing_) {
            relaxing_ = false;
            relax_poll_steps_ = 0;
            spec_dirty_ = true;
            title_dirty_ = true;
        }
    }

    bool handle_key(char key) override {
        switch (key) {
        case '2':
            relax_ground();
            return true;
        case 'F':
            fire_displaced();
            return true;
        case '3':
            ho_ladder(true);
            return true;
        case '4':
            ho_ladder(false);
            return true;
        case 'S':
            random_packet();
            return true;
        default:
            return false;
        }
    }

    double sim_dt() const override { return kQd2dDt; }
    // 32 = 4x base (8): dt shrank 4x for 512^2, keeping the rosette's visual pace.
    int steps_per_tick() const override { return 32; }

    // ---- STM-style surface display ----
    bool cloud() const override { return false; }
    // Tilted so the height relief reads (face-on hides it).
    double default_camera_azimuth() const override { return 0.35; }
    double default_camera_elevation() const override { return 0.95; }
    double default_camera_distance() const override { return 75.0; }

protected:
    bool is_relaxing() const override { return relaxing_; }
    bool steps_frozen() const override { return grabbing_; }

    void rebuild_display() override {
        rebuild_surface(psi_, kQd2dSurfH, kQd2dMeshStride, kQd2dSurfEps);
    }

public:

    std::string title_text() override {
        std::string s = strf(
            "2D quantum dot (Fock-Darwin)  |  t = {:.1f} au  w0 = {:.2f}  "
            "B = {:.2f}  E = {:.3f} eV (hbar*Omega = {:.3f} eV)",
            sim_time_, w0_, b_, energy_meas() * kHaToEv,
            energy_pred() * kHaToEv);
        if (relaxing_) {
            s += "  [relaxing...]";
        }
        if (!note_.empty()) {
            s += "  [" + note_ + "]";
        }
        s += "  keys: 2 ground / F displace / 3 up / 4 down / S random / "
             "drag the surface to gather";
        return s;
    }

    int overlay_curve_count() const override { return 2; }
    OverlayCurve overlay_curve(int i) const override {
        if (i == 0) {
            return {para_.data(), static_cast<int>(para_.size() / 3),
                    1.0f, 0.30f, 0.25f, 0.28f, true};
        }
        return {trail_.data(), static_cast<int>(trail_.size() / 3),
                1.0f, 1.0f, 1.0f, 0.9f};
    }

protected:
    void do_steps(int n) override {
        if (grabbing_) {
            return;
        }
        if (relaxing_) {
            constexpr int kQd2dRelaxPollSteps = 4 * 32;
            int left = 4 * n;
            while (left > 0 && relaxing_) {
                const int need = kQd2dRelaxPollSteps - relax_poll_steps_;
                const int run = std::min(left, need);
                if (!(gpu_active() && gpu_relax(run))) {
                    prop_->relax(psi_, run);
                }
                left -= run;
                relax_poll_steps_ += run;
                if (relax_poll_steps_ >= kQd2dRelaxPollSteps) {
                    relax_poll_steps_ = 0;
                    const double e = prop_->energy(psi_);
                    if (std::abs(e - last_e_) <
                        kQd2dConvTol * std::max(1.0, e)) {
                        if (++conv_streak_ >= 3) {
                            relaxing_ = false;
                            title_dirty_ = true;
                            spec_dirty_ = true;
                        }
                    } else {
                        conv_streak_ = 0;
                    }
                    last_e_ = e;
                }
            }
            return;
        }
        int left = n;
        while (left > 0) {
            const int chunk = std::min(left, 8);
            if (!(gpu_active() && gpu_step(chunk))) {
                prop_->step(psi_, chunk);
            }
            sim_time_ += chunk * kQd2dDt;
            left -= chunk;
            push_trail();
        }
    }

private:
    // Phase that puts a packet centred at (x0, y0) AT REST in this lattice's
    // Landau gauge (A_x = +B y): (B/2)(x y + y0 x - x0 y). Its B y0 x part
    // cancels A_x at the centre; the (B/2)(x - x0)(y - y0) part is the
    // symmetric-gauge quadrupole that makes the Omega Gaussian the displaced
    // Fock-Darwin ground state (no breathing).
    double rest_phase(double x, double y, double x0, double y0) const {
        return 0.5 * b_ * (x * y + y0 * x - x0 * y);
    }

    void ensure_spectrum() {
        if (!spec_dirty_ || relaxing_ || grabbing_) {
            return;  // settle first: mid-relax/grab weights are noise
        }
        spec_dirty_ = false;
        spec_ = ses::fock_darwin_spectrum(psi_, w0_, b_,
                                          200.0 / kHaToEv);
    }

    void rebuild_prop() {
        v_.assign(static_cast<std::size_t>(phys_grid_.size()), 0.0);
        for (int j = 0; j < kQd2dN; ++j) {
            const double y = phys_grid_.y.coord(j);
            for (int i = 0; i < kQd2dN; ++i) {
                const double x = phys_grid_.x.coord(i);
                v_[static_cast<std::size_t>(phys_grid_.flat(i, j, 0))] =
                    0.5 * w0_ * w0_ * (x * x + y * y);
            }
        }
        prop_ = std::make_unique<ses::PeierlsLattice2D>(phys_grid_, v_,
                                                        kQd2dDt);
        prop_->set_uniform_field(b_);
        gpu_set_lattice(v_, kQd2dDt);
        gpu_set_field(b_);
        rebuild_paraboloid();
    }

    // Device came up after construction: push the current potential + field.
    void on_gpu_ready() override {
        gpu_set_lattice(v_, kQd2dDt);
        gpu_set_field(b_);
        gpu_mark_dirty();
    }

    // Triangle-strip rings; z uses the well's e-scale so stiffer w0 visibly narrows it.
    void rebuild_paraboloid() {
        para_.clear();
        const double pi = std::numbers::pi;
        const double r_top = std::min(
            0.95 * kQd2dBox,
            std::sqrt(2.0 * kQd2dParaTop / (kQd2dEScale * w0_ * w0_)));
        auto put = [&](double r, double th) {
            para_.push_back(static_cast<float>(r * std::cos(th)));
            para_.push_back(static_cast<float>(r * std::sin(th)));
            para_.push_back(static_cast<float>(
                kQd2dEScale * 0.5 * w0_ * w0_ * r * r));
        };
        for (int k = 0; k < kQd2dParaRings; ++k) {
            const double r0 = r_top * k / kQd2dParaRings;
            const double r1 = r_top * (k + 1) / kQd2dParaRings;
            strip_bridge(para_, static_cast<float>(r0), 0.0f,
                         static_cast<float>(kQd2dEScale * 0.5 * w0_ * w0_ *
                                            r0 * r0));
            for (int t = 0; t <= kQd2dParaSegs; ++t) {
                const double th = 2.0 * pi * t / kQd2dParaSegs;
                put(r0, th);
                put(r1, th);
            }
        }
    }

    void push_trail() {
        double mx = 0.0;
        double my = 0.0;
        double den = 0.0;
        for (int j = 0; j < kQd2dN; ++j) {
            for (int i = 0; i < kQd2dN; ++i) {
                const double w = std::norm(psi_(i, j, 0));
                mx += phys_grid_.x.coord(i) * w;
                my += phys_grid_.y.coord(j) * w;
                den += w;
            }
        }
        trail_.push_back(static_cast<float>(mx / den));
        trail_.push_back(static_cast<float>(my / den));
        trail_.push_back(0.0f);
        if (trail_.size() > 3 * kQd2dTrailCap) {
            trail_.erase(trail_.begin(), trail_.begin() + 3);
        }
    }

    std::unique_ptr<ses::PeierlsLattice2D> prop_;
    std::vector<double> v_;  // on-site potential, mirrored to prop_ and the GPU
    std::vector<float> trail_;
    double w0_ = kQd2dW0;
    double b_ = kQd2dB;
    double last_e_ = 1e30;
    int conv_streak_ = 0;
    int relax_poll_steps_ = 0;
    bool relaxing_ = false;
    std::string note_;
    std::mt19937 rng_{20260720u};
    std::vector<float> para_;
    std::vector<std::pair<double, double>> spec_;
    bool spec_dirty_ = true;
    bool grabbing_ = false;
    double grab_x_ = 0.0;
    double grab_y_ = 0.0;
    ses::Field3D grab_base_{phys_grid_};
    ses::Field3D grab_gath_{phys_grid_};  // gather target, built in begin_grab
};

}  // namespace ses_shell
