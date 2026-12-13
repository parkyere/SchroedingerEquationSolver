module;
#include <numbers>
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <string>
#include <utility>
#include <vector>
export module ses.scenario.bloch1d_director;
export import ses.scenario.line1d_director;
import ses.bloch;
import ses.wavepacket;


// V0 sin^2 lattice, SMOOTH so the FFT split-operator stays spectral
// (Kronig-Penney kinks Gibbs-ring). Tilt via comoving gauge A(t) = -F t.
// Bloch period T_B = G/F, G = 2 kL (reciprocal lattice vector).


export namespace ses_shell {

constexpr double kBl1dKl = 1.0;               // kL; lattice period a = pi/kL
constexpr int kBl1dPeriods = 26;              // integer -> FFT-commensurate box
constexpr int kBl1dPoints = 4096;
constexpr double kBl1dDt = 0.01;
constexpr double kBl1dV0 = 1.5;
constexpr double kBl1dV0Min = 0.0;
constexpr double kBl1dV0Max = 4.0;
constexpr double kBl1dFMax = 0.15;
constexpr double kBl1dF = 0.05;
constexpr double kBl1dSigma = 6.0;
constexpr double kBl1dRScale = 150.0;
constexpr double kBl1dEScale = 8.0;           // V display: Ha -> Bohr
constexpr int kBl1dBands = 3;
constexpr int kBl1dQSamples = 65;
// band inset frame: x = xmin + kBl1dInsetX0 .. + kBl1dInsetW (see band_x).
constexpr double kBl1dInsetX0 = 3.0;
constexpr double kBl1dInsetW = 24.0;
constexpr double kBl1dRingFull = 0.1;         // |<e^{i k1 x}>| of a filled ring

// <x> of a packet on the ring, from z = <e^{i 2 pi x / box}>: continued to the
// image nearest the last one, held for good once arg z stops locating it.
struct RingMean {
    double x = 0.0;
    bool held = false;

    void follow(std::complex<double> z, double box) {
        held = held || std::abs(z) < kBl1dRingFull;
        if (!held) {
            x += std::remainder(
                std::arg(z) * box / (2.0 * std::numbers::pi) - x, box);
        }
    }
};

class Bloch1DDirector final : public Line1DDirector, public BlochApi {
public:
    Bloch1DDirector()
        : Line1DDirector(box_grid(), lattice_potential(box_grid(), kBl1dV0),
                         kBl1dDt, kBl1dRScale, kBl1dEScale, kNoYClamp) {
        rebuild_prop();
        rebuild_band_inset();
        fire();
    }

    BlochApi* bloch() override { return this; }

    // ---- BlochApi ----
    void set_depth(double v0) override {
        v0_ = std::clamp(v0, kBl1dV0Min, kBl1dV0Max);
        set_potential(lattice_potential(grid1d_, v0_));  // red curve too
        rebuild_prop();
        rebuild_band_inset();
        fire();
    }
    double depth() const override { return v0_; }
    void set_force(double f) override {
        force_ = std::clamp(f, 0.0, kBl1dFMax);
        rebuild_prop();
        fire();
    }
    double force() const override { return force_; }
    void refire() override { fire(); }
    double bloch_period() const override {
        return force_ > 0.0 ? 2.0 * kBl1dKl / force_ : 0.0;
    }
    // q folded to first BZ [-kL, kL).
    double quasimomentum() const override {
        const double g2 = 2.0 * kBl1dKl;
        double q = tilted_ ? tilted_->drift() : 0.0;
        q -= g2 * std::floor(q / g2 + 0.5);
        return q;
    }
    double mean_x() const override { return mean_.x; }
    double excursion() const override { return excursion_; }

    bool handle_key(char key) override {
        switch (key) {
            case '2': fire(); return true;
            default: return false;
        }
    }

    double default_camera_azimuth() const override { return 0.25; }
    double default_camera_elevation() const override { return 0.22; }
    double default_camera_distance() const override { return 55.0; }

    // 4 base + band inset + q marker.
    int overlay_curve_count() const override { return 6; }
    OverlayCurve overlay_curve(int i) const override {
        switch (i) {
            case 4:  // band inset
                return {band_curve_.data(),
                        static_cast<int>(band_curve_.size() / 3),
                        1.0f, 0.70f, 0.20f, 0.9f};
            case 5:  // q marker on band 0
                return {q_marker_.data(),
                        static_cast<int>(q_marker_.size() / 3),
                        0.35f, 0.85f, 1.0f, 1.0f};
            default:
                return Line1DDirector::overlay_curve(i);
        }
    }

protected:
    const char* scene_name() const override {
        return "1D crystal lattice (Bloch)";
    }

    std::string title_suffix() override {
        std::string s = strf(
            "  V0 = {:.2f} eV (E_R = {:.2f} eV)  F = {:.3f}  q = {:+.2f} kL  <x> = {:+.1f} "
            "(max |dx| {:.1f})",
            v0_ * kHaToEv, 0.5 * kBl1dKl * kBl1dKl * kHaToEv, force_,
            quasimomentum() / kBl1dKl, mean_.x, excursion_);
        if (mean_.held) {
            s += "  <x> held: packet fills the ring";
        }
        if (force_ > 0.0) {
            s += strf("  T_Bloch = {:.0f} au", bloch_period());
        }
        s += "  keys: 2 refire";
        return s;
    }

    // tilted propagator replaces the base split-operator.
    void step_batch(int n) override {
        tilted_->step(psi_, n);
        measure();
        rebuild_q_marker();
    }

    void after_reset() override { fire(); }

private:
    static ses::Grid1D box_grid() {
        const double half =
            0.5 * kBl1dPeriods * std::numbers::pi / kBl1dKl;
        return ses::Grid1D{-half, half, kBl1dPoints};
    }

    static std::vector<double> lattice_potential(const ses::Grid1D& g,
                                                 double v0) {
        std::vector<double> v(static_cast<std::size_t>(g.n));
        for (int i = 0; i < g.n; ++i) {
            const double s = std::sin(kBl1dKl * g.coord(i));
            v[static_cast<std::size_t>(i)] = v0 * s * s;
        }
        return v;
    }

    void rebuild_prop() {
        tilted_ = std::make_unique<ses::TiltedSplitOperator1D>(
            grid1d_, lattice_potential(grid1d_, v0_), kBl1dDt, force_);
    }

    void fire() {
        tilted_->reset_time();
        sim_time_ = 0.0;
        pending_steps_ = 0;
        excursion_ = 0.0;
        mean_ = {};
        // broad packet at a well minimum -> ground band, q~0.
        set_state(ses::gaussian_wavepacket(grid1d_, 0.0, kBl1dSigma, 0.0));
        measure();
        x0_ = mean_.x;
        rebuild_q_marker();
        note_dirty();
    }

    void measure() {
        const double box = grid1d_.xmax - grid1d_.xmin;
        const double k1 = 2.0 * std::numbers::pi / box;
        std::complex<double> z{};
        for (int i = 0; i < grid1d_.n; ++i) {
            z += std::polar(std::norm(psi_[i]), k1 * grid1d_.coord(i));
        }
        mean_.follow(z * grid1d_.spacing(), box);
        excursion_ = std::max(excursion_, std::abs(mean_.x - x0_));
    }

    // Inset x for q in [-kL, kL]; the ONE band-frame mapping.
    double band_x(double q) const {
        return grid1d_.xmin + kBl1dInsetX0 +
               kBl1dInsetW * (q + kBl1dKl) / (2.0 * kBl1dKl);
    }

    // Band inset E_n(q); serpentine chaining so zone-edge connectors trace gaps.
    void rebuild_band_inset() {
        band_curve_.clear();
        const std::vector<double> e_ref =
            ses::lattice_bands(v0_, kBl1dKl, 0.0, kBl1dBands + 1);
        const double e_top = e_ref[static_cast<std::size_t>(kBl1dBands)];
        y_scale_ = 13.0 / std::max(e_top, 1e-6);
        y_off_ = 12.0;
        std::vector<std::vector<double>> samples(
            static_cast<std::size_t>(kBl1dQSamples));
        for (int idx = 0; idx < kBl1dQSamples; ++idx) {
            const double q =
                -kBl1dKl + 2.0 * kBl1dKl * idx / (kBl1dQSamples - 1);
            samples[static_cast<std::size_t>(idx)] =
                ses::lattice_bands(v0_, kBl1dKl, q, kBl1dBands);
        }
        for (int band = 0; band < kBl1dBands; ++band) {
            for (int s = 0; s < kBl1dQSamples; ++s) {
                const int idx =
                    band % 2 == 0 ? s : kBl1dQSamples - 1 - s;
                const double q =
                    -kBl1dKl +
                    2.0 * kBl1dKl * idx / (kBl1dQSamples - 1);
                const std::vector<double>& e =
                    samples[static_cast<std::size_t>(idx)];
                band_curve_.push_back(static_cast<float>(band_x(q)));
                band_curve_.push_back(static_cast<float>(
                    y_off_ + y_scale_ * e[static_cast<std::size_t>(band)]));
                band_curve_.push_back(0.0f);
            }
        }
        rebuild_q_marker();
    }

    void rebuild_q_marker() {
        const double q = quasimomentum();
        const std::vector<double> e =
            ses::lattice_bands(v0_, kBl1dKl, q, 1);
        const float mx = static_cast<float>(band_x(q));
        const float my =
            static_cast<float>(y_off_ + y_scale_ * e[0]);
        q_marker_ = {mx, my - 1.0f, 0.0f, mx, my + 1.0f, 0.0f};
    }

    void note_dirty() {
        display_changed_ = true;
        title_dirty_ = true;
    }

    std::unique_ptr<ses::TiltedSplitOperator1D> tilted_;
    std::vector<float> band_curve_;
    std::vector<float> q_marker_;
    double v0_ = kBl1dV0;
    double force_ = kBl1dF;
    RingMean mean_;
    double x0_ = 0.0;
    double excursion_ = 0.0;
    double y_scale_ = 1.0;
    double y_off_ = 12.0;
};

}  // namespace ses_shell
