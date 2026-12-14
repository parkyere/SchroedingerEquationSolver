module;
#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>
export module ses.scenario.harmonic1d_director;
export import ses.scenario.line1d_director;
import ses.ladder;
import ses.mcwf1d;
import ses.wavepacket;


export namespace ses_shell {

constexpr double kHo1dOmega = 0.25;
constexpr double kHo1dOmegaMin = 0.05;
// Nyquist would only bind near w ~ k_max/x_max ~ 10, past this stop.
constexpr double kHo1dOmegaMax = 4.0;
// Turning points x_n = sqrt((2n+1)/w) fit the box, p_n = sqrt((2n+1) w)
// << k_max = pi/h.
constexpr double kHo1dBox = 100.0;    // Bohr half-extent
constexpr int kHo1dPoints = 65536;
constexpr double kHo1dDt = 0.04;
constexpr double kHo1dRScale = 18.0;  // radius ~ |psi|^2
constexpr double kHo1dEScale = 0.8;   // V display: Ha -> Bohr height
// no clamp; a clamped parabola would read as a finite well.
constexpr double kHo1dYClamp = kNoYClamp;
// eigenstate iff Var(H) < this; grid eigenstates ~1e-13, superpositions
// far above.
constexpr double kHo1dVarEigenTol = 1e-8;
constexpr int kHo1dRandomTop = 5;
// cat lobe offset x0 (coherent alpha = x0 sqrt(w/2)); photon-loss rate.
constexpr double kHo1dCatX0 = 8.0;
constexpr double kHo1dKappa = 0.05;
// ladder_fock gate: in-band residual acceptance.
constexpr double kHo1dFockResidualTol = 1e-2;
constexpr double kHo1dFockResidualNote = 1e-6;  // dropped weight worth naming

class Harmonic1DDirector final : public Line1DDirector, public Ladder1dApi {
public:
    Harmonic1DDirector()
        : Line1DDirector(scene_grid(),
                         ses::harmonic_potential(scene_grid(), kHo1dOmega),
                         kHo1dDt, kHo1dRScale, kHo1dEScale, kHo1dYClamp),
          rng_(20260718u) {
        remeasure_caps();
        set_state(ground());
    }

    Ladder1dApi* ladder1d() override { return this; }

    // ---- Ladder1dApi ----
    int level() const override { return level_; }
    double level_energy() const override {
        return ses::mean_energy(psi_, potential_);
    }
    // two rung algorithms, two ceilings: grid (eigenstate) vs Fock (superposition).
    int max_level() const override {
        return level_ >= 0 ? cap_level_ : fock_top();
    }
    double omega() const override { return omega_; }

    bool ladder(Rung r) override {
        const bool up = r == Rung::Up;
        const bool eigen = level_ >= 0;
        if (up) {
            const int cap = eigen ? cap_level_ : fock_top();
            const double mean_n =
                ses::mean_energy(psi_, potential_) / omega_ - 0.5;
            if (mean_n >= static_cast<double>(cap)) {
                note_ = strf("n = {} cap ({})", cap,
                             eigen ? "grid band" : "fock band");
                title_dirty_ = true;
                return false;
            }
        }
        const ses::Rung rung = up ? ses::Rung::Raise : ses::Rung::Lower;
        const double vanish = vanish_tol();
        double norm2 = 0.0;
        double dropped = 0.0;
        if (eigen) {
            norm2 = ses::ladder_rung_stable(psi_, omega_, level_, rung);
        } else {
            ses::Field1D trial = psi_;
            const ses::LadderBand band =
                ses::ladder_fock(trial, omega_, rung,
                                 up ? fock_top() : cap_level_, vanish,
                                 kHo1dFockResidualTol);
            // No raw-operator fallback: its d/dx gains k_max/sqrt(2w) ~ 3e3 on
            // round-off per rung and the box edge breaks [a, adag] = 1.
            if (band.residual >= kHo1dFockResidualTol) {
                note_ = strf("{:.0e} of psi is outside the Fock band: refused",
                             band.residual);
                title_dirty_ = true;
                return false;
            }
            norm2 = band.norm2;
            dropped = band.residual;
            if (norm2 >= vanish) {
                psi_ = std::move(trial);
            }
        }
        if (norm2 < vanish) {
            note_ = "a|0> = 0: refused";
            title_dirty_ = true;
            return false;
        }
        note_ = dropped < kHo1dFockResidualNote
                    ? std::string{}
                    : strf("{:.0e} outside the Fock band dropped", dropped);
        classify();
        mark_display_dirty();
        title_dirty_ = true;
        return true;
    }

    void set_omega(double w) override {
        if (!std::isfinite(w)) {
            return;
        }
        const double before = omega_;
        omega_ = std::clamp(w, kHo1dOmegaMin, kHo1dOmegaMax);
        // Sudden quench: well swapped under the LIVE (kept) psi.
        set_potential(ses::harmonic_potential(grid1d_, omega_));
        set_reset_target(ground());
        remeasure_caps();
        note_ = "quench: psi kept";
        // Only a softer well lowers the lip V(xmax) under psi.
        const double past = omega_ < before ? weight_past_box() : 0.0;
        if (past > kHo1dFockResidualNote) {
            note_ += strf(", {:.0e} of it past the box", past);
        }
        classify();
    }

    void random_superposition() override {
        // Hermite-oracle basis: clean at any k_max, unlike the raw raise chain.
        ses::Field1D acc{grid1d_};
        std::normal_distribution<double> gauss;
        const int top = std::min(kHo1dRandomTop, fock_top());
        for (int n = 0; n <= top; ++n) {
            const ses::Field1D basis = ses::ho_eigenstate(grid1d_, omega_, n);
            axpy(acc, {gauss(rng_), gauss(rng_)}, basis);
        }
        ses::normalize(acc);
        replace_state(std::move(acc));
        note_.clear();
        classify();
    }

    // ---- cat + photon-loss MCWF ----
    // CONTRACT: tests/mcwf1d_test.cpp (parity flip, kappa bleed) +
    // --selftest-cat (scene energy decay + jump count).
    void cat() override {
        const double sig = 1.0 / std::sqrt(2.0 * omega_);
        ses::Field1D a =
            ses::gaussian_wavepacket(grid1d_, kHo1dCatX0, sig, 0.0);
        const ses::Field1D b =
            ses::gaussian_wavepacket(grid1d_, -kHo1dCatX0, sig, 0.0);
        axpy(a, 1.0, b);
        ses::normalize(a);
        replace_state(std::move(a));
        jumps_ = 0;
        note_ = "cat |a> + |-a>";
        classify();
    }
    void toggle_loss() override {
        kappa_ = kappa_ > 0.0 ? 0.0 : kHo1dKappa;
        note_ = kappa_ > 0.0 ? "photon loss ON" : "photon loss off";
        title_dirty_ = true;
    }
    bool loss_on() const override { return kappa_ > 0.0; }
    long long jump_count() const override { return jumps_; }

    // Lazy spectrum strip (0..200 eV): recomputed only on state mutation,
    // never by unitary evolution. CONTRACT: tests/harmonic1d_director_test.cpp
    // (strip tracks damping between jumps); line shapes: tests/ho_spectrum_test.cpp.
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

    bool handle_key(char key) override {
        switch (key) {
            case 'C': cat(); return true;
            case 'X': toggle_loss(); return true;
            case 'U': ladder(Rung::Up); return true;
            case 'D': ladder(Rung::Down); return true;
            case 'S': random_superposition(); return true;
            case '2': reset_simulation(); return true;
            default: return false;
        }
    }

    double default_camera_azimuth() const override { return 0.35; }
    double default_camera_elevation() const override { return 0.28; }
    double default_camera_distance() const override { return 55.0; }

protected:
    const char* scene_name() const override { return "1D harmonic oscillator"; }

    std::string title_suffix() override {
        const double e = ses::mean_energy(psi_, potential_);
        std::string s;
        if (level_ >= 0) {
            s = strf("  w = {:.2f}  n = {} (cap {})  <H> = {:.3f} eV "
                     "((n+1/2)hw = {:.3f} eV)",
                     omega_, level_, cap_level_, e * kHaToEv,
                     (level_ + 0.5) * omega_ * kHaToEv);
        } else {
            s = strf("  w = {:.2f}  superposition  <N> = {:.2f}  <H> = {:.3f} eV  "
                     "Var(H) = {:.1e}",
                     omega_, e / omega_ - 0.5, e * kHaToEv,
                     ses::energy_variance(psi_, potential_));
        }
        if (kappa_ > 0.0) {
            s += strf("  kappa = {:.2f}  photons lost {}", kappa_, jumps_);
        }
        if (!note_.empty()) {
            s += "  [" + note_ + "]";
        }
        s += "  keys: U up / D down / S random / C cat / X loss / 2 ground";
        return s;
    }

    // kappa > 0: interleave the MCWF photon-loss step with the unitary stride.
    void step_batch(int n) override {
        if (kappa_ <= 0.0) {
            Line1DDirector::step_batch(n);
            return;
        }
        ensure_damp();
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        bool flipped = false;
        for (int s = 0; s < n; ++s) {
            prop_->step(psi_);
            if (ses::photon_loss_step(psi_, uni(rng_), *damp_)) {
                ++jumps_;
                flipped = true;
            }
        }
        if (flipped) {
            note_ = strf("photon #{}: parity flip", jumps_);
        }
        // no-jump damping mutates psi every step: level/spectrum must track.
        classify();
    }

    void after_reset() override {
        jumps_ = 0;
        note_.clear();
        classify();
    }

private:
    static ses::Grid1D scene_grid() {
        return ses::Grid1D{-kHo1dBox, kHo1dBox, kHo1dPoints};
    }

    ses::Field1D ground() const {
        return ses::gaussian_wavepacket(grid1d_, 0.0,
                                        1.0 / std::sqrt(2.0 * omega_), 0.0);
    }

    void ensure_spectrum() {
        if (!spec_dirty_) {
            return;
        }
        spec_dirty_ = false;
        spec_ =
            ses::ho1d_spectrum(psi_, omega_, kStateSpectrumMaxEv / kHaToEv);
    }

    // no-jump damping ITP depends on omega & kappa; rebuild on change
    // (quench-safe: potential_ always matches omega_).
    void ensure_damp() {
        if (damp_ && damp_->omega() == omega_ && damp_->kappa() == kappa_) {
            return;
        }
        damp_ = std::make_unique<ses::PhotonLossDamper>(
            grid1d_, potential_, omega_, kappa_, dt_);
    }

    // Var(H) < tol names the Fock level n, else superposition (-1). Every
    // mutation routes here, so it also invalidates the spectrum cache.
    void classify() {
        spec_dirty_ = true;
        if (ses::energy_variance(psi_, potential_) < kHo1dVarEigenTol) {
            const double e = ses::mean_energy(psi_, potential_);
            level_ = static_cast<int>(std::lround(e / omega_ - 0.5));
        } else {
            level_ = -1;
        }
    }

    // ho_level_cap sweep is expensive; memoize the cap per distinct omega.
    void remeasure_caps() {
        for (const auto& [w, cap] : cap_memo_) {
            if (w == omega_) {
                cap_level_ = cap;
                return;
            }
        }
        cap_level_ = ses::ho_level_cap(grid1d_, omega_, kHo1dVarEigenTol);
        cap_memo_.emplace_back(omega_, cap_level_);
    }
    // The Strang step squeezes a kept |0>: ||a psi||^2 up to (w^2 dt^2 / 8)^2.
    double vanish_tol() const {
        const double r = omega_ * omega_ * dt_ * dt_ / 8.0;
        return std::max(ses::kLadderVanishEps, 2.0 * r * r);
    }
    // Weight above the last level the box holds: it wraps through the seam.
    double weight_past_box() const {
        ses::Field1D probe = psi_;
        return ses::ladder_fock(probe, omega_, ses::Rung::Lower, cap_level_,
                                ses::kLadderVanishEps, 0.0)
            .residual;
    }
    // Fock band top (cap - 1) so an up-rung to fock_top()+1 stays in band.
    int fock_top() const { return cap_level_ - 1; }

    double omega_ = kHo1dOmega;
    std::vector<std::pair<double, int>> cap_memo_;
    int cap_level_ = 0;  // grid representability ceiling
    int level_ = 0;
    std::string note_;
    std::mt19937 rng_;
    std::vector<std::pair<double, double>> spec_;
    bool spec_dirty_ = true;
    double kappa_ = 0.0;
    std::unique_ptr<ses::PhotonLossDamper> damp_;
    long long jumps_ = 0;
};

}  // namespace ses_shell
