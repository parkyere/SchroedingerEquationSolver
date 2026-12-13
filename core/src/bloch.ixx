module;
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
export module ses.bloch;
export import ses.field;
export import ses.grid;
import ses.fft;
import ses.radial;
import ses.spectral;


// 1D periodic lattice V(x) = V0 sin^2(kL x). sin^2 (not Kronig-Penney kinks) keeps
// the FFT plane-wave basis spectral (optical-lattice / Mathieu). Central equation:
// symmetric tridiagonal over {q + m G} (G = 2 kL): diag (q+mG)^2/2 + V0/2, off-diag
// -V0/4. Comoving gauge A(t) = -F t; -F x would break the periodic box.


export namespace ses {

inline std::vector<double> lattice_bands(double v0, double kl, double q,
                                         int n_bands) {
    if (n_bands <= 0) {
        return {};
    }
    const double g2 = 2.0 * kl;
    if (g2 > 0.0 && std::isfinite(q)) {
        q -= g2 * std::floor((q + kl) / g2);
    }
    const int m_max = std::max(8, n_bands + 6);
    const int n = 2 * m_max + 1;
    std::vector<double> d(static_cast<std::size_t>(n));
    std::vector<double> o(static_cast<std::size_t>(n - 1), -0.25 * v0);
    for (int m = -m_max; m <= m_max; ++m) {
        const double k = q + m * g2;
        d[static_cast<std::size_t>(m + m_max)] = 0.5 * k * k + 0.5 * v0;
    }
    const auto [lo, hi] = gershgorin_bracket(d, o);
    std::vector<double> bands;
    bands.reserve(static_cast<std::size_t>(n_bands));
    for (int band = 0; band < n_bands; ++band) {
        bands.push_back(bisect_kth_eigenvalue(
            lo, hi, band, 0.0,
            [&](double mid) { return sturm_count_below(d, o, mid); }));
    }
    return bands;
}

// Comoving-gauge tilt A(t) = -F t: kinetic phase rebuilt each step at midpoint A
// (exact for linear A), unlike the fixed table in SplitOperator1D. The wave
// trapped in the lattice drifts through canonical k by -G per Bloch period:
// regauge() keeps it off the FFT edge, so psi carries box-commensurate boosts.
class TiltedSplitOperator1D {
public:
    TiltedSplitOperator1D(const Grid1D& g, const std::vector<double>& potential,
                          double dt, double force)
        : dt_(dt),
          force_(force),
          k_(wavenumbers(g)),
          twiddles_(fft_twiddles(static_cast<std::size_t>(g.n))) {
        assert(static_cast<int>(potential.size()) == g.n);
        half_v_ = build_half_potential_table(potential, dt, unit_phase);
        kinetic_.resize(k_.size());
    }

    double dt() const noexcept { return dt_; }
    // quasimomentum drift F*t = -A(t)
    double drift() const noexcept { return force_ * t_; }
    void reset_time() noexcept {
        t_ = 0.0;
        boost_ = 0.0;
    }

    void step(Field1D& psi, int nsteps = 1) {
        assert(psi.data().size() == half_v_.size());
        for (int s = 0; s < nsteps; ++s) {
            apply_phase(half_v_, psi.data());
            fft(psi.data().data(), psi.data().size(), twiddles_.data());
            regauge(psi.data());
            const double a_mid = boost_ - force_ * (t_ + 0.5 * dt_);
            for (std::size_t j = 0; j < k_.size(); ++j) {
                const double km = k_[j] - a_mid;
                kinetic_[j] = unit_phase(-0.5 * km * km * dt_);
            }
            apply_phase(kinetic_, psi.data());
            ifft(psi.data().data(), psi.data().size(), twiddles_.data());
            apply_phase(half_v_, psi.data());
            t_ += dt_;
        }
    }

private:
    // Cyclic bin shift by k_max/4 (exact: x-space phase e^{i dk x}) once the
    // octant the drift runs into outweighs the one the shift folds over the
    // edge. At most one shift per dk of drift: a Zener tail that fills every
    // octant would otherwise set off a run of them.
    void regauge(std::vector<std::complex<double>>& phi) {
        if (force_ == 0.0) {
            return;
        }
        const std::size_t n = phi.size();
        const std::size_t octant = n / 8;
        const double dk = k_[octant];
        if (boost_ != 0.0 && std::abs(drift() - regauged_at_) < dk) {
            return;
        }
        const auto weight = [&](std::size_t from, std::size_t count) {
            double w = 0.0;
            for (std::size_t j = from; j < from + count; ++j) {
                w += std::norm(phi[j]);
            }
            return w;
        };
        const double lowest = weight(n / 2, octant);            // k -> -k_max
        const double highest = weight(n / 2 - octant, octant);  // k -> +k_max
        const bool up = force_ > 0.0;
        const double excess = up ? lowest - highest : highest - lowest;
        if (!(excess > 0.0) || !(excess > kEdgeWeight * weight(0, n))) {
            return;
        }
        const auto shift = static_cast<std::ptrdiff_t>(octant);
        std::rotate(phi.begin(), up ? phi.end() - shift : phi.begin() + shift,
                    phi.end());
        boost_ += up ? dk : -dk;
        regauged_at_ = drift();
    }

    static constexpr double kEdgeWeight = 1e-10;  // fraction of the norm

    double dt_;
    double force_;
    double t_ = 0.0;
    double boost_ = 0.0;  // canonical momentum added to psi by regauge()
    double regauged_at_ = 0.0;  // drift() of the last shift
    std::vector<double> k_;
    std::vector<std::complex<double>> half_v_;
    std::vector<std::complex<double>> kinetic_;
    std::vector<std::complex<double>> twiddles_;  // one table for every step
};

}  // namespace ses
