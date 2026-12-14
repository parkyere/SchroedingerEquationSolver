// Shared test scaffolding. Plain header: include AFTER the ses module imports
// (the gated helpers name ses:: types those modules export). Carries NO std
// includes -- textual std headers after an import miscompile on MSVC, so the
// consumer TU must include <algorithm> <cmath> <complex> <cstddef> <vector>
// BEFORE its imports (the repo's include-before-import rule).
// Opt-in sections, chosen by defining before inclusion:
//   SES_TEST_UTIL_HARMONIC  cube, at, harmonic_state (needs ses.grid + ses.field)
//   SES_TEST_UTIL_RADIAL    bare -1/r radial recipe (needs ses.radial)
//   SES_TEST_UTIL_SIMULATION  harmonic_sim_config (ses.simulation + ses.potential)
//   SES_TEST_UTIL_TABLES    table_grids (needs ses.grid)
//   SES_TEST_UTIL_VARIANCE  energy_variance3 (ses.fft + ses.spectral + ses.observables)
#ifndef SES_TESTS_TEST_UTIL_H
#define SES_TESTS_TEST_UTIL_H

namespace ses_test {

// Largest |a_i - b_i| over the raw complex samples (spinexact max_amp_diff
// pattern).
template <class FieldLike>
double max_abs_diff(const FieldLike& a, const FieldLike& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.data().size(); ++i) {
        m = std::max(m, std::abs(a.data()[i] - b.data()[i]));
    }
    return m;
}

// |<a|b>|^2.
template <class FieldLike>
double overlap_sq(const FieldLike& a, const FieldLike& b) {
    return std::norm(inner_product(a, b));
}

#ifdef SES_TEST_UTIL_HARMONIC

inline ses::Grid3D cube(double lo, double hi, int n) {
    return ses::Grid3D{ses::Grid1D{lo, hi, n}, ses::Grid1D{lo, hi, n},
                       ses::Grid1D{lo, hi, n}};
}

// v at cell (i, j, k).
inline double at(const std::vector<double>& v, const ses::Grid3D& g, int i, int j,
                 int k) {
    return v[static_cast<std::size_t>(g.flat(i, j, k))];
}

// Ground state, or one quantum along an axis.
enum class HoState { Ground, X, Y, Z };

// Lowest 3D harmonic-oscillator eigenstates; normalize absorbs the analytic
// prefactors.
inline ses::Field3D harmonic_state(const ses::Grid3D& g, double w0, HoState state) {
    const auto hermite = [state](double x, double y, double z) {
        switch (state) {
            case HoState::X: return x;
            case HoState::Y: return y;
            case HoState::Z: return z;
            case HoState::Ground: break;
        }
        return 1.0;
    };
    ses::Field3D f{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const double x = g.x.coord(i);
                const double y = g.y.coord(j);
                const double z = g.z.coord(k);
                const double env =
                    std::exp(-0.5 * w0 * (x * x + y * y + z * z));
                f(i, j, k) = std::complex<double>{hermite(x, y, z) * env, 0.0};
            }
        }
    }
    ses::normalize(f);
    return f;
}

#endif  // SES_TEST_UTIL_HARMONIC

#ifdef SES_TEST_UTIL_RADIAL

// Copies of ses_shell::kTrapOmega / kTrapBox / kTrapRadialSamples: a core-only
// test binary cannot import the director module (harmonic_director_test.cpp
// asserts they agree).
inline constexpr double kTrapOmega = 0.25;
inline constexpr double kRadialBoxRMax = 20.0;
inline constexpr int kRadialBoxSamples = 3999;

// Bare -1/r hydrogen radial problem, the app's collapse-target construction.
struct BareHydrogenRadial {
    ses::RadialGrid rg;
    std::vector<double> vr;  // -1/r sampled on rg (r = (i+1) h > 0)
};

inline BareHydrogenRadial bare_hydrogen_radial(
    double rmax = kRadialBoxRMax, int n = kRadialBoxSamples) {
    BareHydrogenRadial b{ses::RadialGrid{rmax, n},
                         std::vector<double>(static_cast<std::size_t>(n))};
    for (int i = 0; i < b.rg.n; ++i) {
        b.vr[static_cast<std::size_t>(i)] = -1.0 / b.rg.r(i);
    }
    return b;
}

#endif  // SES_TEST_UTIL_RADIAL

#ifdef SES_TEST_UTIL_SIMULATION

inline constexpr double kHarmonicSimDt = 0.02;

// Unit-width packet in the omega = 1 well.
inline ses::WavepacketSimulation::Config harmonic_sim_config(ses::Vec3d r0,
                                                             ses::Vec3d k0) {
    const ses::Grid1D axis{-8.0, 8.0, 16};
    const ses::Grid3D g{axis, axis, axis};
    return ses::WavepacketSimulation::Config{
        .grid = g,
        .potential = ses::harmonic_potential(g, 1.0, ses::Vec3d{}),
        .r0 = r0,
        .sigma = {1.0, 1.0, 1.0},
        .k0 = k0,
        .dt = kHarmonicSimDt,
    };
}

#endif  // SES_TEST_UTIL_SIMULATION

#ifdef SES_TEST_UTIL_TABLES

// Cube, then n and spacing distinct per axis (an axis or stride mix-up changes
// the table), then planar.
inline std::vector<ses::Grid3D> table_grids() {
    const ses::Grid1D unit{0.0, 4.0, 4};
    const ses::Grid1D x{0.0, 8.0, 8};
    const ses::Grid1D y{0.0, 6.0, 4};
    return {ses::Grid3D{unit, unit, unit},
            ses::Grid3D{x, y, ses::Grid1D{0.0, 5.0, 2}},
            ses::Grid3D{x, y, ses::Grid1D{0.0, 5.0, 1}}};
}

#endif  // SES_TEST_UTIL_TABLES

#ifdef SES_TEST_UTIL_VARIANCE

// Var(H) = <H^2> - <H>^2, scale-free; H = the spectral p^2/2 + v the split step
// exponentiates.
inline double energy_variance3(const ses::Field3D& psi, const std::vector<double>& v) {
    ses::Field3D h_psi = psi;
    ses::fft(h_psi);
    const ses::Grid3D& g = psi.grid();
    const std::vector<double> kx = ses::wavenumbers(g.x);
    const std::vector<double> ky = ses::wavenumbers(g.y);
    const std::vector<double> kz = ses::wavenumbers(g.z);
    ses::for_each_cell(g, [&](int i, int j, int k) {
        h_psi(i, j, k) *= 0.5 * (kx[i] * kx[i] + ky[j] * ky[j] + kz[k] * kz[k]);
    });
    ses::ifft(h_psi);
    for (std::size_t i = 0; i < h_psi.data().size(); ++i) {
        h_psi.data()[i] += v[i] * psi.data()[i];
    }
    const double e = ses::mean_energy(psi, v);
    return ses::norm_sq(h_psi) / ses::norm_sq(psi) - e * e;
}

#endif  // SES_TEST_UTIL_VARIANCE

}  // namespace ses_test

#endif  // SES_TESTS_TEST_UTIL_H
