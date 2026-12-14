// quantum-carpet ring revival, T_rev = L^2 / pi.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>

import ses.scenario.carpet1d_director;
import ses.field;
import ses.grid;
import ses.propagator;
import ses.wavepacket;

namespace {

double overlap2(const ses::Field1D& a, const ses::Field1D& b) {
    return std::norm(ses::inner_product(a, b));
}

ses::Grid1D ring() {
    return {-ses_shell::kCp1dHalf, ses_shell::kCp1dHalf, ses_shell::kCp1dN};
}

ses::Field1D launch(const ses::Grid1D& g) {
    return ses::gaussian_wavepacket(g, ses_shell::kCp1dX0,
                                    ses_shell::kCp1dSigma, ses_shell::kCp1dK0);
}

TEST(Carpet1d, RingRevivesExactlyAtLSquaredOverPi) {
    const ses::Grid1D g = ring();
    const double t_rev =
        ses_shell::carpet_revival_time(2.0 * ses_shell::kCp1dHalf);
    EXPECT_NEAR(t_rev, 1600.0 / std::numbers::pi, 1e-9);
    const std::vector<double> zero(static_cast<std::size_t>(g.n), 0.0);
    const double dt = ses_shell::kCp1dDt;
    const ses::SplitOperator1D prop{g, zero, dt};
    const ses::Field1D psi0 = launch(g);
    ses::Field1D psi = psi0;
    const int n_mid = static_cast<int>(0.37 * t_rev / dt + 0.5);
    prop.step(psi, n_mid);
    EXPECT_LT(overlap2(psi, psi0), 0.5);
    const int n_rest =
        static_cast<int>(t_rev / dt + 0.5) - n_mid;
    prop.step(psi, n_rest);
    // V = 0: every kinetic phase at t_rev is 2 pi j^2, so only the step
    // rounding (0.004 au) is left -- 1 - F ~ 1e-6.
    EXPECT_GT(overlap2(psi, psi0), 0.9999);
}

TEST(Carpet1d, HalfRevivalIsTheHalfRingClone) {
    const ses::Grid1D g = ring();
    const double t_rev =
        ses_shell::carpet_revival_time(2.0 * ses_shell::kCp1dHalf);
    const std::vector<double> zero(static_cast<std::size_t>(g.n), 0.0);
    const double dt = ses_shell::kCp1dDt;
    const ses::SplitOperator1D prop{g, zero, dt};
    const ses::Field1D psi0 = launch(g);
    // half-Talbot image: psi0 shifted by L/2
    ses::Field1D clone{g};
    for (int i = 0; i < g.n; ++i) {
        const int j = (i + g.n / 2) % g.n;
        clone[i] = psi0[j];
    }
    ses::Field1D psi = psi0;
    prop.step(psi, static_cast<int>(0.5 * t_rev / dt + 0.5));
    EXPECT_GT(overlap2(psi, clone), 0.9999);  // 1 - F ~ 3e-7 (as above)
    EXPECT_LT(overlap2(psi, psi0), 0.05);
}

}  // namespace
