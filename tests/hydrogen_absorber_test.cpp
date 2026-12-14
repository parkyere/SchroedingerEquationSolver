// The hydrogen scene's absorber against the packets that reach its walls.

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

import ses.field;
import ses.grid;
import ses.potential;
import ses.propagator;
import ses.scenario.hydrogen_director;
import ses.wavepacket;

namespace {

// Packets the hydrogen scene sends at its walls: slow tails and ionized
// electrons (k < 1) up to the ones E = 0.1 accelerates over 80 bohr (k = 4).
// The scene's CAP leaves no more than the sin^2 ramp (give or take 3e-4) of
// its width, which turns the slow ones back (34% at k = 0.5).
TEST(HydrogenAbsorber, LeavesNoMoreThanTheSin2RampOfEveryScenePacket) {
    const ses::Grid1D g{-ses_shell::kHydrogenBox, ses_shell::kHydrogenBox,
                        ses_shell::kHydrogenPoints};
    constexpr double kDt = ses_shell::kHydrogenDt;
    const ses::SplitOperator1D prop{
        g, std::vector<double>(static_cast<std::size_t>(g.n), 0.0), kDt};
    const auto residue = [&](const std::vector<double>& mask, double k0) {
        ses::Field1D psi = ses::gaussian_wavepacket(g, 30.0, 5.0, k0);
        const int steps = static_cast<int>(std::lround(120.0 / (k0 * kDt)));
        for (int s = 0; s < steps; ++s) {
            prop.step(psi);
            for (int i = 0; i < g.n; ++i) {
                psi[i] *= mask[static_cast<std::size_t>(i)];
            }
        }
        return ses::norm_sq(psi);
    };
    const std::vector<double> ramp =
        ses::absorbing_mask(g, ses_shell::kAbsorbWidth);
    const std::vector<double> cap = ses::box_cap_mask(
        g, ses_shell::kAbsorbWidth, ses_shell::kAbsorbPeak, kDt);
    for (const double k0 : {0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0}) {
        EXPECT_LT(residue(cap, k0), residue(ramp, k0) + 2e-4) << "k0 " << k0;
    }
    EXPECT_LT(residue(cap, 0.5), 0.07);
}

}  // namespace
