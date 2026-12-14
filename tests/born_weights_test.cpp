// Born weights of the hydrogen measurements: the outcome keys, and which part
// of the 1 - sum deficit is a continuum.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numeric>
#include <vector>

import ses.field;
import ses.grid;
import ses.harmonics;
import ses.imaginary_time;
import ses.measurement;
import ses.potential;
import ses.radial;
import ses.scenario.hydrogen_director;
import ses.scenario.manifold_spec;
import ses.vec;

#define SES_TEST_UTIL_RADIAL
#include "test_util.h"

namespace {

using ses_shell::born_weights;
using ses_shell::ManifoldAmplitudes;
using ses_shell::MeasuredBasis;

constexpr MeasuredBasis kEveryBasis[] = {
    MeasuredBasis::State, MeasuredBasis::NShell, MeasuredBasis::LTotal,
    MeasuredBasis::MZ};

double sum(const std::vector<double>& p) {
    return std::accumulate(p.begin(), p.end(), 0.0);
}

ManifoldAmplitudes only(int s, double population) {
    ManifoldAmplitudes a{};
    a[static_cast<std::size_t>(s)] = std::sqrt(population);
    return a;
}

// The grid's own s states are not the sampled radial ones (cusp). What that
// leaves out of the sum must not read as "outside the tracked manifold".
TEST(BornWeights, ACooledSStateHasNoContinuum) {
    const ses::Grid1D axis{-20.0, 20.0, 64};  // the scene's h = 0.625
    ASSERT_DOUBLE_EQ(
        axis.spacing(),
        2.0 * ses_shell::kHydrogenBox / ses_shell::kHydrogenPoints);
    const ses::Grid3D g{axis, axis, axis};
    const ses_test::BareHydrogenRadial bare = ses_test::bare_hydrogen_radial();
    const ses::RadialGrid& rg = bare.rg;
    const std::vector<double>& vr = bare.vr;
    const auto ns = [&](int nodes) {
        return ses::synthesize_orbital(
            g, rg,
            ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 0), nodes)
                .u,
            0, 0);
    };
    const ses::Field3D s_orbitals[] = {ns(0), ns(1)};
    const int slot[] = {ses_shell::kS1, ses_shell::kS2};
    const ses::ImaginaryTimePropagator3D cool{
        g, ses::regularized_coulomb_potential(g, 1.0, ses::Vec3d{}),
        ses::kFlushDtau};
    struct Case {
        int state;  // 0: 1s, 1: 2s
        int steps;
    };
    constexpr Case kCases[] = {
        {0, ses::kFlushStepsGround}, {0, 200}, {1, ses::kFlushSteps}};
    for (const Case& c : kCases) {
        SCOPED_TRACE(testing::Message() << c.state + 1 << "s, " << c.steps
                                        << " steps");
        ses::Field3D psi = s_orbitals[c.state];
        cool.relax(psi, c.steps);
        ManifoldAmplitudes amp{};
        double tracked = 0.0;
        for (int s = 0; s < 2; ++s) {
            const std::complex<double> a =
                ses::inner_product(s_orbitals[s], psi);
            amp[static_cast<std::size_t>(slot[s])] = a;
            tracked += std::norm(a);
        }
        EXPECT_GT(1.0 - tracked, ses_shell::kPopNoiseFloor);
        for (const MeasuredBasis b : kEveryBasis) {
            EXPECT_NEAR(sum(born_weights(b, amp)), 1.0, 1e-12)
                << "basis " << static_cast<int>(b) << ", tracked " << tracked;
        }
    }
}

// Only what the s orbitals can miss is theirs.
TEST(BornWeights, ARealContinuumKeepsItsShare) {
    for (const MeasuredBasis b : kEveryBasis) {
        EXPECT_NEAR(sum(born_weights(b, only(ses_shell::kS1, 0.6))), 0.6, 0.004);
        EXPECT_NEAR(sum(born_weights(b, only(ses_shell::kP2Z, 0.6))), 0.6,
                    1e-12);
    }
}

TEST(BornWeights, OutcomeKeysAreTheStateNLAndSignedM) {
    const int s = ses_shell::k3DXY;  // |3, 2, -2> in the signed basis
    const auto certain = [&](MeasuredBasis b, int key) {
        const std::vector<double> p = born_weights(b, only(s, 1.0));
        ASSERT_LT(static_cast<std::size_t>(key), p.size());
        EXPECT_DOUBLE_EQ(p[static_cast<std::size_t>(key)], 1.0);
        EXPECT_DOUBLE_EQ(sum(p), 1.0);
        EXPECT_EQ(ses_shell::outcome_key(b, s), key);
    };
    certain(MeasuredBasis::State, s);
    certain(MeasuredBasis::NShell, 3 - 1);
    certain(MeasuredBasis::LTotal, 2);
    certain(MeasuredBasis::MZ, -2 + ses_shell::kMOffset);
}

}  // namespace
