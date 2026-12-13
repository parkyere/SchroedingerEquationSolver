// CPU reference phase tables == defining formulas (EXPECT_DOUBLE_EQ: 4 ULP).


#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
import ses.simulation;
import ses.propagator;
import ses.grid;
import ses.spectral;
import ses.vec;
import ses.potential;

#define SES_TEST_UTIL_TABLES
#include "test_util.h"

namespace {

using ses::Grid3D;
using ses::Vec3d;

TEST(PropagatorTables, HalfPotentialPhaseMatchesFormula) {
    for (const Grid3D& g : ses_test::table_grids()) {
        const std::vector<double> v =
            ses::harmonic_potential(g, 2.0, Vec3d{1.0, 2.0, 3.0});
        const double dt = 0.1;
        const ses::SplitOperator3D prop{g, v, dt};

        const auto& half = prop.half_potential_phase();
        ASSERT_EQ(half.size(), v.size());
        for (std::size_t idx = 0; idx < v.size(); ++idx) {
            const double th = -0.5 * v[idx] * dt;
            EXPECT_DOUBLE_EQ(half[idx].real(), std::cos(th));
            EXPECT_DOUBLE_EQ(half[idx].imag(), std::sin(th));
        }
    }
}

TEST(PropagatorTables, KineticPhaseMatchesFormula) {
    for (const Grid3D& g : ses_test::table_grids()) {
        const std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
        const double dt = 0.1;
        const ses::SplitOperator3D prop{g, v, dt};

        const std::vector<double> kx = ses::wavenumbers(g.x);
        const std::vector<double> ky = ses::wavenumbers(g.y);
        const std::vector<double> kz = ses::wavenumbers(g.z);

        const auto& kin = prop.kinetic_phase();
        ASSERT_EQ(kin.size(), static_cast<std::size_t>(g.size()));
        ses::for_each_cell(g, [&](int i, int j, int k) {
            const double kxx = kx[static_cast<std::size_t>(i)];
            const double kyy = ky[static_cast<std::size_t>(j)];
            const double kzz = kz[static_cast<std::size_t>(k)];
            const double th = -0.5 * (kxx * kxx + kyy * kyy + kzz * kzz) * dt;
            const std::size_t idx = static_cast<std::size_t>(g.flat(i, j, k));
            EXPECT_DOUBLE_EQ(kin[idx].real(), std::cos(th));
            EXPECT_DOUBLE_EQ(kin[idx].imag(), std::sin(th));
        });
    }
}

TEST(SimulationAccessors, ExposesDt) {
    const Grid3D g = ses_test::table_grids().front();
    const ses::WavepacketSimulation sim{ses::WavepacketSimulation::Config{
        .grid = g,
        .potential = std::vector<double>(static_cast<std::size_t>(g.size()), 0.0),
        .r0 = {},
        .sigma = {1.0, 1.0, 1.0},
        .k0 = {},
        .dt = 0.025,
    }};
    EXPECT_EQ(sim.dt(), 0.025);
}

}  // namespace
