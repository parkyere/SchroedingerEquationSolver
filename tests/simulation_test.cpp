// WavepacketSimulation facade contract.


#include <gtest/gtest.h>

#include <cmath>
#include <vector>
#include <algorithm>
#include <complex>
#include <cstddef>
import ses.simulation;
import ses.propagator;
import ses.grid;
import ses.vec;
import ses.marching_cubes;
import ses.field;
import ses.wavepacket;
import ses.potential;

#define SES_TEST_UTIL_SIMULATION
#include "test_util.h"

namespace {

using ses::Field3D;
using ses::Grid3D;
using ses::Vec3d;
using ses::WavepacketSimulation;

WavepacketSimulation::Config demo_config() {
    return ses_test::harmonic_sim_config(Vec3d{2.0, 0.0, 0.0}, Vec3d{0.0, 0.5, 0.0});
}

TEST(WavepacketSimulation, TimeAdvancesByStepsTimesDt) {
    WavepacketSimulation sim{demo_config()};
    EXPECT_EQ(sim.time(), 0.0);
    sim.advance(3);
    EXPECT_DOUBLE_EQ(sim.time(), 3 * ses_test::kHarmonicSimDt);
    sim.advance(2);
    EXPECT_DOUBLE_EQ(sim.time(), 5 * ses_test::kHarmonicSimDt);
}

TEST(WavepacketSimulation, ConservesNormWhileAdvancing) {
    WavepacketSimulation sim{demo_config()};
    sim.advance(50);
    EXPECT_NEAR(ses::norm_sq(sim.psi()), 1.0, 1e-12);
}

TEST(WavepacketSimulation, MatchesManualPropagation) {
    const WavepacketSimulation::Config cfg = demo_config();
    WavepacketSimulation sim{cfg};
    sim.advance(5);

    Field3D manual = ses::gaussian_wavepacket(cfg.grid, cfg.r0, cfg.sigma, cfg.k0);
    const ses::SplitOperator3D prop{cfg.grid, cfg.potential, cfg.dt};
    prop.step(manual, 5);

    EXPECT_LT(ses_test::max_abs_diff(sim.psi(), manual), 1e-14);
}

TEST(WavepacketSimulation, DensityMatchesProbabilityDensity) {
    WavepacketSimulation sim{demo_config()};
    sim.advance(10);
    const std::vector<double> rho = sim.density();
    const std::vector<double> expected = ses::probability_density(sim.psi());
    ASSERT_EQ(rho.size(), expected.size());
    for (std::size_t i = 0; i < rho.size(); ++i) {
        EXPECT_EQ(rho[i], expected[i]);
    }
}

// isovalue = fraction * peak.
TEST(MarchingCubesAtFraction, EqualsExplicitIsovalue) {
    WavepacketSimulation sim{demo_config()};
    const Grid3D& g = sim.grid();
    const std::vector<double> rho = sim.density();

    double peak = 0.0;
    for (double v : rho) {
        peak = std::max(peak, v);
    }
    const ses::Mesh a = ses::marching_cubes_at_fraction(rho, g, 0.25);
    const ses::Mesh b = ses::marching_cubes(rho, g, 0.25 * peak);
    ASSERT_EQ(a.vertices.size(), b.vertices.size());
    ASSERT_GT(a.vertices.size(), 0u);
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        EXPECT_EQ(a.vertices[i].x, b.vertices[i].x);
        EXPECT_EQ(a.vertices[i].y, b.vertices[i].y);
        EXPECT_EQ(a.vertices[i].z, b.vertices[i].z);
    }
}

}  // namespace
