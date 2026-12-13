// set_psi() injects a GPU-evolved state; propagator() exposes the CPU step.


#include <gtest/gtest.h>

#include <cmath>
#include <vector>
#include <algorithm>
#include <complex>
#include <cstddef>
import ses.simulation;
import ses.propagator;
import ses.observables;
import ses.grid;
import ses.vec;
import ses.field;
import ses.wavepacket;
import ses.potential;

#define SES_TEST_UTIL_SIMULATION
#include "test_util.h"

namespace {

using ses::Field3D;
using ses::Vec3d;
using ses::WavepacketSimulation;

WavepacketSimulation::Config config() {
    return ses_test::harmonic_sim_config(Vec3d{1.0, 0.0, 0.0}, Vec3d{});
}

TEST(SimulationState, SetPsiReplacesTheState) {
    const WavepacketSimulation::Config cfg = config();
    WavepacketSimulation sim{cfg};

    const Field3D replacement =
        ses::gaussian_wavepacket(cfg.grid, Vec3d{-2.0, 1.0, 0.5}, Vec3d{0.8, 0.9, 1.1},
                                 Vec3d{0.3, 0.0, 0.0});
    sim.set_psi(replacement);

    const Vec3d r = ses::mean_position(sim.psi());
    EXPECT_NEAR(r.x, -2.0, 1e-6);
    EXPECT_NEAR(r.y, 1.0, 1e-6);
    EXPECT_NEAR(r.z, 0.5, 1e-6);
}

TEST(SimulationState, AdvanceEvolvesTheInjectedState) {
    const WavepacketSimulation::Config cfg = config();
    WavepacketSimulation sim{cfg};
    const Field3D replacement =
        ses::gaussian_wavepacket(cfg.grid, Vec3d{-1.0, 0.0, 0.0}, Vec3d{1.0, 1.0, 1.0},
                                 Vec3d{});
    sim.set_psi(replacement);
    sim.advance(5);

    Field3D manual = replacement;
    const ses::SplitOperator3D prop{cfg.grid, cfg.potential, cfg.dt};
    prop.step(manual, 5);

    EXPECT_LT(ses_test::max_abs_diff(sim.psi(), manual), 1e-14);
}

TEST(SimulationState, PropagatorExposesTheTables) {
    const WavepacketSimulation::Config cfg = config();
    const WavepacketSimulation sim{cfg};
    const ses::SplitOperator3D reference{cfg.grid, cfg.potential, cfg.dt};

    EXPECT_EQ(sim.propagator().half_potential_phase(), reference.half_potential_phase());
    EXPECT_EQ(sim.propagator().kinetic_phase(), reference.kinetic_phase());
}

}  // namespace
