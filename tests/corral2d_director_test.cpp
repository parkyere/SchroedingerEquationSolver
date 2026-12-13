// Corral2DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

import ses.scenario.corral2d_director;
import ses.vec;

namespace {

// fermi_wave() = standing wave at E_F (k_F R = j_{0,3}): the 1993 topograph
// images E_F LDOS, NOT the ground.
TEST(Corral2DDirector, FermiWaveIsQuasiStationary) {
    ses_shell::Corral2DDirector d;
    ses_shell::CorralApi* api = d.corral();
    ASSERT_NE(api, nullptr);
    api->fermi_wave();
    const double conf0 = api->confinement();
    EXPECT_GT(conf0, 0.75);  // J0 tail reaches past R by construction
    for (int t = 0; t < 30; ++t) {
        d.tick();
        d.run_frame();
    }
    // measured ~86% over ~5 au; the fence absorbs by design, floor 0.8.
    EXPECT_GT(api->confinement(), 0.8 * conf0);
}

TEST(Corral2DDirector, RelaxationPacingIsDecoupledFromRealTimeScale) {
    ses_shell::Corral2DDirector d1;
    ses_shell::Corral2DDirector d16;
    ASSERT_TRUE(d1.corral()->relaxing());
    ASSERT_TRUE(d16.corral()->relaxing());
    d1.set_time_scale(1);
    d16.set_time_scale(16);
    d1.tick();
    d1.run_frame();
    d16.tick();
    d16.run_frame();
    EXPECT_DOUBLE_EQ(d1.corral()->confinement(), d16.corral()->confinement());
}

TEST(Corral2DDirector, SetRealTimeExitsRelaxationAndRestoresUnitScale) {
    ses_shell::Corral2DDirector d;
    ASSERT_TRUE(d.corral()->relaxing());
    d.set_time_scale(16);
    (void)d.take_title_dirty();
    d.set_real_time();
    EXPECT_FALSE(d.corral()->relaxing());
    EXPECT_EQ(d.time_scale(), 1);
    EXPECT_TRUE(d.take_title_dirty());
}

// A closed corral's standing wave has its node ON the fence (an antinode there
// is no mode: 0.06 of the centre density).
TEST(Corral2DDirector, FermiWaveHasItsNodeOnTheFence) {
    ses_shell::Corral2DDirector d;
    ses_shell::CorralApi* api = d.corral();
    ASSERT_NE(api, nullptr);
    api->fermi_wave();
    d.run_frame();
    double top = 0.0;
    double fence = 0.0;
    for (const ses::Vec3d& v : d.mesh().vertices) {
        top = std::max(top, v.z);
        if (std::abs(std::hypot(v.x, v.y) - api->radius()) < 0.05) {
            fence = std::max(fence, v.z);
        }
    }
    ASSERT_GT(top, 0.0);
    EXPECT_LT(fence, 5e-3 * top);
}

// The captured energy is the mode's, not that of the Dirichlet cut's step at
// r = R (which added ~0.3 of the J0 scale in kinetic energy).
TEST(Corral2DDirector, CapturedGroundEnergyIsTheModesOwn) {
    ses_shell::Corral2DDirector d;
    ses_shell::CorralApi* api = d.corral();
    ASSERT_NE(api, nullptr);
    api->set_radius(6.0);
    for (int t = 0; t < 400 && api->relaxing(); ++t) {
        d.tick();
        d.run_frame();
    }
    ASSERT_EQ(api->captured(), 1);
    const double r = api->radius();
    const double e_hard = 2.405 * 2.405 / (2.0 * api->mass() * r * r);
    EXPECT_GT(api->energy(0), e_hard);  // measured 1.108 of the J0 scale
    EXPECT_LT(api->energy(0), 1.15 * e_hard);
}

}  // namespace
