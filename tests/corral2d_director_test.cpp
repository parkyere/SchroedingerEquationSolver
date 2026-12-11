// Corral2DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

import ses.scenario.corral2d_director;

namespace {

// fermi_wave() = standing wave at E_F (k_F R = j0_10, ~10 nodes): the 1993
// topograph images E_F LDOS, NOT the ground.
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

}  // namespace
