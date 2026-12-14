// RutherfordApi: what the panel needs to stay honest about the director.

#include <gtest/gtest.h>

import ses.scenario.rutherford3d_director;

namespace {

// The slider ends where the director clamps, for the target in place.
TEST(RutherfordApi, EnergyRangeIsTheOneTheDirectorClampsTo) {
    ses_shell::Rutherford3DDirector d;
    const ses_shell::RutherfordApi& api = d;
    d.set_energy(1e3);
    EXPECT_DOUBLE_EQ(api.energy(), api.energy_max());
    d.set_energy(0.0);
    EXPECT_DOUBLE_EQ(api.energy(), api.energy_min());
    const double gold = api.energy_min();
    d.set_z(1e3);
    EXPECT_GT(api.energy_min(), gold);
    EXPECT_DOUBLE_EQ(api.energy(), api.energy_min());
}

// A measured packet is not the fired one: its 0% is not a reading.
TEST(RutherfordApi, TalliesLiveUntilTheFiredPacketIsMeasured) {
    ses_shell::Rutherford3DDirector d;
    EXPECT_TRUE(d.tallies_live());
    d.measure_now();
    EXPECT_FALSE(d.tallies_live());
    d.refire();
    EXPECT_TRUE(d.tallies_live());
}

}  // namespace
