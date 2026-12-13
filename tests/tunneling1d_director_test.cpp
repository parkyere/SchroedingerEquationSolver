// Tunneling1DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <string>

import ses.scenario.tunneling1d_director;

namespace {

// The packet starts wholly left of the barrier, so the readout must say so
// before the first step: at boot and after a Reset made while paused.
TEST(Tunneling1DDirector, SideProbabilitiesAreLiveAtBootAndAfterAPausedReset) {
    ses_shell::Tunneling1DDirector d;
    EXPECT_NE(d.title_text().find("P(x<0) 1.000"), std::string::npos)
        << d.title_text();
    d.tick();
    d.run_frame();
    d.reset_simulation();
    EXPECT_NE(d.title_text().find("P(x<0) 1.000"), std::string::npos)
        << d.title_text();
    EXPECT_LT(d.transmitted_max(), 1e-6);
}

}  // namespace
