// TunnelingDirector contracts on the CPU path (no engine is initialized here;
// needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

import ses.field;
import ses.grid;
import ses.propagator;
import ses.scenario.base_director;
import ses.scenario.tunneling_director;
import ses.wavepacket;

#include "absorber_probe.h"

namespace {

bool contains(const std::string& s, const char* part) {
    return s.find(part) != std::string::npos;
}

// max T is the fired packet's: a measured one (norm 1 wherever it was found)
// would overwrite the transmission, so the record stops until the next reset.
TEST(TunnelingDirector, MeasurementEndsTheTransmissionRecord) {
    ses_shell::TunnelingDirector d;
    EXPECT_TRUE(contains(d.title_text(), "max T 0.000")) << d.title_text();
    d.measure_now();
    EXPECT_TRUE(contains(d.title_text(), "measured")) << d.title_text();
    d.reset_simulation();
    EXPECT_FALSE(contains(d.title_text(), "measured")) << d.title_text();
    EXPECT_TRUE(contains(d.title_text(), "max T 0.000")) << d.title_text();
}

// Before the first probe the two probabilities are unknown, not zero.
TEST(TunnelingDirector, UnprobedProbabilitiesAreNotZero) {
    ses_shell::TunnelingDirector d;
    EXPECT_TRUE(contains(d.title_text(), "P(x<0) -- | P(x>5) --"))
        << d.title_text();
    d.measure_now();
    EXPECT_TRUE(contains(d.title_text(), "P(x<0) -- | P(x>5) --"))
        << d.title_text();
}

// The reflected packet (lambda = 12.6 bohr) leaves the box: < 1% survives its
// first encounter with the wall.
TEST(TunnelingDirector, AbsorberSwallowsTheSlowPacket) {
    ses_shell::TunnelingDirector d;
    const ses::Grid1D& ax = d.grid().x;
    const double x0 = -ses_shell::kTunnelLaunchX;
    const double t = (ax.xmax - x0 + 35.0) / ses_shell::kTunnelK0;
    EXPECT_LT(ses_test::absorber_residue(
                  ses_test::AbsorberProbe::x_mask(d), ax, d.sim_dt(),
                  {x0, ses_shell::kTunnelSigma, ses_shell::kTunnelK0}, t),
              0.01);
}

}  // namespace
