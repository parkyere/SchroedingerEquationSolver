// TunnelingDirector contracts on the CPU path (no engine is initialized here;
// needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <string>

import ses.scenario.tunneling_director;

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

}  // namespace
