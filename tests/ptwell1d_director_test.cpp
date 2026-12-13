// PtWell1DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <string>

import ses.scenario.ptwell1d_director;

namespace {

double live_reflection(ses_shell::PtWell1DDirector& d) {
    const std::string key = "R(k<0) = ";
    const std::string title = d.title_text();
    const std::size_t at = title.find(key);
    return at == std::string::npos ? -1.0
                                   : std::stod(title.substr(at + key.size()));
}

// The live R is the probability reflected by the WELL: once the transmitted
// packet enters the absorber, neither the shrinking norm nor the mask's own
// k < 0 sidebands may raise it next to "REFLECTIONLESS".
TEST(PtWell1DDirector, LiveReflectionIsNotInflatedByTheAbsorber) {
    ses_shell::PtWell1DDirector d;
    d.set_time_scale(16);
    while (d.sim_time() < 150.0) {
        d.tick();
        d.run_frame();
        const double r = live_reflection(d);
        ASSERT_GE(r, 0.0) << d.title_text();
        ASSERT_LT(r, 5e-3) << "t = " << d.sim_time();
    }
}

}  // namespace
