// Anderson localization contract: seeded speckle with W ~ E (some barriers
// above the packet energy) blocks the packet its W = 0 twin lets through.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

import ses.scenario.anderson1d_director;
import ses.grid;

namespace {

TEST(Anderson1D, LandscapeIsDeterministicAndBounded) {
    const ses::Grid1D g{-ses_shell::kAn1dHalf, ses_shell::kAn1dHalf,
                        ses_shell::kAn1dPoints};
    const std::vector<double> a = ses_shell::anderson_potential(g, 1.0, 7);
    const std::vector<double> b = ses_shell::anderson_potential(g, 1.0, 7);
    const std::vector<double> c = ses_shell::anderson_potential(g, 1.0, 8);
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(a, b);
    EXPECT_NE(a, c);
    double vmax = 0.0;
    double vsum = 0.0;
    double top = 0.0;
    for (const double v : a) {
        vmax = std::max(vmax, std::abs(v));
        vsum += std::abs(v);
        top = std::max(top, v);
    }
    EXPECT_GT(vsum, 0.0);
    // Construction bound: |V| <= (1 + 2e^-2 + 2e^-8) w = 1.271 w for ANY seed
    // (bumps 2 sigma apart, cut at 5 sigma); 1.4 guards the construction.
    EXPECT_LT(vmax, 1.4);
    // V is linear in w: at the scene's W some barriers exceed E = k0^2 / 2.
    EXPECT_GT(ses_shell::kAn1dW * top,
              0.5 * ses_shell::kAn1dK0 * ses_shell::kAn1dK0);
}

// transmitted() after t = 110: full transit + tail.
double transmitted_by_the_wire(ses_shell::Anderson1DDirector& d) {
    while (d.sim_time() < 110.0 - 0.5 * ses_shell::kAn1dDt) {
        d.tick();
        d.run_frame();
    }
    return d.anderson()->transmitted();
}

TEST(Anderson1D, DisorderBlocksTheBallisticPacket) {
    ses_shell::Anderson1DDirector d;
    ses_shell::AndersonApi* an = d.anderson();
    an->set_disorder(0.0);
    const double t_clean = transmitted_by_the_wire(d);
    an->set_disorder(ses_shell::kAn1dW);
    for (unsigned seed = ses_shell::kAn1dSeed0; seed < 7; ++seed) {
        an->reroll();
    }
    const double t_dis = transmitted_by_the_wire(d);
    std::printf("anderson: transmitted clean %.3f, disordered %.3f\n",
                t_clean, t_dis);
    EXPECT_GT(t_clean, 0.7);
    EXPECT_LT(t_dis, 0.3 * t_clean);
}

TEST(Anderson1DDirector, NotANumberIsNoDisorder) {
    ses_shell::Anderson1DDirector d;
    ses_shell::AndersonApi* an = d.anderson();
    an->set_disorder(std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(an->disorder(), ses_shell::kAn1dW);
}

}  // namespace
