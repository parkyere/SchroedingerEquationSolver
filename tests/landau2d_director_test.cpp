// Landau2DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

import ses.scenario.landau2d_director;

namespace {

// Largest |psi|^2 in the staged display volume (interleaved re, im floats).
double staged_peak(const std::vector<float>& s) {
    double pk = 0.0;
    for (std::size_t i = 0; i + 1 < s.size(); i += 2) {
        const double re = s[i];
        const double im = s[i + 1];
        pk = std::max(pk, re * re + im * im);
    }
    return pk;
}

// The central-difference ladder fails far below the 4/h^2 band top: the scene
// refuses an up-jump past <H> = 0.30/h^2 and a down-jump that removes nothing.
TEST(Landau2DDirector, LadderRefusesPastTheLatticeBand) {
    ses_shell::Landau2DDirector d;
    ses_shell::LandauApi* api = d.landau();
    ASSERT_NE(api, nullptr);
    int climbed = 0;
    while (climbed < 40 && api->ladder(true)) {
        ++climbed;
    }
    // The band ceiling scales as h^-2, so the rung count tracks the grid:
    // never immediately, never unbounded.
    EXPECT_GE(climbed, 15);
    EXPECT_LE(climbed, 35);
    // the Landau index followed the rungs
    const double top_n = api->mean_n();
    EXPECT_GT(top_n, 0.6 * climbed);
    // A climbed packet is no Landau level: how much a removes depends on the
    // state. Contract = TERMINATION + monotonicity, not unwinding.
    int descended = 0;
    while (descended < 40 && api->ladder(false)) {
        ++descended;
    }
    EXPECT_LT(descended, 40);
    EXPECT_LE(api->mean_n(), top_n + 1e-9);
}

// peak() normalizes the cloud's brightness, so it must follow the state: a
// ladder jump replaces psi and the normalizer may not stay at the launch value.
TEST(Landau2DDirector, DisplayPeakFollowsALadderJump) {
    ses_shell::Landau2DDirector d;
    ses_shell::LandauApi* api = d.landau();
    ASSERT_NE(api, nullptr);
    d.run_frame();  // packs the display plane
    const double launch = staged_peak(d.psi_staging());
    ASSERT_GT(launch, 0.0);
    EXPECT_NEAR(d.peak(), launch, 1e-5 * launch);
    for (int k = 0; k < 4; ++k) {
        ASSERT_TRUE(api->ladder(true)) << "rung " << k;
    }
    d.run_frame();
    const double now = staged_peak(d.psi_staging());
    ASSERT_GT(std::abs(now - launch), 1e-2 * launch)
        << "the jumps must change the peak for this test to mean anything";
    EXPECT_NEAR(d.peak(), now, 1e-5 * now);
}

// a on the launch packet: it is no exact coherent state, so the first jump
// still takes a third of a quantum; the second finds nothing to remove.
TEST(Landau2DDirector, LadderDownFromTheLaunchPacket) {
    ses_shell::Landau2DDirector d;
    ses_shell::LandauApi* api = d.landau();
    ASSERT_NE(api, nullptr);
    const double n0 = api->mean_n();
    ASSERT_TRUE(api->ladder(false));
    const double n1 = api->mean_n();
    EXPECT_NEAR(n0 - n1, 0.33, 0.02);
    EXPECT_FALSE(api->ladder(false));
    EXPECT_EQ(api->mean_n(), n1);
}

// The measured trail must close on the predicted circle at every field.
TEST(Landau2DDirector, TrailHoldsAWholeOrbitAtTheWeakestField) {
    ses_shell::Landau2DDirector d;
    d.tick();
    d.run_frame();
    const int pushed = d.overlay_curve(1).count - 1;  // after the launch point
    ASSERT_GT(pushed, 0);
    const double held = ses_shell::kLd2dTrailCap * d.sim_time() / pushed;
    EXPECT_GE(held, 2.0 * std::numbers::pi / ses_shell::kLd2dBMin);
}

// The crossing records belong to the launched orbit: after a level jump the
// clock runs on, and the next batch must not fill them from a late phase.
TEST(Landau2DDirector, LadderLeavesTheCrossingRecordsEmptyUntilTheNextLaunch) {
    ses_shell::Landau2DDirector d;
    ses_shell::LandauApi* api = d.landau();
    ASSERT_NE(api, nullptr);
    api->set_field(1.2);
    d.set_time_scale(2);  // 64-step frames: overshoots T/2 by at most 0.16 au
    const double half_period = std::numbers::pi / api->omega_c();
    const auto run_past_the_antipode = [&] {
        while (d.sim_time() < half_period) {
            d.tick();
            d.run_frame();
        }
    };
    run_past_the_antipode();
    ASSERT_GE(api->antipode_dist(), 0.0);
    ASSERT_TRUE(api->ladder(true));
    d.tick();
    d.run_frame();
    EXPECT_EQ(api->antipode_dist(), -1.0);
    api->refire();
    run_past_the_antipode();
    EXPECT_GE(api->antipode_dist(), 0.0);
}

// The band-edge rule reads the kinetic momentum: what A_x = B y and the orbit's
// phase do to the canonical one is no noise.
TEST(Landau2DDirector, LadderClimbsAtEveryPhaseOfTheStrongestField) {
    for (const int quarter : {0, 1, 2}) {
        ses_shell::Landau2DDirector d;
        ses_shell::LandauApi* api = d.landau();
        ASSERT_NE(api, nullptr);
        api->set_field(ses_shell::kLd2dBMax);
        const double t_end = 0.5 * quarter * std::numbers::pi / api->omega_c();
        while (d.sim_time() < t_end) {
            d.tick();
            d.run_frame();
        }
        EXPECT_TRUE(api->ladder(true)) << "quarter " << quarter;
    }
}

// At a weak field the box, not the lattice band, bounds the ladder: a climbed
// orbit must stay clear of the absorber frame.
TEST(Landau2DDirector, LadderKeepsTheOrbitOffTheAbsorber) {
    ses_shell::Landau2DDirector d;
    ses_shell::LandauApi* api = d.landau();
    ASSERT_NE(api, nullptr);
    api->set_k0(2.5);
    const double open = ses_shell::kLd2dBox - ses_shell::kLd2dEdgeW;
    for (const double b : {0.15, 0.20}) {
        api->set_field(b);
        int climbed = 0;
        double n = api->mean_n();
        double gain = 2.0;
        while (climbed < 40 && api->ladder(true)) {
            ++climbed;
            // A rung's gain settles toward one quantum: growth = the stencil's
            // band-edge noise has taken over.
            const double up = api->mean_n() - n;
            EXPECT_LT(up, gain + 0.1) << "B = " << b << ", rung " << climbed;
            gain = up;
            n = api->mean_n();
        }
        EXPECT_GE(climbed, 1) << "B = " << b;
        d.run_frame();
        const std::vector<float>& s = d.psi_staging();
        const ses::Grid3D& g = d.grid();
        double edge = 0.0;
        double all = 0.0;
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const std::size_t c =
                    2 * static_cast<std::size_t>(g.flat(i, j, 0));
                const double w = static_cast<double>(s[c]) * s[c] +
                                 static_cast<double>(s[c + 1]) * s[c + 1];
                all += w;
                if (std::abs(g.x.coord(i)) > open ||
                    std::abs(g.y.coord(j)) > open) {
                    edge += w;
                }
            }
        }
        EXPECT_LT(edge, 1e-2 * all) << "B = " << b << ", rungs " << climbed;
    }
}

}  // namespace
