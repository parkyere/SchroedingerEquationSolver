// HarmonicDirector contracts on its 256^3 GPU path: decay against the tracked
// N <= 3 ladder, and the display peak after key E.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

import ses.radial;
import ses.scenario;
import ses.scenario.harmonic_director;
import ses.vk.device;

#define SES_TEST_UTIL_RADIAL
#include "test_util.h"

namespace {

static_assert(ses_shell::kTrapOmega == ses_test::kTrapOmega &&
              ses_shell::kTrapBox == ses_test::kRadialBoxRMax &&
              ses_shell::kTrapRadialSamples == ses_test::kRadialBoxSamples);

void frame(ses_shell::HarmonicDirector& d, int ticks) {
    for (int t = 0; t < ticks; ++t) {
        d.tick();
    }
    d.run_frame();
}

bool title_has(ses_shell::HarmonicDirector& d, const char* what) {
    return d.title_text().find(what) != std::string::npos;
}

// The title's "emit P"; NaN = not shown.
double emitted_power(ses_shell::HarmonicDirector& d) {
    const std::string key = "emit P = ";
    const std::string title = d.title_text();
    const std::size_t at = title.find(key);
    return at == std::string::npos ? std::numeric_limits<double>::quiet_NaN()
                                   : std::stod(title.substr(at + key.size()));
}

// The boot coherent state cooled to <N> = 8 e^{-2 w 5.6} ~ 0.5, at x16.
void cool_onto_the_ladder(ses_shell::HarmonicDirector& d) {
    d.reset_simulation();
    ASSERT_TRUE(d.handle_key('2'));
    for (int f = 0; f < 7; ++f) {
        frame(d, 1);
    }
    d.set_real_time();
    d.set_time_scale(16);
}

// Flushes run up to (and with) the next photon; -1 = none came.
long long flushes_to_next_photon(ses_shell::HarmonicDirector& d,
                                 int max_frames = 600) {
    const long long photons = d.photon_count();
    const long long flushes = d.projection_audit().flushes;
    for (int f = 0; f < max_frames; ++f) {
        frame(d, 10);
        if (d.photon_count() > photons) {
            return d.projection_audit().flushes - flushes;
        }
    }
    return -1;
}

// One director for all contracts (the ladder costs seconds to build).
TEST(HarmonicDirector, DecayAndMeasurementRespectTheTrackedLadder) {
    ses_vk::DeviceContext ctx;
    const ses_vk::Boot boot = ctx.create(false);
    if (boot == ses_vk::Boot::no_driver) {
        GTEST_SKIP() << "no Vulkan driver";
    }
    ASSERT_EQ(boot, ses_vk::Boot::ok);
    ses_shell::HarmonicDirector d;
    d.init_compute(ctx, true, 0);
    if (!d.gpu_ok()) {
        d.release_gpu();
        GTEST_SKIP() << "256^3 GPU engine unavailable";
    }

    // Key E sets the display peak of the state it leaves: the first read of
    // the next title batch (taken before it steps) finds the same one.
    frame(d, 1);
    d.measure_now();
    ASSERT_TRUE(d.handle_key('E'));
    d.run_frame();
    const double collapsed = d.peak();
    frame(d, 10);
    EXPECT_NEAR(d.peak(), collapsed, 1e-6 * collapsed);

    // The boot coherent state (<N> = 8) has 4% on the ladder: no trial may
    // rebuild psi from that part. The interval is held and the title says so.
    d.reset_simulation();
    ASSERT_TRUE(d.handle_key('D'));
    for (int f = 0; f < 3; ++f) {
        frame(d, 10);
    }
    const ses_shell::ProjectionAudit held = d.projection_audit();
    EXPECT_EQ(held.tried_time, 0.0);
    EXPECT_GT(held.held_time, 0.0);
    EXPECT_EQ(held.held_time, held.pending_time);
    EXPECT_EQ(d.photon_count(), 0);
    EXPECT_TRUE(title_has(d, "decay HELD"));

    // A rung of the ladder decays; its jump lands on one shell and is flushed.
    ASSERT_TRUE(d.handle_key('5'));
    frame(d, 10);
    EXPECT_GT(d.projection_audit().tried_time, 0.0);
    EXPECT_FALSE(title_has(d, "decay HELD"));
    d.set_time_scale(16);
    if (d.photon_count() == 0) {
        EXPECT_EQ(flushes_to_next_photon(d), 1);
    }

    // No photon lowers <N> too (H_eff): <a> falls as e^{-gamma t/2}, so half a
    // period (20 x 0.64 au ~ pi/w) after launch the Larmor power is at
    // e^{-0.0694 x 12.8} = 41% of the launch value, undamped at 99.7%.
    cool_onto_the_ladder(d);
    frame(d, 10);  // read before its steps
    const long long photons = d.photon_count();
    const double launch = emitted_power(d);
    ASSERT_GT(launch, 0.0);
    for (int f = 0; f < 20; ++f) {
        frame(d, 10);
    }
    ASSERT_EQ(d.photon_count(), photons);
    EXPECT_LT(emitted_power(d), 0.6 * launch);

    // On several rungs a jump must not be flushed: e^{-H tau} there would move
    // population down without a photon. A preparation emits with probability
    // 1 - e^{-<N>} ~ 0.4, so several are tried.
    long long flushes = -1;
    for (int prep = 0; prep < 12 && flushes < 0; ++prep) {
        cool_onto_the_ladder(d);
        flushes = flushes_to_next_photon(d, 40);
    }
    EXPECT_EQ(flushes, 0);

    // Key 5 whose synthesis failed prepared nothing: the old psi stays, and no
    // imaginary time runs on it.
    const long long flushed = d.projection_audit().flushes;
    ctx.fault.begin_fail_after = 0;
    ASSERT_TRUE(d.handle_key('5'));
    ASSERT_EQ(ctx.fault.begin_fail_after, -1);
    EXPECT_EQ(d.projection_audit().flushes, flushed);
    d.release_gpu();
}

}  // namespace
