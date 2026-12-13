// HarmonicDirector contracts on its 256^3 GPU path: decay against the tracked
// N <= 3 ladder, and the display peak after key E.

#include <gtest/gtest.h>

#include <string>

import ses.scenario;
import ses.scenario.harmonic_director;
import ses.vk.device;

namespace {

void frame(ses_shell::HarmonicDirector& d, int ticks) {
    for (int t = 0; t < ticks; ++t) {
        d.tick();
    }
    d.run_frame();
}

bool title_has(ses_shell::HarmonicDirector& d, const char* what) {
    return d.title_text().find(what) != std::string::npos;
}

// Flushes run up to (and with) the next photon; -1 = none came.
long long flushes_to_next_photon(ses_shell::HarmonicDirector& d) {
    const long long photons = d.photon_count();
    const long long flushes = d.projection_audit().flushes;
    for (int f = 0; f < 600; ++f) {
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

    // Cooled to <N> ~ 0.5 the coherent state is on the ladder; a jump leaves
    // it on several rungs, and e^{-H tau} there would move population down
    // without a photon.
    d.reset_simulation();
    ASSERT_TRUE(d.handle_key('2'));
    for (int f = 0; f < 7; ++f) {
        frame(d, 1);
    }
    d.set_real_time();
    d.set_time_scale(16);
    EXPECT_EQ(flushes_to_next_photon(d), 0);
    d.release_gpu();
}

}  // namespace
