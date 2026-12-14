// HarmonicDirector contracts on its 256^3 GPU path: photon loss from any state,
// energy measurements on the tracked N <= 3 ladder, and the display peak after
// key E.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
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

// The number the title shows after `key`; NaN = not shown.
double title_number(ses_shell::HarmonicDirector& d, const std::string& key) {
    const std::string title = d.title_text();
    const std::size_t at = title.find(key);
    return at == std::string::npos ? std::numeric_limits<double>::quiet_NaN()
                                   : std::stod(title.substr(at + key.size()));
}

double emitted_power(ses_shell::HarmonicDirector& d) {
    return title_number(d, "emit P = ");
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

// The ladder's E1 table and the lowering operator tell of one loss: N quanta
// leave at N times the rate of one, and the strongest line goes at the display
// rate.
TEST(HarmonicDirector, TheLadderLosesItsQuantaAtTheTrapRate) {
    const ses::RadialGrid rg{ses_shell::kTrapBox,
                             ses_shell::kTrapRadialSamples};
    std::vector<double> vr;
    for (int i = 0; i < rg.n; ++i) {
        vr.push_back(0.5 * std::pow(ses_shell::kTrapOmega * rg.r(i), 2));
    }
    ses_shell::AtomModel atom;
    atom.solve_radial_manifold(rg, vr, ses_shell::kTrapStates,
                               ses_shell::kNumTrapStates,
                               ses_shell::kTrapLevels,
                               ses_shell::kNumTrapLevels);
    atom.build_channel_table();
    ASSERT_TRUE(atom.finalize_channel_table(ses_shell::kBaseGammaDisplay));
    std::vector<double> out(static_cast<std::size_t>(atom.n_states()));
    for (const ses_shell::ShellChannel& line : atom.channels()) {
        out[static_cast<std::size_t>(line.from)] += line.gamma_display;
    }
    for (int s = 0; s < atom.n_states(); ++s) {
        EXPECT_NEAR(out[static_cast<std::size_t>(s)],
                    ses_shell::trap_quanta(s) * ses_shell::kTrapLossRate,
                    2e-3 * ses_shell::kTrapLossRate)
            << ses_shell::kTrapStates[s].name;
    }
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
    d.init_compute(ctx, true);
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

    // The boot coherent state (<N> = 8) is 96% above the ladder and radiates all
    // the same. It stays coherent: whatever photons come, <N> = 8 e^{-gamma t}
    // and |psi|^2 keeps its ground-state shape and peak (w/pi)^{3/2}.
    d.reset_simulation();
    ASSERT_TRUE(d.handle_key('D'));
    d.set_time_scale(16);
    const double tried = d.projection_audit().tried_time;
    const double armed = d.sim_time();
    const auto quanta_left = [&d, armed] {
        return 8.0 * std::exp(-ses_shell::kTrapLossRate * (d.sim_time() - armed));
    };
    for (int f = 0; f < 20; ++f) {
        SCOPED_TRACE(f);
        frame(d, 10);
        EXPECT_NEAR(title_number(d, "<N> = "), quanta_left(), 0.006)
            << d.title_text();
        EXPECT_NEAR(d.peak() /
                        std::pow(ses_shell::kTrapOmega / std::numbers::pi, 1.5),
                    1.0, 2e-3);
    }
    EXPECT_GT(d.photon_count(), 0);
    EXPECT_EQ(d.projection_audit().held_time, 0.0);
    EXPECT_NEAR(d.projection_audit().tried_time - tried, d.sim_time() - armed,
                1e-9);
    d.set_time_scale(1);
    // Imaginary time cools psi: its last <N> is no longer the state's.
    ASSERT_TRUE(title_has(d, "<N> = ")) << d.title_text();
    d.set_relaxing();
    EXPECT_FALSE(title_has(d, "<N>")) << d.title_text();
    d.set_real_time();

    // Key E reads an energy: the title names the shell, not an orbital. The
    // last <N> was another state's.
    ASSERT_TRUE(d.handle_key('5'));
    EXPECT_FALSE(title_has(d, "<N>")) << d.title_text();
    ASSERT_TRUE(d.handle_key('E'));
    d.run_frame();
    EXPECT_TRUE(title_has(d, "measured N = 1 (E = 17.01 eV)"))
        << d.title_text();
    d.reset_simulation();

    // 2d_z2 gives up its two quanta one photon each, with no flush: the operator
    // acts on the grid state. Then it is the ground state, and dark.
    ASSERT_TRUE(d.handle_key('5'));
    frame(d, 1);
    d.set_time_scale(16);
    const long long first = d.photon_count();
    while (d.photon_count() < first + 2) {
        ASSERT_EQ(flushes_to_next_photon(d), 0);
    }
    EXPECT_EQ(d.photon_count(), first + 2);
    for (int f = 0; f < 20; ++f) {
        frame(d, 10);
        EXPECT_TRUE(title_has(d, "<N> = 0.00")) << d.title_text();
    }
    EXPECT_EQ(d.photon_count(), first + 2);

    // <a> falls as e^{-gamma t/2} with or without photons, so half a period
    // (20 x 0.64 au ~ pi/w) after launch the Larmor power is at
    // e^{-0.0694 x 12.8} = 41% of the launch value, undamped at 99.7%.
    cool_onto_the_ladder(d);
    frame(d, 10);  // read before its steps
    const double launch = emitted_power(d);
    ASSERT_GT(launch, 0.0);
    for (int f = 0; f < 20; ++f) {
        frame(d, 10);
    }
    EXPECT_NEAR(emitted_power(d) / launch, 0.41, 0.02);

    // Nor is a jump on several rungs flushed: e^{-H tau} there would move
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
