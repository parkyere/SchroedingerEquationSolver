// SpinDirector / SpinsDirector contracts (needs the GPU-layer library
// ses_scenario).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>

import ses.scenario.spin_director;
import ses.scenario.spins_director;
import ses.vk.device;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTickDt = ses_shell::kSpStepsPerTick * ses_shell::kSpDt;

// The RF drive must co-rotate with the Larmor precession whatever way B
// points (SpinApi: "B free to point anywhere", "co-rotating Rabi drive at
// omega_L"). The boot spin (+x) precesses a quarter turn, so it is then
// transverse to B AND to the drive's start axis; RF goes on and runs one
// Rabi quarter period pi / (2 Omega_R). Returns the largest |<s>.B-hat| seen:
// ~1 for a resonant drive, small for a counter-rotating one.
double rabi_quarter_peak(double bx, double by, double bz) {
    ses_shell::SpinDirector d;
    ses_shell::SpinApi* s = d.spin();
    s->set_b(0, bx);
    s->set_b(1, by);
    s->set_b(2, bz);
    const double w = std::sqrt(bx * bx + by * by + bz * bz);
    const auto run = [&d](double t) {
        const long ticks = std::lround(t / kTickDt);
        for (long k = 0; k < ticks; ++k) {
            d.tick();
            d.run_frame();
        }
    };
    run(0.5 * kPi / w);  // quarter Larmor turn
    s->toggle_rf();
    double peak = 0.0;
    const long ticks = std::lround(0.5 * kPi / ses_shell::kSpRfB1 / kTickDt);
    for (long k = 0; k < ticks; ++k) {
        d.tick();
        d.run_frame();
        const double along =
            (s->bloch_x() * bx + s->bloch_y() * by + s->bloch_z() * bz) / w;
        peak = std::max(peak, std::abs(along));
    }
    return peak;
}

TEST(SpinDirector, RfDriveIsResonantForAnyFieldDirection) {
    EXPECT_GT(rabi_quarter_peak(0.0, 0.0, 0.5), 0.95) << "B along +z";
    EXPECT_GT(rabi_quarter_peak(0.0, 0.0, -0.5), 0.95) << "B along -z";
    EXPECT_GT(rabi_quarter_peak(0.0, 0.5, 0.0), 0.95) << "B along +y";
    EXPECT_GT(rabi_quarter_peak(0.3, -0.25, -0.3), 0.95) << "oblique B";
}

// The Bloch arrow and <s> follow every state change, not only time steps:
// a Measure, a pulse or a Reset made while paused must show at once.
TEST(SpinDirector, BlochReadoutFollowsInstantOperations) {
    ses_shell::SpinDirector d;
    ses_shell::SpinApi* s = d.spin();
    d.measure_now();  // boot +x, B along +z: collapses onto +-z
    EXPECT_NEAR(std::abs(s->bloch_z()), 1.0, 1e-9);
    EXPECT_NEAR(s->bloch_x(), 0.0, 1e-9);
    s->pulse(ses_shell::Pulse::Half);  // +-z tipped into the x = 0 plane
    EXPECT_NEAR(std::abs(s->bloch_y()), 1.0, 1e-9);
    d.reset_simulation();  // back to the boot +x
    EXPECT_NEAR(s->bloch_x(), 1.0, 1e-9);
}

// The axis is a virtual-API argument: one outside 0..2 is ignored (no write
// past the 3-vector into its neighbours) and reads back 0.
TEST(SpinDirector, AxisOutsideZeroToTwoIsIgnored) {
    ses_shell::SpinDirector d;
    ses_shell::SpinApi* s = d.spin();
    for (const int axis : {-1, 3}) {
        s->set_b(axis, 0.7);
        s->set_e(axis, 0.7);
        EXPECT_EQ(s->b(axis), 0.0) << "axis " << axis;
        EXPECT_EQ(s->e(axis), 0.0) << "axis " << axis;
    }
    EXPECT_EQ(s->b(0), 0.0);
    EXPECT_EQ(s->b(1), 0.0);
    EXPECT_EQ(s->b(2), ses_shell::kSpB0);
    EXPECT_EQ(s->e(0), 0.0);
    EXPECT_EQ(s->e(2), 0.0);
    EXPECT_NEAR(s->bloch_x(), 1.0, 1e-9);  // boot +x untouched
}

TEST(SpinsDirector, AxisOutsideZeroToTwoIsIgnored) {
    ses_shell::SpinsDirector d;
    ses_shell::SpinsApi* s = d.spins();
    const double j0 = s->j();
    const double bz = s->b(2);
    for (const int axis : {-1, 3}) {
        s->set_b(axis, 0.7);
        EXPECT_EQ(s->b(axis), 0.0) << "axis " << axis;
    }
    EXPECT_EQ(s->j(), j0);
    EXPECT_EQ(s->b(2), bz);
}

struct EchoTrace {
    double init_transverse = 0.0;
    double mid_transverse = 0.0;
    double echo_transverse = 0.0;
    double peak = 0.0;
};

EchoTrace hahn_echo_trace_for_field(double bx, double by, double bz) {
    ses_shell::SpinDirector d;
    ses_shell::SpinApi* s = d.spin();
    s->set_b(0, bx);
    s->set_b(1, by);
    s->set_b(2, bz);
    const double bm = std::sqrt(bx * bx + by * by + bz * bz);
    const auto transverse_mag = [&]() {
        const double mx = s->bloch_x();
        const double my = s->bloch_y();
        const double mz = s->bloch_z();
        const double along = (mx * bx + my * by + mz * bz) / bm;
        const double tx = mx - along * (bx / bm);
        const double ty = my - along * (by / bm);
        const double tz = mz - along * (bz / bm);
        return std::sqrt(tx * tx + ty * ty + tz * tz);
    };
    s->spin_echo();
    const double init_tr = transverse_mag();
    const long mid_ticks = std::lround(0.8 * s->echo_tau() / kTickDt);
    const long echo_ticks = std::lround(2.0 * s->echo_tau() / kTickDt);
    const long end_ticks = echo_ticks + 4;
    double mid_tr = 1.0;
    double echo_tr = 0.0;
    for (long k = 0; k < end_ticks; ++k) {
        d.tick();
        d.run_frame();
        if (k + 1 == mid_ticks) {
            mid_tr = transverse_mag();
        }
        if (k + 1 == echo_ticks) {
            echo_tr = transverse_mag();
        }
    }
    return {init_tr, mid_tr, echo_tr, s->echo_peak()};
}

TEST(SpinDirector, HahnEchoRefocusesForAnyFieldDirection) {
    struct Case {
        const char* label;
        double bx, by, bz;
    };
    for (const Case& c : {
             Case{"B along +z", 0.0, 0.0, 0.5},
             Case{"B along +x", 0.5, 0.0, 0.0},
             Case{"B along +y", 0.0, 0.5, 0.0},
             Case{"B in yz plane", 0.0, 0.3, 0.4},
             Case{"oblique B", 0.3, -0.25, -0.3},
         }) {
        const EchoTrace tr = hahn_echo_trace_for_field(c.bx, c.by, c.bz);
        EXPECT_NEAR(tr.init_transverse, 1.0, 1e-6)
            << c.label << " must tip into the transverse plane at t = 0";
        EXPECT_LT(tr.mid_transverse, 0.55) << c.label << " must dephase before pi";
        EXPECT_GT(tr.echo_transverse, 0.98)
            << c.label << " must refocus transverse to B at 2*tau";
        EXPECT_NEAR(tr.peak, tr.echo_transverse, 1e-6)
            << c.label << " echo_peak must measure transverse-to-B magnetization";
    }
}

TEST(SpinDirector, SpinEchoDisarmsRfAndPausedFramesPreserveStaticDisplay) {
    ses_shell::SpinDirector d;
    ses_shell::SpinApi* s = d.spin();
    ASSERT_NE(s, nullptr);
    s->toggle_rf();
    ASSERT_TRUE(s->rf_on());
    s->spin_echo();
    EXPECT_FALSE(s->rf_on());

    d.run_frame();
    (void)d.take_volume_written();
    // Paused frame (no tick): static Bloch display must not invalidate accumulation.
    d.run_frame();
    EXPECT_FALSE(d.take_volume_written());
}

// overlay_curve() is valid from construction, like every other scene's.
TEST(SpinsDirector, ArrowsExistBeforeTheFirstFrame) {
    const ses_shell::SpinsDirector d;
    for (int site = 0; site < ses_shell::kSlN * ses_shell::kSlN; ++site) {
        EXPECT_EQ(d.overlay_curve(3 * site + 2).count, 2) << "site " << site;
    }
}

// A measurement the GPU refused measured nothing: no tally in the title, and
// the spins stay as they were.
TEST(SpinsDirector, GpuRefusedExactMeasurementIsNotReportedAsMeasured) {
    ses_vk::DeviceContext ctx;
    const ses_vk::Boot boot = ctx.create(false);
    if (boot == ses_vk::Boot::no_driver) {
        GTEST_SKIP() << "no Vulkan driver";
    }
    ASSERT_EQ(boot, ses_vk::Boot::ok);
    ses_shell::SpinsDirector d;
    ses_shell::SpinsApi* s = d.spins();
    d.init_compute(ctx, true, 0);
    s->seed_ferro();
    s->set_exact(true);
    ASSERT_NE(d.title_text().find("(GPU)"), std::string::npos)
        << d.title_text();
    const double m0 = s->magnetization();

    ctx.fault.begin_fail_after = 1;  // n -> z rotation passes, sampling fails
    d.measure_now();
    EXPECT_LT(ctx.fault.begin_fail_after, 0) << "fault not consumed";
    ctx.fault.begin_fail_after = -1;
    EXPECT_FALSE(ctx.device_lost);
    EXPECT_EQ(d.title_text().find("measured:"), std::string::npos)
        << d.title_text();
    EXPECT_NEAR(s->magnetization(), m0, 1e-5);

    d.measure_now();
    EXPECT_NE(d.title_text().find("measured:"), std::string::npos)
        << d.title_text();
    d.release_gpu();
}

// A seed whose upload loses the device continues on the CPU from THAT seed,
// not from the engine's previous Bloch vectors.
TEST(SpinsDirector, GpuLossDuringASeedUploadKeepsTheSeed) {
    for (const bool exact : {false, true}) {
        ses_vk::DeviceContext ctx;
        const ses_vk::Boot boot = ctx.create(false);
        if (boot == ses_vk::Boot::no_driver) {
            GTEST_SKIP() << "no Vulkan driver";
        }
        ASSERT_EQ(boot, ses_vk::Boot::ok);
        ses_shell::SpinsDirector d;
        ses_shell::SpinsApi* s = d.spins();
        d.init_compute(ctx, true, 0);
        s->set_exact(exact);
        d.run_frame();
        ASSERT_LT(s->magnetization(), 0.9) << "random boot seed";

        ctx.fault.submit_fail_after = 0;
        s->seed_ferro();
        EXPECT_TRUE(ctx.device_lost) << "fault not consumed";
        ctx.fault.submit_fail_after = -1;
        d.run_frame();
        EXPECT_NEAR(s->magnetization(), 1.0, 1e-9) << "exact " << exact;
        d.release_gpu();
    }
}

}  // namespace
