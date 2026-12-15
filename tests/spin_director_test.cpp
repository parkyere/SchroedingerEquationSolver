// SpinDirector / SpinsDirector contracts (needs the GPU-layer library
// ses_scenario).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

import ses.vk.render;
import ses.scenario.spin_director;
import ses.scenario.spins_director;
import ses.vk.device;
import ses.vk.spin_engine;

namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTickDt = ses_shell::kSpStepsPerTick * ses_shell::kSpDt;

// The RF drive must co-rotate with the Larmor precession whatever way B
// points (SpinApi: "B free to point anywhere", "co-rotating Rabi drive at
// omega_L"). The boot spin (+x) precesses a quarter turn, so its transverse
// part leaves the drive's start axis at right angles; RF goes on and runs one
// Rabi quarter period pi / (2 Omega_R), which turns that part onto B-hat.
struct RabiQuarter {
    double along0 = 0.0;  // <s>.B-hat at switch-on: 0 only if B is normal to x
    double peak = 0.0;    // largest |<s>.B-hat| seen
    double along = 0.0;   // <s>.B-hat at the end
};

RabiQuarter rabi_quarter(double bx, double by, double bz) {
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
    const auto along_b = [&] {
        return (s->bloch_x() * bx + s->bloch_y() * by + s->bloch_z() * bz) / w;
    };
    RabiQuarter q{.along0 = along_b()};
    const long ticks = std::lround(0.5 * kPi / ses_shell::kSpRfB1 / kTickDt);
    for (long k = 0; k < ticks; ++k) {
        d.tick();
        d.run_frame();
        q.along = along_b();
        q.peak = std::max(q.peak, std::abs(q.along));
    }
    return q;
}

TEST(SpinDirector, RfDriveIsResonantForAnyFieldDirection) {
    struct Case {
        const char* label;
        double bx, by, bz;
    };
    for (const Case& c : {
             Case{"B along +z", 0.0, 0.0, 0.5},
             Case{"B along -z", 0.0, 0.0, -0.5},
             Case{"B along +y", 0.0, 0.5, 0.0},
             Case{"oblique B", 0.3, -0.25, -0.3},
         }) {
        const RabiQuarter q = rabi_quarter(c.bx, c.by, c.bz);
        EXPECT_GT(q.peak, 0.95) << c.label;
        // The peak alone passes a 40 % drive on the oblique B.
        EXPECT_NEAR(q.along, std::sqrt(1.0 - q.along0 * q.along0), 0.02)
            << c.label;
    }
}

// The renderer draws no curve past its cap: both fields on must still fit.
TEST(SpinDirector, EveryFieldStreakFitsTheRendererCurveCap) {
    ses_shell::SpinDirector d;
    ses_shell::SpinApi* s = d.spin();
    s->set_b(0, 0.5);
    s->set_e(1, 0.5);
    d.run_frame();
    EXPECT_GT(d.overlay_curve_count(), 2 * ses_shell::kSpFlux);
    EXPECT_LE(d.overlay_curve_count(),
              ses_vk::SceneRenderer::kMaxOverlayCurves);
}

// A tracer leaving the shell |p|^2 > 1.4 R^2 respawns inside it: one landing
// outside respawns again next frame, a one-frame flicker.
TEST(SpinDirector, EveryDrawnTracerIsInsideTheShell) {
    ses_shell::SpinDirector d;
    ses_shell::SpinApi* s = d.spin();
    s->set_b(0, 1.0);
    s->set_e(1, 1.0);
    const double shell2 = 1.4 * ses_shell::kSpFluxR * ses_shell::kSpFluxR;
    int outside = 0;
    for (int frame = 0; frame < 400; ++frame) {  // 48 Bohr > any chord
        d.tick();
        d.run_frame();
        const int n = d.overlay_curve_count();
        for (int i = n - 2 * ses_shell::kSpFlux; i < n; ++i) {
            const float* head = d.overlay_curve(i).xyz;
            const double r2 = double{head[0]} * head[0] +
                              double{head[1]} * head[1] +
                              double{head[2]} * head[2];
            outside += r2 > shell2 * (1.0 + 1e-6);  // float heads
        }
    }
    EXPECT_EQ(outside, 0);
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
    d.init_compute(ctx, true);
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
        d.init_compute(ctx, true);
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

// The same refusal without a lost device (nothing latched, only the call's
// false): the staging copy (0) or the Bloch reduction behind it (1).
TEST(SpinsDirector, GpuRefusedSeedUploadKeepsTheSeed) {
    for (const bool exact : {false, true}) {
        for (const int refused : {0, 1}) {
            ses_vk::DeviceContext ctx;
            const ses_vk::Boot boot = ctx.create(false);
            if (boot == ses_vk::Boot::no_driver) {
                GTEST_SKIP() << "no Vulkan driver";
            }
            ASSERT_EQ(boot, ses_vk::Boot::ok);
            ses_shell::SpinsDirector d;
            ses_shell::SpinsApi* s = d.spins();
            d.init_compute(ctx, true);
            s->set_exact(exact);
            d.run_frame();
            ASSERT_LT(s->magnetization(), 0.9) << "random boot seed";

            ctx.fault.begin_fail_after = refused;
            s->seed_ferro();
            EXPECT_LT(ctx.fault.begin_fail_after, 0) << "fault not consumed";
            ctx.fault.begin_fail_after = -1;
            EXPECT_FALSE(ctx.device_lost);
            d.run_frame();
            EXPECT_NEAR(s->magnetization(), 1.0, 1e-9)
                << "exact " << exact << ", refused begin " << refused;
            d.release_gpu();
        }
    }
}

void one_frame(ses_shell::SpinsDirector& d) {
    d.tick();
    d.run_frame();
}

// Largest distance between the two scenes' arrow tips, in sphere radii.
double arrow_gap(const ses_shell::SpinsDirector& a,
                 const ses_shell::SpinsDirector& b) {
    double gap = 0.0;
    for (int site = 0; site < ses_shell::kSlN * ses_shell::kSlN; ++site) {
        const float* p = a.overlay_curve(3 * site + 2).xyz + 3;
        const float* q = b.overlay_curve(3 * site + 2).xyz + 3;
        gap = std::max(gap, std::hypot(static_cast<double>(p[0] - q[0]),
                                       static_cast<double>(p[1] - q[1]),
                                       static_cast<double>(p[2] - q[2])));
    }
    return gap / ses_shell::kSlR;
}

// A refused step batch evolved nothing: the frame is carried by the CPU from
// the last GPU state, so the clock never runs ahead of the spins. Exact mode
// keeps its entanglement (the device still answers a download).
TEST(SpinsDirector, GpuRefusedStepBatchIsCarriedByTheCpu) {
    for (const bool exact : {false, true}) {
        ses_vk::DeviceContext ctx;
        const ses_vk::Boot boot = ctx.create(false);
        if (boot == ses_vk::Boot::no_driver) {
            GTEST_SKIP() << "no Vulkan driver";
        }
        ASSERT_EQ(boot, ses_vk::Boot::ok);
        ses_shell::SpinsDirector gpu;
        ses_shell::SpinsDirector cpu;  // reference: never sees a device
        gpu.init_compute(ctx, true);
        for (ses_shell::SpinsDirector* d : {&gpu, &cpu}) {
            d->set_exact(exact);
            if (exact) {
                d->seed_neel();
            } else {
                d->seed_ferro();
            }
            d->set_time_scale(16);
            one_frame(*d);
        }
        const double before = cpu.arrow_mean();
        ASSERT_LT(arrow_gap(gpu, cpu), 5e-3) << "healthy frame";

        ctx.fault.begin_fail_after = 0;
        one_frame(gpu);
        EXPECT_LT(ctx.fault.begin_fail_after, 0) << "fault not consumed";
        ctx.fault.begin_fail_after = -1;
        EXPECT_FALSE(ctx.device_lost);
        one_frame(cpu);
        EXPECT_EQ(gpu.sim_time(), cpu.sim_time());
        EXPECT_LT(arrow_gap(gpu, cpu), 5e-3) << "exact " << exact;
        if (exact) {
            EXPECT_LT(cpu.arrow_mean(), before - 0.01)
                << "the reference must entangle in the refused frame";
        }
        gpu.release_gpu();
    }
}

// After a loss the shell halts: the rest of the frame is nobody's.
TEST(SpinsDirector, TheClockStopsWithTheDevice) {
    for (const bool exact : {false, true}) {
        SCOPED_TRACE(exact);
        ses_vk::DeviceContext ctx;
        const ses_vk::Boot boot = ctx.create(false);
        if (boot == ses_vk::Boot::no_driver) {
            GTEST_SKIP() << "no Vulkan driver";
        }
        ASSERT_EQ(boot, ses_vk::Boot::ok);
        ses_shell::SpinsDirector d;
        d.init_compute(ctx, true);
        d.set_exact(exact);
        one_frame(d);
        ASSERT_TRUE(d.steps_on_gpu());
        const double before = d.sim_time();
        ASSERT_GT(before, 0.0);
        ctx.fault.submit_fail_after = 0;
        one_frame(d);
        EXPECT_TRUE(ctx.device_lost) << "fault not consumed";
        EXPECT_EQ(d.sim_time(), before);
        d.release_gpu();
    }
}

TEST(SpinsDirector, GpuRefusedMeanFieldMeasurementIsNotReportedAsMeasured) {
    ses_vk::DeviceContext ctx;
    const ses_vk::Boot boot = ctx.create(false);
    if (boot == ses_vk::Boot::no_driver) {
        GTEST_SKIP() << "no Vulkan driver";
    }
    ASSERT_EQ(boot, ses_vk::Boot::ok);
    ses_shell::SpinsDirector d;
    ses_shell::SpinsApi* s = d.spins();
    d.init_compute(ctx, true);
    s->seed_ferro();  // +x, across the measured axis B = +z

    ctx.fault.begin_fail_after = 0;
    d.measure_now();
    EXPECT_LT(ctx.fault.begin_fail_after, 0) << "fault not consumed";
    ctx.fault.begin_fail_after = -1;
    EXPECT_FALSE(ctx.device_lost);
    EXPECT_EQ(d.title_text().find("measured:"), std::string::npos)
        << d.title_text();
    EXPECT_NEAR(s->magnetization(), 1.0, 1e-5);

    d.measure_now();
    EXPECT_NE(d.title_text().find("measured:"), std::string::npos)
        << d.title_text();
    d.release_gpu();
}

// alpha = R dt = 400: the order must follow the Bessel edge (alpha^(1/3) wide);
// ceil(alpha) + 24 terms lose 2.4e-4. The Neel state has zero energy at J = 0,
// so its amplitude stays 1.
TEST(SpinEngine, LongChebyshevStepSumsTheWholeSeries) {
    ses_vk::DeviceContext ctx;
    const ses_vk::Boot boot = ctx.create(false);
    if (boot == ses_vk::Boot::no_driver) {
        GTEST_SKIP() << "no Vulkan driver";
    }
    ASSERT_EQ(boot, ses_vk::Boot::ok);
    ses_vk::SpinEngine eng;
    ASSERT_TRUE(eng.initialize(ctx));
    std::size_t neel = 0;
    for (int i = 0; i < ses::kExactSites; ++i) {
        if (((i % ses::kExactSide + i / ses::kExactSide) & 1) != 0) {
            neel |= std::size_t{1} << i;
        }
    }
    std::vector<std::complex<double>> c(eng.dim());
    c[neel] = 1.0;
    const double dt = 50.0;  // R = 8 |B|
    eng.set_params(0.0, 0.0, 1.0, 0.0, dt);
    ASSERT_TRUE(eng.upload(c));
    ASSERT_TRUE(eng.chebyshev_step(dt));
    ASSERT_TRUE(eng.download_state());
    EXPECT_NEAR(eng.state()[2 * neel], 1.0, 1e-5);
    EXPECT_NEAR(eng.state()[2 * neel + 1], 0.0, 1e-5);
}

// Only a missing driver may skip the GPU harness: an instance a working
// loader refuses is a broken setup.
TEST(DeviceContext, RefusedInstanceIsAnErrorNotAMissingDriver) {
    {
        ses_vk::DeviceContext probe;
        if (probe.create(false) == ses_vk::Boot::no_driver) {
            GTEST_SKIP() << "no Vulkan driver";
        }
    }
    ses_vk::DeviceContext ctx;
    EXPECT_EQ(ctx.create_instance(false, {"VK_SES_no_such_extension"}),
              ses_vk::Boot::error);
}

// Reset restarts the drive on e1 whenever RF was switched on: the same Reset
// must not give a spin lock or a full Rabi flip by the moment L was pressed.
TEST(SpinDirector, ResetRestartsTheRfPhase) {
    const auto flip_after_reset = [](int ticks_before_rf) {
        ses_shell::SpinDirector d;
        ses_shell::SpinApi* s = d.spin();
        const auto run = [&d, s](long ticks) {
            double peak = 0.0;
            for (long k = 0; k < ticks; ++k) {
                d.tick();
                d.run_frame();
                peak = std::max(peak, std::abs(s->bloch_z()));
            }
            return peak;
        };
        run(ticks_before_rf);
        s->toggle_rf();
        d.reset_simulation();
        EXPECT_TRUE(s->rf_on());
        return run(std::lround(kPi / ses_shell::kSpRfB1 / kTickDt));
    };
    const double at_start = flip_after_reset(0);
    EXPECT_LT(at_start, 0.05);  // boot spin +x on the e1 drive: spin lock
    const int quarter_turn =
        static_cast<int>(std::lround(0.5 * kPi / ses_shell::kSpB0 / kTickDt));
    EXPECT_NEAR(flip_after_reset(quarter_turn), at_start, 1e-12);
}

}  // namespace
