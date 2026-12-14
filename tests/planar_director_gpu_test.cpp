// PlanarEngine contract: a GPU batch the device refuses without a loss did not
// run, so the CPU runs it -- or the clock advances over a frozen psi. Each case
// compares a refused frame with a director that never had a device. After a loss
// nothing runs: the shell halts.

#include <gtest/gtest.h>

#include <cmath>

import ses.scenario.billiard2d_director;
import ses.scenario.corral2d_director;
import ses.scenario.doubleslit2d_director;
import ses.scenario.landau2d_director;
import ses.scenario.qdot2d_director;
import ses.scenario.qpc2d_director;
import ses.vec;
import ses.vk.device;

namespace {

class PlanarDirectorGpu : public ::testing::Test {
protected:
    void SetUp() override {
        const ses_vk::Boot booted = ctx.create(false);
        if (booted == ses_vk::Boot::no_driver) {
            GTEST_SKIP() << "no Vulkan driver";
        }
        ASSERT_EQ(booted, ses_vk::Boot::ok);
    }
    ses_vk::DeviceContext ctx;
};

void one_frame(ses_shell::ScenarioDirector& d) {
    d.tick();
    d.run_frame();
}

// <x^2 + y^2> of the drawn |psi|^2 surface.
double drawn_r2(const ses_shell::Lattice2DDirectorBase& d) {
    double r2w = 0.0;
    double w = 0.0;
    for (const ses::Vec3d& v : d.mesh().vertices) {
        r2w += (v.x * v.x + v.y * v.y) * v.z;
        w += v.z;
    }
    return r2w / w;
}

// A full-strength gather leaves the analytic packet at rest at (x, 0).
void put_packet(ses_shell::QdotApi& q, double x) {
    q.begin_grab(x, 0.0);
    q.update_grab(1.0);
    q.end_grab();
}

TEST_F(PlanarDirectorGpu, QdotRunsARefusedBatchOnTheCpu) {
    ses_shell::Qdot2DDirector gpu;
    ses_shell::Qdot2DDirector cpu;
    const auto frame = [&] {
        gpu.tick();
        gpu.run_frame();
        cpu.tick();
        cpu.run_frame();
    };
    const auto refused_frame = [&] {
        frame();  // uploads psi: the next begin is the batch's own
        ctx.fault.begin = true;
        frame();
        EXPECT_FALSE(ctx.fault.begin) << "the batch must reach the device";
        ctx.fault.begin = false;
    };

    gpu.init_compute(ctx, true);
    refused_frame();  // relaxing
    EXPECT_NEAR(gpu.qdot()->energy_meas(), cpu.qdot()->energy_meas(), 1e-3);

    gpu.release_gpu();
    gpu.init_compute(ctx, true);
    put_packet(*gpu.qdot(), 8.0);
    put_packet(*cpu.qdot(), 8.0);
    refused_frame();  // real time
    const auto trail_x = [](const ses_shell::Qdot2DDirector& d) {
        const ses_shell::OverlayCurve c = d.overlay_curve(1);
        return c.count > 0 ? c.xyz[3 * (c.count - 1)] : 0.0f;
    };
    ASSERT_GT(trail_x(cpu), 7.0f);
    // One lost 8-step chunk is 3e-3 bohr here.
    EXPECT_NEAR(trail_x(gpu), trail_x(cpu), 5e-4f);
    gpu.release_gpu();
}

TEST_F(PlanarDirectorGpu, LandauRunsARefusedBatchOnTheCpu) {
    ses_shell::Landau2DDirector gpu;
    ses_shell::Landau2DDirector cpu;
    gpu.init_compute(ctx, true);  // uploads psi: the next begin is the batch's
    ctx.fault.begin = true;
    gpu.tick();
    gpu.run_frame();
    EXPECT_FALSE(ctx.fault.begin) << "the batch must reach the device";
    ctx.fault.begin = false;
    cpu.tick();
    cpu.run_frame();
    // One lost 8-step chunk is 0.03 bohr of orbit.
    EXPECT_NEAR(gpu.landau()->orbit_x(), cpu.landau()->orbit_x(), 1e-3);
    EXPECT_NEAR(gpu.landau()->orbit_y(), cpu.landau()->orbit_y(), 1e-3);
    gpu.release_gpu();
}

// gpu_ok() is about the picture, which is the CPU's here: this says who steps.
TEST_F(PlanarDirectorGpu, StepsOnGpuUntilTheFirstRefusal) {
    ses_shell::Landau2DDirector d;
    EXPECT_FALSE(d.steps_on_gpu());
    d.init_compute(ctx, true);
    EXPECT_TRUE(d.steps_on_gpu());
    ctx.fault.begin = true;
    d.tick();
    d.run_frame();
    ctx.fault.begin = false;
    EXPECT_FALSE(d.steps_on_gpu());
    d.release_gpu();
}

// Its projected seed may not be counted as relaxed.
TEST_F(PlanarDirectorGpu, CorralRunsARefusedRelaxBatchOnTheCpu) {
    ses_shell::Corral2DDirector gpu;
    ses_shell::Corral2DDirector cpu;
    gpu.init_compute(ctx, true);
    const auto frame = [&] {
        gpu.tick();
        gpu.run_frame();
        cpu.tick();
        cpu.run_frame();
    };
    frame();  // uploads the relax tables
    ctx.fault.begin_fail_after = 1;  // psi upload passes; the batch is refused
    frame();
    EXPECT_LT(ctx.fault.begin_fail_after, 0) << "the batch must reach the device";
    ctx.fault.begin_fail_after = -1;
    // One lost 20-step chunk changes P(inside) by 9e-5.
    EXPECT_NEAR(gpu.corral()->confinement(), cpu.corral()->confinement(), 2e-5);
    gpu.release_gpu();
}

// Refuses the second frame's first batch and compares the two surfaces.
template <class Director>
void expect_refused_frame_matches_the_cpu(ses_vk::DeviceContext& ctx,
                                          Director& gpu, Director& cpu) {
    one_frame(gpu);  // uploads psi: the next begin is the batch's own
    one_frame(cpu);
    const double before = drawn_r2(cpu);
    ctx.fault.begin = true;
    one_frame(gpu);
    EXPECT_FALSE(ctx.fault.begin) << "the batch must reach the device";
    ctx.fault.begin = false;
    one_frame(cpu);
    const double moved = std::abs(drawn_r2(cpu) - before);
    ASSERT_GT(moved, 0.05);
    EXPECT_NEAR(drawn_r2(gpu), drawn_r2(cpu), 0.02 * moved);
}

TEST_F(PlanarDirectorGpu, BilliardRunsARefusedBatchOnTheCpu) {
    ses_shell::Billiard2DDirector gpu;
    ses_shell::Billiard2DDirector cpu;
    gpu.init_compute(ctx, true);
    expect_refused_frame_matches_the_cpu(ctx, gpu, cpu);
    gpu.release_gpu();
}

TEST_F(PlanarDirectorGpu, CorralRunsARefusedRealTimeBatchOnTheCpu) {
    ses_shell::Corral2DDirector gpu;
    ses_shell::Corral2DDirector cpu;
    gpu.init_compute(ctx, true);
    gpu.corral()->fire_packet();
    cpu.corral()->fire_packet();
    expect_refused_frame_matches_the_cpu(ctx, gpu, cpu);
    gpu.release_gpu();
}

// The next frame's batch loses the device.
void lose_a_frame(ses_shell::ScenarioDirector& d, ses_vk::DeviceContext& ctx) {
    ASSERT_TRUE(d.steps_on_gpu());
    ctx.fault.submit_fail_after = 0;
    one_frame(d);
    EXPECT_TRUE(ctx.device_lost) << "the batch must reach the device";
}

template <class Director>
void expect_the_clock_stops(ses_vk::DeviceContext& ctx) {
    Director d;
    d.init_compute(ctx, true);
    if (ses_shell::CorralApi* c = d.corral()) {
        c->fire_packet();  // boots relaxing
    }
    if (ses_shell::QdotApi* q = d.qdot()) {
        put_packet(*q, 8.0);  // boots relaxing
    }
    one_frame(d);
    const double before = d.sim_time();
    ASSERT_GT(before, 0.0);
    lose_a_frame(d, ctx);
    EXPECT_EQ(d.sim_time(), before);
    d.release_gpu();
}

TEST_F(PlanarDirectorGpu, BilliardStopsWithTheDevice) {
    expect_the_clock_stops<ses_shell::Billiard2DDirector>(ctx);
}
TEST_F(PlanarDirectorGpu, CorralStopsWithTheDevice) {
    expect_the_clock_stops<ses_shell::Corral2DDirector>(ctx);
}
TEST_F(PlanarDirectorGpu, DoubleSlitStopsWithTheDevice) {
    expect_the_clock_stops<ses_shell::DoubleSlit2DDirector>(ctx);
}
TEST_F(PlanarDirectorGpu, LandauStopsWithTheDevice) {
    expect_the_clock_stops<ses_shell::Landau2DDirector>(ctx);
}
TEST_F(PlanarDirectorGpu, QdotStopsWithTheDevice) {
    expect_the_clock_stops<ses_shell::Qdot2DDirector>(ctx);
}
TEST_F(PlanarDirectorGpu, QpcStopsWithTheDevice) {
    expect_the_clock_stops<ses_shell::Qpc2DDirector>(ctx);
}

// Imaginary time has no clock: psi shows that no batch ran.
TEST_F(PlanarDirectorGpu, QdotStopsRelaxingWithTheDevice) {
    ses_shell::Qdot2DDirector d;
    d.init_compute(ctx, true);
    one_frame(d);
    const double before = d.qdot()->energy_meas();
    lose_a_frame(d, ctx);
    EXPECT_EQ(d.qdot()->energy_meas(), before);
    d.release_gpu();
}

// Its psi is cut to the disc before every batch; the batch leaks out again.
TEST_F(PlanarDirectorGpu, CorralStopsRelaxingWithTheDevice) {
    ses_shell::Corral2DDirector d;
    d.init_compute(ctx, true);
    one_frame(d);
    ASSERT_LT(d.corral()->confinement(), 1.0 - 1e-6);
    lose_a_frame(d, ctx);
    EXPECT_NEAR(d.corral()->confinement(), 1.0, 1e-12);
    d.release_gpu();
}

}  // namespace
