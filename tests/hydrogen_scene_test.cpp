// Hydrogen scene contracts: the CPU fallback's picture and title, keys pressed
// before init_compute, resets, and GPU work that did not run.

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

import ses.radial;
import ses.scenario;
import ses.scenario.atom_model;
import ses.scenario.hydrogen_director;
import ses.vk.device;

namespace {

using ses_shell::HydrogenDirector;

bool has(const std::string& s, const char* what) {
    return s.find(what) != std::string::npos;
}

// Only the CPU path reads the staged picture: a refused device owes one.
TEST(HydrogenSceneCpu, ARefusedDeviceStagesThePicture) {
    ses_vk::DeviceContext ctx;  // never created
    HydrogenDirector d;
    (void)d.take_volume_dirty();
    d.init_compute(ctx, false, 0);
    ASSERT_FALSE(d.gpu_ok());
    EXPECT_EQ(d.psi_staging().size(),
              2u * static_cast<std::size_t>(d.grid().size()));
    EXPECT_TRUE(d.take_volume_dirty());
}

// The relax title holds the last title tick's <H>: one at 256^3 costs ~0.7 s.
TEST(HydrogenSceneCpu, RelaxTitleShowsTheCadencedEnergy) {
    HydrogenDirector d;
    d.set_relaxing();
    const std::string at_entry = d.title_text();
    ASSERT_TRUE(has(at_entry, "relaxing->1s")) << at_entry;
    ASSERT_TRUE(has(at_entry, "E = ")) << at_entry;
    EXPECT_FALSE(has(at_entry, "E = 0.000")) << at_entry;
    d.tick();  // a step, not a title tick
    EXPECT_EQ(d.title_text(), at_entry);
}

TEST(AtomModelCpu, StateEnergyNeedsOnlyTheRadialSolve) {
    const ses_shell::RadialLevelSpec levels[] = {{0, 0}, {1, 0}};
    const ses_shell::StateSpec states[] = {{0, 0, 0, "1s"}, {1, 1, 0, "2p_z"}};
    const ses::RadialGrid rg{40.0, 1999};
    std::vector<double> v(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        v[static_cast<std::size_t>(i)] = -1.0 / rg.r(i);
    }
    ses_shell::AtomModel atom;
    atom.solve_radial_manifold(rg, v, states, 2, levels, 2);
    EXPECT_NEAR(atom.state_energy(0), -0.5, 1e-3);
    EXPECT_NEAR(atom.state_energy(1), -0.125, 1e-3);
}

struct Rig {
    ses_vk::DeviceContext ctx;
    HydrogenDirector d;

    bool boot() {
        if (ctx.create(false) != ses_vk::Boot::ok) {
            return false;
        }
        d.init_compute(ctx, true, 0);
        for (int f = 0; f < 500 && d.gpu_ok() && !d.scene_ready(); ++f) {
            d.run_frame();
        }
        return d.gpu_ok() && d.scene_ready();
    }
    ~Rig() { d.release_gpu(); }
};

// One booted scene for the suite; every test starts on a 1s in real time,
// paused, no field, no drive, no decay.
class HydrogenSceneGpu : public testing::Test {
protected:
    static void TearDownTestSuite() { rig_.reset(); }
    void SetUp() override {
        if (!rig_ || rig_->ctx.device_lost) {
            rig_.reset();
            rig_ = std::make_unique<Rig>();
            if (!rig_->boot()) {
                rig_.reset();
            }
        }
        if (!rig_) {
            GTEST_SKIP() << "256^3 GPU engine unavailable";
        }
        d().set_laser_axis(ses_shell::LaserAxis::Off);
        d().set_efield_e0(0.0);
        d().set_bfield_b(0.0);
        d().set_real_time();
        d().set_decay(false);
        d().debug_prepare_state(ses_shell::kS1);
    }
    void TearDown() override {
        if (rig_) {
            rig_->ctx.fault = {};
        }
    }

    static HydrogenDirector& d() { return rig_->d; }
    static ses_vk::DeviceContext& ctx() { return rig_->ctx; }
    static void frames(int n) {
        for (int f = 0; f < n; ++f) {
            d().tick();
            d().run_frame();
        }
    }
    // The next nine frames are plain batches.
    static void finish_title_tick() {
        (void)d().take_title_dirty();
        for (int f = 0; f < 10 && !d().take_title_dirty(); ++f) {
            frames(1);
        }
    }

private:
    static inline std::unique_ptr<Rig> rig_;
};

// One-shot begins f() takes.
template <typename F>
int begins_in(ses_vk::DeviceContext& ctx, F f) {
    constexpr int kFar = std::numeric_limits<int>::max();
    ctx.fault.begin_fail_after = kFar;
    f();
    return kFar - std::exchange(ctx.fault.begin_fail_after, -1);
}

// A photon emitted by the replaced state (an n = 6 -> 5 one flies 48 s) must
// not cross the new one, nor its flash light it.
TEST_F(HydrogenSceneGpu, ResetClearsThePhotonsInFlight) {
    d().debug_prepare_state(ses_shell::kP2Z);
    d().set_decay(true);
    d().set_time_scale(16);  // 6.4 au a title tick: a jump in 55% of them
    for (int f = 0; f < 600 && d().overlay_curve_count() == 0; ++f) {
        frames(1);
    }
    ASSERT_GT(d().overlay_curve_count(), 0);
    ASSERT_GT(d().next_flash_intensity(), 0.0f);
    d().reset_simulation();
    EXPECT_EQ(d().photon_count(), 0);
    EXPECT_EQ(d().overlay_curve_count(), 0);
    EXPECT_EQ(d().next_flash_intensity(), 0.0f);
    d().run_frame();
    EXPECT_EQ(d().overlay_curve_count(), 0);
}

// The clock (and the drive's phase with it) counts steps that ran.
TEST_F(HydrogenSceneGpu, ABatchThatDidNotRunAddsNoTime) {
    const auto refused_batch = [](const char* what) {
        finish_title_tick();
        const double t = d().sim_time();
        ctx().fault.begin = true;
        frames(1);
        ASSERT_FALSE(ctx().fault.begin) << what;
        EXPECT_EQ(d().sim_time(), t) << what;
        frames(1);
        EXPECT_NEAR(d().sim_time(), t + d().sim_dt(), 1e-9) << what;
    };
    d().set_bfield_b(0.08);
    refused_batch("magnetic");
    d().set_laser_axis(ses_shell::LaserAxis::Z);
    refused_batch("driven");
}

// A norm that was not read back is not a norm of zero.
TEST_F(HydrogenSceneGpu, AFailedNormReadoutKeepsTheLastOne) {
    finish_title_tick();
    for (int t = 0; t < 10; ++t) {
        d().tick();  // one title tick; its first begin is the norm's
    }
    ctx().fault.begin = true;
    d().run_frame();
    ASSERT_FALSE(ctx().fault.begin);
    EXPECT_FALSE(has(d().title_text(), "norm = 0.000000")) << d().title_text();
}

// The 6s reaches the absorber; the measured packet is normalized again.
TEST_F(HydrogenSceneGpu, MeasureRefreshesTheDisplayedNorm) {
    d().debug_prepare_state(ses_shell::k6S);
    d().set_time_scale(4);
    frames(20);
    ASSERT_FALSE(has(d().title_text(), "norm = 1.000000"))
        << d().title_text();
    d().measure_now();
    EXPECT_TRUE(has(d().title_text(), "norm = 1.000000")) << d().title_text();
}

// The orbital is in psi before its norm is read and scaled out: a failure there
// must not leave it behind.
TEST_F(HydrogenSceneGpu, AnExcitationThatFailedLeavesTheStateAlone) {
    const long long flushes = d().projection_audit().flushes;
    for (int nth = 0; nth < 4; ++nth) {
        SCOPED_TRACE(nth);
        ctx().fault.begin_fail_after = nth;
        d().excite_n3();
        ASSERT_EQ(ctx().fault.begin_fail_after, -1);
        EXPECT_EQ(d().projection_audit().flushes, flushes);
        EXPECT_NEAR(d().probe_population(ses_shell::kS1), 1.0, 0.01);
    }
}

TEST_F(HydrogenSceneGpu, AMeasurementThatFailedLeavesTheSuperposition) {
    d().debug_prepare_superposition(ses_shell::kS2, ses_shell::kP2Z);
    const std::uint64_t draw = d().projection_audit().rng_next;
    for (int nth = 1; nth <= 4; ++nth) {  // begin 0 is the deposit
        SCOPED_TRACE(nth);
        d().measure_energy_now();
        ctx().fault.begin_fail_after = nth;
        d().run_frame();
        ASSERT_EQ(ctx().fault.begin_fail_after, -1);
        EXPECT_EQ(d().projection_audit().rng_next, draw);
        EXPECT_NEAR(d().probe_population(ses_shell::kS2), 0.5, 0.01);
        EXPECT_NEAR(d().probe_population(ses_shell::kP2Z), 0.5, 0.01);
    }
}

TEST_F(HydrogenSceneGpu, ARotationThatFailedShowsNothingNew) {
    const auto shown = d().psi_volume_view();
    ctx().fault.begin = true;
    d().rotate_state(2, 0.5);
    ASSERT_FALSE(ctx().fault.begin);
    EXPECT_EQ(d().psi_volume_view(), shown);
}

// A found packet (kinetic 0.24 Ha, far out) is mostly continuum: that verdict
// needs the tracked part removed, whose norm is the begin after the deposit's.
TEST_F(HydrogenSceneGpu, AContinuumVerdictNeedsTheManifoldRemoved) {
    const auto found_packet = [] {
        d().debug_prepare_state(ses_shell::k6S);
        d().measure_now();
        d().run_frame();  // uploads it
    };
    d().reset_simulation();  // no outcome yet
    bool cancelled = false;
    for (int attempt = 0; attempt < 8 && !cancelled; ++attempt) {
        found_packet();
        const ses_shell::ProjectionAudit before = d().projection_audit();
        d().measure_l_now();
        ctx().fault.begin_fail_after = 1;
        d().run_frame();
        ASSERT_EQ(ctx().fault.begin_fail_after, -1);
        const ses_shell::ProjectionAudit after = d().projection_audit();
        ASSERT_NE(d().last_partial_outcome(),
                  ses_shell::kPartialOutcomeContinuum);
        cancelled = after.measures_cancelled == before.measures_cancelled + 1;
        if (cancelled) {
            EXPECT_EQ(after.rng_next, before.rng_next);  // no draw
        }
    }
    EXPECT_TRUE(cancelled);

    for (int attempt = 0; attempt < 4; ++attempt) {
        found_packet();
        d().measure_energy_now();
        ctx().fault.begin_fail_after = 1;
        d().run_frame();
        ASSERT_EQ(ctx().fault.begin_fail_after, -1);
        EXPECT_NE(d().last_measured_index(), -1) << "attempt " << attempt;
    }
}

// Keys reach the scene before the deferred init_compute.
TEST_F(HydrogenSceneGpu, ASurfaceChosenBeforeInitGetsItsBuffers) {
    HydrogenDirector early;
    early.toggle_view_mode();
    ASSERT_FALSE(early.cloud());
    early.init_compute(ctx(), true, 0);
    ASSERT_TRUE(early.gpu_ok());
    EXPECT_TRUE(early.cloud() || early.surface_vbuf() != nullptr);
    (void)early.take_volume_written();
    early.run_frame();  // the atlas montage shows in either view
    EXPECT_TRUE(early.take_volume_written());
    early.release_gpu();
}

TEST_F(HydrogenSceneGpu, AFailedAbsorberIsReported) {
    int begins = 0;
    {
        HydrogenDirector good;
        begins = begins_in(ctx(), [&] { good.init_compute(ctx(), true, 0); });
        ASSERT_TRUE(good.gpu_ok());
        EXPECT_FALSE(has(good.title_text(), "NO ABSORBER"));
        good.release_gpu();
    }
    HydrogenDirector bare;
    ctx().fault.begin_fail_after = begins - 1;  // the mask upload comes last
    bare.init_compute(ctx(), true, 0);
    ASSERT_EQ(ctx().fault.begin_fail_after, -1);
    ASSERT_TRUE(bare.gpu_ok());
    EXPECT_TRUE(has(bare.title_text(), "NO ABSORBER")) << bare.title_text();
    bare.release_gpu();
}

// No display volume to be had ends the GPU path: the picture staged there is
// still owed to the renderer.
TEST_F(HydrogenSceneGpu, AFailedDisplayVolumeLeavesTheStagedPictureDue) {
    int begins = 0;
    {
        HydrogenDirector good;
        good.init_compute(ctx(), true, 0);
        ASSERT_TRUE(good.gpu_ok());
        begins = begins_in(ctx(), [&] { good.run_frame(); });
        EXPECT_TRUE(good.gpu_ok());
        good.release_gpu();
    }
    HydrogenDirector d2;
    d2.init_compute(ctx(), true, 0);
    ASSERT_TRUE(d2.gpu_ok());
    (void)d2.take_volume_dirty();
    ctx().fault.begin_fail_after = begins - 2;  // its layout, then the write
    d2.run_frame();
    ASSERT_EQ(ctx().fault.begin_fail_after, -1);
    EXPECT_FALSE(d2.gpu_ok());
    EXPECT_TRUE(d2.take_volume_dirty());
    EXPECT_EQ(d2.psi_staging().size(),
              2u * static_cast<std::size_t>(d2.grid().size()));
    d2.release_gpu();
}

}  // namespace
