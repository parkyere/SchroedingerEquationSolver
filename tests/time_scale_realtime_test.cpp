// RED: set_real_time() must restore time_scale()==1 on every director family.
// Root cause: set_real_time never touched time_scale_ (1D/2D overrides no-ops,
// base only flips stepping_) -> slider x16 stayed sticky.

#include <gtest/gtest.h>

#include <cmath>
#include <string>

import ses.scenario;
import ses.scenario.tunneling1d_director;
import ses.scenario.doubleslit2d_director;
import ses.scenario.hydrogen_director;
import ses.vk.device;

namespace {

// 1D family: set_real_time was a pure no-op here (override did nothing).
TEST(TimeScaleRealTime, Line1dFamilyRestoresUnitScale) {
    ses_shell::Tunneling1DDirector d;
    d.set_time_scale(16);
    ASSERT_EQ(d.time_scale(), 16);
    d.set_real_time();
    EXPECT_EQ(d.time_scale(), 1);
}

// Leaf-local time_scale_ copy (derives ScenarioDirector directly).
TEST(TimeScaleRealTime, Lattice2dFamilyRestoresUnitScale) {
    ses_shell::DoubleSlit2DDirector d;
    d.set_time_scale(16);
    ASSERT_EQ(d.time_scale(), 16);
    d.set_real_time();
    EXPECT_EQ(d.time_scale(), 1);
}

// The shared pacing invariants themselves (formerly copy-pasted per director).

TEST(TickPacing, DialClampsToTheHistoricalRange) {
    EXPECT_EQ(ses_shell::clamp_time_scale(0), 1);
    EXPECT_EQ(ses_shell::clamp_time_scale(-5), 1);
    EXPECT_EQ(ses_shell::clamp_time_scale(1), 1);
    EXPECT_EQ(ses_shell::clamp_time_scale(16), 16);
    EXPECT_EQ(ses_shell::clamp_time_scale(99), 16);
}

TEST(TickPacing, CatchUpTicksDropInsteadOfBundling) {
    EXPECT_EQ(ses_shell::pending_after_tick(0, 16), 16);
    // Un-consumed pending from a stalled frame must NOT stack up.
    EXPECT_EQ(ses_shell::pending_after_tick(16, 16), 16);
    EXPECT_EQ(ses_shell::pending_after_tick(3, 8), 8);
    EXPECT_EQ(ses_shell::pending_after_tick(0, 1), 1);
}

TEST(HydrogenResetAndRotate, ResetClearsStaticElectricFieldAndPausedRotateStagesDisplay) {
    ses_shell::HydrogenDirector d;
    ses_shell::HydrogenApi* h = d.hydrogen();
    ASSERT_NE(h, nullptr);
    h->set_efield_e0(0.04);
    ASSERT_DOUBLE_EQ(h->efield_e0(), 0.04);
    d.reset_simulation();
    EXPECT_DOUBLE_EQ(h->efield_e0(), 0.0);

    (void)d.take_volume_dirty();
    h->rotate_state(0, 0.5);
    EXPECT_TRUE(d.take_volume_dirty());
}

TEST(HydrogenResetAndRotate, PausedMutationsDirtyTitleUpdatePeakAndSeparateContinuumFromMMinusOne) {
    ses_vk::DeviceContext ctx;
    const ses_vk::Boot boot = ctx.create(false);
    if (boot == ses_vk::Boot::no_driver) {
        GTEST_SKIP() << "no Vulkan driver";
    }
    ASSERT_EQ(boot, ses_vk::Boot::ok);

    ses_shell::HydrogenDirector d;
    ses_shell::HydrogenApi* h = d.hydrogen();
    ASSERT_NE(h, nullptr);
    d.init_compute(ctx, true, 0);
    if (!d.gpu_ok()) {
        d.release_gpu();
        GTEST_SKIP() << "256^3 GPU engine unavailable";
    }
    for (int f = 0; f < 500 && !d.scene_ready(); ++f) {
        d.run_frame();
    }
    ASSERT_TRUE(d.scene_ready());

    // Direct API controls invoked by panel buttons while paused must dirty title.
    (void)d.take_title_dirty();
    h->set_relaxing();
    EXPECT_TRUE(d.take_title_dirty());
    d.set_real_time();

    (void)d.take_title_dirty();
    h->toggle_decay();
    EXPECT_TRUE(d.take_title_dirty());

    (void)d.take_title_dirty();
    h->toggle_laser();
    EXPECT_TRUE(d.take_title_dirty());
    h->set_laser_axis(ses_shell::LaserAxis::Off);

    (void)d.take_title_dirty();
    h->set_efield_e0(0.02);
    EXPECT_TRUE(d.take_title_dirty());
    (void)d.take_title_dirty();
    h->toggle_efield_axis();
    EXPECT_TRUE(d.take_title_dirty());
    h->set_efield_e0(0.0);

    (void)d.take_title_dirty();
    h->set_bfield_b(0.05);
    EXPECT_TRUE(d.take_title_dirty());
    (void)d.take_title_dirty();
    h->toggle_bfield_axis();
    EXPECT_TRUE(d.take_title_dirty());
    h->set_bfield_b(0.0);
    h->set_decay(false);

    // Paused energy collapse on cusp-free (2p_z + 6h_+5)/sqrt(2) must
    // immediately refresh peak() to the collapsed eigenstate (~2x on 2p_z or
    // ~1e-3x on 6h_+5) instead of holding the pre-collapse superposition peak.
    h->debug_prepare_superposition(3, 90);
    const double peak_super = d.peak();
    ASSERT_GT(peak_super, 1e-3);
    h->measure_energy_now();
    d.run_frame();
    EXPECT_GT(std::abs(d.peak() - peak_super), 0.8 * peak_super);

    // Partial m measurement: continuum ("outside tracked manifold") sentinel
    // must stay disjoint from valid magnetic quantum numbers m in [-5, +5]
    // (specifically m = -1).
    h->debug_prepare_state(90);  // 6h_+5 (weakly bound, E = -1/72 Ha)
    h->set_efield_e0(0.10);
    d.set_time_scale(16);
    for (int f = 0; f < 25; ++f) {
        d.tick();
        d.run_frame();
    }
    h->set_efield_e0(0.0);
    d.set_time_scale(1);
    bool hit_continuum = false;
    for (int attempt = 0; attempt < 6; ++attempt) {
        h->debug_prepare_state(90);
        h->set_efield_e0(0.10);
        d.set_time_scale(16);
        for (int f = 0; f < 25; ++f) {
            d.tick();
            d.run_frame();
        }
        h->set_efield_e0(0.0);
        h->measure_m_now();
        d.run_frame();
        if (d.title_text().find("outside tracked manifold") !=
            std::string::npos) {
            hit_continuum = true;
            break;
        }
    }
    ASSERT_TRUE(hit_continuum);
    EXPECT_LT(h->last_partial_outcome(), -5);

    d.release_gpu();
}

}  // namespace
