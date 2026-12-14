// Pacing contracts: set_real_time() restores time_scale() == 1 on every
// director family, catch-up ticks drop, display effects age in wall ticks.

#include <gtest/gtest.h>

#include <cmath>
#include <string>

import ses.grid;
import ses.photon_display;
import ses.potential;
import ses.scenario;
import ses.scenario.base_director;
import ses.scenario.tunneling1d_director;
import ses.scenario.doubleslit2d_director;
import ses.scenario.hydrogen_director;
import ses.simulation;
import ses.vec;
import ses.vk.device;

namespace {

constexpr int k6HPlus5 = ses_shell::kNumStates - 1;  // E = -1/72 Ha
static_assert(ses_shell::state_n(k6HPlus5) == 6 &&
              ses_shell::kStateSpec[k6HPlus5].l == 5 &&
              ses_shell::kStateSpec[k6HPlus5].m == 5);

TEST(TimeScaleRealTime, Line1dFamilyRestoresUnitScale) {
    ses_shell::Tunneling1DDirector d;
    d.set_time_scale(16);
    ASSERT_EQ(d.time_scale(), 16);
    d.set_real_time();
    EXPECT_EQ(d.time_scale(), 1);
}

// Derives ScenarioDirector directly, with a time_scale_ of its own.
TEST(TimeScaleRealTime, Lattice2dFamilyRestoresUnitScale) {
    ses_shell::DoubleSlit2DDirector d;
    d.set_time_scale(16);
    ASSERT_EQ(d.time_scale(), 16);
    d.set_real_time();
    EXPECT_EQ(d.time_scale(), 1);
}

// The pacing invariants every director shares.

TEST(TickPacing, DialClampsToOneThroughSixteen) {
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

// A jump's flash and streak on a scene that steps nothing.
class PhotonProbe final : public ses_shell::BaseDirector {
public:
    PhotonProbe() : BaseDirector(make()) {}
    void emit() {
        photon_streaks_.spawn(
            ses::PhotonRecord{ses::Vec3d{0.0, 0.0, 1.0}, +1},
            ses::kPhotonRefDeltaE);
        flash_ticks_ = ses_shell::kBaseFlashTicks;
    }
    int streak_age() const {
        const ses::PhotonFlightPool::Flight* f = photon_streaks_.pool.active(0);
        return f == nullptr ? -1 : f->age_frames;
    }

protected:
    ses::WavepacketSimulation remake_simulation() const override {
        return make();
    }
    const char* scene_name() const override { return "photon probe"; }

private:
    static ses::WavepacketSimulation make() {
        const ses::Grid1D axis{-8.0, 8.0, 8};
        const ses::Grid3D grid{axis, axis, axis};
        return ses::WavepacketSimulation{ses::WavepacketSimulation::Config{
            .grid = grid,
            .potential = ses::harmonic_potential(grid, 0.25, ses::Vec3d{}),
            .r0 = ses::Vec3d{},
            .sigma = ses::Vec3d{2.0, 2.0, 2.0},
            .k0 = ses::Vec3d{},
            .dt = 0.04}};
    }
};

// Flash and streak live in 16 ms ticks, not in rendered frames: a 20 Hz frame
// ages them by 3, a second frame within one tick redraws them as they are.
TEST(DisplayTicks, AgeTheStreakAndTheFlashByElapsedTime) {
    PhotonProbe d;
    d.emit();
    d.run_frame();  // a caller that never reports ticks: one per frame
    EXPECT_EQ(d.streak_age(), 1);
    d.set_display_ticks(3);
    d.run_frame();
    EXPECT_EQ(d.streak_age(), 4);
    const float full = d.next_flash_intensity();
    EXPECT_FLOAT_EQ(d.next_flash_intensity() / full, 22.0f / 25.0f);
    d.set_display_ticks(0);
    d.run_frame();
    EXPECT_EQ(d.streak_age(), 4);
    EXPECT_EQ(d.overlay_curve_count(), 1);
    const float held = d.next_flash_intensity();
    EXPECT_EQ(d.next_flash_intensity(), held);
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
    h->debug_prepare_superposition(ses_shell::kP2Z, k6HPlus5);
    const double peak_super = d.peak();
    ASSERT_GT(peak_super, 1e-3);
    h->measure_energy_now();
    d.run_frame();
    EXPECT_GT(std::abs(d.peak() - peak_super), 0.8 * peak_super);

    // Partial m measurement of an ionized 6h_+5: the continuum sentinel.
    bool hit_continuum = false;
    for (int attempt = 0; attempt < 6; ++attempt) {
        h->debug_prepare_state(k6HPlus5);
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
    EXPECT_EQ(h->last_partial_outcome(), ses_shell::kPartialOutcomeContinuum);

    d.release_gpu();
}

}  // namespace
