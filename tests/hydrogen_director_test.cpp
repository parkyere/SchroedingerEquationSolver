// Hydrogen scene contracts: field controls off the GPU path, relaxation under
// a static field, and the failure paths a one-shot GPU fault reaches.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numbers>
#include <string>

import ses.emission;
import ses.potential;
import ses.scenario;
import ses.scenario.atom_model;
import ses.scenario.hydrogen_director;
import ses.simulation;
import ses.vk.device;

namespace {

bool has(const std::string& s, const char* what) {
    return s.find(what) != std::string::npos;
}

// The number printed right after `label`; NaN when the label is absent.
double number_after(const std::string& s, const std::string& label) {
    const std::size_t at = s.find(label);
    return at == std::string::npos
               ? std::numeric_limits<double>::quiet_NaN()
               : std::strtod(s.c_str() + at + label.size(), nullptr);
}

TEST(HydrogenDirector, FieldsThatDoNotActAreNotClaimedOnTheCpuPath) {
    ses_vk::DeviceContext ctx;  // never created: the scene boots on the CPU
    ses_shell::HydrogenDirector d;
    ses_shell::HydrogenApi* h = d.hydrogen();
    h->set_efield_e0(0.04);  // moved before the GPU was asked for
    h->set_bfield_b(0.08);
    d.init_compute(ctx, false);
    ASSERT_FALSE(d.gpu_ok());
    EXPECT_EQ(h->efield_e0(), 0.0);
    EXPECT_EQ(h->bfield_b(), 0.0);
    h->set_efield_e0(0.04);
    h->set_bfield_b(0.08);
    EXPECT_EQ(h->efield_e0(), 0.0);
    EXPECT_EQ(h->bfield_b(), 0.0);
    const std::string title = d.title_text();
    EXPECT_FALSE(has(title, "E-field")) << title;
    EXPECT_FALSE(has(title, "B-field")) << title;
    EXPECT_FALSE(has(title, "emit P =")) << title;  // the force is a GPU readout
}

// A slider's text entry parses "nan", and a NaN potential destroys psi.
TEST(HydrogenDirector, FieldsRefuseANonFiniteValue) {
    ses_shell::HydrogenDirector d;
    ses_shell::HydrogenApi* h = d.hydrogen();
    h->set_efield_e0(0.04);
    h->set_bfield_b(-0.08);
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()}) {
        h->set_efield_e0(bad);
        h->set_bfield_b(bad);
        EXPECT_EQ(h->efield_e0(), 0.04);
        EXPECT_EQ(h->bfield_b(), -0.08);
    }
}

// l = 7, 8, 9 are k, l, m: spectroscopic notation skips j.
TEST(HydrogenDirector, SpectrumLogSkipsTheLetterJ) {
    ses_shell::AtomModel atom;
    testing::internal::CaptureStderr();
    atom.solve_radial_atom(80.0);
    const std::string log = testing::internal::GetCapturedStderr();
    EXPECT_TRUE(has(log, " 8k ")) << log;
    EXPECT_TRUE(has(log, "10m ")) << log;
    EXPECT_FALSE(has(log, " 8j ")) << log;
}

struct Rig {
    ses_vk::DeviceContext ctx;
    ses_shell::HydrogenDirector d;
    ses_shell::HydrogenApi* h = d.hydrogen();

    bool boot() {
        if (ctx.create(false) != ses_vk::Boot::ok) {
            return false;
        }
        d.init_compute(ctx, true);
        for (int f = 0; f < 500 && d.gpu_ok() && !d.scene_ready(); ++f) {
            d.run_frame();
        }
        return d.gpu_ok() && d.scene_ready();
    }
    ~Rig() { d.release_gpu(); }
};

// One booted scene for the suite (the atlas montage is most of the cost);
// rebuilt after a test that lost the device.
class HydrogenGpu : public testing::Test {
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
        h()->set_laser_axis(ses_shell::LaserAxis::Off);
        h()->set_efield_e0(0.0);
        h()->set_bfield_b(0.0);
        while (h()->efield_axis() != 2) {
            h()->toggle_efield_axis();
        }
        d().set_real_time();
        h()->set_decay(false);
        h()->debug_prepare_state(ses_shell::kS1);
    }
    static ses_shell::HydrogenDirector& d() { return rig_->d; }
    static ses_shell::HydrogenApi* h() { return rig_->h; }
    static ses_vk::DeviceContext& ctx() { return rig_->ctx; }
    static void frames(int n) {
        for (int f = 0; f < n; ++f) {
            d().tick();
            d().run_frame();
        }
    }

private:
    static inline std::unique_ptr<Rig> rig_;
};

TEST_F(HydrogenGpu, MetastableTwoSHasNoLifetimeOnTheTitle) {
    h()->set_decay(true);
    const std::string title = d().title_text();
    EXPECT_TRUE(has(title, "tau(2s)")) << title;
    EXPECT_FALSE(has(title, "tau(2s) 0.00e+00")) << title;
}

// r_ddot = -<grad V> - <v> x B and only the first term is read back.
TEST_F(HydrogenGpu, EmittedPowerIsWithheldWhileBIsOn) {
    EXPECT_TRUE(has(d().title_text(), "emit P ="));
    h()->set_bfield_b(0.08);
    ASSERT_TRUE(has(d().title_text(), "B-field"));
    EXPECT_FALSE(has(d().title_text(), "emit P =")) << d().title_text();
}

// A force read under B is no number once B is off either: n/a until the next
// title tick reads the field-free one.
TEST_F(HydrogenGpu, EmittedPowerReadUnderBIsNotShownAfterIt) {
    h()->set_bfield_b(0.08);
    frames(10);
    h()->set_bfield_b(0.0);
    EXPECT_FALSE(has(d().title_text(), "emit P =")) << d().title_text();
    frames(10);
    EXPECT_TRUE(has(d().title_text(), "emit P =")) << d().title_text();
}

// The driven half-kicks run in the tilted potential: both act.
TEST_F(HydrogenGpu, StaticFieldStaysOnTheTitleUnderTheLaser) {
    h()->set_efield_e0(0.02);
    h()->set_laser_axis(ses_shell::LaserAxis::Z);
    const std::string title = d().title_text();
    ASSERT_TRUE(has(title, "laser Z")) << title;
    EXPECT_TRUE(has(title, "E-field z: +0.0200")) << title;
}

// r_ddot = -(<grad V> + E0 cos(w t) e). A 1s feels no mean force, so at t = 0
// P = (2/3) alpha^3 E0^2.
TEST_F(HydrogenGpu, EmittedPowerCountsTheLaserField) {
    d().reset_simulation();  // t = 0
    h()->debug_prepare_state(ses_shell::kS1);
    h()->set_laser_axis(ses_shell::LaserAxis::Z);
    ASSERT_EQ(d().sim_time(), 0.0);
    for (int t = 0; t < 10; ++t) {
        d().tick();  // one title tick, read before its steps
    }
    d().run_frame();
    const std::string title = d().title_text();
    const double e0 = number_after(title, "E0 ");
    ASSERT_GT(e0, 0.01) << title;
    const double want = 2.0 / 3.0 * std::pow(ses::kFineStructureConstant, 3) *
                        e0 * e0;
    EXPECT_NEAR(number_after(title, "emit P = "), want, 0.02 * want) << title;
}

// The static field pulls too, though no nucleus carries it: a bare 1s in it
// radiates (2/3) alpha^3 E^2 before it polarizes.
TEST_F(HydrogenGpu, EmittedPowerCountsTheStaticField) {
    h()->set_efield_e0(0.04);
    for (int t = 0; t < 10; ++t) {
        d().tick();  // one title tick, read before its steps
    }
    d().run_frame();
    const std::string title = d().title_text();
    const double want = 2.0 / 3.0 *
                        std::pow(ses::kFineStructureConstant, 3) * 0.04 * 0.04;
    EXPECT_NEAR(number_after(title, "emit P = "), want, 0.02 * want) << title;
}

// Never instantiated: names protected members through a derived class.
struct HydrogenProbe : ses_shell::BaseDirector {
    // The psi that the next frame uploads and reads its power from.
    static const ses::Field3D& psi(ses_shell::BaseDirector& d) {
        EXPECT_TRUE((d.*(&HydrogenProbe::ensure_cpu_current))());
        return (d.*(&HydrogenProbe::sim_)).psi();
    }
};

// A 1s let go by a field sloshes. Its power is that of the nucleus's own pull;
// differences of the sampled V read it 31% low at h = 0.625.
TEST_F(HydrogenGpu, EmittedPowerIsTheNucleusOwnPull) {
    h()->set_efield_e0(0.1);
    frames(40);
    h()->set_efield_e0(0.0);
    const ses::Vec3d pull =
        ses::coulomb_mean_force(HydrogenProbe::psi(d()), ses::Vec3d{}, 1.0);
    d().run_frame();
    const std::string title = d().title_text();
    const double want = ses::larmor_power(pull);
    ASSERT_GT(want, 1e-10);
    EXPECT_NEAR(number_after(title, "emit P = "), want, 0.01 * want) << title;
}

// The carrier's 1s reference is the field-free grid ground state's: a 1s
// cooled under a field is another level.
TEST_F(HydrogenGpu, LaserCarrierIgnoresARelaxUnderAField) {
    const auto carrier = [] {
        h()->set_laser_axis(ses_shell::LaserAxis::Z);
        const double w = number_after(d().title_text(), "laser Z: w ");
        h()->set_laser_axis(ses_shell::LaserAxis::Off);
        return w;
    };
    h()->set_relaxing();
    frames(40);
    d().set_real_time();
    const double w_free = carrier();
    ASSERT_GT(w_free, 0.3);

    h()->set_efield_e0(0.1);
    h()->set_relaxing();
    frames(40);
    d().set_real_time();
    h()->set_efield_e0(0.0);
    EXPECT_NEAR(carrier(), w_free, 1e-3);
}

// |2,1,+-1> is an eigenstate of H, L^2 and L_z: measuring (n, l, m) returns
// it, and the next L_z agrees.
TEST_F(HydrogenGpu, EnergyMeasurementKeepsAnLzEigenstate) {
    h()->debug_prepare_state(ses_shell::kP2X);
    h()->measure_m_now();
    d().run_frame();
    const int m = h()->last_partial_outcome();
    ASSERT_EQ(std::abs(m), 1);
    for (int rep = 0; rep < 4; ++rep) {
        h()->measure_energy_now();
        d().run_frame();
        const int idx = h()->last_measured_index();
        ASSERT_GE(idx, 0);
        EXPECT_EQ(ses_shell::state_n(idx), 2);
        EXPECT_EQ(ses_shell::kStateSpec[idx].l, 1);
        EXPECT_EQ(ses_shell::kStateSpec[idx].m, m);
        EXPECT_TRUE(has(d().title_text(),
                        m > 0 ? "measured 2p m=+1" : "measured 2p m=-1"))
            << d().title_text();
        EXPECT_NEAR(h()->probe_population(ses_shell::kP2X), 0.5, 0.01);
        EXPECT_NEAR(h()->probe_population(ses_shell::kP2Y), 0.5, 0.01);
        h()->measure_m_now();
        d().run_frame();
        EXPECT_EQ(h()->last_partial_outcome(), m);
    }
}

// Only Cloud draws the display volume: no batch writes one (a completed write
// flips the double-buffered view) while the surface is up.
TEST_F(HydrogenGpu, SurfaceBatchesDoNotWriteTheDisplayVolume) {
    frames(2);
    const auto cloud_view = d().psi_volume_view();
    frames(1);
    EXPECT_NE(d().psi_volume_view(), cloud_view);

    d().toggle_view_mode();
    if (d().cloud()) {
        GTEST_SKIP() << "no VRAM for the surface buffers";
    }
    frames(2);  // the Cloud batch in flight lands
    const auto held = d().psi_volume_view();
    for (int f = 0; f < 3; ++f) {
        frames(1);
        EXPECT_EQ(d().psi_volume_view(), held) << "frame " << f;
    }
    d().toggle_view_mode();
    EXPECT_TRUE(d().cloud());
    EXPECT_NE(d().psi_volume_view(), held);  // Cloud is written on the way back
}

// <z> = -(alpha E + gamma E^3 / 6) = -0.253 a0 at E = 0.05 (alpha = 4.5,
// gamma = 1333); the box-seam well, 4 Ha deep, sits at z = -80.
TEST_F(HydrogenGpu, RelaxUnderAStaticFieldStaysOnTheAtom) {
    h()->set_efield_e0(0.05);
    h()->set_relaxing();
    frames(30);  // tau = 24
    EXPECT_NEAR(h()->mean_z(), -0.25, 0.07);
}

TEST_F(HydrogenGpu, ExcitedRelaxUnderAStaticFieldStaysOnTheAtom) {
    h()->set_efield_e0(0.02);
    h()->relax_to_excited();
    ASSERT_TRUE(has(d().title_text(), "relaxing->2p"));
    frames(30);
    EXPECT_LT(std::abs(h()->mean_z()), 10.0);
}

// The collapse flush onto the 1s cools in the 1s' tilt, whatever relax ran
// before it (at E = 0.1 the n = 2 tilt saturates inside the 1s, at 0.75 a0).
TEST_F(HydrogenGpu, CollapseFlushUnderAFieldForgetsTheLastRelaxTarget) {
    h()->set_efield_e0(0.1);
    const auto flushed_1s_z = [] {
        h()->debug_prepare_state(ses_shell::kS1);
        h()->measure_energy_now();
        d().run_frame();
        EXPECT_EQ(h()->last_measured_index(), ses_shell::kS1);
        return h()->mean_z();
    };
    const double z = flushed_1s_z();
    EXPECT_LT(z, -0.1);
    h()->relax_to_excited();
    frames(1);
    d().set_real_time();
    EXPECT_NEAR(flushed_1s_z(), z, 1e-3);
}

// Decay armed keeps the relax tables resident: a field changed while relaxing
// must replace them, in the relax that goes on and in the next one.
TEST_F(HydrogenGpu, RelaxFollowsAFieldChangedWhileRelaxing) {
    h()->set_decay(true);
    h()->set_relaxing();
    frames(2);
    h()->set_efield_e0(0.05);
    ASSERT_TRUE(has(d().title_text(), "real-time"));
    h()->set_relaxing();
    frames(20);
    EXPECT_NEAR(h()->mean_z(), -0.25, 0.07);

    h()->toggle_efield_axis();  // z -> x, the relax goes on
    ASSERT_TRUE(has(d().title_text(), "relaxing->1s"));
    frames(20);
    EXPECT_NEAR(h()->mean_x(), -0.25, 0.07);
    EXPECT_NEAR(h()->mean_z(), 0.0, 0.02);
}

TEST_F(HydrogenGpu, RotationTurnsACollapseNotYetUploaded) {
    h()->debug_prepare_state(ses_shell::kP2Z);
    d().measure_now();
    const double x = h()->mean_x();
    const double y = h()->mean_y();
    const double z = h()->mean_z();
    ASSERT_GT(std::hypot(x, y), 0.5) << "this draw cannot tell the two apart";
    h()->rotate_state(2, 0.5 * std::numbers::pi);  // (x, y) -> (-y, x)
    EXPECT_NEAR(h()->mean_x(), -y, 0.05);
    EXPECT_NEAR(h()->mean_y(), x, 0.05);
    EXPECT_NEAR(h()->mean_z(), z, 0.05);
}

// The montage owns the device state until the atlas is done: a rotation then
// would upload the boot packet over the orbital on show.
TEST(HydrogenGpuMontage, RotationLeavesTheOrbitalOnShow) {
    Rig rig;
    if (rig.ctx.create(false) != ses_vk::Boot::ok) {
        GTEST_SKIP() << "no GPU";
    }
    rig.d.init_compute(rig.ctx, true);
    if (!rig.d.gpu_ok()) {
        GTEST_SKIP() << "256^3 GPU engine unavailable";
    }
    rig.d.run_frame();  // the first orbital
    ASSERT_TRUE(rig.d.solving());
    const double peak = rig.d.peak();
    const auto shown = rig.d.psi_volume_view();
    rig.h->rotate_state(2, 0.5);
    EXPECT_EQ(rig.d.peak(), peak);
    EXPECT_EQ(rig.d.psi_volume_view(), shown);
}

TEST_F(HydrogenGpu, FailedDeflationSetEndsTheRelaxItReplaces) {
    h()->relax_to_excited();
    frames(2);
    ASSERT_TRUE(has(d().title_text(), "relaxing->2p"));
    ctx().fault.begin = true;  // the first lower state of the new set
    h()->relax_to_2s();
    ASSERT_FALSE(ctx().fault.begin);
    EXPECT_TRUE(has(d().title_text(), "real-time")) << d().title_text();
}

// A title tick begins: norm #0, mean force #1, deposit #2, damping #3, its
// norm #4. The norm H_eff removed is not ionization, read back or not.
TEST_F(HydrogenGpu, FailedNormAfterDampingIsNotIonization) {
    h()->set_decay(true);
    bool damped = false;
    for (int attempt = 0; attempt < 20 && !damped; ++attempt) {
        h()->debug_prepare_state(ses_shell::kP2Z);
        const long long photons = h()->photon_count();
        ctx().fault.begin_fail_after = 4;
        frames(10);  // one title tick
        damped = h()->photon_count() == photons &&
                 ctx().fault.begin_fail_after < 0;
        ctx().fault.begin_fail_after = -1;
    }
    ASSERT_TRUE(damped);
    EXPECT_LT(h()->ionized_fraction(), 0.005);
    h()->set_decay(false);
    frames(10);
    EXPECT_LT(h()->ionized_fraction(), 0.005);
}

TEST_F(HydrogenGpu, EnergyMeasurementThatCannotCollapsePsiIsCancelled) {
    h()->debug_prepare_state(ses_shell::kP2Z);
    const int outcome = h()->last_measured_index();
    const long long cancelled = d().projection_audit().measures_cancelled;
    h()->measure_energy_now();
    ctx().fault.submit_fail_after = 1;  // the deposit goes, the synthesis not
    d().run_frame();
    ASSERT_TRUE(ctx().device_lost);
    EXPECT_EQ(d().projection_audit().measures_cancelled, cancelled + 1);
    EXPECT_EQ(h()->last_measured_index(), outcome);
    EXPECT_FALSE(has(d().title_text(), "measured 2p")) << d().title_text();
}

TEST_F(HydrogenGpu, PartialMeasurementThatCannotRebuildPsiIsCancelled) {
    h()->debug_prepare_state(ses_shell::kP2Z);
    const int outcome = h()->last_partial_outcome();
    const long long cancelled = d().projection_audit().measures_cancelled;
    h()->measure_l_now();
    ctx().fault.submit_fail_after = 1;  // the deposit goes, the synthesis not
    d().run_frame();
    ASSERT_TRUE(ctx().device_lost);
    EXPECT_EQ(d().projection_audit().measures_cancelled, cancelled + 1);
    EXPECT_EQ(h()->last_partial_outcome(), outcome);
    EXPECT_FALSE(has(d().title_text(), "measured l=")) << d().title_text();
}

}  // namespace
