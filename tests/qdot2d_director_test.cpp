// Qdot2DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <cmath>
#include <string>

import ses.scenario.qdot2d_director;

namespace {

// The lattice is in Landau gauge (A_x = +B y). A packet gathered AT REST at
// r0 is the displaced Fock-Darwin ground state, energy Omega + w0^2 r0^2/2;
// a real Gaussian there carries the mechanical momentum pi_x = -B y0 (plus a
// breathing excitation B^2/(8 Omega)), i.e. +4.6 Ha at y0 = 5, B = 0.6.
TEST(Qdot2DDirector, GrabGathersAPacketAtRest) {
    ses_shell::Qdot2DDirector d;
    ses_shell::QdotApi* q = d.qdot();
    ASSERT_NE(q, nullptr);
    const double y0 = 5.0;
    q->begin_grab(0.0, y0);
    q->update_grab(1.0);
    q->end_grab();
    const double w0 = q->omega0();
    const double expected = q->energy_pred() + 0.5 * w0 * w0 * y0 * y0;
    EXPECT_NEAR(q->energy_meas(), expected, 0.05)
        << "B = " << q->field() << ", Omega = " << q->energy_pred();
}

// The spectrum strip is indexed through the virtual API: an index outside
// [0, spectrum_count()) reads 0 instead of past the strip.
TEST(Qdot2DDirector, SpectrumOutsideTheStripReadsZero) {
    ses_shell::Qdot2DDirector d;
    ses_shell::QdotApi* q = d.qdot();
    ASSERT_NE(q, nullptr);
    q->begin_grab(0.0, 3.0);  // a settled packet (the boot state is relaxing)
    q->end_grab();
    const int n = q->spectrum_count();
    ASSERT_GT(n, 0);
    for (const int i : {-1, n}) {
        EXPECT_EQ(q->spectrum_ev(i), 0.0) << "i = " << i;
        EXPECT_EQ(q->spectrum_weight(i), 0.0) << "i = " << i;
    }
}

TEST(Qdot2DDirector, RelaxationPacingIsDecoupledFromRealTimeScaleAndCancelsGrab) {
    ses_shell::Qdot2DDirector d1;
    ses_shell::Qdot2DDirector d16;
    ASSERT_TRUE(d1.qdot()->relaxing());
    ASSERT_TRUE(d16.qdot()->relaxing());
    d1.set_time_scale(1);
    d16.set_time_scale(16);
    d1.tick();
    d1.run_frame();
    d16.tick();
    d16.run_frame();
    EXPECT_DOUBLE_EQ(d1.qdot()->energy_meas(), d16.qdot()->energy_meas());

    d1.qdot()->begin_grab(0.0, 3.0);
    ASSERT_TRUE(d1.qdot()->grabbing());
    d1.qdot()->relax_ground();
    EXPECT_FALSE(d1.qdot()->grabbing());
    EXPECT_TRUE(d1.qdot()->relaxing());
}

TEST(Qdot2DDirector, StationaryGrabFreezesEvolutionAndDoesNotRemeshDisplay) {
    ses_shell::Qdot2DDirector d;
    ses_shell::QdotApi* q = d.qdot();
    ASSERT_NE(q, nullptr);
    q->begin_grab(0.0, 3.0);
    d.run_frame();
    (void)d.take_mesh_dirty();
    (void)d.take_volume_written();
    const double t0 = d.sim_time();
    d.tick();
    d.run_frame();
    EXPECT_DOUBLE_EQ(d.sim_time(), t0);
    EXPECT_FALSE(d.take_mesh_dirty());
    EXPECT_FALSE(d.take_volume_written());

    q->relax_ground();
    ASSERT_TRUE(q->relaxing());
    d.set_time_scale(16);
    d.set_real_time();
    EXPECT_FALSE(q->relaxing());
    EXPECT_EQ(d.time_scale(), 1);
}

// a|0> = 0: the relaxed lattice ground keeps a ~1e-5 residual (Strang bias),
// which normalized is a band-edge state hundreds of eV up, not a rung.
TEST(Qdot2DDirector, LadderDownFromTheRelaxedGroundIsRefused) {
    ses_shell::Qdot2DDirector d;
    ses_shell::QdotApi* q = d.qdot();
    ASSERT_NE(q, nullptr);
    q->set_omega0(1.0);  // the stiffest dot relaxes fastest
    q->set_field(0.0);
    for (int t = 0; t < 400 && q->relaxing(); ++t) {
        d.tick();
        d.run_frame();
    }
    ASSERT_FALSE(q->relaxing());
    const double ground = q->energy_meas();
    EXPECT_NEAR(ground, 1.0, 0.03);
    EXPECT_FALSE(q->ho_ladder(false));
    EXPECT_NEAR(q->energy_meas(), ground, 1e-12);
    // A real rung still comes down.
    ASSERT_TRUE(q->ho_ladder(true));
    EXPECT_NEAR(q->energy_meas() - ground, 1.0, 0.05);
    EXPECT_TRUE(q->ho_ladder(false));
    EXPECT_NEAR(q->energy_meas(), ground, 0.05);
}

// A full-strength gather leaves the analytic packet at rest at (x, 0).
void put_packet(ses_shell::QdotApi& q, double x) {
    q.begin_grab(x, 0.0);
    q.update_grab(1.0);
    q.end_grab();
}

// Central-difference a-dag amplifies band-edge round-off every rung: the climb
// must stop while a rung is still one quantum, not show the noise it ends in.
TEST(Qdot2DDirector, LadderUpStopsWhileARungIsStillOneQuantum) {
    ses_shell::Qdot2DDirector d;
    ses_shell::QdotApi* q = d.qdot();
    ASSERT_NE(q, nullptr);
    q->set_field(0.0);
    put_packet(*q, 0.0);  // the ground
    const double w0 = q->omega0();
    double e = q->energy_meas();
    ASSERT_NEAR(e, w0, 0.01 * w0);
    int climbed = 0;
    while (climbed < 40 && q->ho_ladder(true)) {
        ++climbed;
        const double next = q->energy_meas();
        EXPECT_NEAR(next - e, w0, 0.05 * w0) << "rung " << climbed;
        e = next;
    }
    EXPECT_GE(climbed, 15);
    EXPECT_LT(climbed, 40);
    EXPECT_NE(d.title_text().find("refused"), std::string::npos)
        << d.title_text();
}

// Same ceilings as the Landau ladder: the energy ceiling (0.30/h^2 = 49 Ha) for
// a stiff dot, the box for a soft one.
TEST(Qdot2DDirector, LadderUpRefusesPastTheBandAndTheBox) {
    ses_shell::Qdot2DDirector d;
    ses_shell::QdotApi* q = d.qdot();
    ASSERT_NE(q, nullptr);
    q->set_field(0.0);
    struct Case {
        double w0, x;
    };
    for (const Case& c : {Case{1.0, 10.0}, Case{0.2, 16.0}}) {
        q->set_omega0(c.w0);
        put_packet(*q, c.x);
        const double e = q->energy_meas();
        EXPECT_FALSE(q->ho_ladder(true)) << "w0 = " << c.w0;
        EXPECT_EQ(q->energy_meas(), e) << "a refusal keeps the state";
    }
}

// F launches the displaced GROUND, whatever is on stage: repeated presses used
// to push the current state out of the box (psi = 0 after 11).
TEST(Qdot2DDirector, DisplaceLaunchesTheSameCoherentStateEveryTime) {
    ses_shell::Qdot2DDirector d;
    ses_shell::QdotApi* q = d.qdot();
    ASSERT_NE(q, nullptr);
    ASSERT_TRUE(d.handle_key('F'));  // the boot relax has not converged
    EXPECT_FALSE(q->relaxing());
    const double w0 = q->omega0();
    const double x0 = ses_shell::kQd2dDisplace;
    const double first = q->energy_meas();
    EXPECT_NEAR(first, q->energy_pred() + 0.5 * w0 * w0 * x0 * x0, 0.05);
    for (int k = 0; k < 11; ++k) {
        ASSERT_TRUE(d.handle_key('F'));
    }
    EXPECT_NEAR(q->energy_meas(), first, 1e-12);
}

}  // namespace
