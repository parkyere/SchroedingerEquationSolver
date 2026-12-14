// Harmonic1DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <limits>
#include <string>

import ses.field;
import ses.grid;
import ses.ladder;
import ses.observables;
import ses.potential;
import ses.scenario.harmonic1d_director;

namespace {

// kappa > 0 no-jump damping mutates psi every step; the strip must track it
// BETWEEN jumps, not only on parity flips (stale-cache regression).
TEST(Harmonic1DDirector, StripTracksMcwfDampingBetweenJumps) {
    ses_shell::Harmonic1DDirector d;
    ses_shell::Ladder1dApi* ld = d.ladder1d();
    ASSERT_NE(ld, nullptr);
    ld->cat();
    ld->toggle_loss();
    // Prime the lazy cache the way the app does (strip drawn every frame):
    // without a prior read the first read after stepping is trivially fresh
    // and the stale path is invisible.
    ASSERT_GT(ld->spectrum_count(), 0);
    // Land right after >= 25 consecutive no-jump steps: the stale path would
    // still show the spectrum frozen at the last flip (or at t = 0).
    int quiet = 0;
    int steps = 0;
    long long jumps = ld->jump_count();
    while (quiet < 25 && steps < 3000) {
        d.tick();
        d.run_frame();  // steps_per_tick = 1 at scale 1
        ++steps;
        const long long j = ld->jump_count();
        quiet = j == jumps ? quiet + 1 : 0;
        jumps = j;
    }
    ASSERT_GE(quiet, 25);
    const double live = ld->level_energy();  // Ha, moved by the damping
    double tot = 0.0;
    double mean_ev = 0.0;
    const int n = ld->spectrum_count();
    for (int i = 0; i < n; ++i) {
        tot += ld->spectrum_weight(i);
        mean_ev += ld->spectrum_ev(i) * ld->spectrum_weight(i);
    }
    ASSERT_GT(tot, 0.9);
    EXPECT_NEAR(mean_ev / tot / ses_shell::kHaToEv, live, 5e-3);
}

// The strip is indexed through the virtual API: an index outside
// [0, spectrum_count()) reads 0 instead of past the strip.
TEST(Harmonic1DDirector, SpectrumOutsideTheStripReadsZero) {
    ses_shell::Harmonic1DDirector d;
    ses_shell::Ladder1dApi* ld = d.ladder1d();
    ASSERT_NE(ld, nullptr);
    const int n = ld->spectrum_count();
    ASSERT_GT(n, 0);
    for (const int i : {-1, n}) {
        EXPECT_EQ(ld->spectrum_ev(i), 0.0) << "i = " << i;
        EXPECT_EQ(ld->spectrum_weight(i), 0.0) << "i = " << i;
    }
}

TEST(Harmonic1DDirector, ResetClearsPhotonLossJumpCount) {
    ses_shell::Harmonic1DDirector d;
    ses_shell::Ladder1dApi* ld = d.ladder1d();
    ASSERT_NE(ld, nullptr);
    ld->cat();
    ld->toggle_loss();
    d.set_time_scale(16);
    int guards = 0;
    while (ld->jump_count() == 0 && guards < 500) {
        d.tick();
        d.run_frame();
        ++guards;
    }
    ASSERT_GT(ld->jump_count(), 0);
    d.reset_simulation();
    EXPECT_EQ(ld->jump_count(), 0);
}

// A w = 4 ground state quenched to w = 0.05 leaves ~1e-3 of its weight past
// the Fock band. Climbing from there must stay a state the grid can hold (or
// be refused): amplified k_max round-off would read <N> ~ 1e5. The first rung
// is the exact one: squeezed vacuum, <N> -> 3 <N> + 1.
TEST(Harmonic1DDirector, LadderAfterAStiffQuenchStaysInsideTheFockBand) {
    ses_shell::Harmonic1DDirector d;
    ses_shell::Ladder1dApi* ld = d.ladder1d();
    ASSERT_NE(ld, nullptr);
    ld->set_omega(ses_shell::kHo1dOmegaMax);
    d.reset_simulation();
    ld->set_omega(ses_shell::kHo1dOmegaMin);
    for (int k = 0; k < 300; ++k) {
        d.tick();
        d.run_frame();
    }
    const double n0 = ld->level_energy() / ld->omega() - 0.5;
    ASSERT_TRUE(ld->ladder(ses_shell::Rung::Up)) << d.title_text();
    EXPECT_NEAR(ld->level_energy() / ld->omega() - 0.5, 3.0 * n0 + 1.0, 4.0);
    const double top = ld->max_level() + 1.0;
    for (int press = 2; press <= 8; ++press) {
        ld->ladder(ses_shell::Rung::Up);
        const double mean_n = ld->level_energy() / ld->omega() - 0.5;
        ASSERT_LE(mean_n, top) << "press " << press << "  " << d.title_text();
    }
    // A refused climb is no dead end: every weight it left is a legal rung.
    EXPECT_TRUE(ld->ladder(ses_shell::Rung::Down)) << d.title_text();
    EXPECT_LE(ld->level_energy() / ld->omega() - 0.5, top);
}

// max_level() is a promise: |cap> is still the eigenstate the Var(H) gate calls
// one, so n reads back and the next rung stays on the stable path.
TEST(Harmonic1DDirector, TheCapLevelStillPassesTheEigenstateGate) {
    ses_shell::Harmonic1DDirector d;
    ses_shell::Ladder1dApi* ld = d.ladder1d();
    ld->set_omega(ses_shell::kHo1dOmegaMin);
    d.reset_simulation();
    ASSERT_EQ(ld->level(), 0);
    const ses::Grid1D& g = d.grid().x;
    const ses::Field1D top =
        ses::ho_eigenstate(g, ld->omega(), ld->max_level());
    EXPECT_LT(ses::energy_variance(
                  top, ses::harmonic_potential(g, ld->omega())),
              ses_shell::kHo1dVarEigenTol)
        << "cap " << ld->max_level();
    EXPECT_EQ(ld->max_level(), 198);
}

TEST(Harmonic1DDirector, NotANumberIsNoWellStiffness) {
    ses_shell::Harmonic1DDirector d;
    ses_shell::Ladder1dApi* ld = d.ladder1d();
    ld->set_omega(std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(ld->omega(), ses_shell::kHo1dOmega);
    EXPECT_NEAR(ld->level_energy(), 0.5 * ses_shell::kHo1dOmega, 1e-6);
}

// w = 1 cat into w = 0.05: the lip V(100) = 12.5 Ha holds the lobes at rest
// (<H> ~ 0.3 Ha), not at the crossing a quarter period later (p = 8, 32 Ha).
TEST(Harmonic1DDirector, AQuenchThatThrowsPsiPastTheBoxSaysSo) {
    for (const bool crossing : {false, true}) {
        ses_shell::Harmonic1DDirector d;
        ses_shell::Ladder1dApi* ld = d.ladder1d();
        ld->set_omega(1.0);
        ld->cat();
        for (int k = 0; crossing && k < 39; ++k) {
            d.tick();
            d.run_frame();
        }
        ld->set_omega(ses_shell::kHo1dOmegaMin);
        const std::string title = d.title_text();
        EXPECT_NE(title.find("quench: psi kept"), std::string::npos) << title;
        EXPECT_EQ(title.find("past the box") != std::string::npos, crossing)
            << title;
    }
}

// Strang steps at w = 4 squeeze |0>: Var(H) ~ 3e-4 names it a superposition and
// ||a psi||^2 ~ 1e-5 is integrator error, no quantum to take out.
TEST(Harmonic1DDirector, LadderDownRefusesASqueezedGroundState) {
    ses_shell::Harmonic1DDirector d;
    ses_shell::Ladder1dApi* ld = d.ladder1d();
    ld->set_omega(ses_shell::kHo1dOmegaMax);
    d.reset_simulation();
    for (int k = 0; k < 10; ++k) {
        d.tick();
        d.run_frame();
    }
    ld->set_omega(ses_shell::kHo1dOmegaMax);  // reclassifies
    ASSERT_EQ(ld->level(), -1);
    EXPECT_FALSE(ld->ladder(ses_shell::Rung::Down)) << d.title_text();
    EXPECT_NEAR(ld->level_energy(), 2.0, 0.01);
}

}  // namespace
