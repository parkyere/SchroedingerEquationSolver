// Post-collapse eigenstate-error flush.
// Collapse targets = sampled bare -Z/r radial eigenstates, NOT grid-H
// eigenstates (spectral kinetic + regularized Coulomb) -> Ha-scale cusp junk,
// so Var(H) > 0. A short ITP burst damps that junk (e^{-dE tau}, dE ~ Ha) fast
// but bound-bound admixture (dE <= 1 Ha) barely: it flushes error without
// draining identity or opening a non-radiative channel -- no-deflation license.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>
#include <algorithm>
#include <cstddef>

import ses.imaginary_time;
import ses.measurement;
import ses.observables;
import ses.radial;
import ses.grid;
import ses.vec;
import ses.field;
import ses.fft;
import ses.spectral;
import ses.harmonics;
import ses.potential;

#define SES_TEST_UTIL_RADIAL
#define SES_TEST_UTIL_VARIANCE
#include "test_util.h"

namespace {

using ses::Field3D;
using ses::Grid1D;
using ses::Grid3D;
using ses::Vec3d;
using ses_test::energy_variance3;
using ses_test::overlap_sq;

// Coarse grid (as in regularized_coulomb_test) makes the cusp junk large --
// worst-case for the flush; box holds 1s and n=2 tails.
const Grid3D kGrid{Grid1D{-12.0, 12.0, 32}, Grid1D{-12.0, 12.0, 32},
                   Grid1D{-12.0, 12.0, 32}};

const std::vector<double>& reg_potential() {
    static const std::vector<double> v =
        ses::regularized_coulomb_potential(kGrid, 1.0, Vec3d{});
    return v;
}

// Mirrors the app's collapse-target construction: bare -1/r radial solve
// sampled onto the grid.
Field3D synth(int l, int node_k, int m) {
    const auto [rg, vr] = ses_test::bare_hydrogen_radial();
    const ses::RadialState st =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, l), node_k);
    return ses::synthesize_orbital(kGrid, rg, st.u, l, m);
}

void burst(Field3D& psi) {
    const ses::ImaginaryTimePropagator3D relaxer{kGrid, reg_potential(),
                                                 ses::kFlushDtau};
    relaxer.relax(psi, ses::kFlushSteps);  // renormalizes every step
}

TEST(EigenstateFlush, OneSBurstFlushesJunkTenfoldAndKeepsIdentity) {
    Field3D psi = synth(0, 0, 0);
    const Field3D psi0 = psi;
    const double var0 = energy_variance3(psi, reg_potential());
    const double e0 = ses::mean_energy(psi, reg_potential());
    // The sampled 1s is measurably NOT a grid eigenstate (an eigenstate reads Var(H) = 0).
    ASSERT_GT(var0, 1e-3);

    burst(psi);

    const double var1 = energy_variance3(psi, reg_potential());
    const double e1 = ses::mean_energy(psi, reg_potential());
    EXPECT_LT(var1, 0.1 * var0);          // junk flushed
    EXPECT_GT(overlap_sq(psi0, psi), 0.97);  // identity preserved
    EXPECT_LT(e1, e0);                    // ITP is monotone toward the grid 1s
}

TEST(EigenstateFlush, GroundDeepBurstConvergesToTheGridGroundState) {
    Field3D psi = synth(0, 0, 0);
    const Field3D psi0 = psi;
    const ses::ImaginaryTimePropagator3D relaxer{kGrid, reg_potential(),
                                                 ses::kFlushDtau};
    // Converged reference: the same flow run to its fixed point.
    Field3D ref = psi;
    relaxer.relax(ref, 400);
    const double e_ref = ses::mean_energy(ref, reg_potential());

    relaxer.relax(psi, ses::kFlushStepsGround);

    EXPECT_NEAR(ses::mean_energy(psi, reg_potential()), e_ref, 5e-3);
    // The synthesized cusp overlaps the band-limited grid ground at 0.989
    // (point-sampled grid: 0.995): the burst may move it that much.
    EXPECT_GT(overlap_sq(psi0, psi), 0.98);
}

TEST(EigenstateFlush, TwoPzBurstOpensNoParityForbiddenOneSChannel) {
    Field3D psi = synth(1, 0, 0);
    const Field3D psi0 = psi;
    const Field3D s1 = synth(0, 0, 0);

    burst(psi);

    // No non-radiative 2p -> 1s decay: 2p_z is z-odd, H z-even, so the 1s
    // admixture stays at rounding; a fake jump channel would surface here first.
    EXPECT_LT(overlap_sq(s1, psi), 1e-12);
    EXPECT_GT(overlap_sq(psi0, psi), 0.99);  // 2p has no cusp: barely moves
}

TEST(EigenstateFlush, TwoSBurstDoesNotAmplifyGroundAdmixture) {
    Field3D psi = synth(0, 1, 0);
    const Field3D psi0 = psi;
    const Field3D s1 = synth(0, 0, 0);
    const double p1_before = overlap_sq(s1, psi);
    const double var0 = energy_variance3(psi, reg_potential());

    burst(psi);

    // 2s shares the 1s parity sector -- worst case for no-deflation: at tau = 0.3
    // the 1s amplitude gains <= e^{0.35 tau} ~ 1.11, admixture stays same order.
    EXPECT_LT(overlap_sq(s1, psi), 2.0 * p1_before + 1e-8);
    // The budget is bounded: measured 0.9990 at 6 steps, 0.9983 at 24, 0.9971 at 60.
    EXPECT_GT(overlap_sq(psi0, psi), 0.9985);
    EXPECT_LT(energy_variance3(psi, reg_potential()), 0.1 * var0);
}

}  // namespace
