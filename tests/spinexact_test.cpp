// Exact 4x4 Heisenberg contracts.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

import ses.spinexact;

namespace {

ses::SpinLattice product_updown(int flip_site) {
    ses::SpinLattice l;
    l.nx = ses::kExactSide;
    l.ny = ses::kExactSide;
    l.s.assign(ses::kExactSites, ses::spinor_from_bloch(0.0, 0.0, 1.0));
    if (flip_site >= 0) {
        l.s[static_cast<std::size_t>(flip_site)] =
            ses::spinor_from_bloch(0.0, 0.0, -1.0);
    }
    return l;
}

double norm2(const ses::SpinState16& s) {
    double n = 0.0;
    for (const auto& z : s.c) {
        n += std::norm(z);
    }
    return n;
}

double total_sz(const ses::SpinState16& s) {
    double t = 0.0;
    for (int i = 0; i < ses::kExactSites; ++i) {
        t += ses::exact_site_bloch(s, i).z;
    }
    return t;
}

ses::SpinState16 seed_tilted() {
    ses::SpinLattice l;
    l.nx = ses::kExactSide;
    l.ny = ses::kExactSide;
    l.s.resize(ses::kExactSites);
    for (int y = 0; y < ses::kExactSide; ++y) {
        for (int x = 0; x < ses::kExactSide; ++x) {
            const double sgn = ((x + y) & 1) != 0 ? -1.0 : 1.0;
            l.s[static_cast<std::size_t>(y * ses::kExactSide + x)] =
                ses::spinor_from_bloch(0.6, 0.0, sgn * 0.8);
        }
    }
    return ses::exact_from_product(l);
}

double max_amp_diff(const ses::SpinState16& a, const ses::SpinState16& b) {
    double m = 0.0;
    for (std::size_t i = 0; i < a.c.size(); ++i) {
        const double d = std::abs(a.c[i] - b.c[i]);
        if (d > m) {
            m = d;
        }
    }
    return m;
}

// Gate fusion: apply_fused (gather/matmul/scatter) must reproduce the
// hand-written gates, and the fused-gate step must reproduce exact_step.
TEST(SpinFuse, SiteGateMatchesExactRotate) {
    ses::SpinState16 a = seed_tilted();
    ses::SpinState16 b = a;
    ses::exact_site_rotate(a, 5, 0.3, -0.4, 0.85, 0.21);
    ses::apply_fused(b, ses::site_fused_gate(5, 0.3, -0.4, 0.85, 0.21));
    EXPECT_LT(max_amp_diff(a, b), 1e-12);
}

TEST(SpinFuse, BondGateMatchesExactBond) {
    ses::SpinState16 a = seed_tilted();
    ses::SpinState16 b = a;
    ses::exact_bond_gate(a, 6, 7, 0.17);
    ses::apply_fused(b, ses::bond_fused_gate(6, 7, 0.17));
    EXPECT_LT(max_amp_diff(a, b), 1e-12);
}

TEST(SpinFuse, FusedStepMatchesExactStep) {
    const double bx = 0.1, by = -0.05, bz = 0.2, jj = 0.5, dt = 0.05;
    ses::SpinState16 a = seed_tilted();
    ses::SpinState16 b = a;
    const std::vector<ses::FusedGate> gs =
        ses::step_gates(bx, by, bz, jj, dt);
    for (int k = 0; k < 20; ++k) {
        ses::exact_step(a, bx, by, bz, jj, dt);
        ses::fused_step(b, gs);
    }
    EXPECT_LT(max_amp_diff(a, b), 1e-10);
}

TEST(SpinFuse, GreedyFuseReducesPassesAndMatchesExactStep) {
    const double bx = 0.1, by = -0.05, bz = 0.2, jj = 0.5, dt = 0.05;
    const std::vector<ses::FusedGate> flat =
        ses::step_gates(bx, by, bz, jj, dt);
    const std::vector<ses::FusedGate> fused = ses::fuse_gates(flat, 4);
    EXPECT_LT(fused.size(), flat.size());  // fewer passes than raw gates
    ses::SpinState16 a = seed_tilted();
    ses::SpinState16 b = a;
    for (int k = 0; k < 20; ++k) {
        ses::exact_step(a, bx, by, bz, jj, dt);
        ses::fused_step(b, fused);
    }
    EXPECT_LT(max_amp_diff(a, b), 1e-10);
}

// Qubit reordering: the relabel is an exact bijection, and the lattice
// transpose turns a vertical bond into a bond applied in the transposed frame.
TEST(SpinReorder, TransposeIsInvolution) {
    const std::vector<int> t = ses::lattice_transpose_perm();
    const ses::SpinState16 s = seed_tilted();
    const ses::SpinState16 back =
        ses::permute_qubits(ses::permute_qubits(s, t), t);
    EXPECT_LT(max_amp_diff(s, back), 1e-15);  // pure data movement
}

TEST(SpinReorder, TransposeLocalizesVerticalBond) {
    const std::vector<int> t = ses::lattice_transpose_perm();
    const ses::SpinState16 s = seed_tilted();
    // Reference: vertical bond (1,5) applied directly in the original frame.
    ses::SpinState16 ref = s;
    ses::apply_fused(ref, ses::bond_fused_gate(1, 5, 0.19));
    // Same physics via the transpose: act on the T-images of sites 1,5 in the
    // transposed frame (perm[T[q]] = q since T is an involution), then undo T.
    ses::SpinState16 v = ses::permute_qubits(s, t);
    ses::apply_fused(v, ses::bond_fused_gate(t[1], t[5], 0.19));
    const ses::SpinState16 back = ses::permute_qubits(v, t);
    EXPECT_LT(max_amp_diff(ref, back), 1e-12);
}

// Stage 4: H*psi and the Chebyshev exp(-iHt) propagator.
TEST(SpinCheby, HamiltonianExpectationMatchesEnergy) {
    const double bx = 0.2, by = -0.1, bz = 0.3, jj = 0.4;
    const ses::SpinState16 psi = seed_tilted();
    ses::SpinState16 hpsi;
    ses::hamiltonian_apply(hpsi, psi, bx, by, bz, jj);
    std::complex<double> ip{0.0, 0.0};
    for (std::size_t i = 0; i < psi.c.size(); ++i) {
        ip += std::conj(psi.c[i]) * hpsi.c[i];
    }
    EXPECT_NEAR(ip.real(), ses::exact_energy(psi, bx, by, bz, jj), 1e-9);
    EXPECT_NEAR(ip.imag(), 0.0, 1e-9);  // H hermitian -> real expectation
}

TEST(SpinCheby, ChebyshevConservesNormAndEnergy) {
    const double bx = 0.2, by = -0.1, bz = 0.3, jj = 0.4, dt = 0.3;
    ses::SpinState16 psi = seed_tilted();
    const double e0 = ses::exact_energy(psi, bx, by, bz, jj);
    ses::chebyshev_evolve(psi, bx, by, bz, jj, dt);
    EXPECT_NEAR(norm2(psi), 1.0, 1e-9);  // unitary
    EXPECT_NEAR(ses::exact_energy(psi, bx, by, bz, jj), e0, 1e-8);
}

TEST(SpinCheby, ChebyshevMatchesExactStepSmallDt) {
    const double bx = 0.2, by = -0.1, bz = 0.3, jj = 0.4, dt = 0.01;
    ses::SpinState16 a = seed_tilted();
    ses::SpinState16 b = a;
    ses::exact_step(a, bx, by, bz, jj, dt);       // 2nd-order Trotter
    ses::chebyshev_evolve(b, bx, by, bz, jj, dt);  // exact propagator
    EXPECT_LT(max_amp_diff(a, b), 1e-4);           // agree to Trotter O(dt^3)
}

TEST(SpinExact, ProductBootRoundTripsTheArrows) {
    ses::SpinLattice l;
    l.nx = ses::kExactSide;
    l.ny = ses::kExactSide;
    l.s.resize(ses::kExactSites);
    for (int i = 0; i < ses::kExactSites; ++i) {
        const double th = 0.3 + 0.11 * i;
        const double ph = 0.7 * i;
        l.s[static_cast<std::size_t>(i)] = ses::spinor_from_bloch(
            std::sin(th) * std::cos(ph), std::sin(th) * std::sin(ph),
            std::cos(th));
    }
    const ses::SpinState16 s = ses::exact_from_product(l);
    ASSERT_EQ(s.c.size(), ses::kExactDim);
    EXPECT_NEAR(norm2(s), 1.0, 1e-12);
    for (int i = 0; i < ses::kExactSites; ++i) {
        const ses::Vec3d e = ses::exact_site_bloch(s, i);
        const ses::Vec3d p =
            ses::bloch_vector(l.s[static_cast<std::size_t>(i)]);
        EXPECT_NEAR(e.x, p.x, 1e-12);
        EXPECT_NEAR(e.y, p.y, 1e-12);
        EXPECT_NEAR(e.z, p.z, 1e-12);
    }
}

TEST(SpinExact, FerroIsStationaryAndMagnonHopsConservingSz) {
    ses::SpinState16 up = ses::exact_from_product(product_updown(-1));
    for (int k = 0; k < 200; ++k) {
        ses::exact_step(up, 0.0, 0.0, 0.4, 0.5, 0.01);
    }
    for (int i = 0; i < ses::kExactSites; ++i) {
        EXPECT_NEAR(ses::exact_site_bloch(up, i).z, 1.0, 1e-9);
    }

    ses::SpinState16 mg = ses::exact_from_product(product_updown(5));
    const double sz0 = total_sz(mg);
    for (int k = 0; k < 400; ++k) {
        ses::exact_step(mg, 0.0, 0.0, 0.0, 0.5, 0.01);
    }
    EXPECT_NEAR(total_sz(mg), sz0, 1e-9);
    EXPECT_GT(ses::exact_site_bloch(mg, 5).z, -0.9);
    double zmin = 1.0;
    for (int i = 0; i < ses::kExactSites; ++i) {
        if (i == 5) {
            continue;
        }
        zmin = std::min(zmin, ses::exact_site_bloch(mg, i).z);
    }
    EXPECT_LT(zmin, 0.99);
}

TEST(SpinExact, NeelEntanglesArrowsShrinkEnergyConserved) {
    ses::SpinLattice l;
    l.nx = ses::kExactSide;
    l.ny = ses::kExactSide;
    l.s.resize(ses::kExactSites);
    for (int yy = 0; yy < ses::kExactSide; ++yy) {
        for (int xx = 0; xx < ses::kExactSide; ++xx) {
            const double sgn = ((xx + yy) & 1) != 0 ? -1.0 : 1.0;
            l.s[static_cast<std::size_t>(yy * ses::kExactSide + xx)] =
                ses::spinor_from_bloch(0.0, 0.0, sgn);
        }
    }
    ses::SpinState16 s = ses::exact_from_product(l);
    const double e0 = ses::exact_energy(s, 0.0, 0.0, 0.1, 0.5);
    ASSERT_NE(e0, 0.0);
    for (int k = 0; k < 500; ++k) {
        ses::exact_step(s, 0.0, 0.0, 0.1, 0.5, 0.01);
    }
    EXPECT_NEAR(norm2(s), 1.0, 1e-10);
    EXPECT_NEAR(ses::exact_energy(s, 0.0, 0.0, 0.1, 0.5), e0,
                1e-3 * std::abs(e0) + 1e-3);
    double mean_len = 0.0;
    for (int i = 0; i < ses::kExactSites; ++i) {
        const ses::Vec3d p = ses::exact_site_bloch(s, i);
        mean_len += std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
    }
    mean_len /= ses::kExactSites;
    EXPECT_LT(mean_len, 0.8);
}

TEST(SpinExact, MeasurementCollapsesASite) {
    ses::SpinLattice l = product_updown(-1);
    l.s[3] = ses::spinor_from_bloch(1.0, 0.0, 0.0);
    ses::SpinState16 s = ses::exact_from_product(l);
    const int out = ses::exact_measure_z(s, 3, 0.4);
    EXPECT_NE(out, 0);
    EXPECT_NEAR(ses::exact_site_bloch(s, 3).z, static_cast<double>(out),
                1e-12);
    EXPECT_NEAR(norm2(s), 1.0, 1e-12);
    ses::exact_site_rotate(s, 3, 0.0, 1.0, 0.0,
                           std::numbers::pi);
    EXPECT_NEAR(ses::exact_site_bloch(s, 3).z, -static_cast<double>(out),
                1e-12);
}

// The exact measurement's threshold is the site's Born probability
// P(up) = (1 + <sigma_z>) / 2, here 3/4 and 1/4; the other sites of the
// product state keep their arrows through the collapse.
TEST(SpinExact, MeasurementThresholdIsTheSiteBornProbability) {
    const double s60 = std::sqrt(3.0) / 2.0;
    for (const double sz : {0.5, -0.5}) {
        const double p_up = 0.5 * (1.0 + sz);
        for (const double du : {-1e-9, 1e-9}) {
            ses::SpinLattice l = product_updown(-1);
            l.s[3] = ses::spinor_from_bloch(s60, 0.0, sz);
            l.s[7] = ses::spinor_from_bloch(0.0, 1.0, 0.0);
            ses::SpinState16 s = ses::exact_from_product(l);
            const int want = du < 0.0 ? +1 : -1;
            EXPECT_EQ(ses::exact_measure_z(s, 3, p_up + du), want)
                << "P(up) = " << p_up << ", du = " << du;
            EXPECT_NEAR(ses::exact_site_bloch(s, 3).z, static_cast<double>(want),
                        1e-12);
            EXPECT_NEAR(ses::exact_site_bloch(s, 7).y, 1.0, 1e-12);
            EXPECT_NEAR(norm2(s), 1.0, 1e-12);
        }
    }
}

TEST(SpinExact, MeasureZNeverCollapsesPureStateOntoZeroProbabilityOutcome) {
    // Minor norm deficit (e.g. fp32 drift): p_up < 1 while p_dn == 0 exactly.
    // A draw u in [p_up, 1) must still pick +1 and renormalize, never wipe psi.
    ses::SpinState16 up = ses::exact_from_product(product_updown(-1));
    for (auto& z : up.c) {
        z *= (1.0 - 1e-7);
    }
    EXPECT_EQ(ses::exact_measure_z(up, 0, 1.0 - 1e-8), +1);
    EXPECT_NEAR(norm2(up), 1.0, 1e-12);

    ses::SpinState16 dn = ses::exact_from_product(product_updown(0));
    for (auto& z : dn.c) {
        z *= (1.0 - 1e-7);
    }
    EXPECT_EQ(ses::exact_measure_z(dn, 0, 0.0), -1);
    EXPECT_NEAR(norm2(dn), 1.0, 1e-12);
}

TEST(SpinCheby, NegativeTimeStepInvertsForwardEvolution) {
    const double bx = 0.2, by = -0.1, bz = 0.3, jj = 0.4, dt = 0.25;
    const ses::SpinState16 s0 = seed_tilted();
    ses::SpinState16 s = s0;
    ses::chebyshev_evolve(s, bx, by, bz, jj, dt);
    ASSERT_NO_THROW(ses::chebyshev_evolve(s, bx, by, bz, jj, -dt));
    EXPECT_LT(max_amp_diff(s, s0), 1e-12);
}

// J = 0, all up: H psi = 8 Bz psi sits on the spectral bound (x = 1), so the
// exact answer is the phase exp(-i alpha) and every T_k weighs fully -- the
// truncated Bessel tail shows undamped. Round-off there grows as alpha^2 eps.
TEST(SpinCheby, LargeAlphaKeepsTheTailBelowRoundOff) {
    for (const double alpha : {5.0, 22.0, 100.0}) {
        ses::SpinState16 s = ses::exact_from_product(product_updown(-1));
        ses::chebyshev_evolve(s, 0.0, 0.0, 1.0, 0.0, alpha / 8.0);
        const std::complex<double> want = std::polar(1.0, -alpha);
        EXPECT_LT(std::abs(s.c[0] - want),
                  std::max(1e-13, 1e-15 * alpha * alpha))
            << "alpha = " << alpha;
    }
}

TEST(SpinExact, ProductBootRefusesALatticeThatIsNotFourByFour) {
    ses::SpinLattice l = product_updown(-1);
    l.nx = 8;
    l.ny = 2;
    ASSERT_THROW(ses::exact_from_product(l), std::invalid_argument);
    l = product_updown(-1);
    l.s.resize(ses::kExactSites - 1);
    EXPECT_THROW(ses::exact_from_product(l), std::invalid_argument);
}

}  // namespace
