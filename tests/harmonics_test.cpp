// Real spherical harmonics + 3D orbital synthesis.
// psi = (u_nl/r) Y_lm -- exact separation of variables, no imaginary-time ladder.


#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>
import ses.observables;
import ses.radial;
import ses.grid;
import ses.vec;
import ses.field;
import ses.harmonics;
import ses.potential;

namespace {

using ses::Field3D;
using ses::Grid1D;
using ses::Grid3D;
using ses::RadialGrid;

constexpr double kPi = std::numbers::pi;

TEST(RealSphericalHarmonic, PointValuesOnTheUnitSphere) {
    // Y_00 everywhere.
    EXPECT_NEAR(ses::real_spherical_harmonic(0, 0, 0.3, -0.5, 0.8),
                1.0 / (2.0 * std::sqrt(kPi)), 1e-12);
    // p_z at the +z pole; p_x on the +x axis.
    EXPECT_NEAR(ses::real_spherical_harmonic(1, 0, 0.0, 0.0, 1.0),
                std::sqrt(3.0 / (4.0 * kPi)), 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(1, 1, 1.0, 0.0, 0.0),
                std::sqrt(3.0 / (4.0 * kPi)), 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(1, -1, 0.0, -1.0, 0.0),
                -std::sqrt(3.0 / (4.0 * kPi)), 1e-12);
    // d_z2 at the pole: (3 z^2 - r^2)/r^2 = 2 there.
    EXPECT_NEAR(ses::real_spherical_harmonic(2, 0, 0.0, 0.0, 1.0),
                0.5 * std::sqrt(5.0 / kPi), 1e-12);
    // d_xy peaks on the diagonal x = y.
    const double s = 1.0 / std::sqrt(2.0);
    EXPECT_NEAR(ses::real_spherical_harmonic(2, -2, s, s, 0.0),
                0.25 * std::sqrt(15.0 / kPi), 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(1, 0, 1.0, 0.0, 0.0), 0.0, 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(2, -2, 1.0, 0.0, 0.0), 0.0, 1e-12);
}

TEST(RealSphericalHarmonic, LEqualsThreePointValues) {
    // f_z3 at the +z pole: z(5z^2 - 3r^2)/r^3 = 2 there.
    EXPECT_NEAR(ses::real_spherical_harmonic(3, 0, 0.0, 0.0, 1.0),
                0.5 * std::sqrt(7.0 / kPi), 1e-12);
    // f_x(x2-3y2) on the +x axis: x(x^2 - 3y^2)/r^3 = 1.
    EXPECT_NEAR(ses::real_spherical_harmonic(3, 3, 1.0, 0.0, 0.0),
                0.25 * std::sqrt(35.0 / (2.0 * kPi)), 1e-12);
    // f_xyz on the (1,1,1) diagonal.
    const double s3 = 1.0 / std::sqrt(3.0);
    EXPECT_NEAR(ses::real_spherical_harmonic(3, -2, s3, s3, s3),
                0.5 * std::sqrt(105.0 / kPi) * s3 * s3 * s3, 1e-12);
    // f_y(5z2-r2) on the +y axis: y(5z^2 - r^2)/r^3 = -1.
    EXPECT_NEAR(ses::real_spherical_harmonic(3, -1, 0.0, 1.0, 0.0),
                -0.25 * std::sqrt(21.0 / (2.0 * kPi)), 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(3, 0, 1.0, 0.0, 0.0), 0.0, 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(3, -2, 1.0, 1.0, 0.0), 0.0, 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(3, 2, 1.0, 1.0, 1.0), 0.0, 1e-12);
}

TEST(RealSphericalHarmonic, LEqualsFourPointValues) {
    // g_z4 (m=0) at the +z pole: (35 z^4 - 30 z^2 r^2 + 3 r^4)/r^4 = 8 there.
    EXPECT_NEAR(ses::real_spherical_harmonic(4, 0, 0.0, 0.0, 1.0),
                (3.0 / 16.0) * std::sqrt(1.0 / kPi) * 8.0, 1e-12);
    // g (m=+4) on the +x axis: (x^4 - 6 x^2 y^2 + y^4)/r^4 = 1.
    EXPECT_NEAR(ses::real_spherical_harmonic(4, 4, 1.0, 0.0, 0.0),
                (3.0 / 16.0) * std::sqrt(35.0 / kPi), 1e-12);
    // g (m=+2) on the +x axis: (x^2 - y^2)(7 z^2 - r^2)/r^4 = (1)(-1) = -1.
    EXPECT_NEAR(ses::real_spherical_harmonic(4, 2, 1.0, 0.0, 0.0),
                -0.375 * std::sqrt(5.0 / kPi), 1e-12);
    // g (m=+3) on the (1,0,1)/sqrt2 diagonal: x z (x^2 - 3 y^2)/r^4 = 1/4.
    const double s = 1.0 / std::sqrt(2.0);
    EXPECT_NEAR(ses::real_spherical_harmonic(4, 3, s, 0.0, s),
                0.25 * 0.75 * std::sqrt(35.0 / (2.0 * kPi)), 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(4, 4, 0.0, 0.0, 1.0), 0.0, 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(4, -4, s, s, 0.0), 0.0, 1e-12);
}

TEST(RealSphericalHarmonic, LEqualsFivePointValues) {
    // h_z5 (m=0) at the +z pole: z(63 z^4 - 70 z^2 r^2 + 15 r^4)/r^5 = 8 there.
    EXPECT_NEAR(ses::real_spherical_harmonic(5, 0, 0.0, 0.0, 1.0),
                (1.0 / 16.0) * std::sqrt(11.0 / kPi) * 8.0, 1e-12);
    // m=+5 on the +x axis: x^5 / r^5 = 1.
    EXPECT_NEAR(ses::real_spherical_harmonic(5, 5, 1.0, 0.0, 0.0),
                (1.0 / 32.0) * std::sqrt(1386.0 / kPi), 1e-12);
    // m=-5 on the +y axis: (5 x^4 y - 10 x^2 y^3 + y^5)/r^5 = 1.
    EXPECT_NEAR(ses::real_spherical_harmonic(5, -5, 0.0, 1.0, 0.0),
                (1.0 / 32.0) * std::sqrt(1386.0 / kPi), 1e-12);
    // m=+1 on the +x axis: x(21 z^4 - 14 z^2 r^2 + r^4)/r^5 = 1.
    EXPECT_NEAR(ses::real_spherical_harmonic(5, 1, 1.0, 0.0, 0.0),
                (1.0 / 16.0) * std::sqrt(165.0 / kPi), 1e-12);
    // m=-3 on the +y axis: y(3 x^2 - y^2)(9 z^2 - r^2)/r^5 = (1)(-1)(-1) = 1.
    EXPECT_NEAR(ses::real_spherical_harmonic(5, -3, 0.0, 1.0, 0.0),
                (1.0 / 32.0) * std::sqrt(770.0 / kPi), 1e-12);
    // m=+3 on the +x axis: x(x^2 - 3 y^2)(9 z^2 - r^2)/r^5 = (1)(1)(-1) = -1.
    EXPECT_NEAR(ses::real_spherical_harmonic(5, 3, 1.0, 0.0, 0.0),
                -(1.0 / 32.0) * std::sqrt(770.0 / kPi), 1e-12);
    // m=+2 on (1,0,1)/sqrt2: (x^2-y^2) z (3 z^2 - r^2)/r^5 = s/4, s = 1/sqrt2.
    const double s = 1.0 / std::sqrt(2.0);
    EXPECT_NEAR(ses::real_spherical_harmonic(5, 2, s, 0.0, s),
                (1.0 / 8.0) * std::sqrt(1155.0 / kPi) * 0.25 * s, 1e-12);
    const double s3 = 1.0 / std::sqrt(3.0);
    EXPECT_NEAR(ses::real_spherical_harmonic(5, -4, s3, s3, s3), 0.0, 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(5, 4, 0.0, 0.0, 1.0), 0.0, 1e-12);
    EXPECT_NEAR(ses::real_spherical_harmonic(5, 5, 0.0, 0.0, 1.0), 0.0, 1e-12);
}

// Gram matrix of the raw table over the unit sphere: synthesize_orbital
// renormalizes, so only this pins the Y_lm norms. Gauss-Legendre 8 in z
// (exact to degree 15) x 16 uniform phi (exact to |m| = 15); products reach 10.
TEST(RealSphericalHarmonic, TableIsOrthonormalOverTheSphere) {
    constexpr int kNodes = 8;
    constexpr int kPhi = 16;
    constexpr std::size_t kCount = 36;  // sum_{l <= 5} (2l + 1)
    std::array<std::array<double, kCount>, kCount> gram{};
    for (int q = 0; q < kNodes; ++q) {
        double z = std::cos(kPi * (q + 0.75) / (kNodes + 0.5));
        double dp = 0.0;
        for (int it = 0; it < 8; ++it) {  // Newton on P_8
            double p0 = 1.0;
            double p1 = z;
            for (int k = 2; k <= kNodes; ++k) {
                const double p2 = ((2.0 * k - 1.0) * z * p1 - (k - 1.0) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            dp = kNodes * (z * p1 - p0) / (z * z - 1.0);
            z -= p1 / dp;
        }
        const double weight =
            2.0 / ((1.0 - z * z) * dp * dp) * (2.0 * kPi / kPhi);
        const double rho = std::sqrt(1.0 - z * z);
        for (int t = 0; t < kPhi; ++t) {
            const double phi = 2.0 * kPi * (t + 0.5) / kPhi;
            std::array<double, kCount> y{};
            std::size_t next = 0;
            for (int l = 0; l <= 5; ++l) {
                for (int m = -l; m <= l; ++m) {
                    y[next++] = ses::real_spherical_harmonic(
                        l, m, rho * std::cos(phi), rho * std::sin(phi), z);
                }
            }
            for (std::size_t a = 0; a < kCount; ++a) {
                for (std::size_t b = a; b < kCount; ++b) {
                    gram[a][b] += weight * y[a] * y[b];
                }
            }
        }
    }
    for (std::size_t a = 0; a < kCount; ++a) {
        for (std::size_t b = a; b < kCount; ++b) {
            EXPECT_NEAR(gram[a][b], a == b ? 1.0 : 0.0, 1e-13)
                << "pair " << a << "," << b;  // index l(l + 1) + m
        }
    }
}

struct SynthCase {
    int l;
    int m;
    int k;  // radial nodes
    double energy;
};

TEST(SynthesizeOrbital, HarmonicTrapEnergiesThroughTheFull3DMachinery) {
    const Grid1D axis{-8.0, 8.0, 64};
    const Grid3D g{axis, axis, axis};
    const std::vector<double> v3 = ses::harmonic_potential(g, 1.0, ses::Vec3d{});

    const RadialGrid rg{8.0, 1599};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = 0.5 * rg.r(i) * rg.r(i);
    }

    // oracle E = w (2k + l + 3/2).
    const SynthCase cases[] = {
        {0, 0, 0, 1.5}, {1, 0, 0, 2.5}, {2, 0, 0, 3.5}, {2, -2, 0, 3.5},
        {0, 0, 1, 3.5}, {3, 0, 0, 4.5}, {3, -2, 0, 4.5}, {3, 3, 0, 4.5},
        {4, 0, 0, 5.5}, {4, -4, 0, 5.5}, {4, 2, 0, 5.5},
        {5, 0, 0, 6.5}, {5, -5, 0, 6.5}, {5, 3, 0, 6.5},
    };
    for (const SynthCase& c : cases) {
        const ses::RadialState st =
            ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, c.l), c.k);
        const Field3D psi = ses::synthesize_orbital(g, rg, st.u, c.l, c.m);
        EXPECT_NEAR(ses::norm_sq(psi), 1.0, 1e-10);
        EXPECT_NEAR(ses::mean_energy(psi, v3), c.energy, 2e-3)
            << "l=" << c.l << " m=" << c.m << " k=" << c.k;
        EXPECT_NEAR(st.energy, c.energy, 1e-3);
    }
}

TEST(SynthesizeOrbital, SetIsOrthonormalOnTheGrid) {
    const Grid1D axis{-8.0, 8.0, 64};
    const Grid3D g{axis, axis, axis};
    const RadialGrid rg{8.0, 1599};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = 0.5 * rg.r(i) * rg.r(i);
    }

    const auto solve = [&](int l, int k) {
        return ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, l), k);
    };
    std::vector<Field3D> states;
    for (int l = 0; l <= ses::kMaxTesseralL; ++l) {
        const ses::RadialState st = solve(l, 0);
        for (int m = -l; m <= l; ++m) {
            states.push_back(ses::synthesize_orbital(g, rg, st.u, l, m));
        }
    }
    states.push_back(ses::synthesize_orbital(g, rg, solve(0, 1).u, 0, 0));
    for (std::size_t a = 0; a < states.size(); ++a) {
        for (std::size_t b = a; b < states.size(); ++b) {
            const double overlap = std::abs(ses::inner_product(states[a], states[b]));
            if (a == b) {
                EXPECT_NEAR(overlap, 1.0, 1e-9);
            } else {
                EXPECT_LT(overlap, 5e-3) << "pair " << a << "," << b;
            }
        }
    }
}

TEST(SynthesizeOrbital, ParityFollowsTheHarmonic) {
    const Grid1D axis{-8.0, 8.0, 32};
    const Grid3D g{axis, axis, axis};
    const RadialGrid rg{8.0, 799};
    std::vector<double> vr(static_cast<std::size_t>(rg.n));
    for (int i = 0; i < rg.n; ++i) {
        vr[static_cast<std::size_t>(i)] = 0.5 * rg.r(i) * rg.r(i);
    }
    const ses::RadialState p =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 1), 0);
    const Field3D px = ses::synthesize_orbital(g, rg, p.u, 1, 1);
    // p_x odd in x; periodic grid mirrors index i -> n - i (i > 0).
    const int n = g.x.n;
    for (int i = 1; i < n; i += 7) {
        EXPECT_NEAR(px(i, 5, 9).real(), -px(n - i, 5, 9).real(), 1e-12);
    }
    const ses::RadialState d =
        ses::radial_eigenstate(rg, ses::radial_hamiltonian(rg, vr, 2), 0);
    const Field3D dxy = ses::synthesize_orbital(g, rg, d.u, 2, -2);
    for (int i = 1; i < n; i += 7) {
        // d_xy even under simultaneous x,y flip.
        EXPECT_NEAR(dxy(i, 3, 9).real(), dxy(n - i, n - 3, 9).real(), 1e-12);
    }
    // Whole-grid <P>, one mirror at a time.
    EXPECT_NEAR(ses::mirror_parity(px, 0), -1.0, 1e-12);
    EXPECT_NEAR(ses::mirror_parity(dxy, 0), -1.0, 1e-12);
    EXPECT_NEAR(ses::mirror_parity(dxy, 1), -1.0, 1e-12);
}

TEST(RealSphericalHarmonic, CosSinPairsCombineToLzEigenfunctions) {
    // L_z convention: Y_{l,+m} + i Y_{l,-m} ~ e^{+i m phi} for 0 < m <= l.
    // Pins the (cos, sin) pairing and its sign for the whole table.
    const double z = 0.23;  // generic, off the theta nodes
    const double rho = std::sqrt(1.0 - z * z);
    for (int l = 1; l <= 5; ++l) {
        for (int m = 1; m <= l; ++m) {
            const auto f = [&](double phi) {
                const double x = rho * std::cos(phi);
                const double y = rho * std::sin(phi);
                return std::complex<double>{
                    ses::real_spherical_harmonic(l, m, x, y, z),
                    ses::real_spherical_harmonic(l, -m, x, y, z)};
            };
            const std::complex<double> f0 = f(0.0);
            ASSERT_GT(std::abs(f0), 1e-4) << "theta node hit at l=" << l;
            for (int k = 1; k <= 7; ++k) {
                const double phi = 0.83 * k;
                const std::complex<double> ratio = f(phi) / f0;
                EXPECT_NEAR(ratio.real(), std::cos(m * phi), 1e-12)
                    << "l=" << l << " m=" << m;
                EXPECT_NEAR(ratio.imag(), std::sin(m * phi), 1e-12)
                    << "l=" << l << " m=" << m;
            }
        }
    }
}

// Near-rmax fp64 straddler: when h = fl(rmax / (n + 1)) rounds down (e.g. 8/81),
// r = nextafter(rmax, 0) satisfies r < rmax yet int(r / h - 1) == n. fill_orbital
// must treat i0 >= rg.n as the Dirichlet boundary u(rmax) = 0 and never read past
// the n interior radial samples.
TEST(SynthesizeOrbital, NearRmaxStraddlerVanishesAndNeverReadsPastRadialGrid) {
    const RadialGrid rg{8.0, 80};
    const double r_straddle = std::nextafter(8.0, 0.0);
    ASSERT_LT(r_straddle, rg.rmax);
    ASSERT_EQ(static_cast<int>(r_straddle / rg.h() - 1.0), rg.n);

    const Grid1D gx{r_straddle, r_straddle + 1.0, 1};
    const Grid1D gz{0.0, 1.0, 1};
    const Grid3D g{gx, gz, gz};
    // Sentinel at index rg.n detects an out-of-range read without heap UB.
    std::vector<double> u_padded(static_cast<std::size_t>(rg.n + 1), 1.0);
    u_padded[static_cast<std::size_t>(rg.n)] = 9999.0;

    Field3D psi{g};
    ses::fill_orbital(psi, g, rg, u_padded, 0, 0);
    EXPECT_DOUBLE_EQ(psi(0, 0, 0).real(), 0.0);
    EXPECT_DOUBLE_EQ(psi(0, 0, 0).imag(), 0.0);
}

}  // namespace
