// RED: anisotropic on purpose -- axis mix-up surfaces as a wrong per-axis number.


#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>
import ses.observables;
import ses.grid;
import ses.vec;
import ses.field;
import ses.wavepacket;
import ses.potential;

#define SES_TEST_UTIL_HARMONIC
#include "test_util.h"

namespace {

using ses::Field3D;
using ses::Grid1D;
using ses_test::cube;
using ses::Grid3D;
using ses::Vec3d;

const Grid3D kGrid = cube(-10.0, 10.0, 64);
const Vec3d kR0{1.0, -2.0, 0.5};
const Vec3d kSigma{0.8, 1.0, 1.2};
const Vec3d kK0{1.5, 0.0, -1.0};

// The 3D packet is the per-cell closed form, bit for bit: a cheaper
// construction (per-axis tables, pool threads) must keep every cell's value.
TEST(GaussianWavepacket3, EqualsThePerCellClosedFormBitwise) {
    const Grid3D g{Grid1D{-6.0, 6.0, 24}, Grid1D{-5.0, 7.0, 20},
                   Grid1D{-4.0, 4.0, 16}};
    const Vec3d r0{0.7, -1.1, 0.3};
    const Vec3d sigma{1.3, 0.9, 1.7};
    const Vec3d k0{0.8, -0.4, 1.9};
    const auto envelope = [](double u, double u0, double s) {
        return std::pow(2.0 * std::numbers::pi * s * s, -0.25) *
               std::exp(-(u - u0) * (u - u0) / (4.0 * s * s));
    };
    Field3D ref{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const double x = g.x.coord(i);
                const double y = g.y.coord(j);
                const double z = g.z.coord(k);
                const double env = envelope(x, r0.x, sigma.x) *
                                   envelope(y, r0.y, sigma.y) *
                                   envelope(z, r0.z, sigma.z);
                const double phase = k0.x * x + k0.y * y + k0.z * z;
                ref(i, j, k) = std::complex<double>{env * std::cos(phase),
                                                    env * std::sin(phase)};
            }
        }
    }
    ses::normalize(ref);
    const Field3D psi = ses::gaussian_wavepacket(g, r0, sigma, k0);
    std::size_t differing = 0;
    for (std::size_t c = 0; c < psi.data().size(); ++c) {
        if (psi.data()[c] != ref.data()[c]) {
            ++differing;
        }
    }
    EXPECT_EQ(differing, 0u) << "of " << psi.data().size() << " cells";
}

TEST(GaussianWavepacket3, IsNormalized) {
    const Field3D psi = ses::gaussian_wavepacket(kGrid, kR0, kSigma, kK0);
    EXPECT_NEAR(ses::norm_sq(psi), 1.0, 1e-12);
}

TEST(Observables3, MeanPositionPerAxis) {
    const Field3D psi = ses::gaussian_wavepacket(kGrid, kR0, kSigma, kK0);
    const Vec3d r = ses::mean_position(psi);
    EXPECT_NEAR(r.x, kR0.x, 1e-10);
    EXPECT_NEAR(r.y, kR0.y, 1e-10);
    EXPECT_NEAR(r.z, kR0.z, 1e-10);
}

TEST(Observables3, SigmaPerAxis) {
    const Field3D psi = ses::gaussian_wavepacket(kGrid, kR0, kSigma, kK0);
    const Vec3d s = ses::sigma_position(psi);
    EXPECT_NEAR(s.x, kSigma.x, 1e-10);
    EXPECT_NEAR(s.y, kSigma.y, 1e-10);
    EXPECT_NEAR(s.z, kSigma.z, 1e-10);
}

TEST(Observables3, MeanMomentumPerAxis) {
    const Field3D psi = ses::gaussian_wavepacket(kGrid, kR0, kSigma, kK0);
    const Vec3d p = ses::mean_momentum(psi);
    EXPECT_NEAR(p.x, kK0.x, 1e-8);
    EXPECT_NEAR(p.y, kK0.y, 1e-8);
    EXPECT_NEAR(p.z, kK0.z, 1e-8);
}

// A broken state must not read as a converged E = 0 eigenstate.
TEST(Observables3, NanAmplitudeReadsNanNotZero) {
    const Grid3D g = cube(-4.0, 4.0, 8);
    Field3D psi = ses::gaussian_wavepacket(g, Vec3d{}, Vec3d{1.0, 1.0, 1.0}, Vec3d{});
    psi(1, 2, 3) = std::complex<double>{std::numeric_limits<double>::quiet_NaN(), 0.0};
    const std::vector<double> v(static_cast<std::size_t>(g.size()), 1.0);
    EXPECT_TRUE(std::isnan(ses::mean_position(psi).x));
    EXPECT_TRUE(std::isnan(ses::sigma_position(psi).y));
    EXPECT_TRUE(std::isnan(ses::mean_momentum(psi).z));
    EXPECT_TRUE(std::isnan(ses::mean_energy(psi, v)));
    EXPECT_TRUE(std::isnan(ses::mean_lz(psi)));
}

// n=8 on [0,8) -> integer grid points x=0..7; exact EXPECT_EQ below.
const Grid3D kIntGrid = cube(0.0, 8.0, 8);

TEST(HarmonicPotential3, ExactValuesAndMinimum) {
    // V = 1/2 omega^2 |r-c|^2 (omega = 2: prefactor 2).
    const std::vector<double> v = ses::harmonic_potential(kIntGrid, 2.0, Vec3d{1.0, 2.0, 3.0});
    ASSERT_EQ(v.size(), 512u);
    EXPECT_EQ(v[static_cast<std::size_t>(kIntGrid.flat(1, 2, 3))], 0.0);
    EXPECT_EQ(v[static_cast<std::size_t>(kIntGrid.flat(3, 2, 3))], 8.0);   // dx=2
    EXPECT_EQ(v[static_cast<std::size_t>(kIntGrid.flat(1, 4, 3))], 8.0);   // dy=2
    EXPECT_EQ(v[static_cast<std::size_t>(kIntGrid.flat(1, 2, 5))], 8.0);   // dz=2
    EXPECT_EQ(v[static_cast<std::size_t>(kIntGrid.flat(2, 3, 4))], 6.0);   // (1,1,1)
}

TEST(SoftCoulombPotential3, ExactValuesAndFiniteAtNucleus) {
    // V = -Z/sqrt(|r-c|^2 + a^2).
    const std::vector<double> v =
        ses::soft_coulomb_potential(kIntGrid, 1.0, 1.0, Vec3d{2.0, 2.0, 2.0});
    EXPECT_DOUBLE_EQ(v[static_cast<std::size_t>(kIntGrid.flat(2, 2, 2))], -1.0);
    EXPECT_DOUBLE_EQ(v[static_cast<std::size_t>(kIntGrid.flat(4, 2, 2))],
                     -1.0 / std::sqrt(5.0));
    EXPECT_DOUBLE_EQ(v[static_cast<std::size_t>(kIntGrid.flat(2, 4, 2))],
                     -1.0 / std::sqrt(5.0));
    EXPECT_DOUBLE_EQ(v[static_cast<std::size_t>(kIntGrid.flat(3, 3, 3))],
                     -1.0 / 2.0);  // |r-c|^2 = 3, +1 -> sqrt(4)
}

}  // namespace
