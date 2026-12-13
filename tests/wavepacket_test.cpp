// RED: Gaussian wavepacket factory + observables spec.
// Atomic units (docs/ARCHITECTURE.md):
//     psi(x) = (2 pi s^2)^(-1/4) exp(-(x-x0)^2 / (4 s^2)) exp(i k0 x)

#include <complex>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
import ses.observables;
import ses.grid;
import ses.field;
import ses.wavepacket;

namespace {

using ses::Field1D;
using ses::Grid1D;

// Worst packet below (x0 = -1, sigma = 2): |psi|^2 ~ e^-28 at the near wall.
const Grid1D kGrid{-16.0, 16.0, 256};
constexpr double kX0 = 2.0;
constexpr double kSigma = 1.5;
constexpr double kK0 = 3.0;

TEST(GaussianWavepacket, IsNormalized) {
    const Field1D psi = ses::gaussian_wavepacket(kGrid, kX0, kSigma, kK0);
    EXPECT_NEAR(ses::norm_sq(psi), 1.0, 1e-12);
}

TEST(GaussianWavepacket, PhaseCarriesThePlaneWave) {
    const Field1D psi = ses::gaussian_wavepacket(kGrid, kX0, kSigma, kK0);
    for (int i = 0; i < psi.size(); ++i) {
        const double x = kGrid.coord(i);
        const std::complex<double> unwound =
            psi[i] * std::complex<double>{std::cos(-kK0 * x), std::sin(-kK0 * x)};
        EXPECT_NEAR(unwound.imag(), 0.0, 1e-12);
        EXPECT_GE(unwound.real(), -1e-12);
    }
}

TEST(GaussianWavepacket, ZeroMomentumPacketIsReal) {
    const Field1D psi = ses::gaussian_wavepacket(kGrid, 0.0, 1.0, 0.0);
    for (int i = 0; i < psi.size(); ++i) {
        EXPECT_EQ(psi[i].imag(), 0.0);
    }
}

TEST(Observables, MeanPositionOfPacketIsCenter) {
    const Field1D psi = ses::gaussian_wavepacket(kGrid, kX0, kSigma, kK0);
    EXPECT_NEAR(ses::mean_position(psi), kX0, 1e-10);
}

TEST(Observables, SigmaXOfPacketIsSigma) {
    const Field1D psi = ses::gaussian_wavepacket(kGrid, kX0, kSigma, kK0);
    EXPECT_NEAR(ses::sigma_x(psi), kSigma, 1e-10);
}

TEST(Observables, MeanMomentumOfPacketIsK0) {
    // Exercises the fft + wavenumbers pipeline the propagator relies on.
    const Field1D psi = ses::gaussian_wavepacket(kGrid, kX0, kSigma, kK0);
    EXPECT_NEAR(ses::mean_momentum(psi), kK0, 1e-8);
}

TEST(Observables, AreScaleInvariant) {
    constexpr double x0 = -1.0;
    constexpr double sigma = 2.0;
    constexpr double k0 = 1.0;
    Field1D psi = ses::gaussian_wavepacket(kGrid, x0, sigma, k0);
    for (int i = 0; i < psi.size(); ++i) {
        psi[i] = 7.0 * psi[i];
    }
    EXPECT_NEAR(ses::mean_position(psi), x0, 1e-10);
    EXPECT_NEAR(ses::sigma_x(psi), sigma, 1e-10);
    EXPECT_NEAR(ses::mean_momentum(psi), k0, 1e-8);
}

// A broken state must not read as a converged E = 0 eigenstate.
TEST(Observables, NanAmplitudeReadsNanNotZero) {
    Field1D psi = ses::gaussian_wavepacket(kGrid, kX0, kSigma, kK0);
    psi[5] = std::complex<double>{std::numeric_limits<double>::quiet_NaN(), 0.0};
    const std::vector<double> v(static_cast<std::size_t>(kGrid.n), 1.0);
    EXPECT_TRUE(std::isnan(ses::mean_position(psi)));
    EXPECT_TRUE(std::isnan(ses::sigma_x(psi)));
    EXPECT_TRUE(std::isnan(ses::mean_momentum(psi)));
    EXPECT_TRUE(std::isnan(ses::mean_energy(psi, v)));
    EXPECT_TRUE(std::isnan(ses::energy_variance(psi, v)));
}

}  // namespace
