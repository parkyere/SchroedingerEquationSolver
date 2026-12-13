// Linear-combination spectra. Fock-Darwin quanta: Right (L_z = +1) Omega + B/2,
// Left Omega - B/2; the assignment is pinned by tests/ho2d_test.cpp FockDarwinSpectrum.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <utility>
#include <vector>

import ses.ladder;
import ses.lattice2d;
import ses.field;
import ses.grid;
import ses.observables;
import ses.potential;
import ses.wavepacket;

namespace {

TEST(HoSpectrum, OneDEigenstateIsOneLineAndCoherentReconstructs) {
    const ses::Grid1D g{-40.0, 40.0, 2048};
    const double omega = 0.5;
    const ses::Field1D n3 = ses::ho_eigenstate(g, omega, 3);
    const auto lines = ses::ho1d_spectrum(n3, omega, 10.0);
    ASSERT_GE(lines.size(), 5u);
    double total = 0.0;
    for (const auto& [e, w] : lines) {
        total += w;
    }
    EXPECT_NEAR(total, 1.0, 1e-6);
    EXPECT_NEAR(lines[3].first, 3.5 * omega, 1e-12);
    EXPECT_GT(lines[3].second, 0.999);

    // Coherent state: weighted mean rebuilds <H>.
    const double sig = 1.0 / std::sqrt(2.0 * omega);
    const ses::Field1D coh = ses::gaussian_wavepacket(g, 4.0, sig, 0.0);
    const std::vector<double> v = ses::harmonic_potential(g, omega, 0.0);
    const auto cl = ses::ho1d_spectrum(coh, omega, 20.0);
    double mean = 0.0;
    double tot = 0.0;
    for (const auto& [e, w] : cl) {
        mean += e * w;
        tot += w;
    }
    EXPECT_GT(tot, 0.999);
    EXPECT_NEAR(mean / tot, ses::mean_energy(coh, v), 0.01);
}

// Each line is the projection onto the Hermite-Gauss oracle of its level,
// bit for bit: the strip may be computed any cheaper way that keeps that.
TEST(HoSpectrum, OneDLinesAreTheEigenstateProjectionsBitwise) {
    const ses::Grid1D g{-60.0, 60.0, 4096};
    const double omega = 0.25;
    ses::Field1D psi = ses::gaussian_wavepacket(g, 5.5, 1.1, 0.4);  // squeezed, moving
    const auto lines = ses::ho1d_spectrum(psi, omega, 12.0);
    ASSERT_EQ(lines.size(), 48u);  // (n + 1/2) w <= 12
    for (std::size_t n = 0; n < lines.size(); ++n) {
        const ses::Field1D basis =
            ses::ho_eigenstate(g, omega, static_cast<int>(n));
        EXPECT_EQ(lines[n].first, (static_cast<double>(n) + 0.5) * omega);
        EXPECT_EQ(lines[n].second, std::norm(ses::inner_product(basis, psi)))
            << "level " << n;
    }
}

TEST(HoSpectrum, FockDarwinGroundIsOneLineAndBReconstructs) {
    const ses::Grid3D g{ses::Grid1D{-20.0, 20.0, 128},
                        ses::Grid1D{-20.0, 20.0, 128},
                        ses::Grid1D{0.0, 2.0, 1}};
    const double w0 = 0.5;
    const double b = 0.6;
    const double om = std::sqrt(w0 * w0 + 0.25 * b * b);
    // Lattice ground at B (qdot boot path); single z = 0 plane, so the 3D
    // builder matches the 2D slab.
    const std::vector<double> v =
        ses::harmonic_potential(g, w0, ses::Vec3d{});
    ses::PeierlsLattice2D prop{g, v, 0.005};
    prop.set_uniform_field(b);
    ses::Field3D psi{g};
    for (int j = 0; j < g.y.n; ++j) {
        const double y = g.y.coord(j);
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i);
            psi(i, j, 0) = std::exp(-(x * x + y * y) / 18.0);
        }
    }
    ses::normalize(psi);
    prop.relax(psi, 4000);
    const double e_meas = prop.energy(psi);
    ASSERT_NEAR(e_meas, om, 0.02 * om);  // the qdot contract

    const auto lines = ses::fock_darwin_spectrum(psi, w0, b, 4.0);
    ASSERT_GE(lines.size(), 3u);
    double tot = 0.0;
    double mean = 0.0;
    double wmax = 0.0;
    std::size_t imax = 0;
    for (std::size_t k = 0; k < lines.size(); ++k) {
        tot += lines[k].second;
        mean += lines[k].first * lines[k].second;
        if (lines[k].second > wmax) {
            wmax = lines[k].second;
            imax = k;
        }
    }
    EXPECT_GT(tot, 0.98);
    EXPECT_GT(wmax, 0.95);
    EXPECT_NEAR(lines[imax].first, om, 0.03);
    EXPECT_NEAR(mean / tot, e_meas, 0.05);
}

}  // namespace
