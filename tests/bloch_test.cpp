// ses.bloch: lattice_bands + TiltedSplitOperator1D.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>

import ses.bloch;
import ses.field;
import ses.grid;
import ses.observables;
import ses.wavepacket;

namespace {

TEST(LatticeBands, FreeLimitFoldsTheParabola) {
    for (const double kl : {1.0, 0.8}) {
        const double g2 = 2.0 * kl;
        for (const double q : {0.0, 0.3, 0.9}) {
            const std::vector<double> e = ses::lattice_bands(0.0, kl, q, 4);
            ASSERT_EQ(e.size(), 4u);
            std::vector<double> want;
            for (int m = -3; m <= 3; ++m) {
                const double k = q + m * g2;
                want.push_back(0.5 * k * k);
            }
            std::sort(want.begin(), want.end());
            for (int n = 0; n < 4; ++n) {
                EXPECT_NEAR(e[static_cast<std::size_t>(n)],
                            want[static_cast<std::size_t>(n)], 1e-9)
                    << "band " << n << " at q = " << q << ", kl = " << kl;
            }
        }
    }
}

TEST(LatticeBands, FirstGapAtTheZoneEdgeIsHalfV0) {
    const double v0 = 0.1;  // weak lattice: first-order PT regime
    for (const double kl : {1.0, 0.8}) {
        const std::vector<double> e = ses::lattice_bands(v0, kl, kl, 2);
        EXPECT_NEAR(e[1] - e[0], 0.5 * v0, 0.1 * 0.5 * v0) << "kl = " << kl;
        // bands stay monotone across the half zone (no crossing)
        const std::vector<double> mid = ses::lattice_bands(v0, kl, 0.5 * kl, 2);
        EXPECT_LT(mid[0], e[0]) << "kl = " << kl;
        EXPECT_GT(mid[1], e[1]) << "kl = " << kl;
    }
}

TEST(TiltedSplitOperator1D, FreeTiltIsExactlyUniformAcceleration) {
    const ses::Grid1D g{-40.0, 40.0, 2048};
    const std::vector<double> zero(static_cast<std::size_t>(g.n), 0.0);
    const double f = 0.3;
    const double dt = 0.005;
    ses::TiltedSplitOperator1D prop{g, zero, dt, f};
    const double k0 = 1.0;
    const double x0 = -20.0;
    ses::Field1D psi = ses::gaussian_wavepacket(g, x0, 3.0, k0);
    const int steps = 1600;
    prop.step(psi, steps);
    const double t = steps * dt;
    EXPECT_NEAR(ses::mean_position(psi), x0 + k0 * t + 0.5 * f * t * t, 1e-6);
    EXPECT_NEAR(prop.drift(), f * t, 1e-12);
}

TEST(TiltedSplitOperator1D, BlochOscillationReturnsInsteadOfRunningAway) {
    // depth s = V0/E_R = 3: open gaps, negligible Zener (F a << gap^2/bandwidth)
    const double kl = 1.0;
    const double a = std::numbers::pi / kl;
    const ses::Grid1D g{-13.0 * a, 13.0 * a, 2048};
    const double v0 = 1.5;
    std::vector<double> v(static_cast<std::size_t>(g.n));
    for (int i = 0; i < g.n; ++i) {
        const double s = std::sin(kl * g.coord(i));
        v[static_cast<std::size_t>(i)] = v0 * s * s;
    }
    const double f = 0.05;
    const double t_b = 2.0 * kl / f;  // Bloch period G/F
    const double dt = 0.01;
    ses::TiltedSplitOperator1D prop{g, v, dt, f};
    // broad packet at a well minimum: ground band, q ~ 0
    ses::Field1D psi = ses::gaussian_wavepacket(g, 0.0, 6.0, 0.0);
    auto mean_x = [&] { return ses::mean_position(psi); };
    const double x0 = mean_x();
    const int steps = static_cast<int>(t_b / dt + 0.5);
    double excursion = 0.0;
    for (int s = 0; s < steps; s += 50) {
        prop.step(psi, std::min(50, steps - s));
        excursion = std::max(excursion, std::abs(mean_x() - x0));
    }
    const double free_fall = 0.5 * f * t_b * t_b;
    EXPECT_LT(excursion, 0.15 * free_fall);
    EXPECT_LT(std::abs(mean_x() - x0), 1.5);
}

// Density after 18 Bloch periods on an 8-period box (k_max/G = 16 at n = 256).
std::vector<double> density_after_18_periods(int n, double f) {
    const double kl = 1.0;
    const double half = 4.0 * std::numbers::pi / kl;
    const double v0 = 1.5;
    const double dt = 0.04;
    const int steps =
        static_cast<int>(18.0 * (2.0 * kl / std::abs(f)) / dt + 0.5);
    const ses::Grid1D g{-half, half, n};
    std::vector<double> v(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double s = std::sin(kl * g.coord(i));
        v[static_cast<std::size_t>(i)] = v0 * s * s;
    }
    ses::TiltedSplitOperator1D prop{g, v, dt, f};
    ses::Field1D psi = ses::gaussian_wavepacket(g, 0.0, 2.0, 0.0);
    prop.step(psi, steps);
    EXPECT_NEAR(prop.drift(), f * steps * dt, 1e-9) << "n = " << n;
    std::vector<double> rho(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        rho[static_cast<std::size_t>(i)] = std::norm(psi[i]);
    }
    return rho;
}

// Past 16 Bloch periods an unbounded A(t) carries the occupied canonical k
// over the FFT edge. Oracle: the same box at n = 512.
TEST(TiltedSplitOperator1D, BlochOscillationOutlivesTheNyquistDrift) {
    const std::vector<double> coarse = density_after_18_periods(256, 0.2);
    const std::vector<double> fine = density_after_18_periods(512, 0.2);
    const double peak = *std::max_element(fine.begin(), fine.end());
    double worst = 0.0;
    for (std::size_t i = 0; i < coarse.size(); ++i) {
        worst = std::max(worst, std::abs(coarse[i] - fine[2 * i]));
    }
    EXPECT_LT(worst, 1e-3 * peak);
}

TEST(TiltedSplitOperator1D, ReversedForceIsTheMirrorImage) {
    const std::vector<double> right = density_after_18_periods(256, 0.2);
    const std::vector<double> left = density_after_18_periods(256, -0.2);
    const double peak = *std::max_element(right.begin(), right.end());
    const std::size_t n = right.size();
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        worst = std::max(worst, std::abs(left[(n - i) % n] - right[i]));
    }
    EXPECT_LT(worst, 1e-3 * peak);
}

// A wave in every octant of k, heaviest at the edge the drift runs into (what
// Zener tunnelling builds up): making room there may fold the opposite octant,
// not the six in between. A folded packet lands half a box from its ray.
TEST(TiltedSplitOperator1D, FullSpectrumLosesOneOctantToTheEdge) {
    const ses::Grid1D g{-80.0, 80.0, 512};
    const double k_max = std::numbers::pi / g.spacing();
    const double dt = 0.01;
    const std::vector<double> weight = {0.50, 0.04, 0.05, 0.06,
                                        0.07, 0.08, 0.09, 0.11};
    ses::Field1D psi{g};
    for (std::size_t q = 0; q < weight.size(); ++q) {
        const double k0 = k_max * (-0.875 + 0.25 * static_cast<double>(q));
        const ses::Field1D packet = ses::gaussian_wavepacket(g, 0.0, 2.0, k0);
        for (int i = 0; i < g.n; ++i) {
            psi[i] += std::sqrt(weight[q]) * packet[i];
        }
    }
    ses::TiltedSplitOperator1D prop{
        g, std::vector<double>(static_cast<std::size_t>(g.n), 0.0), dt, 0.01};
    prop.step(psi, 400);  // rays: |x| < 36
    double outside = 0.0;
    for (int i = 0; i < g.n; ++i) {
        if (std::abs(g.coord(i)) > 42.0) {
            outside += std::norm(psi[i]) * g.spacing();
        }
    }
    EXPECT_LT(outside, 0.15);
}

// Without a lattice the canonical k stands still, so the kinetic momentum may
// pass k_max: a regauge that follows F t instead of the wave folds it back.
TEST(TiltedSplitOperator1D, FreeFallPassesTheNyquistMomentum) {
    const ses::Grid1D g{-40.0, 40.0, 128};
    const double length = g.xmax - g.xmin;
    const double k_max = std::numbers::pi / g.spacing();
    const double f = 0.3;
    const double dt = 0.01;
    const int steps = static_cast<int>(1.5 * k_max / f / dt);
    ses::TiltedSplitOperator1D prop{
        g, std::vector<double>(static_cast<std::size_t>(g.n), 0.0), dt, f};
    ses::Field1D psi = ses::gaussian_wavepacket(g, 0.0, 3.0, 0.0);
    prop.step(psi, steps);
    const double t = steps * dt;
    ASSERT_GT(prop.drift(), 1.4 * k_max);
    // mean position on the periodic box
    std::complex<double> ring{};
    for (int i = 0; i < g.n; ++i) {
        ring += std::norm(psi[i]) *
                std::polar(1.0, 2.0 * std::numbers::pi * g.coord(i) / length);
    }
    const double x = std::arg(ring) * length / (2.0 * std::numbers::pi);
    EXPECT_NEAR(std::remainder(x - 0.5 * f * t * t, length), 0.0, 1e-6);
}

TEST(LatticeBands, PeriodicAcrossMultipleBrillouinZones) {
    const double kl = 1.0;
    const double g2 = 2.0 * kl;
    const double v0 = 1.2;
    for (const double q0 : {-0.75, 0.0, 0.4, 1.0}) {
        const std::vector<double> ref = ses::lattice_bands(v0, kl, q0, 3);
        ASSERT_EQ(ref.size(), 3u);
        for (const int p : {-20, -3, -1, 1, 4, 25}) {
            const std::vector<double> shifted =
                ses::lattice_bands(v0, kl, q0 + p * g2, 3);
            ASSERT_EQ(shifted.size(), 3u);
            for (std::size_t b = 0; b < 3; ++b) {
                EXPECT_NEAR(shifted[b], ref[b], 1e-11)
                    << "q0=" << q0 << " p=" << p << " band=" << b;
            }
        }
    }
}

}  // namespace
