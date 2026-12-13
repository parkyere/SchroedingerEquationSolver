// Pinned-spin contracts.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <random>
#include <vector>

import ses.spin;

namespace {

constexpr double kPi = std::numbers::pi;

ses::Spinor plus_x() {
    ses::Spinor s;
    const double r = 1.0 / std::sqrt(2.0);
    s.up = {r, 0.0};
    s.dn = {r, 0.0};
    return s;
}

TEST(Spin, LarmorPrecessesAtExactlyB) {
    ses::Spinor s = plus_x();
    const double b = 0.8;
    const double dt = 0.01;
    const int n = 500;
    for (int k = 0; k < n; ++k) {
        ses::spin_step(s, 0.0, 0.0, b, dt);
    }
    const ses::Vec3d p = ses::bloch_vector(s);
    // sign convention: U = e^{-i theta sigma/2}, phase +b t CCW about +B.
    EXPECT_NEAR(p.z, 0.0, 1e-12);
    EXPECT_NEAR(std::hypot(p.x, p.y), 1.0, 1e-12);
    const double phase = std::atan2(p.y, p.x);
    double expect = b * n * dt;
    while (expect > kPi) {
        expect -= 2.0 * kPi;
    }
    EXPECT_NEAR(phase, expect, 1e-9);
    EXPECT_NEAR(std::norm(s.up) + std::norm(s.dn), 1.0, 1e-12);
}

TEST(Spin, ResonantCircularDriveRabiFlips) {
    ses::Spinor s;  // |up> = +z
    const double b0 = 1.0;
    const double b1 = 0.05;
    const double dt = 0.001;
    const int n = static_cast<int>(kPi / b1 / dt + 0.5);  // half Rabi cycle
    for (int k = 0; k < n; ++k) {
        const double t = k * dt;
        // lab-frame circular drive co-rotating with +B (CCW).
        const double bx = b1 * std::cos(b0 * t);
        const double by = b1 * std::sin(b0 * t);
        ses::spin_step(s, bx, by, b0, dt);
    }
    EXPECT_NEAR(ses::bloch_vector(s).z, -1.0,
                5e-3);  // full flip at t = pi / Omega_R
}

TEST(Spin, MeasurementCollapsesOntoTheAxis) {
    const double r = 1.0 / std::sqrt(3.0);
    ses::Spinor s = plus_x();
    EXPECT_EQ(ses::spin_measure(s, 1.0, 0.0, 0.0, 0.5), +1);
    EXPECT_NEAR(ses::bloch_vector(s).x, 1.0, 1e-12);
    // tilted axis: Born picks +-, collapsed state = eigenstate (<sigma.n> = +-1)
    ses::Spinor a = plus_x();
    const int oa = ses::spin_measure(a, r, r, r, 0.0);   // u=0 -> plus
    EXPECT_EQ(oa, +1);
    const ses::Vec3d pa = ses::bloch_vector(a);
    EXPECT_NEAR(pa.x * r + pa.y * r + pa.z * r, 1.0, 1e-12);
    ses::Spinor b = plus_x();
    const int ob = ses::spin_measure(b, r, r, r, 0.999);  // u~1 -> minus
    EXPECT_EQ(ob, -1);
    const ses::Vec3d pb = ses::bloch_vector(b);
    EXPECT_NEAR(pb.x * r + pb.y * r + pb.z * r, -1.0, 1e-12);
}

// The outcome flips exactly at the Born probability p = (1 + n.s) / 2: a draw
// just below p reads +n, just above reads -n. (u = 0 / 0.999 and eigenstates
// alone would pass with any p strictly between.)
TEST(Spin, MeasurementThresholdIsTheBornProbability) {
    struct Case {
        double nx, ny, nz, p;
    };
    const double r = 1.0 / std::sqrt(3.0);
    const Case cases[] = {
        {r, r, r, 0.5 * (1.0 + r)},                       // n.s = 1/sqrt 3
        {-0.5, std::sqrt(3.0) / 2.0, 0.0, 0.25},          // n.s = -1/2
        {0.0, 0.0, 1.0, 0.5},                             // n.s = 0
    };
    for (const Case& c : cases) {
        ses::Spinor below = plus_x();
        EXPECT_EQ(ses::spin_measure(below, c.nx, c.ny, c.nz, c.p - 1e-9), +1)
            << "p = " << c.p;
        ses::Spinor above = plus_x();
        EXPECT_EQ(ses::spin_measure(above, c.nx, c.ny, c.nz, c.p + 1e-9), -1)
            << "p = " << c.p;
    }
}

TEST(Spin, PiPulseRefocusesTheDetunedEnsemble) {
    const int kSpins = 64;
    const double tau = 8.0;
    const double dt = 0.005;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> det(-0.4, 0.4);
    std::vector<ses::Spinor> ens(kSpins);
    std::vector<double> dw(kSpins);
    for (int i = 0; i < kSpins; ++i) {
        ens[static_cast<std::size_t>(i)] = plus_x();
        dw[static_cast<std::size_t>(i)] = det(rng);
    }
    auto mxy = [&] {
        double sx = 0.0;
        double sy = 0.0;
        for (const ses::Spinor& s : ens) {
            const ses::Vec3d p = ses::bloch_vector(s);
            sx += p.x;
            sy += p.y;
        }
        return std::hypot(sx, sy) / kSpins;
    };
    const int n_tau = static_cast<int>(tau / dt + 0.5);
    for (int k = 0; k < n_tau; ++k) {
        for (int i = 0; i < kSpins; ++i) {
            ses::spin_step(ens[static_cast<std::size_t>(i)], 0.0, 0.0,
                           dw[static_cast<std::size_t>(i)], dt);
        }
    }
    const double fanned = mxy();
    EXPECT_LT(fanned, 0.4);
    for (ses::Spinor& s : ens) {
        ses::spin_rotate(s, 1.0, 0.0, 0.0, kPi);  // echo pi pulse
    }
    for (int k = 0; k < n_tau; ++k) {
        for (int i = 0; i < kSpins; ++i) {
            ses::spin_step(ens[static_cast<std::size_t>(i)], 0.0, 0.0,
                           dw[static_cast<std::size_t>(i)], dt);
        }
    }
    EXPECT_GT(mxy(), 0.999);  // refocus at 2 tau
}

// The spinor keeps the tilt of a Bloch vector arbitrarily close to a pole:
// acos(z) alone loses it (condition number 1/sin theta).
TEST(Spin, SpinorFromBlochKeepsSmallTiltsAtBothPoles) {
    for (const double pole : {1.0, -1.0}) {
        for (const double th : {1e-3, 1e-6, 1e-8}) {
            const double x = 0.6 * std::sin(th);
            const double y = -0.8 * std::sin(th);
            const ses::Vec3d p = ses::bloch_vector(
                ses::spinor_from_bloch(x, y, pole * std::cos(th)));
            EXPECT_NEAR(p.x / x, 1.0, 1e-6) << "theta = " << th;
            EXPECT_NEAR(p.y / y, 1.0, 1e-6) << "theta = " << th;
            EXPECT_NEAR(p.z, pole * std::cos(th), 1e-12);
        }
    }
}

// Half-angle amplitudes from the components, not from an angle: pi - theta is
// quantized to 4e-16, which is 2e-5 of a 1e-11 tilt at the -z pole.
TEST(Spin, SpinorFromBlochHasNoAngleQuantumAtTheLowerPole) {
    for (const double pole : {1.0, -1.0}) {
        for (const double th : {1e-4, 1e-9, 1e-11}) {
            const double x = 0.6 * std::sin(th);
            const double y = -0.8 * std::sin(th);
            const ses::Vec3d p = ses::bloch_vector(
                ses::spinor_from_bloch(x, y, pole * std::cos(th)));
            EXPECT_NEAR(p.x / x, 1.0, 1e-12) << "theta = " << pole * th;
            EXPECT_NEAR(p.y / y, 1.0, 1e-12) << "theta = " << pole * th;
        }
    }
}

// |+n> = cos(theta/2) |up> + e^{i phi} sin(theta/2) |dn>: the global phase is
// part of the product states the exact 4x4 lattice starts from.
TEST(Spin, SpinorFromBlochKeepsTheUpAmplitudeRealAndPositive) {
    for (const double th : {0.3, 1.2, 1.9, 3.0}) {
        for (const double phi : {0.4, 2.5, -1.1}) {
            const ses::Spinor s = ses::spinor_from_bloch(
                std::sin(th) * std::cos(phi), std::sin(th) * std::sin(phi),
                std::cos(th));
            EXPECT_NEAR(std::abs(s.up - std::cos(0.5 * th)), 0.0, 1e-14);
            EXPECT_NEAR(std::abs(s.dn - std::polar(std::sin(0.5 * th), phi)),
                        0.0, 1e-14);
        }
    }
}

// z_to_axis: the rotation exp(-i angle/2 axis.sigma) that carries +z onto n.
TEST(Spin, ZToAxisCarriesUpOntoTheDirectionAndBack) {
    const double r = 1.0 / std::sqrt(3.0);
    const ses::Vec3d dirs[] = {{0.0, 0.0, 1.0}, {0.0, 0.0, -1.0}, {r, r, -r},
                               {0.6, -0.8, 0.0}, {-0.28, 0.0, 0.96}};
    for (const ses::Vec3d& n : dirs) {
        const ses::AxisAngle a = ses::z_to_axis(n);
        ses::Spinor s;
        ses::spin_rotate(s, a.axis.x, a.axis.y, a.axis.z, a.angle);
        const ses::Vec3d p = ses::bloch_vector(s);
        EXPECT_NEAR(ses::length(p - n), 0.0, 1e-12) << n.x << "," << n.z;
        ses::Spinor back = ses::spinor_from_bloch(n.x, n.y, n.z);
        ses::spin_rotate(back, a.axis.x, a.axis.y, a.axis.z, -a.angle);
        EXPECT_NEAR(ses::bloch_vector(back).z, 1.0, 1e-12) << n.x << "," << n.z;
    }
    // acos(n.z) = 0 here: the tilt lives in the transverse components only.
    const double tilt = 1e-9;
    EXPECT_NEAR(ses::z_to_axis({tilt, 0.0, 1.0}).angle / tilt, 1.0, 1e-12);
}

}  // namespace
