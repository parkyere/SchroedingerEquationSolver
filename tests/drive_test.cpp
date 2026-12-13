// RED: time-dependent dipole drive V(r, t) = amplitude * (axis . r) * cos(omega t),
// inserted as scalar half-kicks around the static Strang step; the kicks are
// diagonal, so amplitude 0 leaves the static tables bitwise-identical.

#include <complex>

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <vector>
#include <algorithm>
#include <cstddef>
import ses.drive;
import ses.propagator;
import ses.observables;
import ses.grid;
import ses.vec;
import ses.field;
import ses.wavepacket;
import ses.potential;

#define SES_TEST_UTIL_HARMONIC
#include "test_util.h"

namespace {

using ses::DipoleDrive;
using ses::Field3D;
using ses::Grid3D;
using ses::Vec3d;
using ses_test::cube;
using ses_test::HoState;
using ses_test::overlap_sq;

TEST(DipoleDrive, ZeroAmplitudeMatchesStaticBitwise) {
    const Grid3D g = cube(-8.0, 8.0, 16);
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, Vec3d{});
    const ses::SplitOperator3D prop{g, v, 0.02};
    const Field3D psi0 = ses::gaussian_wavepacket(g, Vec3d{1.0, 0.0, 0.0},
                                                  Vec3d{1.0, 1.0, 1.0}, Vec3d{});

    Field3D driven = psi0;
    ses::driven_step(driven, prop, DipoleDrive{Vec3d{0.0, 0.0, 1.0}, 0.0, 0.5}, 0.0, 10);
    Field3D fixed = psi0;
    prop.step(fixed, 10);

    EXPECT_EQ(ses_test::max_abs_diff(driven, fixed), 0.0);
}

// The half-kick fills its cells on the worker pool, and a pool region can
// throw (its bookkeeping allocates; a body's exception is rethrown): a
// noexcept here would turn that into std::terminate.
TEST(DipoleDrive, TheHalfKickDoesNotPromiseNoexcept) {
    const Grid3D g = cube(-4.0, 4.0, 8);
    Field3D psi = ses::gaussian_wavepacket(g, Vec3d{}, Vec3d{1.0, 1.0, 1.0}, Vec3d{});
    const DipoleDrive d{Vec3d{0.0, 0.0, 1.0}, 0.1, 1.0};
    EXPECT_FALSE(noexcept(ses::apply_dipole_halfkick(psi, d, 0.0, 0.01)));
}

TEST(DipoleDrive, ConstantFieldObeysEhrenfest) {
    // omega 0 -> constant force; wide grid keeps the packet clear of the wrap.
    const Grid3D g = cube(-16.0, 16.0, 32);
    const std::vector<double> zero_v(static_cast<std::size_t>(g.size()), 0.0);
    const double dt = 0.04;
    const ses::SplitOperator3D prop{g, zero_v, dt};
    Field3D psi = ses::gaussian_wavepacket(g, Vec3d{}, Vec3d{1.5, 1.5, 1.5}, Vec3d{});

    const double e0 = 0.05;
    const int steps = 50;
    ses::driven_step(psi, prop, DipoleDrive{Vec3d{0.0, 0.0, 1.0}, e0, 0.0}, 0.0, steps);

    const double t = steps * dt;
    EXPECT_NEAR(ses::mean_momentum(psi).z, -e0 * t, 1e-8);
    EXPECT_NEAR(ses::mean_position(psi).z, -0.5 * e0 * t * t, 1e-6);
    EXPECT_NEAR(ses::norm_sq(psi), 1.0, 1e-12);
}

// Free packet: <p> is the sum of the half-kicks, the trapezoid of the cosine
// from t0 on, along the (non-unit) axis.
TEST(DipoleDrive, ObliqueDriveFromAnOffsetTimeDeliversTheTrapezoidImpulse) {
    const Grid3D g = cube(-16.0, 16.0, 32);
    const std::vector<double> zero_v(static_cast<std::size_t>(g.size()), 0.0);
    const double dt = 0.04;
    const ses::SplitOperator3D prop{g, zero_v, dt};
    Field3D psi = ses::gaussian_wavepacket(g, Vec3d{}, Vec3d{1.5, 1.5, 1.5}, Vec3d{});

    const DipoleDrive drive{Vec3d{0.3, -0.5, 0.8}, 0.05, 1.7};
    const double t0 = 1.3;
    const int steps = 20;
    ses::driven_step(psi, prop, drive, t0, steps);

    double cosines = 0.0;
    for (int s = 0; s < steps; ++s) {
        cosines += 0.5 * (std::cos(drive.omega * (t0 + s * dt)) +
                          std::cos(drive.omega * (t0 + (s + 1) * dt)));
    }
    const double impulse = -drive.amplitude * dt * cosines;
    const Vec3d p = ses::mean_momentum(psi);
    EXPECT_NEAR(p.x, impulse * drive.axis.x, 1e-8);
    EXPECT_NEAR(p.y, impulse * drive.axis.y, 1e-8);
    EXPECT_NEAR(p.z, impulse * drive.axis.z, 1e-8);
}

TEST(DipoleDrive, ResonantCoherentLadderAndSelectionRule) {
    // Resonant z-drive climbs the whole equal-gap ladder -> coherent state, not two-level Rabi.
    const double w0 = 1.0;
    const Grid3D g = cube(-8.0, 8.0, 32);
    const std::vector<double> v = ses::harmonic_potential(g, w0, Vec3d{});

    const Field3D ground = ses_test::harmonic_state(g, w0, HoState::Ground);
    const Field3D excited_z = ses_test::harmonic_state(g, w0, HoState::Z);
    const Field3D excited_y = ses_test::harmonic_state(g, w0, HoState::Y);

    const double e0 = 0.2;

    // Ehrenfest is exact for a quadratic + linear V: z(t), p(t) below are the
    // classical orbit from rest, and the state is the coherent state riding on
    // it, |alpha|^2 = w0 z^2 / 2 + p^2 / (2 w0) -- counter-rotating term
    // included (the rotating-wave (e0 t)^2 / (8 w0) reads 3.2e-3 low here,
    // 1.2e-3 in p0).
    struct Deviation {
        double z;
        double p0;
        double p1;
        double p_y;
        double norm;
    };
    auto run = [&](int refine) {
        const double dt = 0.05 / refine;
        const int steps = 283 * refine;  // lands near a sin(w0 t) maximum
        const double t = steps * dt;
        const ses::SplitOperator3D prop{g, v, dt};
        Field3D psi = ground;
        ses::driven_step(psi, prop, DipoleDrive{Vec3d{0.0, 0.0, 1.0}, e0, w0},
                         0.0, steps);
        const double z = -(e0 / (2.0 * w0)) * t * std::sin(w0 * t);
        const double p = -(e0 / (2.0 * w0)) *
                         (std::sin(w0 * t) + w0 * t * std::cos(w0 * t));
        const double alpha_sq = 0.5 * w0 * z * z + 0.5 * p * p / w0;
        return Deviation{
            ses::mean_position(psi).z - z,
            overlap_sq(ground, psi) - std::exp(-alpha_sq),
            overlap_sq(excited_z, psi) - alpha_sq * std::exp(-alpha_sq),
            overlap_sq(excited_y, psi), ses::norm_sq(psi)};
    };

    // What is left is the Strang error of the driven step: 5.0e-4 in z and
    // 1.1e-4 in the Poisson populations at dt = 0.05 (gates about twice that)...
    const Deviation coarse = run(1);
    EXPECT_LT(std::abs(coarse.z), 1e-3);
    EXPECT_LT(std::abs(coarse.p0), 3e-4);
    EXPECT_LT(std::abs(coarse.p1), 3e-4);
    // ...and it is second order: a quarter at dt / 2 (measured 3.98, 3.99, 4.02).
    const Deviation fine = run(2);
    EXPECT_LT(std::abs(fine.z), std::abs(coarse.z) / 3.0);
    EXPECT_LT(std::abs(fine.p0), std::abs(coarse.p0) / 3.0);
    EXPECT_LT(std::abs(fine.p1), std::abs(coarse.p1) / 3.0);

    // Selection rule: z-drive cannot populate the y state (<1_y|z|0> = 0 by
    // symmetry -- exactly, so only rounding is left: measured 1.6e-31).
    EXPECT_LT(coarse.p_y, 1e-20);
    EXPECT_NEAR(coarse.norm, 1.0, 1e-10);
}

}  // namespace
