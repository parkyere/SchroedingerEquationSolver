// rotate_z / rotate_axis: exact unitary rotation (three-shear), |theta| < pi.
// WHY: rotate_z IS the (B/2) L_z paramagnetic evolution acting on the real
// wavefunction (physics-first), not a display-only rotation.


#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <algorithm>
#include <cstddef>
#include <vector>
import ses.rotation;
import ses.observables;
import ses.grid;
import ses.vec;
import ses.field;
import ses.wavepacket;

#define SES_TEST_UTIL_HARMONIC
#include "test_util.h"

namespace {

using ses_test::max_abs_diff;

using ses::Field3D;
using ses::Grid3D;

const Grid3D kGrid = ses_test::cube(-16.0, 16.0, 64);

// exp(-|r - (x0, y0, 0)|^2 / (2 sigma^2)), normalized.
Field3D blob(double x0, double y0, double sigma) {
    const double s = sigma / std::sqrt(2.0);
    return ses::gaussian_wavepacket(kGrid, ses::Vec3d{x0, y0, 0.0},
                                    ses::Vec3d{s, s, s}, ses::Vec3d{});
}

TEST(RotateZ, ConservesNormExactly) {
    Field3D f = blob(4.0, 0.0, 1.5);
    const double n0 = ses::norm_sq(f);
    ses::rotate_z(f, 0.6);
    EXPECT_NEAR(ses::norm_sq(f), n0, 1e-11);
}

TEST(RotateZ, MeanPositionRotates) {
    Field3D f = blob(4.0, 0.0, 1.5);
    const double theta = 0.6;
    ses::rotate_z(f, theta);
    const ses::Vec3d r = ses::mean_position(f);
    EXPECT_NEAR(r.x, 4.0 * std::cos(theta), 2e-2);
    EXPECT_NEAR(r.y, 4.0 * std::sin(theta), 2e-2);
    EXPECT_NEAR(r.z, 0.0, 1e-6);
}

TEST(RotateZ, ZSymmetricFieldIsInvariant) {
    const Grid3D& g = kGrid;
    Field3D f{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const double rho2 =
                    g.x.coord(i) * g.x.coord(i) + g.y.coord(j) * g.y.coord(j);
                const double z = g.z.coord(k);
                f(i, j, k) =
                    std::complex<double>{std::exp(-0.1 * rho2 - 0.1 * z * z), 0.0};
            }
        }
    }
    const Field3D before = f;
    ses::rotate_z(f, 0.5);
    EXPECT_LT(max_abs_diff(f, before), 2e-3);
}

TEST(RotateAxis, AgreesWithRotateZForAxisTwo) {
    Field3D a = blob(3.0, 1.0, 1.6);
    Field3D b = a;
    ses::rotate_z(a, 0.5);
    ses::rotate_axis(b, 2, 0.5);
    EXPECT_LT(max_abs_diff(a, b), 1e-13);
}

TEST(RotateAxis, AboutXRotatesInTheYZPlane) {
    Field3D f = blob(0.0, 4.0, 1.5);
    const double theta = 0.6;
    const double n0 = ses::norm_sq(f);
    ses::rotate_axis(f, 0, theta);
    EXPECT_NEAR(ses::norm_sq(f), n0, 1e-11);
    const ses::Vec3d r = ses::mean_position(f);
    EXPECT_NEAR(r.x, 0.0, 1e-6);
    EXPECT_NEAR(r.y, 4.0 * std::cos(theta), 2e-2);
    EXPECT_NEAR(r.z, 4.0 * std::sin(theta), 2e-2);
}

TEST(RotateAxis, AboutYConservesNormAndLeavesAYSymmetricFieldInvariant) {
    const Grid3D& g = kGrid;
    Field3D f{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const double s2 =
                    g.x.coord(i) * g.x.coord(i) + g.z.coord(k) * g.z.coord(k);
                const double y = g.y.coord(j);
                f(i, j, k) =
                    std::complex<double>{std::exp(-0.1 * s2 - 0.1 * y * y), 0.0};
            }
        }
    }
    const Field3D before = f;
    const double n0 = ses::norm_sq(f);
    ses::rotate_axis(f, 1, 0.5);
    EXPECT_NEAR(ses::norm_sq(f), n0, 1e-11);
    EXPECT_LT(max_abs_diff(f, before), 2e-3);
}

// Right-handed about +y turns z toward x, so a blob on +x moves toward -z.
// The y-symmetric field above is blind to that sign.
TEST(RotateAxis, AboutYRotatesInTheZXPlaneRightHanded) {
    Field3D f = blob(4.0, 0.0, 1.5);
    const double theta = 0.6;
    ses::rotate_axis(f, 1, theta);
    const ses::Vec3d r = ses::mean_position(f);
    EXPECT_NEAR(r.x, 4.0 * std::cos(theta), 2e-2);
    EXPECT_NEAR(r.y, 0.0, 1e-6);
    EXPECT_NEAR(r.z, -4.0 * std::sin(theta), 2e-2);
}

TEST(RotateZ, ComposesAdditively) {
    Field3D a = blob(3.0, 1.0, 1.6);
    Field3D b = a;
    ses::rotate_z(a, 0.3);
    ses::rotate_z(a, 0.4);
    ses::rotate_z(b, 0.7);
    EXPECT_LT(max_abs_diff(a, b), 2e-3);
}

}  // namespace
