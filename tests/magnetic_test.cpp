// Magnetic split-operator propagator. Atomic units, symmetric gauge:
//     H = 1/2 p^2 + V + (B/2) L_z + (B^2/8) rho^2.


#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
import ses.magnetic;
import ses.propagator;
import ses.rotation;
import ses.grid;
import ses.vec;
import ses.field;
import ses.wavepacket;
import ses.potential;

#define SES_TEST_UTIL_HARMONIC
#include "test_util.h"

namespace {

using ses::Field3D;
using ses::Grid3D;
using ses_test::max_abs_diff;

const Grid3D kGrid = ses_test::cube(-12.0, 12.0, 32);

const std::vector<double>& soft_coulomb() {
    static const std::vector<double> v =
        ses::soft_coulomb_potential(kGrid, 1.0, 1.0, ses::Vec3d{});
    return v;
}

TEST(MagneticPropagator, EffectivePotentialCarriesTheDiamagneticTerm) {
    const Grid3D& g = kGrid;
    const std::vector<double>& v = soft_coulomb();
    const double b = 0.4;
    for (int axis = 0; axis < 3; ++axis) {
        SCOPED_TRACE(axis);
        const ses::MagneticPropagator3D prop{g, v, 0.01, b, axis};
        const std::vector<double>& veff = prop.effective_potential();
        for (int k = 0; k < g.z.n; k += 7) {
            for (int j = 0; j < g.y.n; j += 5) {
                for (int i = 0; i < g.x.n; i += 5) {
                    const double u[3] = {g.x.coord(i), g.y.coord(j), g.z.coord(k)};
                    const double p = u[(axis + 1) % 3];
                    const double q = u[(axis + 2) % 3];
                    const std::size_t n = static_cast<std::size_t>(g.flat(i, j, k));
                    EXPECT_NEAR(veff[n], v[n] + b * b / 8.0 * (p * p + q * q), 1e-12);
                }
            }
        }
    }
}

// The diamagnetic V is a free function of (V, grid, B, axis): a caller that
// only needs the potential (the hydrogen scene's field upload) must not build
// a propagator and its kinetic/half-potential phase tables to read it.
TEST(MagneticPropagator, DiamagneticPotentialIsTheEffectivePotential) {
    const Grid3D& g = kGrid;
    const std::vector<double>& v = soft_coulomb();
    for (int axis = 0; axis < 3; ++axis) {
        const ses::MagneticPropagator3D prop{g, v, 0.01, 0.4, axis};
        EXPECT_EQ(ses::diamagnetic_potential(v, g, 0.4, axis),
                  prop.effective_potential())
            << "axis " << axis;
    }
    EXPECT_EQ(ses::diamagnetic_potential(v, g, 0.0, 2), v);  // B = 0: V itself
    const ses::MagneticPropagator3D along_z{g, v, 0.01, 0.4};  // the default axis
    EXPECT_EQ(along_z.effective_potential(), ses::diamagnetic_potential(v, g, 0.4, 2));
}

// Sign of B is physical: it sets the SENSE of the Larmor precession, so a
// negative field must be a first-class input, not clamped or abs()'d away.
TEST(MagneticPropagator, NegativeFieldIsNotThePositiveOne) {
    const Field3D psi0 = ses::gaussian_wavepacket(kGrid, ses::Vec3d{2.5, 0.0, 0.5},
                                                  ses::Vec3d{1.4, 1.4, 1.4},
                                                  ses::Vec3d{0.0, 0.4, 0.0});
    Field3D neg = psi0;
    ses::MagneticPropagator3D{kGrid, soft_coulomb(), 0.01, -0.5}.step(neg, 40);
    Field3D pos = psi0;
    ses::MagneticPropagator3D{kGrid, soft_coulomb(), 0.01, 0.5}.step(pos, 40);
    EXPECT_GT(max_abs_diff(neg, pos), 1e-3);
}

// The diamagnetic term is even in B: flipping the sign must not change it.
TEST(MagneticPropagator, DiamagneticTermIsEvenInB) {
    const Grid3D& g = kGrid;
    const std::vector<double>& v = soft_coulomb();
    // Named objects: effective_potential() returns a reference to a MEMBER, so
    // binding it to a temporary's result would dangle (lifetime extension only
    // covers a reference bound directly to the temporary).
    const ses::MagneticPropagator3D pos{g, v, 0.01, 0.4};
    const ses::MagneticPropagator3D neg{g, v, 0.01, -0.4};
    const std::vector<double>& vp = pos.effective_potential();
    const std::vector<double>& vn = neg.effective_potential();
    ASSERT_EQ(vp.size(), vn.size());
    for (std::size_t i = 0; i < vp.size(); ++i) {
        EXPECT_NEAR(vp[i], vn[i], 1e-12);
    }
}

TEST(MagneticPropagator, ZeroFieldReducesToPlainPropagator) {
    const Grid3D& g = kGrid;
    const std::vector<double>& v = soft_coulomb();
    const double dt = 0.01;
    Field3D psi0 = ses::gaussian_wavepacket(g, ses::Vec3d{2.0, 1.0, 0.0},
                                            ses::Vec3d{1.5, 1.5, 1.5},
                                            ses::Vec3d{0.0, 0.3, 0.0});
    Field3D mag = psi0;
    Field3D plain = psi0;
    ses::MagneticPropagator3D{g, v, dt, 0.0}.step(mag, 30);
    ses::SplitOperator3D{g, v, dt}.step(plain, 30);
    EXPECT_LT(max_abs_diff(mag, plain), 1e-10);
}

// Exact operator identity for a V symmetric about the axis: L commutes with the
// core, so N steps = N core steps and one rotation by (B/2) N dt.
TEST(MagneticPropagator, EvolutionFactorsIntoCorePlusLarmorRotation) {
    const double dt = 0.01;
    const int n = 40;
    struct Case {
        const char* what;
        int axis;
        double b;
        ses::Vec3d r0, k0;
    };
    const Case cases[] = {
        {"+z", 2, 0.5, {2.5, 0.0, 0.5}, {0.0, 0.4, 0.0}},
        {"-z", 2, -0.5, {2.5, 0.0, 0.5}, {0.0, 0.4, 0.0}},
        {"+x", 0, 0.5, {0.5, 2.5, 0.0}, {0.4, 0.0, 0.0}},
        {"+y", 1, 0.5, {0.0, 0.5, 2.5}, {0.4, 0.0, 0.0}},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.what);
        const Field3D psi0 =
            ses::gaussian_wavepacket(kGrid, c.r0, ses::Vec3d{1.4, 1.4, 1.4}, c.k0);
        const ses::MagneticPropagator3D prop{kGrid, soft_coulomb(), dt, c.b, c.axis};
        Field3D mag = psi0;
        prop.step(mag, n);
        Field3D ref = psi0;
        ses::SplitOperator3D{kGrid, prop.effective_potential(), dt}.step(ref, n);
        ses::rotate_axis(ref, c.axis, 0.5 * c.b * (n * dt));
        // The discrete three-shear rotation does not exactly commute with the
        // core: ~1e-5, not a defect.
        EXPECT_LT(max_abs_diff(mag, ref), 1e-4);
    }
}

TEST(MagneticPropagator, ConservesNorm) {
    const Grid3D& g = kGrid;
    const std::vector<double>& v = soft_coulomb();
    Field3D psi = ses::gaussian_wavepacket(g, ses::Vec3d{2.0, 0.0, 0.0},
                                           ses::Vec3d{1.5, 1.5, 1.5},
                                           ses::Vec3d{0.0, 0.3, 0.0});
    const double n0 = ses::norm_sq(psi);
    ses::MagneticPropagator3D{g, v, 0.01, 0.6}.step(psi, 60);
    EXPECT_NEAR(ses::norm_sq(psi), n0, 1e-8);
}

}  // namespace
