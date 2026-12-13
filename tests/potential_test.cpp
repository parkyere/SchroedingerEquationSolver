// Potential and mask builders: pointwise values, band-limit oracles, egg-box
// budgets.


#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>
import ses.grid;
import ses.potential;
import ses.field;
import ses.imaginary_time;
import ses.observables;
import ses.propagator;
import ses.wavepacket;

#define SES_TEST_UTIL_HARMONIC
#include "test_util.h"

namespace {

using ses::Grid1D;
using ses_test::at;

// Integer coords -> values exact in binary: 0..7 and -8..7.
const Grid1D kGrid{0.0, 8.0, 8};
const Grid1D kUnitAxis{-8.0, 8.0, 16};
const ses::Grid3D kUnitCube{kUnitAxis, kUnitAxis, kUnitAxis};
// Three different lengths and spacings.
const ses::Grid3D kUnevenBox{kUnitAxis, Grid1D{-6.0, 6.0, 8}, Grid1D{-5.0, 5.0, 10}};

TEST(AbsorbingMask, OneInInteriorTapersToZeroAtWalls) {
    const ses::Grid3D& g = kUnitCube;
    const std::vector<double> m = ses::absorbing_mask(g, 3.0);
    ASSERT_EQ(m.size(), static_cast<std::size_t>(g.size()));
    // coord (0,0,0): deep interior.
    EXPECT_DOUBLE_EQ(at(m, g, 8, 8, 8), 1.0);
    // coord (-8,-8,-8): on the wall.
    EXPECT_NEAR(at(m, g, 0, 0, 0), 0.0, 1e-12);
    // coord (-7,0,0): x one step into the 3-wide layer -> sin^2(pi/6); y,z interior.
    EXPECT_NEAR(at(m, g, 1, 8, 8), 0.25, 1e-12);
}

TEST(AbsorbingMask, IsTheProductOfItsAxisRamps) {
    for (const ses::Grid3D& g : {kUnitCube, kUnevenBox}) {
        const std::vector<double> m = ses::absorbing_mask(g, 3.0);
        const std::vector<double> mx = ses::absorbing_mask(g.x, 3.0);
        const std::vector<double> my = ses::absorbing_mask(g.y, 3.0);
        const std::vector<double> mz = ses::absorbing_mask(g.z, 3.0);
        ses::for_each_cell(g, [&](int i, int j, int k, int flat) {
            EXPECT_DOUBLE_EQ(m[static_cast<std::size_t>(flat)],
                             mx[static_cast<std::size_t>(i)] *
                                 my[static_cast<std::size_t>(j)] *
                                 mz[static_cast<std::size_t>(k)]);
        });
    }
}

// Collapsed axis (n==1) has no walls -> factor 1; the corral open-boundary mask needs this.
TEST(AbsorbingMask, CollapsedAxisHasNoWalls) {
    const ses::Grid1D flat{-1.0, 1.0, 1};
    const std::vector<double> m1 = ses::absorbing_mask(flat, 3.0);
    ASSERT_EQ(m1.size(), 1u);
    EXPECT_DOUBLE_EQ(m1[0], 1.0);

    const ses::Grid1D ax{-16.0, 16.0, 8};  // h = 4: interior well clear of walls
    const ses::Grid3D g{ax, ax, flat};
    const std::vector<double> m = ses::absorbing_mask(g, 4.0);
    // x,y interior; collapsed z -> 1.
    EXPECT_DOUBLE_EQ(at(m, g, 4, 4, 0), 1.0);
    // x/y wall ramp survives (mask not all-1).
    EXPECT_NEAR(at(m, g, 0, 4, 0), 0.0, 1e-12);
}

TEST(BarrierPotential, SlabAlongXExactAndZeroElsewhere) {
    const ses::Grid3D& g = kUnitCube;
    // slab V=0.25 on x in [0,3), y/z-free.
    const std::vector<double> v = ses::barrier_potential(g, 0.25, 0.0, 3.0);
    ASSERT_EQ(v.size(), static_cast<std::size_t>(g.size()));
    EXPECT_EQ(at(v, g, 8, 8, 8), 0.25);    // x = 0
    EXPECT_EQ(at(v, g, 10, 2, 14), 0.25);  // x = 2, any y/z
    EXPECT_EQ(at(v, g, 7, 8, 8), 0.0);     // x = -1
    EXPECT_EQ(at(v, g, 11, 8, 8), 0.0);    // x = 3: half-open
}

TEST(BarrierPotential, OneDimensionalSlabExactAndHalfOpen) {
    // 1D overload (tunneling scene); half-open [x_lo,x_hi) like the 3D slab.
    const std::vector<double> v = ses::barrier_potential(kUnitAxis, 0.25, 0.0, 3.0);
    ASSERT_EQ(v.size(), 16u);
    EXPECT_EQ(v[8], 0.25);   // x = 0
    EXPECT_EQ(v[10], 0.25);  // x = 2
    EXPECT_EQ(v[7], 0.0);    // x = -1
    EXPECT_EQ(v[11], 0.0);   // x = 3: half-open upper edge
}

TEST(AbsorbingMask, OneDimensionalRampMatchesTheAxisFormula) {
    const std::vector<double> m = ses::absorbing_mask(kUnitAxis, 3.0);
    ASSERT_EQ(m.size(), 16u);
    EXPECT_DOUBLE_EQ(m[8], 1.0);     // x = 0: deep interior
    EXPECT_NEAR(m[0], 0.0, 1e-12);   // x = -8: on the wall
    EXPECT_NEAR(m[1], 0.25, 1e-12);  // x = -7: sin^2(pi/6)
    EXPECT_NEAR(m[2], 0.75, 1e-12);  // x = -6: sin^2(pi/3)
    EXPECT_EQ(m[3], 1.0);            // x = -5: the layer's inner edge
    // Upper wall at x = 8, off the grid: the last cell is one step inside.
    EXPECT_EQ(m[13], 1.0);
    EXPECT_NEAR(m[14], 0.75, 1e-12);
    EXPECT_NEAR(m[15], 0.25, 1e-12);
    for (double v : m) {
        EXPECT_GE(v, 0.0);
        EXPECT_LE(v, 1.0);
    }
}

TEST(DoubleWellPotential, MinimaBarrierAndSymmetryExact) {
    // V(x) = vb ((x/a)^2 - 1)^2.
    const std::vector<double> v = ses::double_well_potential(kUnitAxis, 0.1, 4.0);
    ASSERT_EQ(v.size(), 16u);
    EXPECT_EQ(v[8], 0.1);                 // x = 0: the barrier top
    EXPECT_EQ(v[4], 0.0);                 // x = -4: left minimum
    EXPECT_EQ(v[12], 0.0);                // x = +4: right minimum
    EXPECT_NEAR(v[0], 0.1 * 9.0, 1e-12);  // x = -8: ((4)-1)^2 = 9
    EXPECT_EQ(v[6], v[10]);               // symmetry about the origin
    EXPECT_EQ(v[2], v[14]);
}

TEST(PoschlTellerPotential, DepthAndSechProfileExact) {
    // V(x) = -v0 sech^2((x - x0)/a).
    const std::vector<double> v = ses::poschl_teller_potential(kUnitAxis, 0.375, 2.0);
    ASSERT_EQ(v.size(), 16u);
    EXPECT_DOUBLE_EQ(v[8], -0.375);  // x = 0: the well bottom
    const double c1 = std::cosh(1.0);
    EXPECT_DOUBLE_EQ(v[10], -0.375 / (c1 * c1));  // x = 2 = a
    EXPECT_DOUBLE_EQ(v[6], v[10]);                // even about the center
    for (double x : v) {
        EXPECT_LT(x, 0.0);
    }
}

TEST(MorsePotential, MinimumDissociationAndInnerWall) {
    // V(x) = d (1 - e^{-alpha (x - x0)})^2.
    const std::vector<double> v = ses::morse_potential(kUnitAxis, 0.3, 0.5, -2.0);
    ASSERT_EQ(v.size(), 16u);
    EXPECT_EQ(v[6], 0.0);  // x = -2 = x0: the minimum
    const double e3 = std::exp(-0.5 * 3.0);  // x = 1: alpha (x - x0) = 1.5
    EXPECT_DOUBLE_EQ(v[9], 0.3 * (1.0 - e3) * (1.0 - e3));
    EXPECT_LT(v[15], 0.3);        // approaches d from below on the right
    EXPECT_GT(v[15], 0.25);
    EXPECT_GT(v[0], 0.3);         // the left wall towers past d
    EXPECT_GT(v[0], 10.0 * v[15]);
}

TEST(HarmonicPotential, ExactValuesAndMinimum) {
    // V(x) = 1/2 omega^2 (x-x0)^2 (convention); omega = 2, x0 = 1.
    const std::vector<double> v = ses::harmonic_potential(kGrid, 2.0, 1.0);
    ASSERT_EQ(v.size(), 8u);
    EXPECT_EQ(v[1], 0.0);   // minimum at the center
    EXPECT_EQ(v[3], 8.0);   // 2 * (3-1)^2
    EXPECT_EQ(v[0], 2.0);   // 2 * (0-1)^2
}

TEST(HarmonicPotential, IsSymmetricAboutCenter) {
    // x0 = 4: V(4+d) == V(4-d).
    const std::vector<double> v = ses::harmonic_potential(kGrid, 1.0, 4.0);
    EXPECT_EQ(v[1], v[7]);
    EXPECT_EQ(v[2], v[6]);
    EXPECT_EQ(v[3], v[5]);
}

TEST(SoftCoulombPotential, ExactValuesAndFiniteAtNucleus) {
    // Z = 1, a = 1, nucleus at x0 = 2.
    const std::vector<double> v = ses::soft_coulomb_potential(kGrid, 1.0, 1.0, 2.0);
    EXPECT_DOUBLE_EQ(v[2], -1.0);                    // center: -Z/a, FINITE
    EXPECT_DOUBLE_EQ(v[4], -1.0 / std::sqrt(5.0));   // dx=2: -1/sqrt(4+1)
    EXPECT_DOUBLE_EQ(v[0], -1.0 / std::sqrt(5.0));   // symmetric partner
}

TEST(SoftCoulombPotential, DeepestAtNucleusAndAttractive) {
    const std::vector<double> v = ses::soft_coulomb_potential(kGrid, 2.0, 0.5, 3.0);
    for (std::size_t i = 0; i < v.size(); ++i) {
        EXPECT_LT(v[i], 0.0);
        EXPECT_GE(v[i], v[3]);       // nowhere deeper than the nucleus
    }
    EXPECT_DOUBLE_EQ(v[3], -4.0);    // -Z/a = -2/0.5
}

// V_i = -Z (2/pi) Si(pi r/h) / r at every cell, -2Z/h on the nucleus.
TEST(RegularizedCoulombPotential, IsTheBandLimitedCoulombEverywhere) {
    const ses::Grid3D& g = kUnitCube;  // nucleus at index 8
    const std::vector<double> v = ses::regularized_coulomb_potential(g, 1.0, ses::Vec3d{});
    ASSERT_EQ(v.size(), static_cast<std::size_t>(g.size()));
    EXPECT_DOUBLE_EQ(at(v, g, 8, 8, 8), -2.0);  // -2Z/h
    EXPECT_DOUBLE_EQ(at(v, g, 9, 8, 8),
                     -ses::band_limited_coulomb(1.0, 1.0));
    EXPECT_DOUBLE_EQ(at(v, g, 9, 9, 9),
                     -ses::band_limited_coulomb(std::sqrt(3.0), 1.0));
    // No window: 7 cells out is still the band-limited value, not -1/7.
    EXPECT_DOUBLE_EQ(at(v, g, 15, 8, 8),
                     -ses::band_limited_coulomb(7.0, 1.0));
    EXPECT_NE(at(v, g, 15, 8, 8), -1.0 / 7.0);
    const double center = at(v, g, 8, 8, 8);
    for (double x : v) {
        EXPECT_LT(x, 0.0);
        EXPECT_TRUE(std::isfinite(x));
        EXPECT_GE(x, center);
    }
}

TEST(RegularizedCoulombPotential, MultiCenterSuperposesWithPerCenterRegularization) {
    const ses::Grid3D& g = kUnitCube;
    const std::vector<ses::Vec3d> centers = {{-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
    const std::vector<double> v = ses::regularized_coulomb_potential(g, 1.0, centers);
    ASSERT_EQ(v.size(), static_cast<std::size_t>(g.size()));
    const double b1 = ses::band_limited_coulomb(1.0, 1.0);
    const double b2 = ses::band_limited_coulomb(2.0, 1.0);
    EXPECT_DOUBLE_EQ(at(v, g, 7, 8, 8), -2.0 - b2);
    EXPECT_DOUBLE_EQ(at(v, g, 8, 8, 8), -2.0 * b1);
    EXPECT_DOUBLE_EQ(at(v, g, 6, 8, 8),
                     at(v, g, 10, 8, 8));
}

TEST(RegularizedCoulombPotential, ScalesWithChargeAndInverseSpacing) {
    const ses::Grid1D ax{-4.0, 4.0, 16};  // h = 0.5
    const ses::Grid3D g{ax, ax, ax};
    const std::vector<double> v = ses::regularized_coulomb_potential(g, 2.0, ses::Vec3d{});
    EXPECT_DOUBLE_EQ(at(v, g, 8, 8, 8), -2.0 * 2.0 / 0.5);
    EXPECT_DOUBLE_EQ(at(v, g, 9, 8, 8),
                     -2.0 * ses::band_limited_coulomb(0.5, 0.5));
}

TEST(RegularizedCoulomb, AnOffGridNucleusIsTheSameFunctionOfDistance) {
    const ses::Grid1D axis{-4.0, 4.0, 16};  // h = 0.5
    const ses::Grid3D g{axis, axis, axis};
    const ses::Vec3d c{0.1, 0.0, 0.0};
    const std::vector<double> v = ses::regularized_coulomb_potential(g, 1.0, c);
    EXPECT_DOUBLE_EQ(at(v, g, 8, 8, 8),
                     -ses::band_limited_coulomb(0.1, 0.5));
    EXPECT_DOUBLE_EQ(at(v, g, 9, 8, 8),
                     -ses::band_limited_coulomb(0.4, 0.5));
    EXPECT_DOUBLE_EQ(at(v, g, 7, 8, 8),
                     -ses::band_limited_coulomb(0.6, 0.5));
}

// Si(x) = integral_0^x sin t / t dt. Oracle: composite Simpson.
double si_simpson(double x) {
    const int n = 200000;  // even
    const double h = x / n;
    double acc = 1.0;  // t = 0
    for (int i = 1; i < n; ++i) {
        const double t = i * h;
        acc += (i % 2 == 1 ? 4.0 : 2.0) * std::sin(t) / t;
    }
    acc += std::sin(x) / x;
    return acc * h / 3.0;
}

TEST(SineIntegral, MatchesQuadratureToHalfAMicro) {
    for (const double x : {0.1, 0.5, 1.0, 2.0, 3.9, 4.0, 4.1, 5.0, 7.0, 10.0,
                           15.0, 30.0, 50.0, 120.0, 300.0}) {
        EXPECT_NEAR(ses::sine_integral(x), si_simpson(x), 6e-7) << "x " << x;
    }
}

TEST(SineIntegral, IsOddZeroAtZeroAndApproachesPiOverTwo) {
    EXPECT_DOUBLE_EQ(ses::sine_integral(0.0), 0.0);
    EXPECT_DOUBLE_EQ(ses::sine_integral(-2.5), -ses::sine_integral(2.5));
    EXPECT_NEAR(ses::sine_integral(1.0e4), 0.5 * std::numbers::pi, 2e-4);
    EXPECT_NEAR(ses::sine_integral(std::numbers::pi), 1.851937051982466, 1e-9);
}

TEST(BandLimitedCoulomb, OriginLimitNearestCellAndFarTail) {
    const double h = 0.3125;
    // r -> 0: (2/pi) K = 2/h, continuous.
    EXPECT_NEAR(ses::band_limited_coulomb(1e-9, h) * h, 2.0, 1e-8);
    // The nearest cell is 18% deeper than 1/h: (2/pi) Si(pi) = 1.179.
    EXPECT_NEAR(ses::band_limited_coulomb(h, h) * h, 1.17898, 1e-4);
    // Gibbs tail ~ cos(pi r/h) / (pi r^2/h): 0.7% at 30 cells, 0.07% at 300.
    EXPECT_NEAR(ses::band_limited_coulomb(30.0 * h, h) * 30.0 * h, 1.0, 1e-2);
    EXPECT_NEAR(ses::band_limited_coulomb(300.0 * h, h) * 300.0 * h, 1.0, 1e-3);
    EXPECT_GT(std::abs(ses::band_limited_coulomb(30.0 * h, h) * 30.0 * h - 1.0),
              1e-4);  // it IS a ripple, not bare 1/r
}

TEST(SnapToGrid, RoundsEachAxisToTheNearestGridPointAndClamps) {
    // xmax = 8 is not a point (periodic) -> 7.7 clamps to 7.
    const ses::Grid3D& g = kUnitCube;
    const ses::Vec3d s = ses::snap_to_grid(g, {0.4, -0.6, 7.7});
    EXPECT_DOUBLE_EQ(s.x, 0.0);
    EXPECT_DOUBLE_EQ(s.y, -1.0);
    EXPECT_DOUBLE_EQ(s.z, 7.0);
    const ses::Vec3d lo = ses::snap_to_grid(g, {-9.3, -8.4, 0.2});
    EXPECT_DOUBLE_EQ(lo.x, -8.0);
    EXPECT_DOUBLE_EQ(lo.y, -8.0);
    EXPECT_DOUBLE_EQ(lo.z, 0.0);
    // Cell fractions past 1/2: floor and trunc fail here.
    const ses::Vec3d up = ses::snap_to_grid(g, {0.6, -0.4, 3.5});
    EXPECT_DOUBLE_EQ(up.x, 1.0);
    EXPECT_DOUBLE_EQ(up.y, 0.0);
    EXPECT_DOUBLE_EQ(up.z, 4.0);
}

// nearest_index's contract: whatever comes in, a lattice point comes out.
TEST(SnapToGrid, NotANumberLandsOnTheFirstCell) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const ses::Vec3d s = ses::snap_to_grid(kUnitCube, {nan, 0.4, nan});
    EXPECT_EQ(s.x, -8.0);
    EXPECT_EQ(s.y, 0.0);
    EXPECT_EQ(s.z, -8.0);
}

// Static-E tilt: V += e0 * coord along the chosen axis, other axes untouched.
TEST(TiltedPotential, AddsTheAxisTiltAndNothingElse) {
    const ses::Grid1D ax{-4.0, 4.0, 8};
    const ses::Grid3D g{ax, ax, ax};
    const std::vector<double> base(static_cast<std::size_t>(g.size()), 1.5);
    for (int axis = 0; axis < 3; ++axis) {
        const std::vector<double> v =
            ses::tilted_potential(base, g, 0.02, axis);
        for (const int i : {0, 3, 7}) {
            const double c = axis == 0   ? g.x.coord(i)
                             : axis == 1 ? g.y.coord(i)
                                         : g.z.coord(i);
            const int ix = axis == 0 ? i : 2;
            const int iy = axis == 1 ? i : 2;
            const int iz = axis == 2 ? i : 2;
            EXPECT_DOUBLE_EQ(
                at(v, g, ix, iy, iz),
                1.5 + 0.02 * c)
                << "axis " << axis << " i " << i;
        }
        // Moving along a DIFFERENT axis leaves the tilt unchanged.
        const int other = (axis + 1) % 3;
        const int a0[3] = {1, 1, 1};
        int a1[3] = {1, 1, 1};
        a1[other] = 5;
        EXPECT_DOUBLE_EQ(
            at(v, g, a0[0], a0[1], a0[2]),
            at(v, g, a1[0], a1[1], a1[2]));
    }
}

TEST(TiltedPotential, OddInTheFieldSign) {
    const ses::Grid1D ax{-4.0, 4.0, 8};
    const ses::Grid3D g{ax, ax, ax};
    const std::vector<double> base(static_cast<std::size_t>(g.size()), 0.0);
    const auto vp = ses::tilted_potential(base, g, 0.5, 2);
    const auto vm = ses::tilted_potential(base, g, -0.5, 2);
    const std::size_t p = static_cast<std::size_t>(g.flat(2, 2, 6));
    EXPECT_DOUBLE_EQ(vp[p], -vm[p]);
    EXPECT_NE(vp[p], 0.0);  // z-coord at index 6 is nonzero
}

// ---- egg-box: the sampled Coulomb energy must not depend on where the
// nucleus sits inside a cell (rigid-rotor nuclei sweep the lattice; a
// modulation is a spurious torque and a J drift). h = 0.3125 = the 256^3/+-40
// scene spacing; 32^3 keeps the radix-2 FFT and holds 1s (e^-10 at the wall).

const ses::Grid3D kEggBoxGrid{ses::Grid1D{-5.0, 5.0, 32},
                              ses::Grid1D{-5.0, 5.0, 32},
                              ses::Grid1D{-5.0, 5.0, 32}};
const double kEggBoxH = kEggBoxGrid.x.spacing();

const ses::Vec3d kEggBoxCorner{0.5 * kEggBoxH, 0.5 * kEggBoxH, 0.5 * kEggBoxH};
// The other sub-cell offsets: axis quarter/half-cell, edge, generic.
const std::vector<ses::Vec3d> kEggBoxBetween = {
    {0.25 * kEggBoxH, 0.0, 0.0},
    {0.5 * kEggBoxH, 0.0, 0.0},
    {0.5 * kEggBoxH, 0.5 * kEggBoxH, 0.0},
    {0.37 * kEggBoxH, 0.11 * kEggBoxH, 0.23 * kEggBoxH},
};

double spread(const std::vector<double>& e) {
    return *std::max_element(e.begin(), e.end()) -
           *std::min_element(e.begin(), e.end());
}

struct EggBox {
    double on_point;
    double corner;
    double spread;
};

// energy_of(nucleus position) at every sub-cell offset.
template <class EnergyOf>
EggBox egg_box(const char* what, EnergyOf&& energy_of) {
    const auto energy_at = [&](const ses::Vec3d& c) {
        const double e = energy_of(c);
        std::printf("  %s c = (%.3f, %.3f, %.3f) h  E = %.6f Ha\n", what,
                    c.x / kEggBoxH, c.y / kEggBoxH, c.z / kEggBoxH, e);
        return e;
    };
    const double on_point = energy_at({});
    const double corner = energy_at(kEggBoxCorner);
    std::vector<double> e{on_point, corner};
    for (const ses::Vec3d& c : kEggBoxBetween) {
        e.push_back(energy_at(c));
    }
    const double de = spread(e);
    std::printf("  %s egg-box spread = %.3e Ha\n", what, de);
    return {on_point, corner, de};
}

// ITP ground-state energy of hydrogen with the nucleus at c.
double relaxed_ground_energy(const ses::Grid3D& g, ses::Vec3d c, double dtau,
                             int steps) {
    const std::vector<double> v = ses::regularized_coulomb_potential(g, 1.0, c);
    ses::Field3D psi =
        ses::gaussian_wavepacket(g, c, ses::Vec3d{1.0, 1.0, 1.0}, ses::Vec3d{});
    const ses::ImaginaryTimePropagator3D relaxer{g, v, dtau};
    relaxer.relax(psi, steps);
    return ses::mean_energy(psi, v);
}

// <V> of a frozen SMOOTH cloud e^-|r-c|^2 (grid normalized): no cusp, so the
// modulation is the builder's own aliasing, nothing else.
TEST(RegularizedCoulomb, EggBoxOfASmoothCloudIsBelowBudget) {
    const ses::Grid3D& g = kEggBoxGrid;
    const EggBox box = egg_box("smooth cloud", [&](const ses::Vec3d& c) {
        const std::vector<double> v =
            ses::regularized_coulomb_potential(g, 1.0, c);
        double num = 0.0;
        double den = 0.0;
        ses::for_each_cell(g, [&](int i, int j, int k, int flat) {
            const double dx = g.x.coord(i) - c.x;
            const double dy = g.y.coord(j) - c.y;
            const double dz = g.z.coord(k) - c.z;
            const double w = std::exp(-(dx * dx + dy * dy + dz * dz));
            num += w * v[static_cast<std::size_t>(flat)];
            den += w;
        });
        return num / den;
    });
    EXPECT_LT(box.spread, 1.0e-6);  // measured 6e-8: aliasing of a width-1 Gaussian
}

// The discrete ground state itself (ITP, kinetic + potential): the energy a
// rotor scene's <H_el> reads. Budget: measured 0.27 mHa.
// The spread is a property of the discrete H, not of the ITP's Trotter
// step: the on-point/corner extremes at half dtau must agree.
TEST(RegularizedCoulomb, EggBoxOfTheRelaxedGroundStateIsBelowBudget) {
    const EggBox box = egg_box("relaxed 1s", [](const ses::Vec3d& c) {
        return relaxed_ground_energy(kEggBoxGrid, c, 0.05, 400);  // tau 20
    });
    EXPECT_LT(box.spread, 5.0e-4);
    EXPECT_NEAR(box.on_point, -0.5, 2.0e-3);
    const double coarse = box.corner - box.on_point;
    const double fine = relaxed_ground_energy(kEggBoxGrid, kEggBoxCorner, 0.025, 800) -
                        relaxed_ground_energy(kEggBoxGrid, {}, 0.025, 800);
    std::printf("  on-point -> corner at dtau 0.05: %.3e, dtau 0.025: %.3e Ha\n",
                coarse, fine);
    EXPECT_NEAR(fine, coarse, 0.25 * std::abs(coarse));
}

// The residual must fall at least as h^2.6 (measured ~10x: 0.27 -> 0.026 mHa).
// Extremes only (on-point vs corner); 64^3 at h/2 is the costly half. The
// h/2 discrete ground is -0.50123 (1.2 mHa BELOW exact: non-variational);
// the dtau 0.03 fixed point reads -0.50072 (+0.5 mHa Trotter bias).
TEST(RegularizedCoulomb, EggBoxOfTheRelaxedGroundStateConvergesWithSpacing) {
    const ses::Grid3D fine{ses::Grid1D{-5.0, 5.0, 64}, ses::Grid1D{-5.0, 5.0, 64},
                           ses::Grid1D{-5.0, 5.0, 64}};
    const double hf = 0.5 * kEggBoxH;
    // V dtau / 2 = 0.19 at the -2/hf nucleus cell.
    const double coarse = spread({relaxed_ground_energy(kEggBoxGrid, {}, 0.05, 400),
                                  relaxed_ground_energy(kEggBoxGrid, kEggBoxCorner,
                                                        0.05, 400)});
    const double e_fine_on = relaxed_ground_energy(fine, {}, 0.03, 600);
    const double refined = spread({e_fine_on,
                                   relaxed_ground_energy(
                                       fine, {0.5 * hf, 0.5 * hf, 0.5 * hf},
                                       0.03, 600)});
    std::printf("  egg-box on-point vs corner: h %.3e Ha, h/2 %.3e Ha\n", coarse,
                refined);
    EXPECT_LT(refined, 5.0e-5);
    EXPECT_LT(refined, coarse / 6.0);
    EXPECT_NEAR(e_fine_on, -0.5, 2.0e-3);
}

// ---- Trotter-phase guard: consecutive half-kicks merge into e^{-iV dt}, so
// V is defined mod 2 pi/dt: a half-kick |V| dt/2 > pi/2 ALIASES
// (the Rutherford +2Z/h core at dt = 0.01 is 5.06 rad = an attractive -245 Ha
// trap that collected the absorbed packet's residue). Cells the physics never
// reaches may be clamped so every kick stays below max_phase; reachable cells
// must be untouched. CONTRACT: rutherford3d make(), --selftest-rutherford.
TEST(ClampTrotterPhase, CapsOnlyCellsBeyondThePhaseBudgetSymmetrically) {
    const std::vector<double> v = {0.0, 25.0, -25.0, 300.0, 1011.0, -1011.0};
    const double dt = 0.01;
    const std::vector<double> c = ses::clamp_trotter_phase(v, dt, 1.5);  // |V| <= 300
    ASSERT_EQ(c.size(), v.size());
    EXPECT_EQ(c[0], 0.0);
    EXPECT_EQ(c[1], 25.0);
    EXPECT_EQ(c[2], -25.0);
    EXPECT_DOUBLE_EQ(c[3], 300.0);
    EXPECT_DOUBLE_EQ(c[4], 300.0);
    EXPECT_DOUBLE_EQ(c[5], -300.0);
}

// +400 Ha at dt = 0.01 is a 2.0 rad half-kick = -228 Ha: a budget past pi/2
// cannot be honoured, or the clamped wall is still an attractive well.
TEST(ClampTrotterPhase, NeverLeavesAnAliasedKickWhateverTheBudget) {
    const double dt = 0.01;
    const double alias_free = std::numbers::pi / dt;  // full kick = pi
    for (const double budget : {1.6, 2.0, 3.0, 10.0}) {
        const std::vector<double> c =
            ses::clamp_trotter_phase({400.0, -400.0, 1011.0, 25.0}, dt, budget);
        EXPECT_NEAR(c[0], alias_free, 1e-9) << budget;
        EXPECT_NEAR(c[1], -alias_free, 1e-9) << budget;
        EXPECT_NEAR(c[2], alias_free, 1e-9) << budget;
        EXPECT_EQ(c[3], 25.0) << budget;
    }
}

TEST(ClampTrotterPhase, IsTheIdentityWhenEveryKickIsWithinBudget) {
    const std::vector<double> v =
        ses::regularized_coulomb_potential(kUnitCube, 1.0, ses::Vec3d{});
    // deepest cell -2/h = -2 Ha, dt 0.05 -> 0.05 rad << 1.5.
    const std::vector<double> c = ses::clamp_trotter_phase(v, 0.05, 1.5);
    for (std::size_t i = 0; i < v.size(); ++i) {
        ASSERT_EQ(c[i], v[i]) << i;
    }
}

// Oracle: finite difference of the EXACT band limit (Simpson Si, ~1e-11); one
// of the production potential would add its Si fit's derivative error (1e-5
// relative at 7 h).
TEST(BandLimitedCoulombGradient, MatchesTheFiniteDifferenceOfThePotential) {
    const double h = 0.3125;
    const double k = std::numbers::pi / h;
    auto exact = [&](double r) { return 2.0 / std::numbers::pi * si_simpson(k * r) / r; };
    for (const double cells : {0.3, 1.0, 1.7, 2.5, 7.0, 30.0}) {
        const double r = cells * h;
        const double d = 1e-5 * h;
        const double fd = (exact(r + d) - exact(r - d)) / (2.0 * d);
        const double an = ses::band_limited_coulomb_gradient(r, h);
        EXPECT_NEAR(an, fd, 1e-6 * std::abs(fd) + 1e-9) << "r = " << cells << " h";
    }
}

TEST(BandLimitedCoulombGradient, VanishesLinearlyAtTheOrigin) {
    const double h = 0.3125;
    const double k = std::numbers::pi / h;
    EXPECT_EQ(ses::band_limited_coulomb_gradient(0.0, h), 0.0);
    const double r = 1e-4 * h;
    const double lead = -2.0 / std::numbers::pi * k * k * k * r / 9.0;
    EXPECT_NEAR(ses::band_limited_coulomb_gradient(r, h), lead,
                1e-3 * std::abs(lead));
    EXPECT_LT(ses::band_limited_coulomb_gradient(0.5 * h, h), 0.0);
}

// F(c) = sum_i rho_i grad_r V(r_i; c) h^3 is -dE/dc of the lattice energy
// E(c) = sum_i rho_i V_i(c) h^3 for ANY density -- no smoothness needed.
TEST(CoulombMeanForce, IsMinusTheGradientOfTheLatticeEnergy) {
    const ses::Grid1D ax{-4.0, 4.0, 32};  // h = 0.25
    const ses::Grid3D g{ax, ax, ax};
    ses::Field3D psi = ses::gaussian_wavepacket(
        g, ses::Vec3d{0.4, -0.3, 0.2}, ses::Vec3d{0.8, 0.9, 1.1}, ses::Vec3d{});
    ses::normalize(psi);
    const ses::Vec3d c{0.15, 0.05, -0.1};
    const double Z = 1.0;
    auto energy = [&](ses::Vec3d cc) {
        const std::vector<double> v = ses::regularized_coulomb_potential(g, Z, cc);
        double e = 0.0;
        for (int i = 0; i < g.size(); ++i) {
            e += std::norm(psi.data()[static_cast<std::size_t>(i)]) *
                 v[static_cast<std::size_t>(i)];
        }
        return e * g.cell_volume();
    };
    const ses::Vec3d f = ses::coulomb_mean_force(psi, c, Z);
    const double d = 1e-4;
    const double fx = -(energy({c.x + d, c.y, c.z}) - energy({c.x - d, c.y, c.z})) / (2.0 * d);
    const double fy = -(energy({c.x, c.y + d, c.z}) - energy({c.x, c.y - d, c.z})) / (2.0 * d);
    const double fz = -(energy({c.x, c.y, c.z + d}) - energy({c.x, c.y, c.z - d})) / (2.0 * d);
    const double scale = std::sqrt(fx * fx + fy * fy + fz * fz);
    EXPECT_NEAR(f.x, fx, 1e-6 * scale);
    EXPECT_NEAR(f.y, fy, 1e-6 * scale);
    EXPECT_NEAR(f.z, fz, 1e-6 * scale);
    EXPECT_GT(scale, 0.05);  // the cloud is off-center: a real pull
}

TEST(QuadraticCapMask, PopulatesEveryZSlabOfAMultiSliceGrid) {
    const ses::Grid3D g{ses::Grid1D{-8.0, 8.0, 8},
                        ses::Grid1D{-8.0, 8.0, 8},
                        ses::Grid1D{-2.0, 2.0, 4}};
    const std::vector<double> m = ses::quadratic_cap_mask(g, 2.0, 4.0, 0.01);
    ASSERT_EQ(m.size(), static_cast<std::size_t>(g.size()));
    for (int k = 0; k < g.z.n; ++k) {
        EXPECT_DOUBLE_EQ(at(m, g, 4, 4, k), 1.0)
            << "k=" << k;
        EXPECT_DOUBLE_EQ(at(m, g, 0, 4, k),
                         at(m, g, 0, 4, 0))
            << "k=" << k;
    }
}

// Rate w0 (1 - d/width)^2 per axis, the two rates add: exp(-(wx + wy) dt).
TEST(QuadraticCapMask, RampsQuadraticallyFromEachEdgeAndTheRatesAdd) {
    const ses::Grid3D g{kUnitAxis, Grid1D{-9.0, 9.0, 12}, Grid1D{-2.0, 2.0, 4}};
    const double width = 4.0;
    const double w0 = 0.7;
    const double dt = 0.05;
    const std::vector<double> m = ses::quadratic_cap_mask(g, width, w0, dt);
    struct Cell {
        int i, j;
        double rate;  // of w0
    };
    const Cell cells[] = {
        {8, 6, 0.0},                       // interior
        {0, 6, 1.0},                       // x wall, d = 0
        {2, 6, 0.25},                      // d = 2
        {15, 6, 0.5625},                   // last cell: d = 1
        {8, 0, 1.0},                       // y wall
        {8, 1, 0.390625},                  // d = 1.5
        {8, 11, 0.390625},                 // last cell: d = 1.5
        {15, 1, 0.5625 + 0.390625},        // corner
    };
    for (const Cell& c : cells) {
        for (int k = 0; k < g.z.n; ++k) {
            EXPECT_DOUBLE_EQ(at(m, g, c.i, c.j, k),
                             std::exp(-c.rate * w0 * dt))
                << c.i << ' ' << c.j << ' ' << k;
        }
    }
}

// Dt-scaled CAP on EVERY wall, w = w0 (1 - d/width)^2, factor exp(-w dt).
TEST(BoxCapMask, AxisRampIsTheDtScaledQuadraticCap) {
    const Grid1D& g = kUnitAxis;
    const std::vector<double> m = ses::box_cap_mask(g, 4.0, 2.0, 0.05);
    ASSERT_EQ(m.size(), 16u);
    EXPECT_DOUBLE_EQ(m[0], std::exp(-2.0 * 0.05));           // on the seam
    EXPECT_DOUBLE_EQ(m[1], std::exp(-2.0 * 0.5625 * 0.05));  // d = 1
    EXPECT_EQ(m[4], 1.0);                                    // d = width
    EXPECT_EQ(m[8], 1.0);
    for (int i = 1; i < g.n; ++i) {
        EXPECT_DOUBLE_EQ(m[static_cast<std::size_t>(i)],
                         m[static_cast<std::size_t>(g.n - i)]) << i;
    }
    // Same absorption per unit time: two half steps make one step.
    const std::vector<double> half = ses::box_cap_mask(g, 4.0, 2.0, 0.025);
    for (std::size_t i = 0; i < m.size(); ++i) {
        EXPECT_DOUBLE_EQ(half[i] * half[i], m[i]) << i;
    }
}

TEST(BoxCapMask, CoversAllSixFacesAndSparesTheInterior) {
    const ses::Grid3D& g = kUnevenBox;
    const double width = 3.0;
    const double w0 = 2.0;
    const double dt = 0.05;
    const std::vector<double> m = ses::box_cap_mask(g, width, w0, dt);
    const std::vector<double> mx = ses::box_cap_mask(g.x, width, w0, dt);
    const std::vector<double> my = ses::box_cap_mask(g.y, width, w0, dt);
    const std::vector<double> mz = ses::box_cap_mask(g.z, width, w0, dt);
    ASSERT_EQ(m.size(), static_cast<std::size_t>(g.size()));
    ses::for_each_cell(g, [&](int i, int j, int k, int flat) {
        EXPECT_DOUBLE_EQ(m[static_cast<std::size_t>(flat)],
                         mx[static_cast<std::size_t>(i)] *
                             my[static_cast<std::size_t>(j)] *
                             mz[static_cast<std::size_t>(k)]);
    });
    EXPECT_EQ(at(m, g, 8, 4, 5), 1.0);
    EXPECT_LT(at(m, g, 0, 4, 5), 1.0);
    EXPECT_LT(at(m, g, g.x.n - 1, 4, 5), 1.0);
    EXPECT_LT(at(m, g, 8, 0, 5), 1.0);
    EXPECT_LT(at(m, g, 8, g.y.n - 1, 5), 1.0);
    EXPECT_LT(at(m, g, 8, 4, 0), 1.0);
    EXPECT_LT(at(m, g, 8, 4, g.z.n - 1), 1.0);
}

TEST(BoxCapMask, CollapsedAxisHasNoWalls) {
    const ses::Grid1D flat{-1.0, 1.0, 1};
    const std::vector<double> m1 = ses::box_cap_mask(flat, 3.0, 2.0, 0.05);
    ASSERT_EQ(m1.size(), 1u);
    EXPECT_EQ(m1[0], 1.0);
    const ses::Grid3D g{kUnitAxis, kUnitAxis, flat};
    const std::vector<double> m = ses::box_cap_mask(g, 3.0, 2.0, 0.05);
    EXPECT_EQ(at(m, g, 8, 8, 0), 1.0);
    EXPECT_LT(at(m, g, 0, 8, 0), 1.0);
}

// The tunneling scenes' slow packet (k0 = 0.5, lambda = 12.6 bohr) against
// either wall; a 20-bohr sin^2 absorbing_mask leaves 20%, and 33% at dt = 0.01.
TEST(BoxCapMask, SwallowsASlowPacketWhateverTheTimeStep) {
    const ses::Grid1D g{-80.0, 80.0, 256};
    const std::vector<double> free_v(static_cast<std::size_t>(g.n), 0.0);
    const auto residue = [&](double direction, double dt) {
        const std::vector<double> m = ses::box_cap_mask(g, 20.0, 0.3, dt);
        const ses::SplitOperator1D prop{g, free_v, dt};
        ses::Field1D psi = ses::gaussian_wavepacket(g, direction * 30.0, 5.0,
                                                   direction * 0.5);
        const int steps = static_cast<int>(std::lround(240.0 / dt));
        for (int s = 0; s < steps; ++s) {
            prop.step(psi);
            for (int i = 0; i < g.n; ++i) {
                psi[i] *= m[static_cast<std::size_t>(i)];
            }
        }
        return ses::norm_sq(psi);
    };
    const double coarse = residue(+1.0, 0.04);
    EXPECT_LT(coarse, 0.01);
    EXPECT_NEAR(residue(-1.0, 0.04), coarse, 1e-9);
    EXPECT_NEAR(residue(+1.0, 0.01), coarse, 1e-5);
}

TEST(ClampTrotterPhase, ZeroDtLeavesPotentialFiniteAndUnchanged) {
    const std::vector<double> v = {-10.0, 0.0, 25.0};
    const std::vector<double> c = ses::clamp_trotter_phase(v, 0.0, 0.0);
    EXPECT_EQ(c, v);
}

}  // namespace
