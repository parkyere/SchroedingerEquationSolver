// Degenerate / adversarial-input guards:
// inputs the app never produces, but helpers must not NaN / overrun / spin.


#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <vector>
import ses.observables;
import ses.grid;
import ses.vec;
import ses.fft;
import ses.marching_cubes;
import ses.field;
import ses.sampling;

#define SES_TEST_UTIL_HARMONIC
#include "test_util.h"

namespace {

using ses::Field1D;
using ses::Field3D;
using ses::Grid1D;
using ses::Grid3D;

const Grid3D kCube8 = ses_test::cube(-4.0, 4.0, 8);

TEST(DegenerateGuards, NormalizeZeroFieldStaysFinite) {
    Field3D f{kCube8};  // all zero
    ses::normalize(f);
    for (const std::complex<double>& z : f.data()) {
        EXPECT_TRUE(std::isfinite(z.real()));
        EXPECT_TRUE(std::isfinite(z.imag()));
        EXPECT_EQ(z.real(), 0.0);
        EXPECT_EQ(z.imag(), 0.0);
    }
}

// every observable divides by total weight -> 0/0 on a zero field.
TEST(DegenerateGuards, Observables3ZeroFieldFinite) {
    const Grid3D& g = kCube8;
    const Field3D f{g};  // all zero
    const std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    const ses::Vec3d mp = ses::mean_position(f);
    const ses::Vec3d sp = ses::sigma_position(f);
    const ses::Vec3d mk = ses::mean_momentum(f);
    const double e = ses::mean_energy(f, v);
    for (double c : {mp.x, mp.y, mp.z, sp.x, sp.y, sp.z, mk.x, mk.y, mk.z, e}) {
        EXPECT_TRUE(std::isfinite(c));
    }
}

TEST(DegenerateGuards, Observables1ZeroFieldFinite) {
    const Grid1D a{-4.0, 4.0, 16};
    const Field1D f{a};  // all zero
    const std::vector<double> v(static_cast<std::size_t>(a.n), 0.0);
    EXPECT_TRUE(std::isfinite(ses::mean_position(f)));
    EXPECT_TRUE(std::isfinite(ses::sigma_x(f)));
    EXPECT_TRUE(std::isfinite(ses::mean_momentum(f)));
    EXPECT_TRUE(std::isfinite(ses::mean_energy(f, v)));
}

// single cell: <x^2>-<x>^2 rounds tiny-negative; clamp must keep sigma real, >=0.
TEST(DegenerateGuards, SigmaPositionSingleCellNonNegative) {
    const Grid3D& g = kCube8;
    Field3D f{g};
    f(5, 2, 6) = std::complex<double>{1.0, 0.0};
    const ses::Vec3d sp = ses::sigma_position(f);
    for (double c : {sp.x, sp.y, sp.z}) {
        EXPECT_TRUE(std::isfinite(c));
        EXPECT_GE(c, 0.0);
    }
}

// *max_element(end()) is UB on empty; a non-positive peak has no isosurface.
TEST(DegenerateGuards, MarchingCubesEmptyReturnsEmpty) {
    const Grid3D& g = kCube8;
    const ses::Mesh m = ses::marching_cubes_at_fraction({}, g, 0.25);
    EXPECT_TRUE(m.vertices.empty());
}

TEST(DegenerateGuards, MarchingCubesZeroFieldReturnsEmpty) {
    const Grid3D& g = kCube8;
    const std::vector<double> rho(static_cast<std::size_t>(g.size()), 0.0);
    const ses::Mesh m = ses::marching_cubes_at_fraction(rho, g, 0.25);
    EXPECT_TRUE(m.vertices.empty());
}

// non-power-of-two must throw, not spin / garbage under NDEBUG.
TEST(DegenerateGuards, FftNonPowerOfTwoThrows) {
    std::vector<std::complex<double>> v48(48);
    EXPECT_THROW(ses::fft(v48), std::invalid_argument);
    std::vector<std::complex<double>> v3(3);
    EXPECT_THROW(ses::fft(v3), std::invalid_argument);
    std::vector<std::complex<double>> v16(16);
    EXPECT_NO_THROW(ses::fft(v16));
}

// A collapsed axis (n = 1) must not clamp to [0, -1] (UB) or read the
// neighbour cell: trilinear degrades to bilinear on the live plane.
TEST(DegenerateGuards, TrilinearSampleOnCollapsedAxisStaysOnPlane) {
    const ses::Grid1D ax{-1.0, 1.0, 4};
    const ses::Grid1D az{0.0, 1.0, 1};
    ses::Field3D f{ses::Grid3D{ax, ax, az}};
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            f(i, j, 0) = std::complex<double>{1.0 * i, 10.0 * j};
        }
    }
    const std::complex<double> s = ses::sample_trilinear(f, ses::Vec3d{-0.75, -0.25, 0.3});
    EXPECT_DOUBLE_EQ(s.real(), 0.5);   // halfway between i = 0 and i = 1
    EXPECT_DOUBLE_EQ(s.imag(), 15.0);  // halfway between j = 1 and j = 2
}

}  // namespace
