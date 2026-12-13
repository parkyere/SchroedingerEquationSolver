// RED spec: ||psi||^2 = sum_ijk |psi_ijk|^2 * hx hy hz

#include <complex>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>
import ses.grid;
import ses.field;

namespace {

using ses::Field3D;
using ses::Grid1D;
using ses::Grid3D;

const Grid3D kSmall{Grid1D{0.0, 8.0, 16}, Grid1D{0.0, 4.0, 8}, Grid1D{-1.0, 1.0, 4}};

TEST(Field3D, SizeMatchesGridAndZeroInit) {
    const Field3D f{kSmall};
    EXPECT_EQ(f.size(), 16 * 8 * 4);
    EXPECT_EQ(f(5, 3, 2).real(), 0.0);
    EXPECT_EQ(f(5, 3, 2).imag(), 0.0);
}

TEST(Field3D, TripleIndexMatchesFlatLayout) {
    Field3D f{kSmall};
    f(3, 2, 1) = std::complex<double>{1.5, -2.5};
    const int flat = kSmall.flat(3, 2, 1);
    EXPECT_EQ(f.data()[static_cast<std::size_t>(flat)].real(), 1.5);
    EXPECT_EQ(f.data()[static_cast<std::size_t>(flat)].imag(), -2.5);
}

TEST(Field3D, NormIncludesCellVolume) {
    // psi=1: (16*8*4 cells) * (cell-vol 0.125) = 64 exact
    Field3D f{kSmall};
    for (int i = 0; i < f.size(); ++i) {
        f.data()[static_cast<std::size_t>(i)] = std::complex<double>{1.0, 0.0};
    }
    EXPECT_EQ(norm_sq(f), 64.0);

    // Spacings (0.5, 0.25, 0.125): the norm is the box volume 8 * 2 * 0.5.
    Field3D uneven{Grid3D{Grid1D{0.0, 8.0, 16}, Grid1D{0.0, 2.0, 8}, Grid1D{0.0, 0.5, 4}}};
    for (std::complex<double>& z : uneven.data()) {
        z = std::complex<double>{1.0, 0.0};
    }
    EXPECT_EQ(norm_sq(uneven), 8.0);
}

TEST(Field3D, SeparableGaussianHasUnitNorm) {
    // Product of three continuum-normalized 1D Gaussians (sigma = 1).
    const Grid1D axis{-8.0, 8.0, 32};
    const Grid3D g{axis, axis, axis};
    Field3D f{g};
    const double amp = std::pow(2.0 * std::numbers::pi, -0.25);
    auto env = [&](double u) { return amp * std::exp(-u * u / 4.0); };
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const double val = env(g.x.coord(i)) * env(g.y.coord(j)) * env(g.z.coord(k));
                f(i, j, k) = std::complex<double>{val, 0.0};
            }
        }
    }
    EXPECT_NEAR(norm_sq(f), 1.0, 1e-10);
}

TEST(Field3D, NormalizeMakesUnitNorm) {
    Field3D f{kSmall};
    for (int i = 0; i < f.size(); ++i) {
        f.data()[static_cast<std::size_t>(i)] =
            std::complex<double>{0.01 * i, -0.02 * i};
    }
    normalize(f);
    EXPECT_NEAR(norm_sq(f), 1.0, 1e-12);
}

TEST(Field3D, NormalizeLargeFiniteFieldPreservesUnitNormAndGuardsNaN) {
    Field3D f{kSmall};
    for (int i = 0; i < f.size(); ++i) {
        f.data()[static_cast<std::size_t>(i)] =
            std::complex<double>{1.0e200 * (i + 1), -0.5e200 * i};
    }
    normalize(f);
    EXPECT_NEAR(norm_sq(f), 1.0, 1e-12);

    Field3D bad{kSmall};
    bad.data()[0] = std::complex<double>{2.0, 0.0};
    bad.data()[1] =
        std::complex<double>{std::numeric_limits<double>::quiet_NaN(), 0.0};
    normalize(bad);
    EXPECT_EQ(bad.data()[0].real(), 2.0);
}

// term(flat) summed cell -> row -> slab -> total: the documented rounding order.
template <class Term>
double hierarchical_sum(const Grid3D& g, Term&& term) {
    double total = 0.0;
    for (int k = 0; k < g.z.n; ++k) {
        double slab = 0.0;
        for (int j = 0; j < g.y.n; ++j) {
            double row = 0.0;
            for (int i = 0; i < g.x.n; ++i) {
                row += term(static_cast<std::size_t>(g.flat(i, j, k)));
            }
            slab += row;
        }
        total += slab;
    }
    return total;
}

// CONTRACT: bitwise at any pool width (tests/CMakeLists.txt reruns Field3D* at
// SES_PARALLEL_WORKERS=1 and 3), also on planar and single-line grids.
TEST(Field3D, ReductionsAreTheHierarchicalSumBitwise) {
    const int shapes[][3] = {
        {32, 16, 8}, {32, 70, 1}, {32, 1, 70}, {1, 70, 3}, {64, 1, 1}};
    for (const auto& sh : shapes) {
        const Grid3D g{Grid1D{0.0, 3.0, sh[0]}, Grid1D{0.0, 5.0, sh[1]},
                       Grid1D{-1.0, 6.0, sh[2]}};
        Field3D a{g};
        Field3D b{g};
        for (std::size_t c = 0; c < a.data().size(); ++c) {
            const double t = static_cast<double>(c);
            a.data()[c] = std::complex<double>{std::sin(0.7 * t), std::cos(1.9 * t)};
            b.data()[c] = std::complex<double>{std::cos(2.3 * t), std::sin(0.4 * t)};
        }
        SCOPED_TRACE(testing::Message() << sh[0] << " x " << sh[1] << " x " << sh[2]);
        const double dv = g.cell_volume();
        const double n2 =
            hierarchical_sum(g, [&](std::size_t c) { return std::norm(a.data()[c]); }) * dv;
        EXPECT_EQ(norm_sq(a), n2);

        const std::complex<double> ab = inner_product(a, b);
        EXPECT_EQ(ab.real(), hierarchical_sum(g, [&](std::size_t c) {
                                 return (std::conj(a.data()[c]) * b.data()[c]).real();
                             }) * dv);
        EXPECT_EQ(ab.imag(), hierarchical_sum(g, [&](std::size_t c) {
                                 return (std::conj(a.data()[c]) * b.data()[c]).imag();
                             }) * dv);

        std::vector<std::complex<double>> unit = a.data();
        const double inv = 1.0 / std::sqrt(n2);
        for (std::complex<double>& z : unit) {
            z = inv * z;
        }
        normalize(a);
        EXPECT_EQ(a.data(), unit);
    }
}

TEST(Field3D, ProbabilityDensityIsTheCellwiseNormWithoutVolumeWeight) {
    const Grid3D g{Grid1D{0.0, 3.0, 5}, Grid1D{0.0, 5.0, 7}, Grid1D{-1.0, 6.0, 3}};
    Field3D f{g};
    for (std::size_t c = 0; c < f.data().size(); ++c) {
        const double t = static_cast<double>(c);
        f.data()[c] = std::complex<double>{t + 1.0, -0.5 * t};
    }
    const std::vector<double> rho = ses::probability_density(f);
    ASSERT_EQ(rho.size(), f.data().size());
    for (std::size_t c = 0; c < rho.size(); ++c) {
        const double t = static_cast<double>(c);
        EXPECT_EQ(rho[c], (t + 1.0) * (t + 1.0) + 0.25 * t * t) << "cell " << c;
    }
}

// Full-grid passes run on the worker pool, and a pool region can throw.
TEST(Field3D, FullGridPassesDoNotPromiseNoexcept) {
    EXPECT_FALSE(noexcept(norm_sq(std::declval<const Field3D&>())));
    EXPECT_FALSE(noexcept(normalize(std::declval<Field3D&>())));
    EXPECT_FALSE(noexcept(inner_product(std::declval<const Field3D&>(),
                                        std::declval<const Field3D&>())));
}

}  // namespace
