// RED: 3D FFT = per-axis 1D transform; e^{-} forward, 1/N on inverse.
// Distinct axis sizes so an axis/stride mix-up misplaces the spike.

#include <complex>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>
import ses.grid;
import ses.fft;
import ses.field;

namespace {

using ses::Field3D;
using ses::Grid1D;
using ses::Grid3D;

constexpr double kTol = 1e-12;
constexpr double kTwoPi = 2.0 * std::numbers::pi;

Grid3D make_grid(int nx, int ny, int nz) {
    return Grid3D{Grid1D{0.0, 1.0, nx}, Grid1D{0.0, 1.0, ny}, Grid1D{0.0, 1.0, nz}};
}

// The public 1D kernel along x, then y, then z (gather, transform, scatter).
std::vector<std::complex<double>> per_axis_reference(const Field3D& f) {
    const Grid3D& g = f.grid();
    std::vector<std::complex<double>> a = f.data();
    const int n[3] = {g.x.n, g.y.n, g.z.n};
    const int stride[3] = {1, g.x.n, g.x.n * g.y.n};
    for (int axis = 0; axis < 3; ++axis) {
        const std::size_t len = static_cast<std::size_t>(n[axis]);
        const std::vector<std::complex<double>> w = ses::fft_twiddles(len);
        std::vector<std::complex<double>> line(len);
        const int o1 = (axis + 1) % 3;
        const int o2 = (axis + 2) % 3;
        for (int q = 0; q < n[o2]; ++q) {
            for (int p = 0; p < n[o1]; ++p) {
                const std::size_t base =
                    static_cast<std::size_t>(p * stride[o1] + q * stride[o2]);
                const std::size_t step = static_cast<std::size_t>(stride[axis]);
                for (std::size_t m = 0; m < len; ++m) {
                    line[m] = a[base + m * step];
                }
                ses::fft(line.data(), len, w.data());
                for (std::size_t m = 0; m < len; ++m) {
                    a[base + m * step] = line[m];
                }
            }
        }
    }
    return a;
}

TEST(Fft3, DcConcentratesAtOriginBin) {
    Field3D f{make_grid(8, 4, 2)};
    for (std::complex<double>& v : f.data()) {
        v = std::complex<double>{1.0, 0.0};
    }
    ses::fft(f);
    EXPECT_NEAR(f(0, 0, 0).real(), 64.0, kTol);
    EXPECT_NEAR(f(0, 0, 0).imag(), 0.0, kTol);
    EXPECT_NEAR(f(1, 0, 0).real(), 0.0, kTol);
    EXPECT_NEAR(f(0, 1, 0).real(), 0.0, kTol);
    EXPECT_NEAR(f(0, 0, 1).real(), 0.0, kTol);
}

TEST(Fft3, PlaneWaveSpikesAtItsBin) {
    const int nx = 8, ny = 16, nz = 4;
    Field3D f{make_grid(nx, ny, nz)};
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const double th = kTwoPi * (3.0 * i / nx + 5.0 * j / ny + 1.0 * k / nz);
                f(i, j, k) = std::complex<double>{std::cos(th), std::sin(th)};
            }
        }
    }
    ses::fft(f);
    for (int k = 0; k < nz; ++k) {
        for (int j = 0; j < ny; ++j) {
            for (int i = 0; i < nx; ++i) {
                const double expected = (i == 3 && j == 5 && k == 1) ? 512.0 : 0.0;
                EXPECT_NEAR(f(i, j, k).real(), expected, 1e-9)
                    << "at (" << i << "," << j << "," << k << ")";
                EXPECT_NEAR(f(i, j, k).imag(), 0.0, 1e-9);
            }
        }
    }
}

TEST(Fft3, InverseRestoresInput) {
    Field3D f{make_grid(8, 4, 2)};
    for (int idx = 0; idx < f.size(); ++idx) {
        const double t = static_cast<double>(idx);
        f.data()[static_cast<std::size_t>(idx)] =
            std::complex<double>{std::sin(1.3 * t) + 0.1 * t, std::cos(2.7 * t)};
    }
    const Field3D original = f;
    ses::fft(f);
    ses::ifft(f);
    for (int idx = 0; idx < f.size(); ++idx) {
        const std::size_t s = static_cast<std::size_t>(idx);
        EXPECT_NEAR(f.data()[s].real(), original.data()[s].real(), kTol);
        EXPECT_NEAR(f.data()[s].imag(), original.data()[s].imag(), kTol);
    }
}

TEST(Fft3, ParsevalEnergyIdentity) {
    Field3D f{make_grid(4, 8, 2)};
    for (int idx = 0; idx < f.size(); ++idx) {
        const double t = static_cast<double>(idx);
        f.data()[static_cast<std::size_t>(idx)] =
            std::complex<double>{std::cos(0.9 * t), 0.2 * std::sin(1.7 * t)};
    }
    double time_energy = 0.0;
    for (const std::complex<double>& v : f.data()) {
        time_energy += std::norm(v);
    }
    ses::fft(f);
    double freq_energy = 0.0;
    for (const std::complex<double>& v : f.data()) {
        freq_energy += std::norm(v);
    }
    EXPECT_NEAR(time_energy, freq_energy / 64.0, 1e-10);
}

// Same contract in 3D: a non-power-of-two axis throws with the field intact.
TEST(Fft3, InverseOfARejectedSizeLeavesTheFieldUntouched) {
    const ses::Grid3D g{ses::Grid1D{0.0, 6.0, 6}, ses::Grid1D{0.0, 4.0, 4},
                        ses::Grid1D{0.0, 4.0, 4}};
    ses::Field3D f{g};
    for (std::size_t c = 0; c < f.data().size(); ++c) {
        f.data()[c] = std::complex<double>{1.0 + static_cast<double>(c),
                                           0.5 - static_cast<double>(c)};
    }
    const std::vector<std::complex<double>> before = f.data();
    EXPECT_THROW(ses::ifft(f), std::invalid_argument);
    EXPECT_EQ(f.data(), before);
}

// The bad axis is y: the x pass must not have run when the refusal comes.
TEST(Fft3, ForwardOfARejectedSizeLeavesTheFieldUntouched) {
    Field3D f{make_grid(4, 6, 4)};
    for (std::size_t c = 0; c < f.data().size(); ++c) {
        f.data()[c] = std::complex<double>{1.0 + static_cast<double>(c),
                                           0.5 - static_cast<double>(c)};
    }
    const std::vector<std::complex<double>> before = f.data();
    EXPECT_THROW(ses::fft(f), std::invalid_argument);
    EXPECT_EQ(f.data(), before);
}

// The 3D transform IS the 1D kernel per axis, bit for bit -- also on the planar
// grids of the 2D scenes (nz = 1) and on any other grid with a unit axis,
// where that axis has nothing to transform.
TEST(Fft3, EqualsThePerAxisKernelBitwiseAlsoWithUnitAxes) {
    const int shapes[][3] = {
        {8, 4, 2}, {16, 8, 1}, {16, 1, 8}, {1, 8, 16}, {1, 1, 8}, {8, 1, 1},
        // > 32 lines per pool chunk: runs inside one x-row, then across rows.
        {128, 2, 64}, {128, 64, 2}, {8, 2, 512}, {8, 512, 2}};
    for (const auto& sh : shapes) {
        Field3D f{make_grid(sh[0], sh[1], sh[2])};
        for (int idx = 0; idx < f.size(); ++idx) {
            const double t = static_cast<double>(idx);
            f.data()[static_cast<std::size_t>(idx)] = std::complex<double>{
                std::sin(0.7 * t) + 0.01 * t, std::cos(1.9 * t)};
        }
        const std::vector<std::complex<double>> want = per_axis_reference(f);
        const Field3D original = f;
        ses::fft(f);
        EXPECT_EQ(f.data(), want)
            << sh[0] << " x " << sh[1] << " x " << sh[2];
        // ...and the inverse still undoes it on the same shapes.
        ses::ifft(f);
        for (std::size_t c = 0; c < f.data().size(); ++c) {
            EXPECT_NEAR(std::abs(f.data()[c] - original.data()[c]), 0.0, kTol);
        }
    }
}

}  // namespace
