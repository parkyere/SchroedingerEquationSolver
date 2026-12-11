module;
#include <complex>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
export module ses.rotation;
export import ses.grid;
export import ses.spectral;
export import ses.fft;
export import ses.field;
import ses.parallel;


// Exact unitary axis rotation via Paeth three-shear (norm-conserving, no
// interpolation blur). Paramagnetic (B/2) L_axis factor of the magnetic propagator.


export namespace ses {

namespace rotation_detail {

inline constexpr const Grid1D& axis_grid(const Grid3D& g, int a) noexcept {
    return a == 0 ? g.x : (a == 1 ? g.y : g.z);
}

// Fourier-shift each freq_axis line; requires freq_axis != coord_axis (rotation plane).
inline void axis_shear(Field3D& f, int freq_axis, int coord_axis, double coeff) {
    const Grid3D& g = f.grid();
    const int n[3] = {g.x.n, g.y.n, g.z.n};
    const int s[3] = {1, g.x.n, g.x.n * g.y.n};  // x-fastest strides
    const int nf = n[freq_axis];
    if ((nf & (nf - 1)) != 0) {
        throw std::invalid_argument("ses::fft: size must be a power of two");
    }
    if (nf < 2) {
        return;
    }
    const Grid1D& ca = axis_grid(g, coord_axis);
    const std::vector<double> kf = wavenumbers(axis_grid(g, freq_axis));
    const int sf = s[freq_axis];
    const std::size_t unf = static_cast<std::size_t>(nf);

    int perp[2];
    int pc = 0;
    for (int a = 0; a < 3; ++a) {
        if (a != freq_axis) {
            perp[pc++] = a;
        }
    }

    const std::vector<std::complex<double>> w = fft_twiddles(unf);
    const int nc = n[coord_axis];
    std::vector<std::complex<double>> phase_tab(
        static_cast<std::size_t>(nc) * unf);
    for (int c = 0; c < nc; ++c) {
        const double d = coeff * ca.coord(c);
        std::complex<double>* row =
            phase_tab.data() + static_cast<std::size_t>(c) * unf;
        for (int t = 0; t < nf; ++t) {
            const double ph = -kf[static_cast<std::size_t>(t)] * d;
            row[static_cast<std::size_t>(t)] =
                std::complex<double>{std::cos(ph), std::sin(ph)};
        }
    }

    const int n0 = n[perp[0]];
    const int n1 = n[perp[1]];
    const int total_lines = n0 * n1;
    std::vector<std::vector<std::complex<double>>> scratch(
        static_cast<std::size_t>(parallel_workers()));
    std::vector<std::complex<double>>& a = f.data();

    parallel_ranges(total_lines, [&](int worker, int begin, int end) {
        std::vector<std::complex<double>>& line =
            scratch[static_cast<std::size_t>(worker)];
        line.resize(unf);
        for (int idx = begin; idx < end; ++idx) {
            const int v = idx / n0;
            const int u = idx % n0;
            const int base = u * s[perp[0]] + v * s[perp[1]];
            const int cidx = (coord_axis == perp[0]) ? u : v;
            const std::complex<double>* row =
                phase_tab.data() + static_cast<std::size_t>(cidx) * unf;
            for (int t = 0; t < nf; ++t) {
                line[static_cast<std::size_t>(t)] =
                    a[static_cast<std::size_t>(base + t * sf)];
            }
            fft(line.data(), unf, w.data());
            for (int t = 0; t < nf; ++t) {
                line[static_cast<std::size_t>(t)] =
                    line[static_cast<std::size_t>(t)] *
                    row[static_cast<std::size_t>(t)];
            }
            ifft(line.data(), unf, w.data());
            for (int t = 0; t < nf; ++t) {
                a[static_cast<std::size_t>(base + t * sf)] =
                    line[static_cast<std::size_t>(t)];
            }
        }
    });
}

// In-plane axes for rotation about `axis`, right-handed: b x c = axis.
inline constexpr void plane_axes(int axis, int& b, int& c) noexcept {
    b = (axis + 1) % 3;
    c = (axis + 2) % 3;
}

}  // namespace rotation_detail

// Rotate about `axis` (0=x,1=y,2=z) by theta, active right-handed. |theta| < pi.
inline void rotate_axis(Field3D& f, int axis, double theta) {
    int b = 0;
    int c = 0;
    rotation_detail::plane_axes(axis, b, c);
    const double t = std::tan(0.5 * theta);
    const double s = std::sin(theta);
    rotation_detail::axis_shear(f, b, c, -t);
    rotation_detail::axis_shear(f, c, b, s);
    rotation_detail::axis_shear(f, b, c, -t);
}

inline void rotate_z(Field3D& f, double theta) { rotate_axis(f, 2, theta); }

}  // namespace ses
