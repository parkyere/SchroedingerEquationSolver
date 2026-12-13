module;
#include <algorithm>
#include <complex>
#include <cmath>
#include <cstddef>
#include <vector>
export module ses.measurement;
export import ses.grid;
export import ses.vec;
export import ses.field;
import ses.parallel;


// Soft position measurement (Gaussian POVM). Randomness stays OUT of core:
// callers supply u in [0,1); samplers invert a discrete CDF in flat-index
// order (cell-volume cancels). POVM consistency: Kraus mask e^{-(r-c)^2/(4
// s^2)} gives E_c = M_c^dag M_c, so the outcome density is |psi|^2 blurred by
// std sigma_m, not raw |psi|^2 -- see sample_povm_index.


export namespace ses {

// Incomplete manifold (sum(P) <= 1): returns eigenstate index, or -1 for the
// 1 - sum(P) untracked/continuum deficit (caller then projects the manifold
// OUT, psi <- (1 - P)|psi>).
inline int sample_energy_eigenstate(const std::vector<double>& populations, double u) noexcept {
    double cum = 0.0;
    for (std::size_t n = 0; n < populations.size(); ++n) {
        cum += populations[n];
        if (u < cum) {
            return static_cast<int>(n);
        }
    }
    return -1;
}

namespace measurement_detail {

// Discrete inverse-CDF in flat-index order (cell volume cancels); last
// positive-weight index fallback absorbs u ~ 1 rounding without landing on a
// zero-probability tail cell. SINGLE SOURCE for the samplers below.
template <class T, class Density>
inline int invert_cdf(const std::vector<T>& d, double u, Density&& density) noexcept {
    if (d.empty()) {
        return 0;
    }
    double total = 0.0;
    int last_positive = 0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        const double w = density(d[i]);
        if (w > 0.0) {
            total += w;
            last_positive = static_cast<int>(i);
        }
    }
    if (!(total > 0.0)) {
        return 0;
    }
    const double target = std::clamp(u, 0.0, 1.0) * total;
    double cum = 0.0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        const double w = density(d[i]);
        if (!(w > 0.0)) {
            continue;
        }
        cum += w;
        if (cum > target) {
            return static_cast<int>(i);
        }
    }
    return last_positive;
}

}  // namespace measurement_detail

// Post-collapse flush: imaginary-time burst that burns off the sampled radial
// eigenstate's cusp junk. Excited targets get a short one (longer drains them
// downward); the ground is the ITP fixed point. CONTRACT: eigenstate_flush_test.
inline constexpr double kFlushDtau = 0.05;
inline constexpr int kFlushSteps = 6;
inline constexpr int kFlushStepsGround = 24;

inline int sample_collapse_index(const Field3D& psi, double u) noexcept {
    return measurement_detail::invert_cdf(
        psi.data(), u, [](const std::complex<double>& z) { return std::norm(z); });
}

inline constexpr double kPovmKernelReach = 4.0;     // sigmas; two-sided tail 6.3e-5
inline constexpr double kPovmUniformRadius = 16.0;  // axis lengths; past it the blur is the axis mean

// Per-axis Gaussian (std sigma_m) convolution of |psi|^2; periodic wrap
// matches the grid FFT topology.
inline std::vector<double> povm_outcome_density(const Field3D& psi,
                                                double sigma_m) {
    const Grid3D& g = psi.grid();
    const int nx = g.x.n;
    const int ny = g.y.n;
    const int nz = g.z.n;
    std::vector<double> d(psi.data().size());
    for (std::size_t i = 0; i < d.size(); ++i) {
        d[i] = std::norm(psi.data()[i]);
    }
    if (!(sigma_m > 0.0) || d.empty()) {
        return d;
    }
    std::vector<double> tmp(d.size());
    const Grid1D* axes[3] = {&g.x, &g.y, &g.z};
    const int strides[3] = {1, nx, nx * ny};
    for (int a = 0; a < 3; ++a) {
        const int n = axes[a]->n;
        const double h = axes[a]->spacing();
        if (n <= 1 || !(h > 0.0)) {
            continue;
        }
        const int stride = strides[a];
        const int lines = nx * ny * nz / n;
        const auto line_base = [stride, n](int line) {
            return line % stride + (line / stride) * stride * n;
        };
        const double radius_d = std::ceil(kPovmKernelReach * sigma_m / h);
        if (!(radius_d <= kPovmUniformRadius * static_cast<double>(n))) {
            const double inv_n = 1.0 / static_cast<double>(n);
            parallel_for(lines, [&](int line) {
                const int base = line_base(line);
                double acc = 0.0;
                for (int p = 0; p < n; ++p) {
                    acc += d[static_cast<std::size_t>(base + p * stride)];
                }
                const double avg = acc * inv_n;
                for (int p = 0; p < n; ++p) {
                    tmp[static_cast<std::size_t>(base + p * stride)] = avg;
                }
            });
            d.swap(tmp);
            continue;
        }
        const int radius = static_cast<int>(radius_d);
        std::vector<double> w(static_cast<std::size_t>(2 * radius + 1));
        double sum = 0.0;
        for (int t = -radius; t <= radius; ++t) {
            const double x = t * h / sigma_m;
            const double weight = std::exp(-0.5 * x * x);
            w[static_cast<std::size_t>(t + radius)] = weight;
            sum += weight;
        }
        for (double& v : w) {
            v /= sum;
        }
        parallel_for(lines, [&](int line) {
            const int base = line_base(line);
            for (int p = 0; p < n; ++p) {
                double acc = 0.0;
                for (int t = -radius; t <= radius; ++t) {
                    const int q = (p + t % n + n) % n;
                    acc += w[static_cast<std::size_t>(t + radius)] *
                           d[static_cast<std::size_t>(base + q * stride)];
                }
                tmp[static_cast<std::size_t>(base + p * stride)] = acc;
            }
        });
        d.swap(tmp);
    }
    return d;
}

// Signed-m amplitudes from the real cos/sin pair. Convention (ses.harmonics,
// test-pinned): Y_{l,+|m|} ~ cos(m phi), Y_{l,-|m|} ~ sin(m phi).
struct SignedM {
    std::complex<double> plus;
    std::complex<double> minus;
};
inline SignedM signed_m_amplitudes(std::complex<double> c_cos,
                                   std::complex<double> c_sin) noexcept {
    const double inv = 1.0 / std::sqrt(2.0);
    const std::complex<double> i{0.0, 1.0};
    return SignedM{inv * (c_cos - i * c_sin), inv * (c_cos + i * c_sin)};
}

// Inverse of signed_m_amplitudes: real cos/sin pair from one kept signed-m
// component (both outcomes sum back to the original pair).
struct RealPair {
    std::complex<double> c_cos;
    std::complex<double> c_sin;
};
inline RealPair pair_from_signed_m(std::complex<double> a, int sign) noexcept {
    const double inv = 1.0 / std::sqrt(2.0);
    const std::complex<double> i{0.0, 1.0};
    return RealPair{inv * a, static_cast<double>(sign) * inv * (i * a)};
}

// Sample from the POVM density, not raw |psi|^2: outcomes can land on a node
// of |psi|^2 that a sigma_m detector cannot resolve.
inline int sample_povm_index(const Field3D& psi, double sigma_m, double u) {
    const std::vector<double> d = povm_outcome_density(psi, sigma_m);
    return measurement_detail::invert_cdf(d, u, [](double p) { return p; });
}

// Same amplitude convention as gaussian_wavepacket (4 sigma^2, not 2), so
// Gaussian x Gaussian posteriors stay analytic. Minimum-image distance: same
// topology as povm_outcome_density. Not noexcept: the mask is applied on the
// worker pool, and a pool region can throw.
inline void collapse_wavepacket(Field3D& psi, Vec3d center, double sigma_m) {
    const Grid3D& g = psi.grid();
    const bool positive_width = sigma_m > 0.0;
    const double inv4s2 = positive_width ? 1.0 / (4.0 * sigma_m * sigma_m) : 0.0;
    const auto min_image = [](const Grid1D& ax, double d) {
        const double period = ax.xmax - ax.xmin;
        return period > 0.0 ? d - period * std::round(d / period) : d;
    };
    parallel_for_each_cell(g, [&](int i, int j, int k) {
        const double dx = min_image(g.x, g.x.coord(i) - center.x);
        const double dy = min_image(g.y, g.y.coord(j) - center.y);
        const double dz = min_image(g.z, g.z.coord(k) - center.z);
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double mask =
            r2 == 0.0 ? 1.0 : (positive_width ? std::exp(-r2 * inv4s2) : 0.0);
        psi(i, j, k) = mask * psi(i, j, k);
    });
    normalize(psi);
}

}  // namespace ses
