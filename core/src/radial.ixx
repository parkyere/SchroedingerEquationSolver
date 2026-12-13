module;
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>
export module ses.radial;
export import ses.decay;


// Reduced radial u = r R, psi = (u/r) Y_lm: u'' = 2(V + l(l+1)/(2 r^2) - E) u, u(0)=u(R)=0.
// k radial nodes -> n = l + 1 + k.


export namespace ses {

struct RadialGrid {
    double rmax{};
    int n{};  // interior points; boundary nodes r=0,R excluded

    constexpr double h() const noexcept { return rmax / (n + 1); }
    constexpr double r(int i) const noexcept { return (i + 1) * h(); }
};

// Nodes r_i = (i + 1) h, origin bin r < h. Twin: solver/shaders/radial_sample.slang.
struct RadialBin {
    bool origin{};
    std::size_t i0{};
    double frac{};
};

inline RadialBin radial_bin(double r, double h) noexcept {
    if (r < h) {
        return {true, 0, 0.0};
    }
    const double t = r / h - 1.0;
    const std::size_t i0 = static_cast<std::size_t>(t);
    return {false, i0, t - static_cast<double>(i0)};
}

// Linear u(r) off the origin bin; u = 0 one node past the last (r = rmax) and beyond.
inline double radial_interpolate(std::span<const double> u, const RadialBin& b) noexcept {
    if (b.i0 >= u.size()) {
        return 0.0;
    }
    return (b.i0 + 1 < u.size()) ? (1.0 - b.frac) * u[b.i0] + b.frac * u[b.i0 + 1]
                                 : (1.0 - b.frac) * u[b.i0];
}

struct RadialHamiltonian {
    std::vector<double> diag;
    double off{};
};

inline RadialHamiltonian radial_hamiltonian(const RadialGrid& g,
                                            const std::vector<double>& v, int l) {
    const double h = g.h();
    const double inv_h2 = 1.0 / (h * h);
    RadialHamiltonian ham;
    ham.off = -0.5 * inv_h2;
    ham.diag.resize(static_cast<std::size_t>(g.n));
    for (int i = 0; i < g.n; ++i) {
        const double r = g.r(i);
        ham.diag[static_cast<std::size_t>(i)] =
            inv_h2 + v[static_cast<std::size_t>(i)] +
            0.5 * static_cast<double>(l) * (l + 1) / (r * r);
    }
    return ham;
}

namespace radial_detail {

// Ratio-form LDL^T pivot recurrence (LAPACK dlaebz style; the product form
// sticks at exact leading-minor hits). CONVENTION (test-pinned): zero pivot
// nudged to -1e-300 AFTER the update -> an exact-hit pivot counts below.
template <class Off2At>
inline int sturm_count_impl(const std::vector<double>& diag, double lambda,
                            Off2At&& off2_at) noexcept {
    int count = 0;
    double q = 1.0;
    for (std::size_t i = 0; i < diag.size(); ++i) {
        q = (diag[i] - lambda) - (i == 0 ? 0.0 : off2_at(i) / q);
        if (q == 0.0) {
            q = -1e-300;  // graze: nudge off the singularity, counted below
        }
        if (q < 0.0) {
            ++count;
        }
    }
    return count;
}

}  // namespace radial_detail

// Sturm/Sylvester inertia: #eigenvalues below lambda = #negative LDL^T pivots.
// Symmetric tridiagonal, constant off-diagonal.
inline int sturm_count_below(const std::vector<double>& diag, double off,
                             double lambda) noexcept {
    const double off2 = off * off;
    return radial_detail::sturm_count_impl(diag, lambda,
                                           [off2](std::size_t) { return off2; });
}

inline int sturm_count_below(const std::vector<double>& diag,
                             const std::vector<double>& off,
                             double lambda) noexcept {
    assert(off.size() + 1 == diag.size());
    return radial_detail::sturm_count_impl(
        diag, lambda, [&off](std::size_t i) { return off[i - 1] * off[i - 1]; });
}

inline int sturm_count_below(const RadialHamiltonian& ham, double e) noexcept {
    return sturm_count_below(ham.diag, ham.off, e);
}

// {lo, hi} enclosing the whole spectrum.
inline std::pair<double, double> gershgorin_bracket(const std::vector<double>& diag,
                                                    const std::vector<double>& off) noexcept {
    assert(off.size() + 1 == diag.size());
    double lo = diag[0];
    double hi = diag[0];
    for (std::size_t i = 0; i < diag.size(); ++i) {
        const double r = (i > 0 ? std::abs(off[i - 1]) : 0.0) +
                         (i + 1 < diag.size() ? std::abs(off[i]) : 0.0);
        lo = std::min(lo, diag[i] - r);
        hi = std::max(hi, diag[i] + r);
    }
    return {lo, hi};
}

// Bisect to the k-th eigenvalue: count_below(mid) <= k keeps lo. rel_tol 0
// runs the full 200 halvings (band solver); radial passes 1e-13.
template <class CountBelow>
inline double bisect_kth_eigenvalue(double lo, double hi, int k, double rel_tol,
                                    CountBelow&& count_below) {
    for (int it = 0; it < 200 && (hi - lo) > rel_tol * (1.0 + std::abs(lo)); ++it) {
        const double mid = 0.5 * (lo + hi);
        if (count_below(mid) <= k) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

struct RadialState {
    double energy{};
    std::vector<double> u;  // normalized: sum u_i^2 h = 1
};

namespace radial_detail {

// x <- (T - sigma)^-1 x; off_at(i) couples i and i + 1 (i + 1 < n). Shift sigma
// keeps pivots nonzero for inverse iteration near an eigenvalue.
template <class OffAt>
inline void shifted_thomas_impl(const std::vector<double>& diag, double sigma,
                                std::vector<double>& x, OffAt&& off_at) {
    const std::size_t n = diag.size();
    std::vector<double> c(n);
    std::vector<double> d(n);
    const auto nonzero = [](double piv) {
        return std::abs(piv) < 1e-300 ? 1e-300 : piv;
    };
    double piv = nonzero(diag[0] - sigma);
    d[0] = x[0] / piv;
    for (std::size_t i = 1; i < n; ++i) {
        const double off = off_at(i - 1);
        c[i - 1] = off / piv;
        piv = nonzero((diag[i] - sigma) - off * c[i - 1]);
        d[i] = (x[i] - off * d[i - 1]) / piv;
    }
    x[n - 1] = d[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) {
        x[i] = d[i] - c[i] * x[i + 1];
    }
}

inline void shifted_thomas_solve(const RadialHamiltonian& ham, double sigma,
                                 std::vector<double>& x) {
    shifted_thomas_impl(ham.diag, sigma, x,
                        [off = ham.off](std::size_t) { return off; });
}

inline void shifted_thomas_solve(const std::vector<double>& diag,
                                 const std::vector<double>& off, double sigma,
                                 std::vector<double>& x) {
    assert(off.size() + 1 == diag.size());
    shifted_thomas_impl(diag, sigma, x, [&off](std::size_t i) { return off[i]; });
}

// u_i = par u_{n-1-i}, par = +-1.
inline void enforce_parity(std::vector<double>& u, double par) noexcept {
    const std::size_t n = u.size();
    for (std::size_t i = 0; i < n / 2; ++i) {
        const double avg = 0.5 * (u[i] + par * u[n - 1 - i]);
        u[i] = avg;
        u[n - 1 - i] = par * avg;
    }
    if ((n & 1u) != 0u && par < 0.0) {
        u[n / 2] = 0.0;
    }
}

// Inverse-iteration start of parity par: constant (even) or ramp (odd).
inline std::vector<double> parity_seed(std::size_t n, double par) {
    std::vector<double> u(n, 1.0);
    if (par < 0.0) {
        const double nd = static_cast<double>(n);
        for (std::size_t i = 0; i < n; ++i) {
            u[i] = (2.0 * static_cast<double>(i) + 1.0 - nd) / nd;
        }
    }
    enforce_parity(u, par);
    return u;
}

inline void normalize_u(std::vector<double>& u, double h) noexcept {
    double s = 0.0;
    for (const double x : u) {
        s += x * x;
    }
    const double inv = 1.0 / std::sqrt(s * h);
    for (double& x : u) {
        x *= inv;
    }
}

}  // namespace radial_detail

inline RadialState radial_eigenstate(const RadialGrid& g, const RadialHamiltonian& ham,
                                     int k) {
    double lo = ham.diag[0];
    double hi = ham.diag[0];
    for (const double d : ham.diag) {
        lo = std::min(lo, d);
        hi = std::max(hi, d);
    }
    lo -= 2.0 * std::abs(ham.off);
    hi += 2.0 * std::abs(ham.off);
    RadialState s;
    s.energy = bisect_kth_eigenvalue(
        lo, hi, k, 1e-13, [&](double mid) { return sturm_count_below(ham, mid); });

    const std::size_t n = ham.diag.size();
    bool symmetric = n >= 2;
    for (std::size_t i = 0; symmetric && i < n / 2; ++i) {
        const double a = ham.diag[i];
        const double b = ham.diag[n - 1 - i];
        if (std::abs(a - b) > 1e-12 * (1.0 + std::abs(a) + std::abs(b))) {
            symmetric = false;
        }
    }
    const double sigma = s.energy + 1e-9 * (1.0 + std::abs(s.energy));
    if (!symmetric) {
        s.u.assign(n, 1.0);
        radial_detail::normalize_u(s.u, g.h());
        for (int it = 0; it < 4; ++it) {
            radial_detail::shifted_thomas_solve(ham, sigma, s.u);
            radial_detail::normalize_u(s.u, g.h());
        }
        // Sign convention: positive at the first node (vacuous behind a deep
        // wall, where u underflows).
        if (s.u[0] < 0.0) {
            for (double& x : s.u) {
                x = -x;
            }
        }
        return s;
    }

    const double par = (k % 2 == 0) ? 1.0 : -1.0;
    s.u = radial_detail::parity_seed(n, par);
    radial_detail::normalize_u(s.u, g.h());
    for (int it = 0; it < 4; ++it) {
        radial_detail::shifted_thomas_solve(ham, sigma, s.u);
        radial_detail::enforce_parity(s.u, par);
        radial_detail::normalize_u(s.u, g.h());
    }
    // Sign convention: positive on the leading inner lobe (immune to outer-wall
    // underflow in wide 1D boxes where u[0] ~ 0).
    double mx = 0.0;
    for (double x : s.u) {
        mx = std::max(mx, std::abs(x));
    }
    double lead = s.u[0];
    for (double x : s.u) {
        if (std::abs(x) > 1e-6 * mx) {
            lead = x;
            break;
        }
    }
    if (lead < 0.0) {
        for (double& x : s.u) {
            x = -x;
        }
    }
    return s;
}

inline double radial_dipole_integral(const RadialGrid& g, const std::vector<double>& u1,
                                     const std::vector<double>& u2) noexcept {
    double s = 0.0;
    for (int i = 0; i < g.n; ++i) {
        s += u1[static_cast<std::size_t>(i)] * g.r(i) * u2[static_cast<std::size_t>(i)];
    }
    return s * g.h();
}

// Level-averaged E1 (sum final m, avg initial m): factor = max(l,l')/(2 l_upper+1).
inline double einstein_a_level(double omega, int l_upper, int l_lower,
                               double radial_integral) noexcept {
    const double lmax = static_cast<double>(std::max(l_upper, l_lower));
    const double factor = lmax / (2.0 * l_upper + 1.0);
    return einstein_a(omega, factor * radial_integral * radial_integral);
}

struct LevelInfo {
    int n{};
    int l{};
    double energy{};
    double lifetime{};  // au; 0 = stable (no open E1 channel)
};

inline std::vector<LevelInfo> bound_level_table(const RadialGrid& g,
                                                const std::vector<double>& v,
                                                int n_max) {
    struct Solved {
        int n;
        int l;
        RadialState state;
    };
    std::vector<Solved> solved;
    for (int l = 0; l < n_max; ++l) {
        const RadialHamiltonian ham = radial_hamiltonian(g, v, l);
        for (int k = 0; l + 1 + k <= n_max; ++k) {
            solved.push_back(Solved{l + 1 + k, l, radial_eigenstate(g, ham, k)});
        }
    }
    // kDegenerateGap: gaps below FD resolution (~h^2, e.g. H 2s/2p) are degenerate physics;
    // their omega^3-suppressed rates would fake an E1 decay path for stable levels.
    constexpr double kDegenerateGap = 1e-4;
    std::vector<LevelInfo> table;
    table.reserve(solved.size());
    for (const Solved& up : solved) {
        double a_sum = 0.0;
        for (const Solved& dn : solved) {
            if (std::abs(up.l - dn.l) != 1 ||
                dn.state.energy >= up.state.energy - kDegenerateGap) {
                continue;
            }
            const double omega = up.state.energy - dn.state.energy;
            const double rint = radial_dipole_integral(g, up.state.u, dn.state.u);
            a_sum += einstein_a_level(omega, up.l, dn.l, rint);
        }
        table.push_back(LevelInfo{up.n, up.l, up.state.energy,
                                  a_sum > 0.0 ? 1.0 / a_sum : 0.0});
    }
    return table;
}

}  // namespace ses
