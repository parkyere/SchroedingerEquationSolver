module;
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <vector>
export module ses.spheroidal;
export import ses.grid;
export import ses.field;
export import ses.vec;
import ses.parallel;


// Exact prolate-spheroidal separation of the H2+ electronic Schrodinger
// equation (atomic units, Z=1 each, foci at the nuclei, internuclear R).
// psi = Lambda(xi) M(eta) e^{i m phi}, xi in [1,inf), eta in [-1,1].
// p^2 = -E_elec R^2/2 (E_elec electronic, no nuclear 1/R).
// Separated ODEs (Madsen-Peek; signs verified vs Scott arXiv:physics/0607081,
// Turbiner arXiv:1401.8009):
//   angular: d/deta[(1-eta^2)M'] + [ -A + p^2 eta^2 - m^2/(1-eta^2) ] M = 0
//   radial : d/dxi [(xi^2-1)L'] + [  A + 2R xi - p^2 xi^2 - m^2/(xi^2-1) ] L = 0


export namespace ses {

struct H2plusOrbital {
    int m = 0;         // |m|
    int n_eta = 0;     // interior nodes of M(eta)
    int n_xi = 0;      // interior nodes of Lambda(xi)
    int parity = 1;
    bool valid = true;    // false: p^2 bracket failed (h2plus_orbital); skip
    double energy = 0.0;  // E_elec (Ha), no nuclear 1/R
    double p = 0.0;
    double R = 0.0;
    std::vector<double> eta;     // [-1, 1] cell centers (solver) or nodes (baked atlas)
    std::vector<double> M;       // grid-normalized, sign(peak)>0
    std::vector<double> xi;      // [1, xi_max] cell centers (solver) or nodes (baked atlas)
    std::vector<double> lambda;
};

namespace spheroidal_detail {

constexpr int kNeta = 400;
constexpr int kNxi = 1200;       // covers the wide box + high MOs
constexpr double kXiReach = 40.0;  // radial reach (bohr)

// Sturm count for symmetric tridiagonal (d=diag, b=off): eigenvalues strictly
// below e, via LDL^T pivot signs.
inline int sturm_below(const std::vector<double>& d,
                       const std::vector<double>& b, double e) noexcept {
    int count = 0;
    double q = 1.0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        const double off2 = i == 0 ? 0.0 : b[i - 1] * b[i - 1];
        q = (d[i] - e) - (i == 0 ? 0.0 : off2 / q);
        if (q == 0.0) {
            q = -1e-300;
        }
        if (q < 0.0) {
            ++count;
        }
    }
    return count;
}

// k-th eigenvalue from the top (k=0 largest), by Sturm bisection.
inline double eig_from_top(const std::vector<double>& d,
                           const std::vector<double>& b, int k) {
    const int n = static_cast<int>(d.size());
    double lo = d[0];
    double hi = d[0];
    for (std::size_t i = 0; i < d.size(); ++i) {
        double radius = 0.0;
        if (i > 0) {
            radius += std::abs(b[i - 1]);
        }
        if (i + 1 < d.size()) {
            radius += std::abs(b[i]);
        }
        lo = std::min(lo, d[i] - radius);
        hi = std::max(hi, d[i] + radius);
    }
    // k-th from top = (n-1-k)-th from bottom; want the largest e with
    // sturm_below <= n-1-k.
    const int target = n - 1 - k;
    for (int it = 0; it < 200 && (hi - lo) > 1e-12 * (1.0 + std::abs(hi));
         ++it) {
        const double mid = 0.5 * (lo + hi);
        if (sturm_below(d, b, mid) <= target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// Eigenvector for e by shifted inverse iteration (Thomas solves of the
// near-singular T - e).
inline std::vector<double> eigvec(const std::vector<double>& d,
                                  const std::vector<double>& b, double e) {
    const std::size_t n = d.size();
    std::vector<double> x(n, 1.0);
    const double sigma = e + 1e-8 * (1.0 + std::abs(e));
    std::vector<double> c(n), rhs(n);
    for (int iter = 0; iter < 3; ++iter) {
        // Thomas solve (T - sigma) y = x.
        double piv = d[0] - sigma;
        if (std::abs(piv) < 1e-300) {
            piv = 1e-300;
        }
        c[0] = (n > 1 ? b[0] : 0.0) / piv;
        rhs[0] = x[0] / piv;
        for (std::size_t i = 1; i < n; ++i) {
            piv = (d[i] - sigma) - b[i - 1] * c[i - 1];
            if (std::abs(piv) < 1e-300) {
                piv = 1e-300;
            }
            c[i] = (i + 1 < n ? b[i] : 0.0) / piv;
            rhs[i] = (x[i] - b[i - 1] * rhs[i - 1]) / piv;
        }
        x[n - 1] = rhs[n - 1];
        for (std::size_t i = n - 1; i-- > 0;) {
            x[i] = rhs[i] - c[i] * x[i + 1];
        }
        double s = 0.0;
        for (double v : x) {
            s += v * v;
        }
        const double inv = 1.0 / std::sqrt(s);
        for (double& v : x) {
            v *= inv;
        }
    }
    return x;
}

// Angular eigenvector with parity fallback for quasi-degenerate stretched-bond
// doublets; returns eigvec(d, b, e) unchanged whenever parity already holds.
inline std::vector<double> angular_eigvec(const std::vector<double>& d,
                                          const std::vector<double>& b,
                                          double e, int parity_sign) {
    std::vector<double> x = eigvec(d, b, e);
    const std::size_t n = d.size();
    const double p = parity_sign > 0 ? 1.0 : -1.0;
    double peak = 0.0;
    double asym_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        peak = std::max(peak, std::abs(x[i]));
        asym_err = std::max(asym_err, std::abs(x[i] - p * x[n - 1 - i]));
    }
    if (peak > 0.0 && asym_err <= 1e-6 * peak) {
        return x;
    }

    const auto enforce_parity = [&]() {
        for (std::size_t i = 0; i < n / 2; ++i) {
            const double avg = 0.5 * (x[i] + p * x[n - 1 - i]);
            x[i] = avg;
            x[n - 1 - i] = p * avg;
        }
        if ((n & 1u) != 0u && parity_sign < 0) {
            x[n / 2] = 0.0;
        }
    };
    const double nd = static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double ramp = (2.0 * static_cast<double>(i) + 1.0 - nd) / nd;
        x[i] = parity_sign > 0 ? 1.0 : ramp;
    }
    enforce_parity();
    const double sigma = e + 1e-8 * (1.0 + std::abs(e));
    std::vector<double> c(n), rhs(n);
    for (int iter = 0; iter < 4; ++iter) {
        double piv = d[0] - sigma;
        if (std::abs(piv) < 1e-300) {
            piv = 1e-300;
        }
        c[0] = (n > 1 ? b[0] : 0.0) / piv;
        rhs[0] = x[0] / piv;
        for (std::size_t i = 1; i < n; ++i) {
            piv = (d[i] - sigma) - b[i - 1] * c[i - 1];
            if (std::abs(piv) < 1e-300) {
                piv = 1e-300;
            }
            c[i] = (i + 1 < n ? b[i] : 0.0) / piv;
            rhs[i] = (x[i] - b[i - 1] * rhs[i - 1]) / piv;
        }
        x[n - 1] = rhs[n - 1];
        for (std::size_t i = n - 1; i-- > 0;) {
            x[i] = rhs[i] - c[i] * x[i + 1];
        }
        enforce_parity();
        double s = 0.0;
        for (double v : x) {
            s += v * v;
        }
        const double inv = s > 0.0 ? 1.0 / std::sqrt(s) : 0.0;
        for (double& v : x) {
            v *= inv;
        }
    }
    return x;
}

// Angular operator (diag/off) for trial p^2; eigenvalue = A.
inline void angular_operator(double p2, int m, std::vector<double>& eta,
                             std::vector<double>& d, std::vector<double>& b) {
    const double deta = 2.0 / kNeta;
    eta.resize(kNeta);
    d.resize(kNeta);
    b.assign(kNeta - 1, 0.0);
    for (int i = 0; i < kNeta; ++i) {
        eta[i] = -1.0 + (i + 0.5) * deta;
    }
    const double inv2 = 1.0 / (deta * deta);
    for (int i = 0; i < kNeta; ++i) {
        const double etl = -1.0 + i * deta;
        const double eth = -1.0 + (i + 1) * deta;
        const double cl = (1.0 - etl * etl) * inv2;
        const double ch = (1.0 - eth * eth) * inv2;
        const double e2 = eta[i] * eta[i];
        d[i] = -(cl + ch) + p2 * e2 - m * m / (1.0 - e2);
        if (i + 1 < kNeta) {
            b[i] = ch;
        }
    }
}

// A_{n_eta}(p^2): the (n_eta)-th eigenvalue from the top of the angular op.
inline double angular_A(double p2, int m, int n_eta) {
    std::vector<double> eta, d, b;
    angular_operator(p2, m, eta, d, b);
    return eig_from_top(d, b, n_eta);
}

// Radial GEP L Lambda = p^2 (xi^2) Lambda at fixed A, symmetrized by
// S=diag(xi); returns n_xi-th p^2 from the top, optional eigenvector Lambda.
inline double radial_p2(double A, int m, double R, int n_xi, double xi_max,
                        std::vector<double>* xi_out,
                        std::vector<double>* lam_out) {
    const double dxi = (xi_max - 1.0) / kNxi;
    const double inv2 = 1.0 / (dxi * dxi);
    std::vector<double> xi(kNxi), s(kNxi);
    std::vector<double> ld(kNxi), lb(kNxi - 1, 0.0);
    for (int i = 0; i < kNxi; ++i) {
        xi[i] = 1.0 + (i + 0.5) * dxi;
        s[i] = xi[i];  // sqrt(weight xi^2)
    }
    for (int i = 0; i < kNxi; ++i) {
        const double xl = 1.0 + i * dxi;
        const double xh = 1.0 + (i + 1) * dxi;
        const double cl = (xl * xl - 1.0) * inv2;
        const double ch = (xh * xh - 1.0) * inv2;  // top face = Dirichlet
        const double x = xi[i];
        ld[i] = -(cl + ch) + A + 2.0 * R * x - m * m / (x * x - 1.0);
        if (i + 1 < kNxi) {
            lb[i] = ch;
        }
    }
    // Symmetrize M = S^-1 L S^-1; eigenvalues = p^2.
    std::vector<double> md(kNxi), mb(kNxi - 1);
    for (int i = 0; i < kNxi; ++i) {
        md[i] = ld[i] / (s[i] * s[i]);
        if (i + 1 < kNxi) {
            mb[i] = lb[i] / (s[i] * s[i + 1]);
        }
    }
    const double p2 = eig_from_top(md, mb, n_xi);
    if (xi_out != nullptr && lam_out != nullptr) {
        *xi_out = xi;
        const std::vector<double> y = eigvec(md, mb, p2);
        lam_out->resize(kNxi);
        for (int i = 0; i < kNxi; ++i) {
            (*lam_out)[i] = y[i] / s[i];  // undo the symmetrizing scale
        }
    }
    return p2;
}

// ys / w(xs)^(m/2) with w = xi^2 - 1 (radial) or 1 - eta^2: the part of an
// m > 0 profile that stays smooth at its axis end, where the profile itself
// goes like w^(m/2) (a square root for m = 1). A node ON the end (w = 0: the
// baked tables are end-inclusive) is rebuilt from its neighbours -- whatever
// the table holds there is not used:
//  - the cubic through four of them on the xi table (its nodes are 0.17
//    apart and the smooth part of 1pi_u falls by a fifth over the first
//    interval: a line read 6 % low at xi = 1) and on the eta table of even m;
//  - the nearest one on the eta table of ODD m. There the neighbours carry
//    the boundary layer of the finite-difference solve the table was baked
//    from (M / sqrt(1 - eta^2) of 1pi_u runs 8.6 % high at the first node,
//    4.4 % at the second), and an extrapolating stencil amplifies it: the
//    cubic read 17.5 % high at the end, the nearest node its own 8.5 %.
inline std::vector<double> smooth_part(const std::vector<double>& xs,
                                       const std::vector<double>& ys, int m,
                                       bool radial) {
    constexpr double kOnTheEnd = 1e-9;
    const std::size_t n = std::min(xs.size(), ys.size());
    const auto weight = [radial](double x) {
        return radial ? x * x - 1.0 : 1.0 - x * x;
    };
    std::vector<double> s(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double w = weight(xs[i]);
        if (w > kOnTheEnd) {
            s[i] = ys[i] / std::pow(w, 0.5 * m);
        }
    }
    if (n >= 5) {
        const bool hold = !radial && m % 2 == 1;
        if (!(weight(xs[0]) > kOnTheEnd)) {
            s[0] = hold ? s[1]
                        : 4.0 * s[1] - 6.0 * s[2] + 4.0 * s[3] - s[4];
        }
        if (!(weight(xs[n - 1]) > kOnTheEnd)) {
            s[n - 1] = hold ? s[n - 2]
                            : 4.0 * s[n - 2] - 6.0 * s[n - 3] +
                                  4.0 * s[n - 4] - s[n - 5];
        }
    }
    return s;
}

}  // namespace spheroidal_detail

// Solve one H2+ orbital at internuclear R.
inline H2plusOrbital h2plus_orbital(double R, int m, int n_eta, int n_xi) {
    using namespace spheroidal_detail;
    m = std::abs(m);
    // xi_max reaches kXiReach bohr: covers the display box so diffuse orbitals
    // aren't truncated.
    const double xi_max = 1.0 + 2.0 * kXiReach / R;

    // Couple E (via p^2) and A: root of g(p^2) = radial_p2(A(p^2)) - p^2.
    auto g = [&](double p2) {
        const double A = angular_A(p2, m, n_eta);
        return radial_p2(A, m, R, n_xi, xi_max, nullptr, nullptr) - p2;
    };

    // Bracket: g'(p^2) = <xi^-2> <eta^2> - 1 in (-1, 0), so g is strictly
    // decreasing everywhere. Binary-search the 0.05*k grid to land on the
    // exact same 0.05 sub-interval [lo, hi] as a linear 0.05 scan in O(log N)
    // Sturm solves instead of O(N).
    double lo = 1e-4;
    double glo = g(lo);
    double hi = lo;
    const double p2_ceiling = R * R + 8.0;  // bound branch crosses below this
    const int n_grid = static_cast<int>(std::floor(p2_ceiling / 0.05));
    bool bracketed = false;
    if (n_grid >= 1) {
        if (glo == 0.0) {
            hi = 0.05;
            bracketed = true;
        } else {
            const double g_sign = glo > 0.0 ? 1.0 : -1.0;
            const double g_top = g(0.05 * static_cast<double>(n_grid));
            if (g_sign * g_top <= 0.0) {
                int k_lo = 0;  // k = 0 -> p2 = 1e-4, g = glo
                int k_hi = n_grid;
                double g_klo = glo;
                while (k_hi - k_lo > 1) {
                    const int k_mid = k_lo + (k_hi - k_lo) / 2;
                    const double gm = g(0.05 * static_cast<double>(k_mid));
                    if (g_sign * gm <= 0.0) {
                        k_hi = k_mid;
                    } else {
                        k_lo = k_mid;
                        g_klo = gm;
                    }
                }
                lo = (k_lo == 0) ? 1e-4 : 0.05 * static_cast<double>(k_lo);
                glo = g_klo;
                hi = 0.05 * static_cast<double>(k_hi);
                bracketed = true;
            }
        }
    }
    double p2 = 0.5 * (lo + hi);
    if (bracketed) {
        for (int it = 0; it < 100 && (hi - lo) > 1e-11; ++it) {
            p2 = 0.5 * (lo + hi);
            const double gm = g(p2);
            if (glo * gm <= 0.0) {
                hi = p2;
            } else {
                lo = p2;
                glo = gm;
            }
        }
        p2 = 0.5 * (lo + hi);
    }

    H2plusOrbital o;
    o.m = m;
    o.n_eta = n_eta;
    o.n_xi = n_xi;
    o.parity = ((n_eta + m) % 2 == 0) ? +1 : -1;
    o.valid = bracketed;  // no crossing: p2 is a stale midpoint, not a root
    o.p = std::sqrt(std::max(0.0, p2));
    o.energy = -2.0 * p2 / (R * R);
    o.R = R;

    // Profiles at the converged (p^2, A).
    const double A = angular_A(p2, m, n_eta);
    std::vector<double> ad, ab;
    angular_operator(p2, m, o.eta, ad, ab);
    o.M = angular_eigvec(ad, ab, A, (n_eta % 2 == 0) ? +1 : -1);
    radial_p2(A, m, R, n_xi, xi_max, &o.xi, &o.lambda);

    // Sign: make the peak positive for reproducible display.
    auto fix_sign = [](std::vector<double>& f) {
        double mx = 0.0;
        double val = 0.0;
        for (double v : f) {
            if (std::abs(v) > mx) {
                mx = std::abs(v);
                val = v;
            }
        }
        if (val < 0.0) {
            for (double& v : f) {
                v = -v;
            }
        }
    };
    fix_sign(o.M);
    fix_sign(o.lambda);
    return o;
}

// Lowest bound orbitals (E_elec<0), sorted by energy, up to max_states;
// sweeps small (m, n_eta, n_xi).
inline std::vector<H2plusOrbital> h2plus_atlas(double R, int max_states) {
    // Shell sweep emits low-energy states late: keep extra candidates alive
    // so the post-sort resize cannot drop one that outranks an early find.
    constexpr int kOverscan = 12;
    std::vector<H2plusOrbital> out;
    for (int shell = 0; shell <= 6 && static_cast<int>(out.size()) <
                                          max_states + kOverscan; ++shell) {
        for (int m = 0; m <= shell; ++m) {
            for (int n_eta = 0; n_eta + m <= shell; ++n_eta) {
                const int n_xi = shell - m - n_eta;
                if (n_xi < 0) {
                    continue;
                }
                H2plusOrbital o = h2plus_orbital(R, m, n_eta, n_xi);
                if (o.valid && o.energy < -1e-3) {  // bound, real root
                    out.push_back(std::move(o));
                }
            }
        }
    }
    std::sort(out.begin(), out.end(),
              [](const H2plusOrbital& a, const H2plusOrbital& b) {
                  return a.energy < b.energy;
              });
    if (static_cast<int>(out.size()) > max_states) {
        out.resize(static_cast<std::size_t>(max_states));
    }
    return out;
}

// Sample a real orbital onto a Cartesian grid along the molecular axis n
// (unit), nuclei at -+(R/2) n; azimuth phi about n measured from e1 with
// e2 = n x e1. partner: 0 = cos(m phi) (e1-lobed), 1 = sin(m phi)
// (e2-lobed); m=0 ignores it. Grid-normalized. CONTRACT:
// tests/spheroidal_test.cpp SynthesizeH2plus.*.
inline Field3D synthesize_h2plus(const Grid3D& g, const H2plusOrbital& o,
                                 int partner, Vec3d n, Vec3d e1) {
    Field3D f{g};
    const double R = o.R;
    const double half = 0.5 * R;
    const Vec3d e2 = cross(n, e1);
    const Vec3d na = (-half) * n;  // nucleus A
    const Vec3d nb = half * n;     // nucleus B
    // high_zero: xi (semi-infinite) decays to 0 past xi_max; eta (compact)
    // holds its edge value.
    auto interp = [](const std::vector<double>& xs,
                     const std::vector<double>& ys, double x, bool high_zero) {
        const int n = static_cast<int>(xs.size());
        if (n == 0) {
            return 0.0;
        }
        if (x <= xs.front()) {
            return ys.front();
        }
        if (x >= xs.back()) {
            return high_zero ? 0.0 : ys.back();
        }
        const double dx = xs[1] - xs[0];
        const double t = (x - xs[0]) / dx;
        const int i = std::clamp(static_cast<int>(t), 0, n - 2);
        const double frac = t - i;
        return ys[static_cast<std::size_t>(i)] * (1.0 - frac) +
               ys[static_cast<std::size_t>(i + 1)] * frac;
    };
    // m > 0: the orbital is rho^m e^{i m phi} times a smooth function, and
    //     (xi^2 - 1)(1 - eta^2) = (2 rho / R)^2.
    // Lambda and M themselves cannot be interpolated across their axis ends
    // (a square root for m = 1, and the end value is zero, not what a table
    // of cell centres clamps to), so the tables carry their smooth parts and
    // the factor comes back per cell as Re / Im of ((2/R)(u + i v))^m, with
    // (u, v) the coordinates across the axis: exactly zero ON the axis for
    // both partners, and no atan2. m = 0 reads the tables as they are.
    std::vector<double> lam_smooth;
    std::vector<double> m_smooth;
    if (o.m > 0) {
        lam_smooth = spheroidal_detail::smooth_part(o.xi, o.lambda, o.m, true);
        m_smooth = spheroidal_detail::smooth_part(o.eta, o.M, o.m, false);
    }
    const std::vector<double>& lam_tab = o.m > 0 ? lam_smooth : o.lambda;
    const std::vector<double>& m_tab = o.m > 0 ? m_smooth : o.M;
    const double two_over_r = 2.0 / R;
    // Each cell on its own (the scene samples up to 24 members per orbital
    // selection at 256^3): rows run on the pool, values as in a serial scan.
    parallel_for_each_cell(g, [&](int i, int j, int k) {
        const Vec3d r{g.x.coord(i), g.y.coord(j), g.z.coord(k)};
        const Vec3d da = r - na;
        const Vec3d db = r - nb;
        const double rA = std::sqrt(dot(da, da));
        const double rB = std::sqrt(dot(db, db));
        double xi = (rA + rB) / R;
        double eta = (rA - rB) / R;
        xi = std::max(1.0, xi);
        eta = std::clamp(eta, -1.0, 1.0);
        double ang = 1.0;
        if (o.m > 0) {
            const double u = two_over_r * dot(r, e1);
            const double v = two_over_r * dot(r, e2);
            double re = 1.0;
            double im = 0.0;
            for (int q = 0; q < o.m; ++q) {  // (re + i im) *= (u + i v)
                const double t = re * u - im * v;
                im = re * v + im * u;
                re = t;
            }
            ang = partner == 0 ? re : im;
        }
        const double val = interp(o.xi, lam_tab, xi, true) *
                           interp(o.eta, m_tab, eta, false) * ang;
        f(i, j, k) = std::complex<double>{val, 0.0};
    });
    const double nrm = norm_sq(f);
    if (nrm > 0.0) {
        const double inv = 1.0 / std::sqrt(nrm);
        for (auto& c : f.data()) {
            c *= inv;
        }
    }
    return f;
}

inline Field3D synthesize_h2plus(const Grid3D& g, const H2plusOrbital& o,
                                 int partner) {
    return synthesize_h2plus(g, o, partner, Vec3d{1.0, 0.0, 0.0},
                             Vec3d{0.0, 1.0, 0.0});
}

struct H2plusTerm {
    const H2plusOrbital* orb = nullptr;
    int partner = 0;
    std::complex<double> weight{};
};

// Accumulate sum_t weight_t * (|orb_t> / ||orb_t||_grid) directly into one
// Field3D, sharing the two-center (xi, eta, u, v) coordinate transform across
// all terms on a shared internuclear R (avoids allocating one 268 MB Field3D
// per atlas member at 256^3).
inline Field3D synthesize_h2plus_superposition(const Grid3D& g,
                                               std::span<const H2plusTerm> terms,
                                               Vec3d n, Vec3d e1) {
    Field3D acc{g};
    if (terms.empty()) {
        return acc;
    }
    const double R = terms.front().orb->R;
    for (const H2plusTerm& t : terms) {
        if (t.orb == nullptr || t.orb->R != R) {
            for (const H2plusTerm& s : terms) {
                if (s.orb == nullptr) {
                    continue;
                }
                const Field3D o =
                    synthesize_h2plus(g, *s.orb, s.partner, n, e1);
                for (int c = 0; c < acc.size(); ++c) {
                    acc.data()[static_cast<std::size_t>(c)] +=
                        s.weight * o.data()[static_cast<std::size_t>(c)];
                }
            }
            normalize(acc);
            return acc;
        }
    }

    const std::size_t mcount = terms.size();
    struct Prepared {
        const H2plusOrbital* orb = nullptr;
        int partner = 0;
        int m = 0;
        std::vector<double> lam_smooth;
        std::vector<double> m_smooth;
        const std::vector<double>* lam_tab = nullptr;
        const std::vector<double>* m_tab = nullptr;
    };
    std::vector<Prepared> prep(mcount);
    int max_m = 0;
    for (std::size_t idx = 0; idx < mcount; ++idx) {
        Prepared& p = prep[idx];
        p.orb = terms[idx].orb;
        p.partner = terms[idx].partner;
        p.m = p.orb->m;
        max_m = std::max(max_m, p.m);
        if (p.m > 0) {
            p.lam_smooth = spheroidal_detail::smooth_part(
                p.orb->xi, p.orb->lambda, p.m, true);
            p.m_smooth = spheroidal_detail::smooth_part(
                p.orb->eta, p.orb->M, p.m, false);
            p.lam_tab = &p.lam_smooth;
            p.m_tab = &p.m_smooth;
        } else {
            p.lam_tab = &p.orb->lambda;
            p.m_tab = &p.orb->M;
        }
    }

    auto interp = [](const std::vector<double>& xs,
                     const std::vector<double>& ys, double x, bool high_zero) {
        const int sz = static_cast<int>(xs.size());
        if (sz == 0) {
            return 0.0;
        }
        if (x <= xs.front()) {
            return ys.front();
        }
        if (x >= xs.back()) {
            return high_zero ? 0.0 : ys.back();
        }
        const double dx = xs[1] - xs[0];
        const double t = (x - xs[0]) / dx;
        const int i = std::clamp(static_cast<int>(t), 0, sz - 2);
        const double frac = t - i;
        return ys[static_cast<std::size_t>(i)] * (1.0 - frac) +
               ys[static_cast<std::size_t>(i + 1)] * frac;
    };

    const double half = 0.5 * R;
    const Vec3d e2 = cross(n, e1);
    const Vec3d na = (-half) * n;
    const Vec3d nb = half * n;
    const double two_over_r = 2.0 / R;
    const int nz = g.z.n;
    const int ny = g.y.n;
    const int nx = g.x.n;

    std::vector<double> slab_norm2(static_cast<std::size_t>(nz) * mcount, 0.0);
    parallel_for(nz, [&](int k) {
        double* row_n2 =
            slab_norm2.data() + static_cast<std::size_t>(k) * mcount;
        std::vector<double> pow_re(static_cast<std::size_t>(max_m + 1), 1.0);
        std::vector<double> pow_im(static_cast<std::size_t>(max_m + 1), 0.0);
        const double z = g.z.coord(k);
        for (int j = 0; j < ny; ++j) {
            const double y = g.y.coord(j);
            for (int i = 0; i < nx; ++i) {
                const Vec3d r{g.x.coord(i), y, z};
                const Vec3d da = r - na;
                const Vec3d db = r - nb;
                const double rA = std::sqrt(dot(da, da));
                const double rB = std::sqrt(dot(db, db));
                const double xi = std::max(1.0, (rA + rB) / R);
                const double eta = std::clamp((rA - rB) / R, -1.0, 1.0);
                if (max_m > 0) {
                    const double u = two_over_r * dot(r, e1);
                    const double v = two_over_r * dot(r, e2);
                    double re = 1.0;
                    double im = 0.0;
                    for (int q = 1; q <= max_m; ++q) {
                        const double t = re * u - im * v;
                        im = re * v + im * u;
                        re = t;
                        pow_re[static_cast<std::size_t>(q)] = re;
                        pow_im[static_cast<std::size_t>(q)] = im;
                    }
                }
                for (std::size_t idx = 0; idx < mcount; ++idx) {
                    const Prepared& p = prep[idx];
                    const double ang =
                        p.m == 0 ? 1.0
                                 : (p.partner == 0
                                        ? pow_re[static_cast<std::size_t>(p.m)]
                                        : pow_im[static_cast<std::size_t>(p.m)]);
                    const double val =
                        interp(p.orb->xi, *p.lam_tab, xi, true) *
                        interp(p.orb->eta, *p.m_tab, eta, false) * ang;
                    row_n2[idx] += val * val;
                }
            }
        }
    });

    const double dv = g.cell_volume();
    std::vector<std::complex<double>> scale(mcount);
    for (std::size_t idx = 0; idx < mcount; ++idx) {
        double sum = 0.0;
        for (int k = 0; k < nz; ++k) {
            sum += slab_norm2[static_cast<std::size_t>(k) * mcount + idx];
        }
        const double nrm = sum * dv;
        scale[idx] = nrm > 0.0 ? terms[idx].weight * (1.0 / std::sqrt(nrm))
                               : std::complex<double>{};
    }

    parallel_for(nz, [&](int k) {
        std::vector<double> pow_re(static_cast<std::size_t>(max_m + 1), 1.0);
        std::vector<double> pow_im(static_cast<std::size_t>(max_m + 1), 0.0);
        const double z = g.z.coord(k);
        for (int j = 0; j < ny; ++j) {
            const double y = g.y.coord(j);
            for (int i = 0; i < nx; ++i) {
                const Vec3d r{g.x.coord(i), y, z};
                const Vec3d da = r - na;
                const Vec3d db = r - nb;
                const double rA = std::sqrt(dot(da, da));
                const double rB = std::sqrt(dot(db, db));
                const double xi = std::max(1.0, (rA + rB) / R);
                const double eta = std::clamp((rA - rB) / R, -1.0, 1.0);
                if (max_m > 0) {
                    const double u = two_over_r * dot(r, e1);
                    const double v = two_over_r * dot(r, e2);
                    double re = 1.0;
                    double im = 0.0;
                    for (int q = 1; q <= max_m; ++q) {
                        const double t = re * u - im * v;
                        im = re * v + im * u;
                        re = t;
                        pow_re[static_cast<std::size_t>(q)] = re;
                        pow_im[static_cast<std::size_t>(q)] = im;
                    }
                }
                std::complex<double> sum{};
                for (std::size_t idx = 0; idx < mcount; ++idx) {
                    const Prepared& p = prep[idx];
                    const double ang =
                        p.m == 0 ? 1.0
                                 : (p.partner == 0
                                        ? pow_re[static_cast<std::size_t>(p.m)]
                                        : pow_im[static_cast<std::size_t>(p.m)]);
                    const double val =
                        interp(p.orb->xi, *p.lam_tab, xi, true) *
                        interp(p.orb->eta, *p.m_tab, eta, false) * ang;
                    sum += scale[idx] * val;
                }
                acc(i, j, k) = sum;
            }
        }
    });
    normalize(acc);
    return acc;
}

// A SAMPLED member is not a grid eigenstate (h = 0.31: the cusp's high-k
// content puts 1sigma_g ~11 mHa above the grid ground, Var ~0.7 Ha^2).
// Scene flush: ITP tau = 2, deflated against the lower synthesized members,
// lands it on the grid state (E within 1 mHa, overlap > 0.9999). CONTRACT:
// spheroidal_test AtlasFlush; --selftest-h2p grid <H_el>.
inline constexpr double kH2plusAtlasFlushDtau = 0.05;
inline constexpr int kH2plusAtlasFlushSteps = 40;

}  // namespace ses
