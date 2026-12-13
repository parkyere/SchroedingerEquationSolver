module;
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>
export module ses.spheroidal;
export import ses.grid;
export import ses.field;
export import ses.vec;
import ses.parallel;
import ses.radial;


// Exact prolate-spheroidal separation of the H2+ electronic Schrodinger
// equation (atomic units, Z=1 each, foci at the nuclei, internuclear R).
// psi = Lambda(xi) M(eta) e^{i m phi}, xi in [1,inf), eta in [-1,1].
// p^2 = -E_elec R^2/2 (E_elec electronic, no nuclear 1/R).
// Separated ODEs (Madsen-Peek; signs verified vs Scott arXiv:physics/0607081,
// Turbiner arXiv:1401.8009):
//   angular: d/deta[(1-eta^2)M'] + [ -A + p^2 eta^2 - m^2/(1-eta^2) ] M = 0
//   radial : d/dxi [(xi^2-1)L'] + [  A + 2R xi - p^2 xi^2 - m^2/(xi^2-1) ] L = 0
// Differenced for the smooth part, L = w^(m/2) f, w = xi^2-1 or 1-eta^2 (the
// centrifugal pole costs O(h) at m = 1):
//   (w^(m+1) g')' + w^m [ -A + p^2 eta^2 - m(m+1) ] g = 0
//   (w^(m+1) f')' + w^m [  A + 2R xi - p^2 xi^2 + m(m+1) ] f = 0
// Symmetrized by w^(m/2): the eigenvectors are M and L themselves.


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

// Node i of n, END-INCLUSIVE, over [lo, hi]: where the baked atlas samples its
// profiles (eta over [-1, 1], xi over [1, the live grid's edge]).
constexpr double baked_node(double lo, double hi, int i, int n) noexcept {
    return lo + i * ((hi - lo) / (n - 1));
}

// A profile sampled on uniform xs, read linearly: the first value below the
// range; above it 0 (high_zero: xi decays) or the last value (eta is compact).
class UniformProfile {
public:
    UniformProfile(const std::vector<double>& xs, std::vector<double> ys,
                   bool high_zero)
        : y_(std::move(ys)) {
        assert(xs.size() >= 2 && xs.size() == y_.size());
        lo_ = xs.front();
        hi_ = xs.back();
        dx_ = xs[1] - xs[0];
        above_ = high_zero ? 0.0 : y_.back();
    }

    double at(double x) const noexcept {
        if (x <= lo_) {
            return y_.front();
        }
        if (x >= hi_) {
            return above_;
        }
        const double t = (x - lo_) / dx_;
        const int i = std::min(static_cast<int>(t), static_cast<int>(y_.size()) - 2);
        const double frac = t - i;
        return y_[static_cast<std::size_t>(i)] * (1.0 - frac) +
               y_[static_cast<std::size_t>(i + 1)] * frac;
    }

private:
    double lo_ = 0.0;
    double hi_ = 0.0;
    double dx_ = 1.0;
    double above_ = 0.0;
    std::vector<double> y_;
};

namespace spheroidal_detail {

constexpr int kNeta = 400;
constexpr int kNxi = 1200;       // covers the wide box + high MOs
constexpr double kXiReach = 40.0;  // radial reach (bohr)

// k-th eigenvalue from the top (k=0 largest). Own bisection: the stop rule scales
// with |hi|, ses::bisect_kth_eigenvalue's with |lo| (other last bits in the atlas).
inline double eig_from_top(const std::vector<double>& d,
                           const std::vector<double>& b, int k) {
    auto [lo, hi] = gershgorin_bracket(d, b);
    const int target = static_cast<int>(d.size()) - 1 - k;  // k from the bottom
    for (int it = 0; it < 200 && (hi - lo) > 1e-12 * (1.0 + std::abs(hi));
         ++it) {
        const double mid = 0.5 * (lo + hi);
        if (sturm_count_below(d, b, mid) <= target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// x <- l2-normalized project((T - e)^-1 x), `iterations` times.
template <class Project>
inline void inverse_iterate(const std::vector<double>& d,
                            const std::vector<double>& b, double e,
                            int iterations, std::vector<double>& x,
                            Project&& project) {
    const double sigma = e + 1e-8 * (1.0 + std::abs(e));
    for (int iter = 0; iter < iterations; ++iter) {
        radial_detail::shifted_thomas_solve(d, b, sigma, x);
        project(x);
        double s = 0.0;
        for (double v : x) {
            s += v * v;
        }
        const double inv = s > 0.0 ? 1.0 / std::sqrt(s) : 0.0;
        for (double& v : x) {
            v *= inv;
        }
    }
}

inline std::vector<double> eigvec(const std::vector<double>& d,
                                  const std::vector<double>& b, double e) {
    std::vector<double> x(d.size(), 1.0);
    inverse_iterate(d, b, e, 3, x, [](std::vector<double>&) {});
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
    x = radial_detail::parity_seed(n, p);
    inverse_iterate(d, b, e, 4, x, [p](std::vector<double>& u) {
        radial_detail::enforce_parity(u, p);
    });
    return x;
}

constexpr double int_pow(double x, int n) noexcept {
    double r = 1.0;
    for (int i = 0; i < n; ++i) {
        r *= x;
    }
    return r;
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
    const auto weight = [&](int i) {
        return int_pow(1.0 - eta[i] * eta[i], m);
    };
    for (int i = 0; i < kNeta; ++i) {
        const double etl = -1.0 + i * deta;
        const double eth = -1.0 + (i + 1) * deta;
        const double cl = int_pow(1.0 - etl * etl, m + 1) * inv2;
        const double ch = int_pow(1.0 - eth * eth, m + 1) * inv2;
        const double e2 = eta[i] * eta[i];
        d[i] = -(cl + ch) / weight(i) + p2 * e2 - m * (m + 1);
        if (i + 1 < kNeta) {
            b[i] = ch / std::sqrt(weight(i) * weight(i + 1));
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
    const auto weight = [&](int i) { return int_pow(xi[i] * xi[i] - 1.0, m); };
    for (int i = 0; i < kNxi; ++i) {
        const double xl = 1.0 + i * dxi;
        const double xh = 1.0 + (i + 1) * dxi;
        const double cl = int_pow(xl * xl - 1.0, m + 1) * inv2;
        // top face = Dirichlet
        const double ch = int_pow(xh * xh - 1.0, m + 1) * inv2;
        const double x = xi[i];
        ld[i] = -(cl + ch) / weight(i) + A + 2.0 * R * x + m * (m + 1);
        if (i + 1 < kNxi) {
            lb[i] = ch / std::sqrt(weight(i) * weight(i + 1));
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
// baked tables are end-inclusive) is rebuilt by the cubic through its four
// neighbours -- whatever the table holds there is not used (xi nodes are 0.17
// apart: a line read 1pi_u 6 % low at xi = 1).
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
        if (!(weight(xs[0]) > kOnTheEnd)) {
            s[0] = 4.0 * s[1] - 6.0 * s[2] + 4.0 * s[3] - s[4];
        }
        if (!(weight(xs[n - 1]) > kOnTheEnd)) {
            s[n - 1] = 4.0 * s[n - 2] - 6.0 * s[n - 3] + 4.0 * s[n - 4] -
                       s[n - 5];
        }
    }
    return s;
}

// One orbital's lookup tables. m > 0: the orbital is rho^m e^{i m phi} times a
// smooth function, (xi^2 - 1)(1 - eta^2) = (2 rho / R)^2, and the profiles
// themselves cannot be interpolated across their axis ends (a square root for
// m = 1): the tables carry the smooth parts and the factor comes back per cell
// as Re / Im of ((2/R)(u + i v))^m -- exactly zero ON the axis, no atan2.
struct CellTables {
    double R;
    int m;
    bool sine;  // partner 1 (m = 0 ignores it)
    UniformProfile lambda;
    UniformProfile M;

    CellTables(const H2plusOrbital& o, int partner)
        : R(o.R),
          m(o.m),
          sine(o.m > 0 && partner != 0),
          lambda(o.xi, m > 0 ? smooth_part(o.xi, o.lambda, m, true) : o.lambda, true),
          M(o.eta, m > 0 ? smooth_part(o.eta, o.M, m, false) : o.M, false) {}

    // axial[q] = ((2/R)(u + i v))^q
    double at(double xi, double eta,
              std::span<const std::complex<double>> axial) const noexcept {
        const std::complex<double>& a = axial[static_cast<std::size_t>(m)];
        return lambda.at(xi) * M.at(eta) * (sine ? a.imag() : a.real());
    }
};

// visit(i, j, k, values): every orbital's unnormalized real value in the cell.
// All share one R; z-slabs run on the pool.
template <class Visit>
inline void scan_cells(const Grid3D& g, std::span<const CellTables> tables,
                       Vec3d n, Vec3d e1, Visit&& visit) {
    const double R = tables.front().R;
    const double half = 0.5 * R;
    const Vec3d e2 = cross(n, e1);
    const Vec3d na = (-half) * n;  // nucleus A
    const Vec3d nb = half * n;     // nucleus B
    const double two_over_r = 2.0 / R;
    int max_m = 0;
    for (const CellTables& t : tables) {
        max_m = std::max(max_m, t.m);
    }
    parallel_for(g.z.n, [&](int k) {
        std::vector<double> values(tables.size());
        std::vector<std::complex<double>> axial(static_cast<std::size_t>(max_m) + 1,
                                                {1.0, 0.0});
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const Vec3d r{g.x.coord(i), g.y.coord(j), g.z.coord(k)};
                const double rA = length(r - na);
                const double rB = length(r - nb);
                const double xi = std::max(1.0, (rA + rB) / R);
                const double eta = std::clamp((rA - rB) / R, -1.0, 1.0);
                const double u = two_over_r * dot(r, e1);
                const double v = two_over_r * dot(r, e2);
                for (std::size_t q = 1; q < axial.size(); ++q) {
                    const double re = axial[q - 1].real();
                    const double im = axial[q - 1].imag();
                    axial[q] = {re * u - im * v, re * v + im * u};
                }
                for (std::size_t t = 0; t < tables.size(); ++t) {
                    values[t] = tables[t].at(xi, eta, axial);
                }
                visit(i, j, k, std::span<const double>{values});
            }
        }
    });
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
    // decreasing: binary search of the grid p2_at(k), O(log N) Sturm solves.
    constexpr double kP2Step = 0.05;
    constexpr double kP2Floor = 1e-4;
    const auto p2_at = [](int k) { return k == 0 ? kP2Floor : kP2Step * k; };
    double lo = kP2Floor;
    double glo = g(lo);
    double hi = lo;
    const double p2_ceiling = R * R + 8.0;  // bound branch crosses below this
    const int n_grid = static_cast<int>(std::floor(p2_ceiling / kP2Step));
    bool bracketed = false;
    if (n_grid >= 1) {
        if (glo == 0.0) {
            hi = p2_at(1);
            bracketed = true;
        } else {
            const double g_sign = glo > 0.0 ? 1.0 : -1.0;
            const double g_top = g(p2_at(n_grid));
            if (g_sign * g_top <= 0.0) {
                int k_lo = 0;
                int k_hi = n_grid;
                double g_klo = glo;
                while (k_hi - k_lo > 1) {
                    const int k_mid = k_lo + (k_hi - k_lo) / 2;
                    const double gm = g(p2_at(k_mid));
                    if (g_sign * gm <= 0.0) {
                        k_hi = k_mid;
                    } else {
                        k_lo = k_mid;
                        g_klo = gm;
                    }
                }
                lo = p2_at(k_lo);
                glo = g_klo;
                hi = p2_at(k_hi);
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

    // Sign: the first peak is positive (odd M peaks equally at +-eta, so the
    // tie needs a margin above round-off).
    auto fix_sign = [](std::vector<double>& f) {
        constexpr double kTie = 1e-6;
        double mx = 0.0;
        for (double v : f) {
            mx = std::max(mx, std::abs(v));
        }
        const auto peak = std::find_if(f.begin(), f.end(), [&](double v) {
            return std::abs(v) >= (1.0 - kTie) * mx;
        });
        if (peak != f.end() && *peak < 0.0) {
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
    const spheroidal_detail::CellTables tables{o, partner};
    spheroidal_detail::scan_cells(
        g, {&tables, 1}, n, e1,
        [&](int i, int j, int k, std::span<const double> value) {
            f(i, j, k) = value[0];
        });
    normalize(f);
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
// Field3D when all terms share R (one 268 MB Field3D per atlas member at 256^3
// otherwise).
inline Field3D synthesize_h2plus_superposition(const Grid3D& g,
                                               std::span<const H2plusTerm> terms,
                                               Vec3d n, Vec3d e1) {
    Field3D acc{g};
    if (terms.empty()) {
        return acc;
    }
    const H2plusOrbital* const first = terms.front().orb;
    const bool shared_r =
        first != nullptr &&
        std::all_of(terms.begin(), terms.end(), [&](const H2plusTerm& t) {
            return t.orb != nullptr && t.orb->R == first->R;
        });
    if (!shared_r) {
        for (const H2plusTerm& s : terms) {
            if (s.orb == nullptr) {
                continue;
            }
            const Field3D o = synthesize_h2plus(g, *s.orb, s.partner, n, e1);
            for (int c = 0; c < acc.size(); ++c) {
                acc.data()[static_cast<std::size_t>(c)] +=
                    s.weight * o.data()[static_cast<std::size_t>(c)];
            }
        }
        normalize(acc);
        return acc;
    }

    std::vector<spheroidal_detail::CellTables> tables;
    tables.reserve(terms.size());
    for (const H2plusTerm& t : terms) {
        tables.emplace_back(*t.orb, t.partner);
    }
    const std::size_t count = tables.size();
    std::vector<double> slab_norm2(static_cast<std::size_t>(g.z.n) * count, 0.0);
    spheroidal_detail::scan_cells(
        g, tables, n, e1, [&](int, int, int k, std::span<const double> value) {
            double* row = slab_norm2.data() + static_cast<std::size_t>(k) * count;
            for (std::size_t t = 0; t < count; ++t) {
                row[t] += value[t] * value[t];
            }
        });

    const double dv = g.cell_volume();
    std::vector<std::complex<double>> scale(count);
    for (std::size_t t = 0; t < count; ++t) {
        double sum = 0.0;
        for (int k = 0; k < g.z.n; ++k) {
            sum += slab_norm2[static_cast<std::size_t>(k) * count + t];
        }
        const double nrm = sum * dv;
        scale[t] = nrm > 0.0 ? terms[t].weight * (1.0 / std::sqrt(nrm))
                             : std::complex<double>{};
    }

    spheroidal_detail::scan_cells(
        g, tables, n, e1,
        [&](int i, int j, int k, std::span<const double> value) {
            std::complex<double> sum{};
            for (std::size_t t = 0; t < count; ++t) {
                sum += scale[t] * value[t];
            }
            acc(i, j, k) = sum;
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
