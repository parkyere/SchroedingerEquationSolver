module;
#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <utility>
#include <vector>
export module ses.lattice2d;
export import ses.field;
export import ses.grid;
import ses.parallel;


// 2D finite-difference propagator with Peierls link phases: the engine for a
// LOCALIZED magnetic flux (double-slit solenoid), where FFT split-operator
// fails -- (p-A)^2/2 has no FFT-diagonal factor for a flux line. Kinetic
// bonds split into 4 disjoint parity groups, each an exact 2x2 rotation;
// symmetric-Strang ordering is the only approximation, O(dt^2). Onsite
// carries +2tx+2ty (FD Laplacian diagonal, t = 1/(2h^2) per axis) so energies
// stay honest. Solenoid = string gauge: straddling x-links carry e^{-+i Phi},
// so every plaquette product is 1 except the solenoid's -- B=0 on the
// electron's domain. Boundaries OPEN (no wrap bonds); scenes add absorbers.


export namespace ses {

namespace lattice2d_detail {

// Uniform-axis cell bracket: largest i with coord(i) <= v < coord(i+1), -1 if
// none. Index arithmetic; the +-1 sweep absorbs coord()/spacing() round-off.
inline int bracket_cell(const Grid1D& ax, double v) noexcept {
    if (!std::isfinite(v) || ax.n < 2) {
        return -1;
    }
    const double t = std::floor((v - ax.coord(0)) / ax.spacing());
    const int guess =
        static_cast<int>(std::clamp(t, -1.0, static_cast<double>(ax.n)));
    for (int i = guess - 1; i <= guess + 1; ++i) {
        if (i >= 0 && i + 1 < ax.n && ax.coord(i) <= v && v < ax.coord(i + 1)) {
            return i;
        }
    }
    return -1;
}

}  // namespace lattice2d_detail

class PeierlsLattice2D {
public:
    PeierlsLattice2D(const Grid3D& g, const std::vector<double>& potential,
                     double dt)
        : g_(g), nx_(g.x.n), ny_(g.y.n), dt_(dt), v_(potential) {
        assert(g.z.n == 1);
        assert(static_cast<int>(potential.size()) == g.size());
        tx_ = 0.5 / (g.x.spacing() * g.x.spacing());
        ty_ = 0.5 / (g.y.spacing() * g.y.spacing());
        // half-dt for the palindrome; y-odd (cy2) is the full-dt center.
        cx_ = std::cos(tx_ * 0.5 * dt);
        sx_ = std::sin(tx_ * 0.5 * dt);
        cy_ = std::cos(ty_ * 0.5 * dt);
        sy_ = std::sin(ty_ * 0.5 * dt);
        cy2_ = std::cos(ty_ * dt);
        sy2_ = std::sin(ty_ * dt);
        // imaginary-time twins: cosh/sinh mixing.
        rcx_ = std::cosh(tx_ * 0.5 * dt);
        rsx_ = std::sinh(tx_ * 0.5 * dt);
        rcy_ = std::cosh(ty_ * 0.5 * dt);
        rsy_ = std::sinh(ty_ * 0.5 * dt);
        rcy2_ = std::cosh(ty_ * dt);
        rsy2_ = std::sinh(ty_ * dt);
        half_v_.resize(potential.size());
        relax_half_v_.resize(potential.size());
        for (std::size_t i = 0; i < potential.size(); ++i) {
            const double e0 = potential[i] + 2.0 * tx_ + 2.0 * ty_;
            const double th = -0.5 * e0 * dt;
            half_v_[i] = std::complex<double>{std::cos(th), std::sin(th)};
            relax_half_v_[i] = std::exp(-0.5 * e0 * dt);
        }
        link_x_.assign(static_cast<std::size_t>(nx_ * ny_), 1.0);
        link_y_.assign(static_cast<std::size_t>(nx_ * ny_), 1.0);
    }

    double dt() const noexcept { return dt_; }

    // String gauge: cut_up puts e^{-i phi} on the x-links above the solenoid,
    // cut_down e^{+i phi} below -- gauge-equivalent (tested as such).
    void set_solenoid(double phi, double xs, double ys, bool cut_up = true) {
        link_x_.assign(link_x_.size(), 1.0);
        const int is = lattice2d_detail::bracket_cell(g_.x, xs);
        const int js = lattice2d_detail::bracket_cell(g_.y, ys);
        if (is < 0 || js < 0) {
            return;  // solenoid outside the lattice
        }
        const std::complex<double> up{std::cos(phi), -std::sin(phi)};
        const std::complex<double> dn{std::cos(phi), std::sin(phi)};
        if (cut_up) {
            for (int j = js + 1; j < ny_; ++j) {
                link_x_[static_cast<std::size_t>(j * nx_ + is)] = up;
            }
        } else {
            for (int j = 0; j <= js; ++j) {
                link_x_[static_cast<std::size_t>(j * nx_ + is)] = dn;
            }
        }
    }

    // Uniform field B along z, Landau gauge A_x = +B y, A_y = 0: x-links of
    // row j carry e^{-i B hx y_j}. Anchor at y = 0, NOT ymin, or the packet
    // gets a spurious v_x = +B*ymin. Replaces any solenoid.
    void set_uniform_field(double b) {
        const double bh = b * g_.x.spacing();
        for (int j = 0; j < ny_; ++j) {
            const double th = -bh * g_.y.coord(j);
            const std::complex<double> u{std::cos(th), std::sin(th)};
            for (int i = 0; i < nx_; ++i) {
                link_x_[static_cast<std::size_t>(j * nx_ + i)] = u;
            }
        }
    }

    // Directed link U on edge (i,j)->(i+1,j) [x] resp. (i,j)->(i,j+1) [y];
    // exposed for the plaquette-topology contract.
    std::complex<double> link_x(int i, int j) const {
        return link_x_[static_cast<std::size_t>(j * nx_ + i)];
    }
    std::complex<double> link_y(int i, int j) const {
        return link_y_[static_cast<std::size_t>(j * nx_ + i)];
    }

    void step(Field3D& psi, int nsteps = 1) const;

    // Imaginary-time relaxation: same bond splitting with cosh/sinh mixing
    // plus real onsite decay, renormalized each step. Reaches the ground of
    // a dot IN a B field (Fock-Darwin), out of reach for B=0 imaginary time.
    void relax(Field3D& psi, int nsteps = 1) const;

    // <H> = hops + onsite, normalized; live readout + relax convergence check.
    double energy(const Field3D& psi) const;

private:
    void phase(std::vector<std::complex<double>>& a,
               const std::vector<std::complex<double>>& table) const;

    // One x-bond parity group, all rows (rows independent, bonds disjoint by
    // parity -> parallel-safe). mix = i*sin (real time) or sinh (imaginary).
    void sweep_x(std::vector<std::complex<double>>& a, int parity, double c,
                 std::complex<double> mix) const;

    // One y-bond parity group (bond-rows disjoint by parity -> parallel-safe).
    void sweep_y(std::vector<std::complex<double>>& a, int parity, double c,
                 std::complex<double> mix) const;

    // The Strang palindrome shared by step (cos/i*sin) and relax (cosh/sinh):
    // ONE owner of the sweep order.
    void palindrome(std::vector<std::complex<double>>& a,
                    const std::vector<std::complex<double>>& half, double cx,
                    std::complex<double> mx, double cy,
                    std::complex<double> my, double cy2,
                    std::complex<double> my2) const;

    Grid3D g_;  // by value: a caller's temporary grid must not dangle
    int nx_;
    int ny_;
    double dt_;
    double tx_ = 0.0;
    double ty_ = 0.0;
    double cx_, sx_;    // x bonds, dt/2
    double cy_, sy_;    // y-even bonds, dt/2
    double cy2_, sy2_;  // y-odd bonds, full dt (palindrome center)
    double rcx_, rsx_;  // imaginary-time twins (cosh/sinh)
    double rcy_, rsy_;
    double rcy2_, rsy2_;
    std::vector<double> v_;
    std::vector<std::complex<double>> half_v_;
    std::vector<std::complex<double>> relax_half_v_;
    std::vector<std::complex<double>> link_x_;
    std::vector<std::complex<double>> link_y_;
};

void PeierlsLattice2D::phase(
    std::vector<std::complex<double>>& a,
    const std::vector<std::complex<double>>& table) const {
    parallel_for(static_cast<int>(a.size()), [&](int i) {
        a[static_cast<std::size_t>(i)] *= table[static_cast<std::size_t>(i)];
    });
}

void PeierlsLattice2D::sweep_x(std::vector<std::complex<double>>& a,
                               int parity, double c,
                               std::complex<double> mix) const {
    parallel_for(ny_, [&](int j) {
        const std::size_t row = static_cast<std::size_t>(j * nx_);
        for (int i = parity; i + 1 < nx_; i += 2) {
            const std::complex<double> u =
                link_x_[row + static_cast<std::size_t>(i)];
            const std::complex<double> pa =
                a[row + static_cast<std::size_t>(i)];
            const std::complex<double> pb =
                a[row + static_cast<std::size_t>(i + 1)];
            a[row + static_cast<std::size_t>(i)] = c * pa + mix * u * pb;
            a[row + static_cast<std::size_t>(i + 1)] =
                mix * std::conj(u) * pa + c * pb;
        }
    });
}

void PeierlsLattice2D::sweep_y(std::vector<std::complex<double>>& a,
                               int parity, double c,
                               std::complex<double> mix) const {
    const int rows = (ny_ - 1 - parity + 1) / 2;  // j = parity, +2, ...
    parallel_for(rows, [&](int r) {
        const int j = parity + 2 * r;
        if (j + 1 >= ny_) {
            return;
        }
        const std::size_t lo = static_cast<std::size_t>(j * nx_);
        const std::size_t hi = static_cast<std::size_t>((j + 1) * nx_);
        for (int i = 0; i < nx_; ++i) {
            const std::complex<double> u =
                link_y_[lo + static_cast<std::size_t>(i)];
            const std::complex<double> pa =
                a[lo + static_cast<std::size_t>(i)];
            const std::complex<double> pb =
                a[hi + static_cast<std::size_t>(i)];
            a[lo + static_cast<std::size_t>(i)] = c * pa + mix * u * pb;
            a[hi + static_cast<std::size_t>(i)] =
                mix * std::conj(u) * pa + c * pb;
        }
    });
}

void PeierlsLattice2D::palindrome(std::vector<std::complex<double>>& a,
                                  const std::vector<std::complex<double>>& half,
                                  double cx, std::complex<double> mx,
                                  double cy, std::complex<double> my,
                                  double cy2, std::complex<double> my2) const {
    phase(a, half);
    sweep_x(a, 0, cx, mx);
    sweep_x(a, 1, cx, mx);
    sweep_y(a, 0, cy, my);
    sweep_y(a, 1, cy2, my2);
    sweep_y(a, 0, cy, my);
    sweep_x(a, 1, cx, mx);
    sweep_x(a, 0, cx, mx);
    phase(a, half);
}

void PeierlsLattice2D::step(Field3D& psi, int nsteps) const {
    assert(psi.data().size() == half_v_.size());
    std::vector<std::complex<double>>& a = psi.data();
    for (int s = 0; s < nsteps; ++s) {
        palindrome(a, half_v_, cx_, {0.0, sx_}, cy_, {0.0, sy_}, cy2_,
                   {0.0, sy2_});
    }
}

void PeierlsLattice2D::relax(Field3D& psi, int nsteps) const {
    assert(psi.data().size() == half_v_.size());
    std::vector<std::complex<double>>& a = psi.data();
    for (int s = 0; s < nsteps; ++s) {
        palindrome(a, relax_half_v_, rcx_, {rsx_, 0.0}, rcy_, {rsy_, 0.0},
                   rcy2_, {rsy2_, 0.0});
        normalize(psi);
    }
}

double PeierlsLattice2D::energy(const Field3D& psi) const {
    double e = 0.0;
    double den = 0.0;
    for (int j = 0; j < ny_; ++j) {
        for (int i = 0; i < nx_; ++i) {
            const std::complex<double> z = psi(i, j, 0);
            const double w = std::norm(z);
            den += w;
            e += (v_[static_cast<std::size_t>(g_.flat(i, j, 0))] +
                  2.0 * tx_ + 2.0 * ty_) *
                 w;
            if (i + 1 < nx_) {
                e += -tx_ * 2.0 *
                     (std::conj(z) * link_x(i, j) * psi(i + 1, j, 0)).real();
            }
            if (j + 1 < ny_) {
                e += -ty_ * 2.0 *
                     (std::conj(z) * link_y(i, j) * psi(i, j + 1, 0)).real();
            }
        }
    }
    return den > 0.0 ? e / den : 0.0;
}

namespace lattice2d_detail {

// Shared periodic central-difference harness for the 2D ladder operators:
// core(x, y, psi_ij, ddx, ddy) supplies the physics.
template <class Core>
inline Field3D stencil2d(const Field3D& psi, Core&& core) {
    const Grid3D& g = psi.grid();
    const double inv2hx = 1.0 / (2.0 * g.x.spacing());
    const double inv2hy = 1.0 / (2.0 * g.y.spacing());
    Field3D out{g};
    parallel_for(g.y.n, [&](int j) {
        const int ny = g.y.n;
        const int nx = g.x.n;
        const double y = g.y.coord(j);
        const int jp = (j + 1) % ny;
        const int jm = (j - 1 + ny) % ny;
        for (int i = 0; i < nx; ++i) {
            const int ip = (i + 1) % nx;
            const int im = (i - 1 + nx) % nx;
            const std::complex<double> ddx =
                (psi(ip, j, 0) - psi(im, j, 0)) * inv2hx;
            const std::complex<double> ddy =
                (psi(i, jp, 0) - psi(i, jm, 0)) * inv2hy;
            out(i, j, 0) = core(g.x.coord(i), y, psi(i, j, 0), ddx, ddy);
        }
    });
    return out;
}

}  // namespace lattice2d_detail

// Landau-level ladder in the SAME gauge as set_uniform_field. pi = -i grad
// - A, central differences with periodic wrap; the gauge is not wrap-
// consistent, so states must stay off the boundary (magnetic length
// 1/sqrt(B) << box, as the scene guarantees). UNNORMALIZED; callers renormalize.
// CONTRACT: tests/lattice2d_test.cpp LandauLadderClimbsOneCyclotronQuantum.
inline Field3D landau_ladder(const Field3D& psi, double b, Rung rung) {
    if (!(b > 0.0)) {
        return Field3D{psi.grid()};
    }
    const bool up = rung == Rung::Raise;
    const double s = 1.0 / std::sqrt(2.0 * b);
    const std::complex<double> kI{0.0, 1.0};
    return lattice2d_detail::stencil2d(
        psi, [&](double, double y, const std::complex<double>& p,
                 const std::complex<double>& ddx,
                 const std::complex<double>& ddy) {
            // A_x = +B y, sign pinned by the contract (guiding-center pair,
            // <H> unchanged).
            const std::complex<double> pix = -kI * ddx - b * y * p;
            const std::complex<double> piy = -kI * ddy;
            return s * (up ? (pix + kI * piy) : (pix - kI * piy));
        });
}

enum class Chirality { Right, Left };  // Rung lives in ses.field (re-exported)

// 2D isotropic-HO circular ladder at B=0: a_R = (a_x - i a_y)/sqrt(2)
// (dagger adds omega to <H>, +1 to <L_z>). UNNORMALIZED; callers renormalize.
// CONTRACT: tests/ho2d_test.cpp.
inline Field3D ho2d_ladder(const Field3D& psi, double omega, Rung rung,
                           Chirality chi = Chirality::Right) {
    if (!(omega > 0.0)) {
        return Field3D{psi.grid()};
    }
    const double cx = std::sqrt(omega / 2.0);
    const double cd = 1.0 / std::sqrt(2.0 * omega);
    const double s = 1.0 / std::sqrt(2.0);
    const std::complex<double> kI{0.0, 1.0};
    // a_R = (a_x - i a_y)/sqrt(2); LEFT chirality (+i a_y) flips q,
    // dagger flips the derivative sign.
    const std::complex<double> qI = chi == Chirality::Left ? -kI : kI;
    const bool up = rung == Rung::Raise;
    return lattice2d_detail::stencil2d(
        psi, [&](double x, double y, const std::complex<double>& p,
                 const std::complex<double>& ddx,
                 const std::complex<double>& ddy) {
            return up ? s * (cx * (x + qI * y) * p - cd * (ddx + qI * ddy))
                      : s * (cx * (x - qI * y) * p + cd * (ddx - qI * ddy));
        });
}

// Fock-Darwin spectrum of a lattice-gauge state: rotate to the symmetric gauge,
// project onto the circular states |nr, nl> at Omega and enumerate the rungs
// (capped at 512 per ladder) with energy E <= e_max. Returns (E, probability)
// per LEVEL, ascending: a degenerate shell is one line.
// Basis in closed form (Laguerre recurrence at fixed m = nr - nl, stable in
// k = min(nr, nl)): repeated ho2d_ladder steps amplify round-off until the
// rungs above ~20 of a weak trap are noise.
// CONTRACT: tests/ho_spectrum_test.cpp, tests/ho2d_test.cpp.
inline std::vector<std::pair<double, double>> fock_darwin_spectrum(
    const Field3D& psi, double omega0, double b, double e_max) {
    if (!std::isfinite(omega0) || !std::isfinite(b) || !(e_max >= 0.0)) {
        return {};
    }
    const Grid3D& g = psi.grid();
    const double om = std::sqrt(omega0 * omega0 + 0.25 * b * b);
    // H = H_HO(Omega) + (B/2) L_z; a Right quantum carries L_z = +1.
    const double w_r = om + 0.5 * b;
    const double w_l = om - 0.5 * b;
    if (!(w_r > 0.0) || !(w_l > 0.0)) {
        return {};
    }
    constexpr int kMaxFockDarwinRungs = 512;
    const auto energy = [&](int nr, int nl) { return om + nr * w_r + nl * w_l; };
    const int nx = g.x.n;
    const int ny = g.y.n;
    const double f0 = std::sqrt(om / (std::numbers::pi * g.z.spacing()));
    std::vector<std::pair<double, double>> lines;
    // conj(|k = 0, m>) * psi, psi in the symmetric gauge (chi = -B x y / 2).
    std::vector<std::complex<double>> lead(static_cast<std::size_t>(nx * ny));
    for (const Chirality chi : {Chirality::Right, Chirality::Left}) {
        const bool right = chi == Chirality::Right;
        for (int m = 0; m < kMaxFockDarwinRungs; ++m) {  // |L_z|
            const auto level = [&](int k) {
                return right ? energy(k + m, k) : energy(k, k + m);
            };
            int nk = 0;
            while (nk + m < kMaxFockDarwinRungs && level(nk) <= e_max) {
                ++nk;
            }
            if (nk == 0) {
                break;
            }
            // L_k^m three-term recurrence, normalized.
            std::vector<double> root(static_cast<std::size_t>(nk + 1));
            for (int k = 0; k <= nk; ++k) {
                root[static_cast<std::size_t>(k)] =
                    std::sqrt(static_cast<double>(k) * (k + m));
            }
            std::vector<std::complex<double>> row(
                static_cast<std::size_t>(ny * nk));
            parallel_for(ny, [&](int j) {
                const double y = g.y.coord(j);
                std::complex<double>* const sum =
                    row.data() + static_cast<std::size_t>(j * nk);
                for (int i = 0; i < nx; ++i) {
                    const double x = g.x.coord(i);
                    const double rho2 = om * (x * x + y * y);
                    std::complex<double>& c =
                        lead[static_cast<std::size_t>(j * nx + i)];
                    c = m == 0 ? std::polar(f0 * std::exp(-0.5 * rho2),
                                            -0.5 * b * x * y) *
                                     psi(i, j, 0)
                               : c * (std::sqrt(om / m) *
                                      std::complex<double>{x, right ? -y : y});
                    if (c == std::complex<double>{}) {
                        continue;  // underflow: cur may overflow there
                    }
                    double prev = 0.0;
                    double cur = 1.0;
                    for (int k = 0; k < nk; ++k) {
                        sum[k] += cur * c;
                        const double next =
                            ((2 * k + 1 + m - rho2) * cur -
                             root[static_cast<std::size_t>(k)] * prev) /
                            root[static_cast<std::size_t>(k + 1)];
                        prev = cur;
                        cur = next;
                    }
                }
            });
            if (m == 0 && !right) {
                continue;  // nr = nl belongs to the Right pass
            }
            for (int k = 0; k < nk; ++k) {
                std::complex<double> overlap{};
                for (int j = 0; j < ny; ++j) {
                    overlap += row[static_cast<std::size_t>(j * nk + k)];
                }
                lines.emplace_back(level(k),
                                   std::norm(overlap * g.cell_volume()));
            }
        }
    }
    std::sort(lines.begin(), lines.end());
    constexpr double kDegenerate = 1e-12;  // relative: round-off of nr w_r + nl w_l
    std::vector<std::pair<double, double>> levels;
    for (const auto& [e, w] : lines) {
        if (!levels.empty() && e - levels.back().first <= kDegenerate * e) {
            levels.back().second += w;
        } else {
            levels.emplace_back(e, w);
        }
    }
    return levels;
}

}  // namespace ses

