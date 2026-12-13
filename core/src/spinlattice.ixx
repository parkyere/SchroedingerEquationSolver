module;
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>
export module ses.spinlattice;
export import ses.spin;


// MEAN-FIELD Heisenberg lattice: B_eff = B_ext - 2 J sum_nn <sigma_j>
// (J>0 ferro, J<0 Neel), H = +1/2 B.sigma; exact SU(2) step + Gilbert alpha.
// CONTRACT: tests/spinlattice_test.cpp (ferro, Neel, energy conservation, Larmor).


export namespace ses {

struct SpinLattice {
    int nx = 0;
    int ny = 0;
    std::vector<Spinor> s;
};

// n = Bloch-vector cache, refreshed per site. No sweep-order bias: a parity
// sweep reads only the other sublattice, so the stencil must stay nn-only.
inline void spinlattice_step(SpinLattice& l, double bx, double by,
                             double bz, double j, double alpha,
                             double dt) {
    const std::size_t count = l.s.size();
    std::vector<Vec3d> n(count);
    for (std::size_t i = 0; i < count; ++i) {
        n[i] = bloch_vector(l.s[i]);
    }
    // Strang-symmetrized checkerboard (bipartite): 2nd order, cancels leapfrog skew.
    auto sweep = [&](int parity, double h) {
        for (int yy = 0; yy < l.ny; ++yy) {
            for (int xx = 0; xx < l.nx; ++xx) {
                if (((xx + yy) & 1) != parity) {
                    continue;
                }
                const std::size_t i =
                    static_cast<std::size_t>(yy * l.nx + xx);
                double ex = bx;
                double ey = by;
                double ez = bz;
                const int dx[4] = {1, -1, 0, 0};
                const int dy[4] = {0, 0, 1, -1};
                for (int d = 0; d < 4; ++d) {
                    const int qx = xx + dx[d];
                    const int qy = yy + dy[d];
                    if (qx < 0 || qx >= l.nx || qy < 0 || qy >= l.ny) {
                        continue;
                    }
                    const std::size_t q =
                        static_cast<std::size_t>(qy * l.nx + qx);
                    ex -= 2.0 * j * n[q].x;
                    ey -= 2.0 * j * n[q].y;
                    ez -= 2.0 * j * n[q].z;
                }
                // The FULL effective field: exp(-i h B.sigma/2) precesses n on
                // its Larmor cone about B_eff, which keeps n.B_eff (and so the
                // mean-field energy) exact. Projecting B_eff perpendicular to n
                // first would rotate n along a great circle instead, shrinking
                // the cone every step -- a first-order energy drift.
                spin_step(l.s[i], ex, ey, ez, h);
                Vec3d p = bloch_vector(l.s[i]);
                if (alpha > 0.0) {
                    // Gilbert drift off the post-rotation vector: n(n.B) - B = -B_perp.
                    const double pb = p.x * ex + p.y * ey + p.z * ez;
                    p.x += alpha * h * (p.x * pb - ex);
                    p.y += alpha * h * (p.y * pb - ey);
                    p.z += alpha * h * (p.z * pb - ez);
                    const double nn =
                        std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
                    if (nn > 1e-12) {
                        p.x /= nn;
                        p.y /= nn;
                        p.z /= nn;
                        l.s[i] = spinor_from_bloch(p.x, p.y, p.z);
                    }
                }
                n[i] = p;
            }
        }
    };
    sweep(0, 0.5 * dt);
    sweep(1, dt);
    sweep(0, 0.5 * dt);
}

inline Vec3d lattice_magnetization(const SpinLattice& l) {
    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    for (const Spinor& s : l.s) {
        const Vec3d p = bloch_vector(s);
        sx += p.x;
        sy += p.y;
        sz += p.z;
    }
    const double inv = l.s.empty() ? 0.0 : 1.0 / l.s.size();
    return Vec3d{sx * inv, sy * inv, sz * inv};
}

inline double lattice_staggered(const SpinLattice& l) {
    double sx = 0.0;
    double sy = 0.0;
    double sz = 0.0;
    for (int yy = 0; yy < l.ny; ++yy) {
        for (int xx = 0; xx < l.nx; ++xx) {
            const std::size_t i =
                static_cast<std::size_t>(yy * l.nx + xx);
            const double sgn = ((xx + yy) & 1) != 0 ? -1.0 : 1.0;
            const Vec3d p = bloch_vector(l.s[i]);
            sx += sgn * p.x;
            sy += sgn * p.y;
            sz += sgn * p.z;
        }
    }
    const double inv = l.s.empty() ? 0.0 : 1.0 / l.s.size();
    return std::sqrt(sx * sx + sy * sy + sz * sz) * inv;
}

// Mean-field energy E = -J sum_bonds n_i.n_j + 1/2 B . sum_i n_i.
inline double lattice_energy(const SpinLattice& l, double bx, double by,
                             double bz, double j) {
    std::vector<Vec3d> n(l.s.size());
    for (std::size_t i = 0; i < l.s.size(); ++i) {
        n[i] = bloch_vector(l.s[i]);
    }
    double e = 0.0;
    for (int yy = 0; yy < l.ny; ++yy) {
        for (int xx = 0; xx < l.nx; ++xx) {
            const std::size_t i =
                static_cast<std::size_t>(yy * l.nx + xx);
            e += 0.5 * (bx * n[i].x + by * n[i].y + bz * n[i].z);
            if (xx + 1 < l.nx) {
                const std::size_t q = i + 1;
                e -= j * (n[i].x * n[q].x + n[i].y * n[q].y +
                          n[i].z * n[q].z);
            }
            if (yy + 1 < l.ny) {
                const std::size_t q =
                    i + static_cast<std::size_t>(l.nx);
                e -= j * (n[i].x * n[q].x + n[i].y * n[q].y +
                          n[i].z * n[q].z);
            }
        }
    }
    return e;
}

}  // namespace ses
