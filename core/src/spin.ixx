module;
#include <numbers>
#include <cmath>
#include <complex>
export module ses.spin;
export import ses.vec;


// Pinned single-electron spin: 2-spinor under H = (1/2) B . sigma
// (atomic units, gamma folded, Larmor omega = |B|); exact SU(2) step, no Trotter.
// Static E on a pinned spin = global phase only (no electric dipole).
// CONTRACT: tests/spin_test.cpp (Larmor rate, Rabi flip, collapse, echo).


export namespace ses {

struct Spinor {
    std::complex<double> up{1.0, 0.0};
    std::complex<double> dn{0.0, 0.0};
};

// exp(-i angle/2 n.sigma) = cos - i sin n.sigma about UNIT axis n. Single source
// for spin_rotate, the exact 4x4 lattice, the GPU kernel UBO and vkcheck.
struct SiteGate {
    std::complex<double> a00, a01, a10, a11;
};
inline SiteGate site_gate_matrix(double nx, double ny, double nz,
                                 double angle) {
    const double c = std::cos(0.5 * angle);
    const double sn = std::sin(0.5 * angle);
    const std::complex<double> i{0.0, 1.0};
    return SiteGate{c - i * sn * nz, -i * sn * (nx - i * ny),
                    -i * sn * (nx + i * ny), c + i * sn * nz};
}

inline void spin_rotate(Spinor& s, double nx, double ny, double nz,
                        double angle) {
    const SiteGate g = site_gate_matrix(nx, ny, nz, angle);
    s = Spinor{g.a00 * s.up + g.a01 * s.dn, g.a10 * s.up + g.a11 * s.dn};
}

inline void spin_step(Spinor& s, double bx, double by, double bz,
                      double dt) {
    const double b = std::sqrt(bx * bx + by * by + bz * bz);
    if (b <= 0.0) {
        return;
    }
    spin_rotate(s, bx / b, by / b, bz / b, b * dt);
}

inline Vec3d bloch_vector(const Spinor& s) {
    const std::complex<double> cr = std::conj(s.up) * s.dn;
    return Vec3d{2.0 * cr.real(), 2.0 * cr.imag(),
                 std::norm(s.up) - std::norm(s.dn)};
}

// |+n>, n unit: cos(theta/2) |up> + e^{i phi} sin(theta/2) |dn> by half-angle
// algebra (an angle quantizes pi - theta near -z). phi = -pi/2 at -z itself.
inline Spinor spinor_from_bloch(double x, double y, double z) {
    const std::complex<double> xy{x, y};
    const double major = std::sqrt(0.5 * (1.0 + std::abs(z)));
    if (z >= 0.0) {
        return Spinor{major, xy / (2.0 * major)};
    }
    const double axn = std::hypot(x, y);
    if (axn <= 1e-12) {
        return Spinor{0.0, {0.0, -1.0}};
    }
    return Spinor{axn / (2.0 * major), xy * (major / axn)};
}

// exp(-i angle/2 axis.sigma) carries +z onto unit n: axis = z x n (x at the
// poles). atan2, not acos: acos drops tilts below ~1e-8.
struct AxisAngle {
    Vec3d axis;
    double angle;
};
inline AxisAngle z_to_axis(const Vec3d& n) {
    const double axn = std::hypot(n.x, n.y);
    const Vec3d axis = axn > 1e-12 ? Vec3d{-n.y / axn, n.x / axn, 0.0}
                                   : Vec3d{1.0, 0.0, 0.0};
    return {axis, std::atan2(axn, n.z)};
}

// Born measurement along UNIT axis n: return +1 (|+n>) if u<p_plus else -1;
// collapsed state = |up> rotated onto the outcome axis.
inline int spin_measure(Spinor& s, double nx, double ny, double nz,
                        double u) {
    const Vec3d p = bloch_vector(s);
    const double p_plus = 0.5 * (1.0 + p.x * nx + p.y * ny + p.z * nz);
    const int outcome = u < p_plus ? +1 : -1;
    s = spinor_from_bloch(outcome * nx, outcome * ny, outcome * nz);
    return outcome;
}

}  // namespace ses
