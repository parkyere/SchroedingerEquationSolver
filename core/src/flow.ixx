module;
#include <complex>
#include <algorithm>
export module ses.flow;
import ses.vec;


// Atomic units (hbar = m_e = 1). std::complex rides in the GMF (not exported):
// consumers naming it must #include <complex> themselves.


export namespace ses {

// A = (B/2)(b x r), b = full field vector: H = (p + A)^2/2 = p^2/2 + (B/2)L +
// (B^2/8)rho_perp^2, the ses.magnetic convention (origin = rotation centre).
constexpr Vec3d symmetric_gauge_a(Vec3d b, Vec3d r) noexcept {
    return 0.5 * cross(b, r);
}

// Probability current j = Im(conj(psi) grad psi) + rho A = rho v (Madelung).
inline Vec3d probability_current(std::complex<double> psi, std::complex<double> dpsi_dx,
                                 std::complex<double> dpsi_dy,
                                 std::complex<double> dpsi_dz,
                                 Vec3d a = {}) noexcept {
    const auto jc = [&](std::complex<double> d) {
        return psi.real() * d.imag() - psi.imag() * d.real();
    };
    return Vec3d{jc(dpsi_dx), jc(dpsi_dy), jc(dpsi_dz)} + std::norm(psi) * a;
}

// Bohmian velocity v = j / rho, rho = |psi|^2; guarded where rho->0 (nodes).
inline Vec3d bohmian_velocity(std::complex<double> psi, std::complex<double> dpsi_dx,
                              std::complex<double> dpsi_dy,
                              std::complex<double> dpsi_dz,
                              Vec3d a = {}) noexcept {
    const double rho = std::norm(psi);
    const Vec3d j = probability_current(psi, dpsi_dx, dpsi_dy, dpsi_dz, a);
    const double inv = rho > 1e-12 ? 1.0 / rho : 0.0;
    return Vec3d{j.x * inv, j.y * inv, j.z * inv};
}

// Trail fade: oldest tail transparent -> newest head opaque.
inline double trail_fade(int v, int trail_len) noexcept {
    if (trail_len <= 1) {
        return 1.0;
    }
    const double t =
        static_cast<double>(v) / static_cast<double>(trail_len - 1);
    return std::clamp(t, 0.0, 1.0);
}

}  // namespace ses
