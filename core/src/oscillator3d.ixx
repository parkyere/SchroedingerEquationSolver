module;
#include <algorithm>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <optional>
#include <vector>
export module ses.oscillator3d;
export import ses.emission;
export import ses.field;
export import ses.grid;
import ses.fft;
import ses.parallel;
import ses.spectral;
import ses.vec;


// Photon loss of the 3D isotropic oscillator about the origin, m = hbar = 1:
// a_q = sqrt(w/2) q + d_q / sqrt(2w), N = sum_q a_q^dag a_q = H/w - 3/2.
// a_q H = (H + w) a_q and [N, H] = 0: damping and jumps commute with the motion
// up to a phase, so an interval's loss applied at its end is exact.
// CONTRACT: tests/oscillator3d_test.cpp.


export namespace ses {

// e^{-theta N} = (gain e^{-alpha r^2/2} e^{-beta p^2/2} e^{-alpha r^2/2})^steps,
// exact for any theta.
struct QuantaDamping {
    double gain;
    double alpha;
    double beta;
    int steps;
};
// beta is a diffusion length^2. Damping draws psi to the centre, half a box from
// the image of a packet at the edge: e^{-half^2 / 2 beta} of it wraps around.
inline QuantaDamping quanta_damping(const Grid3D& g, double omega, double theta) {
    constexpr double kWrap = 28.0;  // e^{-28} = 7e-13
    constexpr double kAllGone = 20.0;  // e^{-20}: what is left is the lowest shell
    const double half = 0.5 * std::min({g.x.xmax - g.x.xmin, g.y.xmax - g.y.xmin,
                                        g.z.xmax - g.z.xmin});
    const double most = std::asinh(0.5 * omega * half * half / kWrap);
    const double all = std::min(theta, kAllGone);
    const int steps = std::max(1, static_cast<int>(std::ceil(all / most)));
    const double t = all / steps;
    return {std::exp(1.5 * t), omega * std::tanh(0.5 * t),
            std::sinh(t) / omega, steps};
}

namespace oscillator_detail {

// Per-axis positions or wavenumbers.
struct AxisTables {
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    Vec3d at(int i, int j, int k) const {
        return {x[static_cast<std::size_t>(i)], y[static_cast<std::size_t>(j)],
                z[static_cast<std::size_t>(k)]};
    }
};

inline AxisTables positions(const Grid3D& g) {
    const auto axis = [](const Grid1D& a) {
        std::vector<double> q(static_cast<std::size_t>(a.n));
        for (int i = 0; i < a.n; ++i) {
            q[static_cast<std::size_t>(i)] = a.coord(i);
        }
        return q;
    };
    return {axis(g.x), axis(g.y), axis(g.z)};
}

inline AxisTables momenta(const Grid3D& g) {
    return {wavenumbers(g.x), wavenumbers(g.y), wavenumbers(g.z)};
}

// f(q) <- factor(q) f(q)
template <class Factor>
void multiply(Field3D& f, const AxisTables& q, Factor&& factor) {
    parallel_for_each_cell(f.grid(), [&](int i, int j, int k) {
        f(i, j, k) *= factor(q.at(i, j, k));
    });
}

inline double mean_square(const Field3D& f, const AxisTables& q) {
    double num = 0.0;
    double den = 0.0;
    for_each_cell(f.grid(), [&](int i, int j, int k) {
        const double w = std::norm(f(i, j, k));
        const Vec3d at = q.at(i, j, k);
        num += dot(at, at) * w;
        den += w;
    });
    return num / den;
}

}  // namespace oscillator_detail

// <N> from <r^2> and <p^2>. Below 0 it is round-off; NaN stays.
inline double quanta_of(double omega, double r2, double p2) {
    return std::max(0.5 * omega * r2 + 0.5 / omega * p2 - 1.5, 0.0);
}

// <N>, psi's norm divided out.
inline double mean_quanta(const Field3D& psi, double omega) {
    namespace od = oscillator_detail;
    Field3D phi = psi;
    fft(phi);
    return quanta_of(omega, od::mean_square(psi, od::positions(psi.grid())),
                     od::mean_square(phi, od::momenta(psi.grid())));
}

// psi <- e^{-theta N} psi; from a normalized psi the norm^2 left is the chance
// that no photon came in t = 2 theta / gamma.
inline void damp_quanta(Field3D& psi, double omega, double theta) {
    namespace od = oscillator_detail;
    const QuantaDamping d = quanta_damping(psi.grid(), omega, theta);
    const od::AxisTables r = od::positions(psi.grid());
    const od::AxisTables p = od::momenta(psi.grid());
    const auto in_position = [&d](const Vec3d& q) {
        return std::sqrt(d.gain) * std::exp(-0.5 * d.alpha * dot(q, q));
    };
    for (int s = 0; s < d.steps; ++s) {
        od::multiply(psi, r, in_position);
        fft(psi);
        od::multiply(psi, p, [&d](const Vec3d& q) {
            return std::exp(-0.5 * d.beta * dot(q, q));
        });
        ifft(psi);
        od::multiply(psi, r, in_position);
    }
}

// psi <- (c . a) psi.
inline void lower_quantum(Field3D& psi, double omega,
                          const DipoleMatrixElement& c) {
    namespace od = oscillator_detail;
    const auto along = [&c](const Vec3d& q) {
        return c.x * q.x + c.y * q.y + c.z * q.z;
    };
    Field3D gradient = psi;
    fft(gradient);
    const std::complex<double> i_scale{0.0, 1.0 / std::sqrt(2.0 * omega)};
    od::multiply(gradient, od::momenta(psi.grid()),
                 [&](const Vec3d& k) { return i_scale * along(k); });
    ifft(gradient);
    od::multiply(psi, od::positions(psi.grid()), [&](const Vec3d& r) {
        return std::sqrt(0.5 * omega) * along(r);
    });
    parallel_for(static_cast<int>(psi.data().size()), [&](int i) {
        psi.data()[static_cast<std::size_t>(i)] +=
            gradient.data()[static_cast<std::size_t>(i)];
    });
}

// <N> that fp32 cannot tell from the ground state's 0.
inline constexpr double kQuantaFloor = 1e-4;

// The state an unraveling acts on.
//   quanta: <N>, the norm divided out.
//   hold:   called once, before the first change that more steps follow: what a
//           refused interval goes back to.
//   damp:   psi <- e^{-theta N} psi, its norm free.
//   keep:   |kept> = psi, normalized.
//   lower:  psi <- (c . a)|kept>; returns its norm^2.
// A refused step answers false / nullopt.
template <class S>
concept LossyOscillator = requires(S s, double theta, DipoleMatrixElement c) {
    { s.quanta() } -> std::same_as<std::optional<double>>;
    { s.hold() } -> std::same_as<bool>;
    { s.damp(theta) } -> std::same_as<bool>;
    { s.keep() } -> std::same_as<bool>;
    { s.lower(c) } -> std::same_as<std::optional<double>>;
};

// The photon psi (of <N> = quanta) emits, and psi after it: (n, helicity) ~
// ||conj(e) . a psi||^2, by rejection from uniform ones (3 tries on average).
template <LossyOscillator S, class U01>
std::optional<PhotonRecord> emit_photon(S& psi, double quanta, U01&& u01) {
    constexpr int kTries = 256;  // (2/3)^256: psi is not what quanta was read from
    if (!psi.keep()) {
        return std::nullopt;
    }
    for (int tried = 0; tried < kTries; ++tried) {
        const Vec3d n = uniform_direction(u01);
        const PhotonRecord photon{n, u01() < 0.5 ? +1 : -1};
        const DipoleMatrixElement e = helicity_vector(n, photon.helicity);
        const std::optional<double> w =
            psi.lower({std::conj(e.x), std::conj(e.y), std::conj(e.z)});
        if (!w) {
            return std::nullopt;
        }
        if (u01() * quanta < *w) {
            return photon;
        }
    }
    return std::nullopt;
}

// dt of photon loss at the rate gamma <N>: the photons in order and psi after
// them, its norm free; exact for any state and any dt. Thinning: between photons
// <N> only falls, so gamma times the last <N> read bounds the rate. nullopt = a
// step was refused: psi is the caller's to put back.
template <LossyOscillator S, class U01>
std::optional<std::vector<PhotonRecord>> photon_loss_interval(S& psi,
                                                              double gamma,
                                                              double dt,
                                                              U01&& u01) {
    std::vector<PhotonRecord> photons;
    double left = dt;
    bool held = false;
    std::optional<double> quanta = psi.quanta();
    while (quanta) {
        if (*quanta <= kQuantaFloor) {
            return photons;
        }
        const double wait = -std::log1p(-u01()) / (gamma * *quanta);
        if (!(wait < left)) {
            if (!psi.damp(0.5 * gamma * left)) {
                return std::nullopt;
            }
            return photons;
        }
        left -= wait;
        if (!held && !psi.hold()) {
            return std::nullopt;
        }
        held = true;
        if (!psi.damp(0.5 * gamma * wait)) {
            return std::nullopt;
        }
        const std::optional<double> now = psi.quanta();
        if (!now) {
            return std::nullopt;
        }
        if (!(u01() * *quanta < *now)) {
            quanta = now;
            continue;
        }
        const std::optional<PhotonRecord> photon = emit_photon(psi, *now, u01);
        if (!photon) {
            return std::nullopt;
        }
        photons.push_back(*photon);
        quanta = psi.quanta();
    }
    return std::nullopt;
}

}  // namespace ses
