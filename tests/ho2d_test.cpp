// 2D circular HO ladder -- a-dag adds one omega; a|0> = 0; up-down round-trips.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <utility>
#include <vector>

import ses.lattice2d;
import ses.field;
import ses.grid;
import ses.observables;
import ses.potential;

namespace {

ses::Field3D ho_ground(const ses::Grid3D& g, double omega) {
    ses::Field3D psi{g};
    for (int j = 0; j < g.y.n; ++j) {
        const double y = g.y.coord(j);
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i);
            psi(i, j, 0) = std::exp(-0.5 * omega * (x * x + y * y));
        }
    }
    ses::normalize(psi);
    return psi;
}

TEST(Ho2dLadder, RaisesExactlyOneOmegaAndRoundTrips) {
    const double omega = 0.5;
    const ses::Grid3D g{ses::Grid1D{-14.0, 14.0, 128},
                        ses::Grid1D{-14.0, 14.0, 128},
                        ses::Grid1D{0.0, 2.0, 1}};
    // z axis holds the single z = 0 plane, so the 3D builder matches the 2D slab.
    const std::vector<double> v =
        ses::harmonic_potential(g, omega, ses::Vec3d{});
    const ses::Field3D ground = ho_ground(g, omega);
    const double e0 = ses::mean_energy(ground, v);
    EXPECT_NEAR(e0, omega, 0.01 * omega);  // E_00 = omega (2D zero point)

    ses::Field3D up = ses::ho2d_ladder(ground, omega, ses::Rung::Raise);
    const double n_up = ses::norm_sq(up);
    ASSERT_GT(n_up, 0.5);
    ses::normalize(up);
    const double e1 = ses::mean_energy(up, v);
    EXPECT_NEAR(e1 - e0, omega, 0.02 * omega);

    ses::Field3D down = ses::ho2d_ladder(up, omega, ses::Rung::Lower);
    ses::normalize(down);
    EXPECT_GT(std::norm(ses::inner_product(down, ground)), 0.999);

    ses::Field3D dead = ses::ho2d_ladder(ground, omega, ses::Rung::Lower);
    EXPECT_LT(ses::norm_sq(dead), 1e-3);  // a|0> = 0
}

// hx != hy: d/dy must use the y spacing. With the x spacing the y derivative
// is off by hy/hx = 2 here and a|0> keeps |a|0>|^2 ~ 1/8 of the ground.
TEST(Ho2dLadder, AnisotropicGridUsesEachAxisSpacing) {
    const double omega = 0.5;
    const ses::Grid3D g{ses::Grid1D{-14.0, 14.0, 256},
                        ses::Grid1D{-14.0, 14.0, 128},
                        ses::Grid1D{0.0, 2.0, 1}};
    const std::vector<double> v =
        ses::harmonic_potential(g, omega, ses::Vec3d{});
    const ses::Field3D ground = ho_ground(g, omega);
    for (const ses::Chirality chi :
         {ses::Chirality::Right, ses::Chirality::Left}) {
        const ses::Field3D dead =
            ses::ho2d_ladder(ground, omega, ses::Rung::Lower, chi);
        EXPECT_LT(ses::norm_sq(dead), 1e-3);  // a|0> = 0 on both chains
        ses::Field3D up = ses::ho2d_ladder(ground, omega, ses::Rung::Raise, chi);
        ses::normalize(up);
        EXPECT_NEAR(ses::mean_energy(up, v) - ses::mean_energy(ground, v),
                    omega, 0.02 * omega);
    }
}

// Right raises to ~(x + i y), L_z = +1; Left to ~(x - i y), L_z = -1.
TEST(Ho2dLadder, ChiralityIsTheSignOfTheAngularMomentum) {
    const double omega = 0.5;
    const ses::Grid3D g{ses::Grid1D{-14.0, 14.0, 128},
                        ses::Grid1D{-14.0, 14.0, 128},
                        ses::Grid1D{0.0, 2.0, 1}};
    const ses::Field3D ground = ho_ground(g, omega);
    ses::Field3D right = ses::ho2d_ladder(ground, omega, ses::Rung::Raise,
                                          ses::Chirality::Right);
    ses::Field3D left = ses::ho2d_ladder(ground, omega, ses::Rung::Raise,
                                         ses::Chirality::Left);
    ses::normalize(right);
    ses::normalize(left);
    const int o = ses::nearest_index(g.x, 0.0);
    const int r = ses::nearest_index(g.x, 1.5);
    const auto quarter_turn = [&](const ses::Field3D& f) {
        return std::arg(f(o, r, 0) * std::conj(f(r, o, 0)));
    };
    EXPECT_NEAR(quarter_turn(right), 0.5 * std::numbers::pi, 1e-9);
    EXPECT_NEAR(quarter_turn(left), -0.5 * std::numbers::pi, 1e-9);
    EXPECT_LT(std::norm(ses::inner_product(right, left)), 1e-6);
}

constexpr double kFdOmega0 = 0.5;

ses::Grid3D dot_grid() {
    return ses::Grid3D{ses::Grid1D{-16.0, 16.0, 192},
                       ses::Grid1D{-16.0, 16.0, 192},
                       ses::Grid1D{0.0, 2.0, 1}};
}

double line_mean(const std::vector<std::pair<double, double>>& lines) {
    double tot = 0.0;
    double mean = 0.0;
    for (const auto& [e, w] : lines) {
        tot += w;
        mean += e * w;
    }
    return mean / tot;
}

// One circular quantum in the lattice gauge: H = H_HO(Omega) + (B/2) L_z, so
// the L_z-raising (Right) quantum costs Omega + B/2 and the Left Omega - B/2.
TEST(FockDarwinSpectrum, CircularQuantaSitAtTheLatticeEnergy) {
    const ses::Grid3D g = dot_grid();
    const std::vector<double> v =
        ses::harmonic_potential(g, kFdOmega0, ses::Vec3d{});
    for (const double b : {0.6, -0.6}) {
        const double om = std::sqrt(kFdOmega0 * kFdOmega0 + 0.25 * b * b);
        ses::PeierlsLattice2D prop{g, v, 0.005};
        prop.set_uniform_field(b);
        for (const ses::Chirality chi :
             {ses::Chirality::Right, ses::Chirality::Left}) {
            ses::Field3D psi =
                ses::ho2d_ladder(ho_ground(g, om), om, ses::Rung::Raise, chi);
            // Symmetric gauge -> the lattice's Landau gauge.
            for (int j = 0; j < g.y.n; ++j) {
                for (int i = 0; i < g.x.n; ++i) {
                    psi(i, j, 0) *= std::polar(
                        1.0, 0.5 * b * g.x.coord(i) * g.y.coord(j));
                }
            }
            ses::normalize(psi);
            const double quantum =
                om + (chi == ses::Chirality::Right ? 0.5 : -0.5) * b;
            const double e_lat = prop.energy(psi);
            ASSERT_NEAR(e_lat, om + quantum, 0.02);
            const auto lines =
                ses::fock_darwin_spectrum(psi, kFdOmega0, b, 4.0);
            const auto top = std::max_element(
                lines.begin(), lines.end(),
                [](const auto& p, const auto& q) { return p.second < q.second; });
            ASSERT_NE(top, lines.end());
            EXPECT_GT(top->second, 0.99);
            EXPECT_NEAR(top->first, e_lat, 0.02) << "b = " << b;
        }
    }
}

TEST(FockDarwinSpectrum, DisplacedPacketLinesAverageToTheLatticeEnergy) {
    const ses::Grid3D g = dot_grid();
    const std::vector<double> v =
        ses::harmonic_potential(g, kFdOmega0, ses::Vec3d{});
    const double b = 0.6;
    const double om = std::sqrt(kFdOmega0 * kFdOmega0 + 0.25 * b * b);
    ses::PeierlsLattice2D prop{g, v, 0.005};
    prop.set_uniform_field(b);
    ses::Field3D psi{g};
    for (int j = 0; j < g.y.n; ++j) {
        const double y = g.y.coord(j);
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i) - 3.0;
            // Gauge factor keeps it at rest: no kinetic kick from A.
            psi(i, j, 0) = std::polar(std::exp(-0.5 * om * (x * x + y * y)),
                                      0.5 * b * x * y);
        }
    }
    ses::normalize(psi);
    const auto lines = ses::fock_darwin_spectrum(psi, kFdOmega0, b, 12.0);
    EXPECT_NEAR(line_mean(lines), prop.energy(psi), 0.03);
}

// The circular oscillator state (x +- i y)^n exp(-Omega r^2 / 2) IS one rung:
// its line must carry everything however high the rung sits.
TEST(FockDarwinSpectrum, HighRungsOfAWeakTrapStayResolved) {
    const ses::Grid3D g{ses::Grid1D{-20.0, 20.0, 512},
                        ses::Grid1D{-20.0, 20.0, 512},
                        ses::Grid1D{0.0, 2.0, 1}};
    const double w0 = 0.2;
    struct Case {
        double b;
        int n;
        int lz;  // per quantum: +1 Right, -1 Left
    };
    for (const Case c : {Case{0.0, 28, +1}, Case{0.4, 12, +1}, Case{0.4, 48, -1}}) {
        const double om = std::sqrt(w0 * w0 + 0.25 * c.b * c.b);
        ses::Field3D psi{g};
        for (int j = 0; j < g.y.n; ++j) {
            const double y = g.y.coord(j);
            for (int i = 0; i < g.x.n; ++i) {
                const double x = g.x.coord(i);
                const double r2 = x * x + y * y;
                if (r2 > 0.0) {
                    // Last term: symmetric gauge -> the lattice's Landau gauge.
                    psi(i, j, 0) = std::polar(
                        std::exp(0.5 * c.n * std::log(r2 / 100.0) - 0.5 * om * r2),
                        c.lz * c.n * std::atan2(y, x) + 0.5 * c.b * x * y);
                }
            }
        }
        ses::normalize(psi);
        const double e_rung = om + c.n * (om + 0.5 * c.lz * c.b);
        const auto lines = ses::fock_darwin_spectrum(psi, w0, c.b, 7.35);
        double at_rung = 0.0;
        for (const auto& [e, w] : lines) {
            if (std::abs(e - e_rung) < 1e-9) {
                at_rung += w;
            }
        }
        EXPECT_GT(at_rung, 0.999) << "b = " << c.b << " n = " << c.n * c.lz;
    }
}

// A resting packet parked at x0 holds Omega + (1/2) omega0^2 x0^2; the lines
// carry all of it.
TEST(FockDarwinSpectrum, FarParkedPacketLinesHoldItsWholeEnergy) {
    const ses::Grid3D g{ses::Grid1D{-20.0, 20.0, 256},
                        ses::Grid1D{-20.0, 20.0, 256},
                        ses::Grid1D{0.0, 2.0, 1}};
    const double w0 = 0.2;
    const double b = 1.2;
    const double x0 = 12.0;
    const double om = std::sqrt(w0 * w0 + 0.25 * b * b);
    ses::Field3D psi{g};
    for (int j = 0; j < g.y.n; ++j) {
        const double y = g.y.coord(j);
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i) - x0;
            psi(i, j, 0) = std::polar(std::exp(-0.5 * om * (x * x + y * y)),
                                      0.5 * b * x * y);
        }
    }
    ses::normalize(psi);
    const auto lines = ses::fock_darwin_spectrum(psi, w0, b, 16.0);
    double total = 0.0;
    for (const auto& [e, w] : lines) {
        total += w;
    }
    EXPECT_NEAR(total, 1.0, 1e-6);
    EXPECT_NEAR(line_mean(lines), om + 0.5 * w0 * w0 * x0 * x0, 1e-5);
}

// B = 0: E = omega0 (nr + nl + 1), one line per LEVEL carrying the whole
// degenerate shell's probability (Poisson for a displaced ground).
TEST(FockDarwinSpectrum, DegenerateShellsMergeIntoOneLine) {
    const ses::Grid3D g = dot_grid();
    ses::Field3D psi{g};
    for (int j = 0; j < g.y.n; ++j) {
        const double y = g.y.coord(j);
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i) - 2.0;
            psi(i, j, 0) = std::exp(-0.5 * kFdOmega0 * (x * x + y * y));
        }
    }
    ses::normalize(psi);
    const auto lines = ses::fock_darwin_spectrum(psi, kFdOmega0, 0.0, 7.01);
    ASSERT_EQ(lines.size(), 14u);
    const double nbar = 0.5 * kFdOmega0 * 2.0 * 2.0;
    double poisson = std::exp(-nbar);
    for (std::size_t n = 0; n < lines.size(); ++n) {
        EXPECT_NEAR(lines[n].first, kFdOmega0 * (static_cast<double>(n) + 1.0),
                    1e-12);
        EXPECT_NEAR(lines[n].second, poisson, 5e-3) << "level " << n;
        poisson *= nbar / (static_cast<double>(n) + 1.0);
    }
}

}  // namespace
