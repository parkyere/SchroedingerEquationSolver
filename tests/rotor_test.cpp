// ses.rotor -- Ehrenfest rigid LINEAR rotor for the H2+ rotor scene.
// Nuclei = classical unit axis n with angular momentum L PERPENDICULAR to n
// (a linear molecule carries no nuclear angular momentum along its axis;
// that component is the electronic Lambda), moment of inertia I = mu R^2.
// The electron cloud drives it through the orientation torque
//     tau = -dE/d(orientation) = (R/2) n x (F1 - F2),  F_k = <psi|grad V_k|psi>
// (force ON nucleus k from the electron). Sign oracle below is the finite
// difference of E(n) itself, independent of that formula.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <numbers>
#include <vector>
import ses.field;
import ses.grid;
import ses.parallel;
import ses.potential;
import ses.rotor;
import ses.spheroidal;
import ses.vec;
import ses.wavepacket;
import ses.propagator;
import ses.observables;
import ses.h2plus_atlas_loader;
import ses.imaginary_time;

#define SES_TEST_UTIL_HARMONIC
#include "test_util.h"

namespace {

using ses::Vec3d;

constexpr double kPi = std::numbers::pi;
constexpr double kH2plusReducedMass = 0.5 * 1836.15267343;  // m_p / 2 (CODATA)
constexpr double kBondLength = 1.875;  // the baked atlas R
constexpr double kJ0 = 35.0;           // hbar, at the start of the quarter turn

TEST(RigidRotor, OmegaEnergyPeriodFollowFromLAndInertia) {
    const ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{0.0, 2.0, 0.0}, 4.0};
    const Vec3d w = ses::rotor_omega(r);  // L / I
    EXPECT_NEAR(w.x, 0.0, 1e-15);
    EXPECT_NEAR(w.y, 0.5, 1e-15);
    EXPECT_NEAR(w.z, 0.0, 1e-15);
    EXPECT_NEAR(ses::rotor_energy(r), 0.5, 1e-15);        // L^2 / (2I)
    EXPECT_NEAR(ses::rotor_period(r), 4.0 * kPi, 1e-12);  // 2 pi I / |L|

    const ses::RigidRotor s{Vec3d{0.0, 0.0, 1.0}, Vec3d{0.0, 3.0, 0.0}, 5.0};
    EXPECT_NEAR(ses::rotor_omega(s).y, 0.6, 1e-15);
    EXPECT_NEAR(ses::rotor_energy(s), 0.9, 1e-15);
    EXPECT_NEAR(ses::rotor_period(s), 10.0 * kPi / 3.0, 1e-12);
}

TEST(RigidRotor, KickProjectsOutTheAxisComponent) {
    ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{}, 1.0};
    ses::rotor_kick(r, Vec3d{0.0, 0.0, 1.0}, 3.0);  // along the axis: nothing
    EXPECT_NEAR(ses::length(r.L), 0.0, 1e-15);
    ses::rotor_kick(r, Vec3d{1.0, 0.0, 0.0}, 3.0);
    EXPECT_NEAR(r.L.x, 3.0, 1e-15);
    // (0, 1, 1)/sqrt2 scaled by sqrt2 = (0, 1, 1): only the y part survives.
    const double s = 1.0 / std::sqrt(2.0);
    ses::rotor_kick(r, Vec3d{0.0, s, s}, std::sqrt(2.0));
    EXPECT_NEAR(r.L.x, 3.0, 1e-12);
    EXPECT_NEAR(r.L.y, 1.0, 1e-12);
    EXPECT_NEAR(r.L.z, 0.0, 1e-12);
}

TEST(RigidRotor, FreeRotationIsExactForAnyStepSize) {
    // I = 2, L = y-hat: omega = 1/2 about y; z-hat -> (sin wt, 0, cos wt).
    ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{0.0, 1.0, 0.0}, 2.0};
    const double dt = 0.37;
    const int n = 50;
    for (int i = 0; i < n; ++i) {
        ses::rotor_step(r, Vec3d{}, dt);
    }
    const double th = 0.5 * dt * n;
    EXPECT_NEAR(r.n.x, std::sin(th), 1e-12);
    EXPECT_NEAR(r.n.y, 0.0, 1e-12);
    EXPECT_NEAR(r.n.z, std::cos(th), 1e-12);
    EXPECT_NEAR(ses::length(r.n), 1.0, 1e-13);
    EXPECT_NEAR(ses::dot(r.L, r.n), 0.0, 1e-13);
    EXPECT_NEAR(ses::length(r.L), 1.0, 1e-13);  // free: L conserved
}

TEST(RigidRotor, ConstantTorqueAcceleratesUniformly) {
    // From rest under tau y-hat: L = tau t, angle = tau t^2 / (2I).
    ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{}, 2.0};
    const double tau = 0.1;
    const double dt = 1e-3;
    const int n = 2000;
    for (int i = 0; i < n; ++i) {
        ses::rotor_step(r, Vec3d{0.0, tau, 0.0}, dt);
    }
    const double t = dt * n;
    EXPECT_NEAR(r.L.y, tau * t, 1e-10);
    EXPECT_NEAR(std::atan2(r.n.x, r.n.z), tau * t * t / (2.0 * 2.0), 1e-6);
    EXPECT_NEAR(ses::length(r.n), 1.0, 1e-12);
}

TEST(RigidRotor, ConstantTorqueAlongLIsExactForAnyStepSize) {
    ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{1.0, 0.0, 0.0}, 1.0};
    for (int i = 0; i < 5; ++i) {
        ses::rotor_step(r, Vec3d{0.5, 0.0, 0.0}, 0.2);
    }
    EXPECT_NEAR(r.L.x, 1.5, 1e-13);
    EXPECT_NEAR(r.n.y, -std::sin(1.25), 1e-13);  // angle t + tau t^2 / 2
    EXPECT_NEAR(r.n.z, std::cos(1.25), 1e-13);
}

TEST(RigidRotor, ConstantTorqueOffLIsSecondOrderInTheStep) {
    const auto l_after_unit_time = [](int steps) {
        ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{1.0, 0.0, 0.0}, 1.0};
        for (int i = 0; i < steps; ++i) {
            ses::rotor_step(r, Vec3d{0.0, 0.5, 0.0}, 1.0 / steps);
        }
        return r.L;
    };
    const Vec3d ref = l_after_unit_time(4096);
    const double coarse = ses::length(l_after_unit_time(10) - ref);
    const double fine = ses::length(l_after_unit_time(20) - ref);
    EXPECT_GT(coarse, 1e-4);
    EXPECT_NEAR(coarse / fine, 4.0, 0.1);
}

TEST(RigidRotor, TorqueAlongTheAxisCannotSpinALinearMolecule) {
    ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{}, 1.0};
    for (int i = 0; i < 100; ++i) {
        ses::rotor_step(r, Vec3d{0.0, 0.0, 5.0}, 0.01);
    }
    EXPECT_NEAR(ses::length(r.L), 0.0, 1e-14);
    EXPECT_NEAR(r.n.z, 1.0, 1e-14);
}

// <psi| V(n) |psi> for H2+ nuclei at +-(R/2) n (unit charges).
double orientation_energy(const ses::Field3D& psi, double R, Vec3d n) {
    const ses::Grid3D& g = psi.grid();
    const std::vector<double> v = ses::regularized_coulomb_potential(
        g, 1.0, std::vector<Vec3d>{(0.5 * R) * n, (-0.5 * R) * n});
    double e = 0.0;
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                e += std::norm(psi(i, j, k)) *
                     v[static_cast<std::size_t>(g.flat(i, j, k))];
            }
        }
    }
    return e * g.cell_volume();
}

TEST(RotorTorque, AxisSymmetricCloudExertsNone) {
    const ses::Grid3D g = ses_test::cube(-6.0, 6.0, 48);
    ses::Field3D psi = ses::gaussian_wavepacket(g, Vec3d{}, Vec3d{1.2, 1.2, 1.2},
                                                Vec3d{});
    const Vec3d tau = ses::rotor_torque(psi, 2.0, Vec3d{0.0, 0.0, 1.0});
    EXPECT_NEAR(tau.x, 0.0, 1e-10);
    EXPECT_NEAR(tau.y, 0.0, 1e-10);
    EXPECT_NEAR(tau.z, 0.0, 1e-10);
}

TEST(RotorTorque, PullsTheAxisTowardATiltedCloudWithMinusDEDTheta) {
    // Two lobes along m = R_y(eps) z-hat (tilted toward +x). The torque must
    // rotate n = z-hat toward m: about +y (R_y(+) takes z-hat to +x), with
    // magnitude -dE/dtheta from the energy's own finite difference.
    const ses::Grid3D g = ses_test::cube(-6.0, 6.0, 48);
    const double eps = 0.3;
    const Vec3d m{std::sin(eps), 0.0, std::cos(eps)};
    const Vec3d sig{0.7, 0.7, 0.7};
    ses::Field3D psi = ses::gaussian_wavepacket(g, 1.0 * m, sig, Vec3d{});
    const ses::Field3D lobe2 = ses::gaussian_wavepacket(g, -1.0 * m, sig, Vec3d{});
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                psi(i, j, k) += lobe2(i, j, k);
            }
        }
    }
    ses::normalize(psi);
    const double R = 2.0;
    const Vec3d tau = ses::rotor_torque(psi, R, Vec3d{0.0, 0.0, 1.0});
    const double d = 1e-3;
    const double e_plus = orientation_energy(psi, R, Vec3d{std::sin(d), 0.0, std::cos(d)});
    const double e_minus = orientation_energy(psi, R, Vec3d{-std::sin(d), 0.0, std::cos(d)});
    const double de_dtheta = (e_plus - e_minus) / (2.0 * d);
    EXPECT_LT(de_dtheta, 0.0) << "energy must fall as n turns toward the cloud";
    EXPECT_GT(tau.y, 0.0);
    // Exact: the analytic force is -dE/dc of the same lattice sum; only the
    // theta finite difference (d = 1e-3) separates them.
    EXPECT_NEAR(tau.y, -de_dtheta, 1e-4 * std::abs(de_dtheta));
    EXPECT_NEAR(tau.x, 0.0, 1e-8);  // lobes lie in the xz-plane
    EXPECT_NEAR(tau.z, 0.0, 1e-8);
}

// ---- dissociation cap: J is limited to what the REAL molecule can hold ----
// Effective rotational potential V_J(R) = V(R) + J(J+1)/(2 mu R^2). BOUND
// means a well whose floor lies below the dissociation asymptote V(inf)
// (approximated by the last sample of the bare curve); a well held only by
// the centrifugal barrier is quasi-bound (it tunnels away) and does NOT
// count. V_J dips below V(inf) somewhere iff J(J+1) < 2 mu max_r r^2 (V(inf) -
// V(r)); both curves below start above V(inf), so that dip IS an interior well.
int last_bound_j(const std::vector<double>& r, const std::vector<double>& v,
                 double mu) {
    double reach = 0.0;
    for (std::size_t i = 0; i < r.size(); ++i) {
        reach = std::max(reach, r[i] * r[i] * (v.back() - v[i]));
    }
    return static_cast<int>(
        std::ceil(0.5 * (std::sqrt(1.0 + 8.0 * mu * reach) - 1.0))) - 1;
}

TEST(RotorJMax, LastJWithAWellOnAMorseCurve) {
    // Morse with H2+-like numbers: D_e = 0.1026 Ha, R_e = 2.0, a = 0.72.
    const double de = 0.1026;
    const double re = 2.0;
    const double a = 0.72;
    std::vector<double> r;
    std::vector<double> v;
    for (int i = 0; i < 3000; ++i) {
        const double x = 1.0 + 14.0 * i / 2999.0;
        const double u = 1.0 - std::exp(-a * (x - re));
        r.push_back(x);
        v.push_back(de * u * u - de);
    }
    const int jmax = ses::rotor_j_max(r, v, kH2plusReducedMass);
    EXPECT_GT(jmax, 10);
    EXPECT_EQ(jmax, last_bound_j(r, v, kH2plusReducedMass));
}

TEST(RotorJMax, RealH2plusGroundCurveHoldsAboutThirtyFiveQuanta) {
    // V(R) = E_1s-sigma-g(R) + 1/R from the exact spheroidal solver; mu = m_p/2.
    // The X state's v = 0 rotational ladder ends near J ~ 35 (literature); the
    // classical well floor sits one zero-point energy lower, so the cap lands
    // a few quanta above that.
    std::vector<double> r;
    std::vector<double> v;
    for (int i = 0; i <= 60; ++i) {
        const double R = 1.0 + 0.15 * i;  // 1.0 .. 10.0 bohr
        const ses::H2plusOrbital o = ses::h2plus_orbital(R, 0, 0, 0);
        ASSERT_TRUE(o.valid) << "R = " << R;
        r.push_back(R);
        v.push_back(o.energy + 1.0 / R);
    }
    const int jmax = ses::rotor_j_max(r, v, kH2plusReducedMass);
    std::fprintf(stderr, "H2+ rigid-rotor bound cap: J_max = %d\n", jmax);
    EXPECT_GE(jmax, 30);
    EXPECT_LE(jmax, 42);
    EXPECT_EQ(jmax, last_bound_j(r, v, kH2plusReducedMass));
}

TEST(RigidRotor, KickRefusesBeyondTheCapButAlwaysAllowsSlowingDown) {
    ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{}, 1.0};
    EXPECT_TRUE(ses::rotor_kick(r, Vec3d{1.0, 0.0, 0.0}, 3.0, 5.0));
    EXPECT_FALSE(ses::rotor_kick(r, Vec3d{1.0, 0.0, 0.0}, 3.0, 5.0));  // 6 > 5
    EXPECT_NEAR(r.L.x, 3.0, 1e-15);  // refused kick leaves L untouched
    EXPECT_TRUE(ses::rotor_kick(r, Vec3d{-1.0, 0.0, 0.0}, 3.0, 5.0));
    EXPECT_NEAR(ses::length(r.L), 0.0, 1e-15);
}

TEST(RigidRotor, KickToTheCapIsAllowedFromAResidualSpin) {
    // An egg-box residue of either sign must not close one spin direction.
    for (const double dJ : {36.0, -36.0}) {
        ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{1e-9, 0.0, 0.0}, 1.0};
        EXPECT_TRUE(ses::rotor_kick(r, Vec3d{1.0, 0.0, 0.0}, dJ, 36.0)) << dJ;
        EXPECT_NEAR(r.L.x, dJ, 1e-8);
    }
    ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{}, 1.0};
    EXPECT_FALSE(ses::rotor_kick(r, Vec3d{1.0, 0.0, 0.0}, 36.01, 36.0));
    EXPECT_DOUBLE_EQ(r.L.x, 0.0);
}

TEST(RigidRotor, KickRefusesANonFiniteResult) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    ses::RigidRotor r{Vec3d{0.0, 0.0, 1.0}, Vec3d{2.0, 0.0, 0.0}, 1.0};
    EXPECT_FALSE(ses::rotor_kick(r, Vec3d{1.0, 0.0, 0.0}, nan, 36.0));
    EXPECT_DOUBLE_EQ(r.L.x, 2.0);
    EXPECT_FALSE(ses::rotor_kick(r, Vec3d{1.0, 0.0, 0.0}, nan));  // no cap
    EXPECT_DOUBLE_EQ(r.L.x, 2.0);
}

// The real thing: the ITP-relaxed sigma_g (cusped, lattice-scale content)
// tilted off the axis must pull with EXACTLY -dE/dtheta -- central
// differences of the sampled V read 24% low here.
TEST(RotorTorque, MatchesMinusDEDThetaForTheRelaxedSigmaG) {
    const ses::Grid3D g = ses_test::cube(-5.0, 5.0, 32);  // h = 0.3125
    const double R = kBondLength;
    const double eps = 0.2;
    const Vec3d m{std::sin(eps), 0.0, std::cos(eps)};
    const std::vector<double> v = ses::regularized_coulomb_potential(
        g, 1.0, std::vector<Vec3d>{(0.5 * R) * m, (-0.5 * R) * m});
    ses::Field3D psi = ses::gaussian_wavepacket(g, Vec3d{}, Vec3d{1.2, 1.2, 1.2},
                                                Vec3d{});
    const ses::ImaginaryTimePropagator3D relaxer{g, v, 0.05};
    relaxer.relax(psi, 400);
    const Vec3d n{0.0, 0.0, 1.0};
    const Vec3d tau = ses::rotor_torque(psi, R, n);
    const double d = 1e-3;
    const double e_plus = orientation_energy(psi, R, Vec3d{std::sin(d), 0.0, std::cos(d)});
    const double e_minus = orientation_energy(psi, R, Vec3d{-std::sin(d), 0.0, std::cos(d)});
    const double de_dtheta = (e_plus - e_minus) / (2.0 * d);
    std::printf("  sigma_g torque %.6e vs -dE/dtheta %.6e\n", tau.y, -de_dtheta);
    EXPECT_LT(de_dtheta, 0.0);
    EXPECT_NEAR(tau.y, -de_dtheta, 1e-4 * std::abs(de_dtheta));
}

// Cubic-Hermite radial table of band_limited_coulomb for the per-kick V(n(t)).
class RadialCoulombTable {
public:
    RadialCoulombTable(double h, double r_max)
        : step_(h / 64.0),
          value_(static_cast<std::size_t>(r_max / step_) + 2),
          slope_(value_.size()) {
        for (std::size_t i = 0; i < value_.size(); ++i) {
            const double r = step_ * static_cast<double>(i);
            value_[i] = ses::band_limited_coulomb(r, h);
            slope_[i] = step_ * ses::band_limited_coulomb_gradient(r, h);
        }
    }

    double operator()(double r) const {
        const double t = r / step_;
        const std::size_t i = static_cast<std::size_t>(t);
        const double s = t - static_cast<double>(i);
        const double rise = value_[i + 1] - value_[i];
        const double c2 = 3.0 * rise - 2.0 * slope_[i] - slope_[i + 1];
        const double c3 = slope_[i] + slope_[i + 1] - 2.0 * rise;
        return value_[i] + s * (slope_[i] + s * (c2 + s * c3));
    }

private:
    double step_;
    std::vector<double> value_;
    std::vector<double> slope_;
};

void fill_two_center(std::vector<double>& v, const ses::Grid3D& g,
                     const RadialCoulombTable& coulomb, Vec3d c) {
    ses::parallel_for(g.z.n, [&](int k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const Vec3d p{g.x.coord(i), g.y.coord(j), g.z.coord(k)};
                v[static_cast<std::size_t>(g.flat(i, j, k))] =
                    -coulomb(ses::length(p - c)) - coulomb(ses::length(p + c));
            }
        }
    });
}

TEST(RotorEhrenfest, TabulatedPotentialMatchesTheLatticeCoulomb) {
    const ses::Grid3D g = ses_test::cube(-5.0, 5.0, 32);
    const Vec3d c = (0.5 * kBondLength) * Vec3d{0.0, -std::sin(0.7), std::cos(0.7)};
    const std::vector<double> exact = ses::regularized_coulomb_potential(
        g, 1.0, std::vector<Vec3d>{c, -1.0 * c});
    std::vector<double> v(exact.size());
    fill_two_center(v, g, RadialCoulombTable{g.x.spacing(), 10.0}, c);
    double worst = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        worst = std::max(worst, std::abs(v[i] - exact[i]));
    }
    std::printf("  tabulated V: worst error %.1e Ha\n", worst);
    EXPECT_LT(worst, 1e-6);
}

struct QuarterTurnResult {
    double j_end;
    double n_y;
    double e_total_drift;  // (E_el + E_rot)(T/4) - (E_el + E_rot)(0)
};

// CONTRACT: V follows n(t) at EVERY kick (half V(n_0), [drift, full V(n_k)],
// drift, half V(n_N)), torque impulse once per batch. A frozen-V batch biases J.
QuarterTurnResult quarter_turn(bool follow, int batch, double dt = 0.04) {
    const ses::Grid3D g = ses_test::cube(-5.0, 5.0, 32);  // h = 0.3125 like the 256^3 scene
    const double R = kBondLength;
    const ses::H2plusOrbital orb = ses::h2plus_atlas_baked(R).front();
    const Vec3d z{0.0, 0.0, 1.0};
    const RadialCoulombTable coulomb{g.x.spacing(), 10.0};
    std::vector<double> v(static_cast<std::size_t>(g.size()));
    auto potential = [&](Vec3d n) -> const std::vector<double>& {
        fill_two_center(v, g, coulomb, (0.5 * R) * n);
        return v;
    };
    ses::Field3D psi = ses::synthesize_h2plus(g, orb, 0, z, Vec3d{1.0, 0.0, 0.0});
    ses::normalize(psi);
    ses::RigidRotor r{z, Vec3d{kJ0, 0.0, 0.0}, kH2plusReducedMass * R * R};
    const double t_end = 0.25 * ses::rotor_period(r);
    const ses::SplitOperator3D prop{g, potential(z), dt};  // drift tables
    const double e0 = ses::mean_energy(psi, potential(r.n)) + ses::rotor_energy(r);
    double t = 0.0;
    while (t < t_end) {
        ses::RigidRotor pred = r;
        if (follow) {
            prop.kick(psi, potential(pred.n), 0.5 * dt);
            for (int s = 0; s < batch; ++s) {
                prop.drift(psi);
                ses::rotor_step(pred, Vec3d{}, dt);
                prop.kick(psi, potential(pred.n), s + 1 < batch ? dt : 0.5 * dt);
            }
        } else {
            const ses::SplitOperator3D frozen{g, potential(r.n), dt};
            frozen.step(psi, batch);
            ses::rotor_step(pred, Vec3d{}, batch * dt);
        }
        t += batch * dt;
        const Vec3d tau = ses::rotor_torque(psi, R, pred.n);
        ses::rotor_step(r, tau, batch * dt);
    }
    const double e1 = ses::mean_energy(psi, potential(r.n)) + ses::rotor_energy(r);
    return {ses::length(r.L), r.n.y, e1 - e0};
}

TEST(RotorEhrenfest, PotentialFollowingBatchesConserveJOverAQuarterTurn) {
    const QuarterTurnResult f = quarter_turn(true, 16);
    std::printf("  following B=16: J = %.4f, n_y = %.4f, dE_total = %.2e Ha\n",
                f.j_end, f.n_y, f.e_total_drift);
    EXPECT_LT(f.n_y, -0.99);
    EXPECT_NEAR(f.j_end, kJ0, 0.05);
    // Total energy: the exact force makes the exchange itself conservative;
    // what remains is the boundary-sampled Strang error of the MOVING V,
    // ~dt^2 and independent of the batch length (1.4 mHa at dt 0.04, 0.23
    // at 0.02, same at B = 1..64). Ceiling at the scene dt + convergence.
    EXPECT_LT(std::abs(f.e_total_drift), 2e-3);
    const QuarterTurnResult g = quarter_turn(true, 16, 0.02);
    std::printf("  following B=16 dt/2: dE_total = %.2e Ha\n", g.e_total_drift);
    EXPECT_LT(std::abs(g.e_total_drift), std::abs(f.e_total_drift) / 3.0);
}

TEST(RotorEhrenfest, FrozenPotentialBatchesBiasJ) {
    const QuarterTurnResult z = quarter_turn(false, 32);
    std::printf("  frozen B=32: J = %.4f, n_y = %.4f\n", z.j_end, z.n_y);
    // Magnitude only: the sign follows the state and the batch length.
    EXPECT_GT(std::abs(z.j_end - kJ0), 0.15);
}

}  // namespace
