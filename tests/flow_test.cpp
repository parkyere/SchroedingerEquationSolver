// Handedness: e^{+i phi} (m=+1) circulates CCW about +z, matching L_z = +m (ses.measurement).

#include <cmath>
#include <complex>
#include <vector>

#include <gtest/gtest.h>
import ses.vec;
import ses.flow;
import ses.field;
import ses.grid;
import ses.magnetic;


namespace {

using ses::Vec3d;

// Plane wave e^{ikx}: j = k|psi|^2, so j_x = k at psi = 1.
TEST(Flow, PlaneWaveCurrentIsKTimesDensity) {
    const double k = 2.0;
    const std::complex<double> psi{1.0, 0.0};
    const std::complex<double> dx{0.0, k};
    const Vec3d j = ses::probability_current(psi, dx, {0.0, 0.0}, {0.0, 0.0});
    EXPECT_NEAR(j.x, k, 1e-12);
    EXPECT_NEAR(j.y, 0.0, 1e-12);
    EXPECT_NEAR(j.z, 0.0, 1e-12);
}

// Im(conj(psi) dpsi), not Im(dpsi): a general phase and modulus, |psi|^2 = 4.
TEST(Flow, CurrentAndVelocityOfAPlaneWaveOfAnyPhase) {
    const std::complex<double> psi{1.2, 1.6};
    const std::complex<double> i{0.0, 1.0};
    const Vec3d k{2.0, -0.7, 0.3};
    const Vec3d j = ses::probability_current(psi, i * k.x * psi, i * k.y * psi,
                                             i * k.z * psi);
    EXPECT_NEAR(ses::length(j - 4.0 * k), 0.0, 1e-12);
    const Vec3d v = ses::bohmian_velocity(psi, i * k.x * psi, i * k.y * psi,
                                          i * k.z * psi);
    EXPECT_NEAR(ses::length(v - k), 0.0, 1e-12);
    // The -Im(psi) Re(dpsi) term alone.
    EXPECT_DOUBLE_EQ(ses::probability_current(i, 1.0, 0.0, 0.0).x, -1.0);
}

// m = +1 ring psi ~ x + i y: grad = (1, i, 0); at (1,0) current -> +y (CCW, L_z > 0).
TEST(Flow, RingStateM1CirculatesCounterclockwise) {
    const std::complex<double> psi{1.0, 0.0};
    const std::complex<double> dx{1.0, 0.0};
    const std::complex<double> dy{0.0, 1.0};
    const Vec3d j = ses::probability_current(psi, dx, dy, {0.0, 0.0});
    EXPECT_NEAR(j.x, 0.0, 1e-12);
    EXPECT_GT(j.y, 0.0);
}

// m = -1 ring (x - i y): grad = (1, -i, 0); at (1,0) current -> -y (CW, L_z < 0).
TEST(Flow, RingStateMinus1CirculatesClockwise) {
    const std::complex<double> psi{1.0, 0.0};
    const std::complex<double> dx{1.0, 0.0};
    const std::complex<double> dy{0.0, -1.0};
    const Vec3d j = ses::probability_current(psi, dx, dy, {0.0, 0.0});
    EXPECT_LT(j.y, 0.0);
}

TEST(Flow, RealStateHasNoCurrent) {
    const std::complex<double> psi{0.7, 0.0};
    const std::complex<double> dx{-0.3, 0.0};
    const std::complex<double> dy{0.5, 0.0};
    const std::complex<double> dz{0.1, 0.0};
    const Vec3d j = ses::probability_current(psi, dx, dy, dz);
    EXPECT_NEAR(j.x, 0.0, 1e-15);
    EXPECT_NEAR(j.y, 0.0, 1e-15);
    EXPECT_NEAR(j.z, 0.0, 1e-15);
}

// v = j/rho; guarded to 0 at a node (rho -> 0).
TEST(Flow, BohmianVelocityGuardsNodes) {
    const std::complex<double> zero{0.0, 0.0};
    const std::complex<double> dx{5.0, 5.0};
    const Vec3d v = ses::bohmian_velocity(zero, dx, {0.0, 0.0}, {0.0, 0.0});
    EXPECT_EQ(v.x, 0.0);
    EXPECT_EQ(v.y, 0.0);
    EXPECT_EQ(v.z, 0.0);
}

TEST(Flow, TrailFadeMonotoneTailToHead) {
    EXPECT_NEAR(ses::trail_fade(0, 40), 0.0, 1e-12);
    EXPECT_NEAR(ses::trail_fade(39, 40), 1.0, 1e-12);
    EXPECT_LT(ses::trail_fade(10, 40), ses::trail_fade(20, 40));
    EXPECT_DOUBLE_EQ(ses::trail_fade(0, 1), 1.0);  // degenerate length
}

// A real state under B still flows: v = A = (B/2)(b x r), Larmor precession.
TEST(Flow, RealStateInAFieldFlowsWithTheSymmetricGaugePotential) {
    const Vec3d r{4.0, -1.0, 2.0};
    const Vec3d a = ses::symmetric_gauge_a({0.0, 0.0, 0.2}, r);
    EXPECT_DOUBLE_EQ(a.x, 0.1);  // (B/2)(-y, x, 0)
    EXPECT_DOUBLE_EQ(a.y, 0.4);
    EXPECT_DOUBLE_EQ(a.z, 0.0);
    const std::complex<double> psi{0.5, 0.0};
    const std::complex<double> d{0.3, 0.0};
    const Vec3d j = ses::probability_current(psi, d, d, d, a);
    EXPECT_NEAR(j.x, 0.25 * a.x, 1e-15);
    EXPECT_NEAR(j.y, 0.25 * a.y, 1e-15);
    const Vec3d v = ses::bohmian_velocity(psi, d, d, d, a);
    EXPECT_NEAR(v.x, a.x, 1e-15);
    EXPECT_NEAR(v.y, a.y, 1e-15);
    EXPECT_NEAR(v.z, a.z, 1e-15);
}

// Continuity against the magnetic propagator itself (pins the sign of A):
// d<xy>/dt = int rho (x v_y + y v_x) for a real p_x packet, = (B/2) <x^2 - y^2>.
TEST(Flow, VelocityObeysContinuityUnderTheMagneticPropagator) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    const double b = 0.2;
    ses::Field3D psi{g};
    for (int k = 0; k < ax.n; ++k) {
        for (int j = 0; j < ax.n; ++j) {
            for (int i = 0; i < ax.n; ++i) {
                const Vec3d r{ax.coord(i), ax.coord(j), ax.coord(k)};
                psi(i, j, k) = r.x * std::exp(-0.5 * ses::dot(r, r));
            }
        }
    }
    ses::normalize(psi);
    const double dv = std::pow(ax.spacing(), 3);
    const double inv2h = 0.5 / ax.spacing();
    double flow = 0.0;
    for (int k = 1; k + 1 < ax.n; ++k) {
        for (int j = 1; j + 1 < ax.n; ++j) {
            for (int i = 1; i + 1 < ax.n; ++i) {
                const Vec3d r{ax.coord(i), ax.coord(j), ax.coord(k)};
                const Vec3d jc = ses::probability_current(
                    psi(i, j, k),
                    (psi(i + 1, j, k) - psi(i - 1, j, k)) * inv2h,
                    (psi(i, j + 1, k) - psi(i, j - 1, k)) * inv2h,
                    (psi(i, j, k + 1) - psi(i, j, k - 1)) * inv2h,
                    ses::symmetric_gauge_a({0.0, 0.0, b}, r));
                flow += (r.x * jc.y + r.y * jc.x) * dv;
            }
        }
    }
    const auto mean_xy_after = [&](double dt) {
        ses::Field3D out = psi;
        const std::vector<double> v0(static_cast<std::size_t>(g.size()), 0.0);
        ses::MagneticPropagator3D{g, v0, dt, b, 2}.step(out);
        double q = 0.0;
        for (int k = 0; k < ax.n; ++k) {
            for (int j = 0; j < ax.n; ++j) {
                for (int i = 0; i < ax.n; ++i) {
                    q += ax.coord(i) * ax.coord(j) * std::norm(out(i, j, k)) * dv;
                }
            }
        }
        return q;
    };
    const double dt = 0.01;
    const double rate = (mean_xy_after(dt) - mean_xy_after(-dt)) / (2.0 * dt);
    EXPECT_NEAR(rate, 0.5 * b, 1e-3);  // <x^2 - y^2> = 1
    EXPECT_NEAR(flow, rate, 1e-3);
}

}  // namespace
