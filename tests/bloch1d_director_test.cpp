// Bloch1DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>

import ses.grid;
import ses.scenario.bloch1d_director;

namespace {

void run_until(ses_shell::Bloch1DDirector& d, double t_end) {
    while (d.sim_time() < t_end - 0.5 * d.sim_dt()) {
        d.tick();
        d.run_frame();
    }
}

// psi back from the drawn phasor curve (r = r_scale |psi|^2, angle = arg psi).
std::vector<std::complex<double>> drawn_psi(
    const ses_shell::Bloch1DDirector& d) {
    const ses_shell::OverlayCurve c = d.overlay_curve(3);
    std::vector<std::complex<double>> psi(static_cast<std::size_t>(c.count));
    for (int i = 0; i < c.count; ++i) {
        const std::complex<double> z{c.xyz[3 * i + 1], c.xyz[3 * i + 2]};
        const double r = std::abs(z);
        psi[static_cast<std::size_t>(i)] =
            r > 0.0 ? z / std::sqrt(r * ses_shell::kBl1dRScale)
                    : std::complex<double>{};
    }
    return psi;
}

// <x> is the position on the infinite lattice the periodic box stands for:
// a flat lattice under F is free fall, F t^2 / 2, straight through the seam.
TEST(Bloch1DDirector, MeanPositionRunsThroughThePeriodicSeam) {
    ses_shell::Bloch1DDirector d;
    ses_shell::BlochApi* b = d.bloch();
    ASSERT_NE(b, nullptr);
    b->set_depth(0.0);
    b->set_force(ses_shell::kBl1dFMax);
    d.set_time_scale(4);
    const double box = ses_shell::kBl1dPeriods * std::numbers::pi /
                       ses_shell::kBl1dKl;
    run_until(d, 34.0);
    const double t = d.sim_time();
    const double fall = 0.5 * b->force() * t * t;
    ASSERT_GT(fall, box);
    EXPECT_NEAR(b->mean_x(), fall, 0.5);
    EXPECT_NEAR(b->excursion(), fall, 0.5);
}

// No lattice, no Bragg partner: free fall conserves the canonical momentum.
TEST(Bloch1DDirector, FreeFallKeepsItsCanonicalMomentum) {
    ses_shell::Bloch1DDirector d;
    ses_shell::BlochApi* b = d.bloch();
    ASSERT_NE(b, nullptr);
    b->set_depth(0.0);
    b->set_force(ses_shell::kBl1dFMax);
    d.set_time_scale(16);
    run_until(d, 1.25 * b->bloch_period());
    const std::vector<std::complex<double>> psi = drawn_psi(d);
    std::complex<double> hop{};
    for (std::size_t i = 0; i + 1 < psi.size(); ++i) {
        hop += std::conj(psi[i]) * psi[i + 1];
    }
    EXPECT_NEAR(std::arg(hop) / d.grid().x.spacing(), 0.0, 1e-3);
}

// A dispersing packet at rest (F = 0) has real z = <e^{i k1 x}>: it decays, then
// grows back NEGATIVE when the ring refocuses at the antipode (T = pi / k1^2 =
// 531 au at V0 = 0). That image is no motion of <x>.
TEST(Bloch1DDirector, MeanPositionIsHeldOnceThePacketFillsTheRing) {
    const double box = 80.0;
    const double k1 = 2.0 * std::numbers::pi / box;
    ses_shell::RingMean m;
    for (const double x : {3.0, 30.0, 45.0, 70.0}) {
        m.follow(std::polar(0.5, k1 * x), box);
        EXPECT_NEAR(m.x, x, 1e-9);
    }
    EXPECT_FALSE(m.held);
    for (const double z : {0.2, 0.01, -0.01, -0.5}) {
        m.follow(std::polar(1.0, k1 * 70.0) * z, box);
        EXPECT_NEAR(m.x, 70.0, 1e-9) << "z = " << z;
    }
    EXPECT_TRUE(m.held);
}

}  // namespace
