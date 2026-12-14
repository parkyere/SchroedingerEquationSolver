// Line1DDirector scene contracts read back from the drawn phasor curve (needs
// the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

import ses.bloch;
import ses.fft;
import ses.field;
import ses.grid;
import ses.observables;
import ses.scenario.bloch1d_director;
import ses.scenario.line1d_director;
import ses.scenario.ptwell1d_director;
import ses.scenario.tunneling1d_director;
import ses.spectral;

namespace {

void run_until(ses_shell::Line1DDirector& d, double t_end) {
    while (d.sim_time() < t_end - 0.5 * d.sim_dt()) {
        d.tick();
        d.run_frame();
    }
}

// psi up to a real factor: the curve is r_scale |psi| psi.
ses::Field1D drawn_psi(const ses_shell::Line1DDirector& d) {
    const ses_shell::OverlayCurve c = d.overlay_curve(3);
    ses::Field1D psi{d.grid().x};
    for (int i = 0; i < psi.size(); ++i) {
        const std::complex<double> z{c.xyz[3 * i + 1], c.xyz[3 * i + 2]};
        const double r = std::abs(z);
        psi[i] = r > 0.0 ? z / std::sqrt(r) : std::complex<double>{};
    }
    return psi;
}

std::vector<double> lattice(const ses::Grid1D& g, double v0) {
    std::vector<double> v(static_cast<std::size_t>(g.n));
    for (int i = 0; i < g.n; ++i) {
        const double s = std::sin(ses_shell::kBl1dKl * g.coord(i));
        v[static_cast<std::size_t>(i)] = v0 * s * s;
    }
    return v;
}

// Over the band bottom a ground-band packet has only its band kinetic energy,
// ~<q^2> / 2m* = 1 / (8 sigma^2 m*) ~ 3e-3 Ha; a bare Gaussian puts 6 % (23 %
// at V0 = 4) of its norm >= 2 Ha higher.
TEST(Bloch1DScene, LaunchPacketSitsInTheGroundBand) {
    ses_shell::Bloch1DDirector d;
    for (const double v0 : {ses_shell::kBl1dV0, ses_shell::kBl1dV0Max}) {
        d.bloch()->set_depth(v0);
        const ses::Field1D psi = drawn_psi(d);
        const double bottom =
            ses::lattice_bands(v0, ses_shell::kBl1dKl, 0.0, 1)[0];
        const double above =
            ses::mean_energy(psi, lattice(psi.grid(), v0)) - bottom;
        EXPECT_GT(above, 0.0) << "V0 = " << v0;
        EXPECT_LT(above, 0.01) << "V0 = " << v0;
    }
}

// <T + V> - F <x> is conserved, so <x> on the infinite lattice is the work of
// the tilt over F. Zener-split packet, 3 Bloch periods: psi lives in the gauge
// p = k + F t, and F t = 3 G is a whole number of box harmonics.
TEST(Bloch1DScene, MeanPositionIsTheWorkOfTheTilt) {
    ses_shell::Bloch1DDirector d;
    ses_shell::BlochApi* b = d.bloch();
    b->set_force(ses_shell::kBl1dFMax);
    const std::vector<double> v = lattice(d.grid().x, b->depth());
    const double e0 = ses::mean_energy(drawn_psi(d), v);
    const double t_end = 3.0 * b->bloch_period();
    d.set_time_scale(16);
    run_until(d, t_end);
    ASSERT_NEAR(d.sim_time(), t_end, 1e-6);
    ses::Field1D psi = drawn_psi(d);
    for (int i = 0; i < psi.size(); ++i) {
        psi[i] *= std::polar(1.0, 6.0 * ses_shell::kBl1dKl *
                                      psi.grid().coord(i));
    }
    const double dx = (ses::mean_energy(psi, v) - e0) / b->force();
    ASSERT_GT(dx, 5.0);
    EXPECT_NEAR(b->mean_x(), dx, 0.05);
    EXPECT_GE(b->excursion(), dx - 0.05);
}

TEST(Bloch1DScene, NotANumberIsNoLatticeSetting) {
    ses_shell::Bloch1DDirector d;
    ses_shell::BlochApi* b = d.bloch();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    b->set_depth(nan);
    b->set_force(nan);
    EXPECT_EQ(b->depth(), ses_shell::kBl1dV0);
    EXPECT_EQ(b->force(), ses_shell::kBl1dF);
}

// k < 0 over k > 0 weight in a window 30 Bohr off the right wall.
double wall_reflection(const ses::Field1D& psi) {
    std::vector<std::complex<double>> phi = psi.data();
    for (int i = 0; i < psi.size(); ++i) {
        const double u = (psi.grid().coord(i) - 50.0) / 10.0;
        phi[static_cast<std::size_t>(i)] *= std::exp(-0.5 * u * u);
    }
    ses::fft(phi);
    const std::vector<double> k = ses::wavenumbers(psi.grid());
    double back = 0.0;
    double out = 0.0;
    for (std::size_t j = 0; j < phi.size(); ++j) {
        (k[j] < 0.0 ? back : out) += std::norm(phi[j]);
    }
    return back / out;
}

// By 160 au the fast half of the packet has met the right wall: the absorber
// must eat it, not send 2 % of it back.
TEST(Line1DAbsorber, WallDoesNotReflectTheTransmittedPacket) {
    ses_shell::Tunneling1DDirector tunnel;
    ses_shell::PtWell1DDirector well;
    for (ses_shell::Line1DDirector* d :
         {static_cast<ses_shell::Line1DDirector*>(&tunnel),
          static_cast<ses_shell::Line1DDirector*>(&well)}) {
        d->set_time_scale(16);
        run_until(*d, 160.0);
        EXPECT_LT(wall_reflection(drawn_psi(*d)), 1e-3) << d->title_text();
    }
}

}  // namespace
