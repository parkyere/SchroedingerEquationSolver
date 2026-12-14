// Rutherford3DDirector / BaseDirector contracts on the CPU path (no engine is
// initialized here; needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

import ses.field;
import ses.grid;
import ses.propagator;
import ses.scenario.base_director;
import ses.scenario.rutherford3d_director;
import ses.wavepacket;

#include "absorber_probe.h"

namespace {

// One director for both contracts: a 256^3 scene costs seconds to build.
//  - When the CPU path restages the cloud the shell must hear that the picture
//    changed: take_volume_written() resets the temporal accumulation and
//    rebuilds the occupancy/shadow volumes built from the old field.
//  - The panel button reads "Fire alpha (2)": key 2 must re-fire. The collapse
//    makes the re-fire observable through the display peak.
TEST(Rutherford3DDirector, CpuRestageIsReportedAndKeyTwoRefires) {
    ses_shell::Rutherford3DDirector d;
    const double launch = d.peak();
    (void)d.take_volume_dirty();
    (void)d.take_volume_written();
    d.measure_now();  // a narrower packet somewhere else
    ASSERT_NE(d.peak(), launch);
    EXPECT_TRUE(d.take_volume_dirty());
    EXPECT_TRUE(d.take_volume_written());
    EXPECT_TRUE(d.handle_key('2'));
    EXPECT_DOUBLE_EQ(d.peak(), launch);
}

// Never instantiated: names protected virtuals through a derived class.
struct LayerProbe : ses_shell::BaseDirector {
    static double width(const ses_shell::BaseDirector& d) {
        return (d.*(&LayerProbe::absorber_width))();
    }
    static double charge(const ses_shell::BaseDirector& d) {
        return (d.*(&LayerProbe::projectile_charge))();
    }
    static double flow_limit(const ses_shell::BaseDirector& d) {
        return (d.*(&LayerProbe::flow_speed_limit))();
    }
};

struct Launch {
    double x = 0.0;      // <x>
    double k = 0.0;      // <k_x> inside the grid band (-pi/h, pi/h]
    double layer = 0.0;  // share of the norm inside the absorber
};

Launch launched_packet(const ses_shell::Rutherford3DDirector& d) {
    const ses::Grid1D& ax = d.grid().x;
    const std::vector<float>& f = d.psi_staging();
    const std::size_t nx = static_cast<std::size_t>(ax.n);
    const double wall = LayerProbe::width(d);
    Launch out;
    double norm = 0.0;
    std::complex<double> hop;
    for (std::size_t row = 0; row < f.size() / 2; row += nx) {
        std::complex<double> prev;
        for (std::size_t i = 0; i < nx; ++i) {
            const std::complex<double> z{f[2 * (row + i)],
                                         f[2 * (row + i) + 1]};
            const double x = ax.coord(static_cast<int>(i));
            const double p = std::norm(z);
            norm += p;
            out.x += x * p;
            if (x < ax.xmin + wall || x > ax.xmax - wall) {
                out.layer += p;
            }
            hop += std::conj(prev) * z;
            prev = z;
        }
    }
    out.x /= norm;
    out.layer /= norm;
    out.k = std::arg(hop) / ax.spacing();
    return out;
}

// The packet flies at the target, outside the absorber, and the advertised
// turning point is the one its own energy gives, k^2/2 + 2Z/|x| = 2Z/r_min,
// past the packet's front.
void expect_honest_launch(const ses_shell::Rutherford3DDirector& d) {
    const Launch p = launched_packet(d);
    EXPECT_GT(p.k, 0.0);
    EXPECT_LT(p.layer, 0.002);
    const double two_z = 2.0 * d.z();
    const double r_turn = two_z / (0.5 * p.k * p.k + two_z / std::abs(p.x));
    EXPECT_NEAR(d.turning_point(), r_turn, 0.01 * r_turn);
    EXPECT_LT(d.turning_point(),
              std::abs(p.x) - 2.0 * ses_shell::kRu3dSigma + 1e-3);
}

TEST(Rutherford3DDirector, LaunchMatchesTheReadoutsAtEverySliderEnd) {
    ses_shell::Rutherford3DDirector d;
    {
        SCOPED_TRACE("default");
        EXPECT_DOUBLE_EQ(d.energy(), 25.0);
        d.refire();  // psi_staging() is empty until the first (re)stage
        expect_honest_launch(d);
    }
    {
        SCOPED_TRACE("E max");
        d.set_energy(1e3);
        expect_honest_launch(d);
    }
    {
        SCOPED_TRACE("E min, Z max");
        d.set_energy(0.0);
        d.set_z(1e3);
        expect_honest_launch(d);
    }
}

// The beam leaves the box at any slider energy: < 1% of a free packet
// survives its first encounter with the wall.
TEST(Rutherford3DDirector, AbsorberSwallowsTheBeamOverTheWholeSlider) {
    ses_shell::Rutherford3DDirector d;
    const ses::Grid1D& ax = d.grid().x;
    const std::vector<double> mask = ses_test::AbsorberProbe::x_mask(d);
    const double path = ax.xmax - ses_shell::kRu3dLaunchX + 14.0;
    for (const double e : {ses_shell::kRu3dEMin, 11.3,
                           ses_shell::kRu3dEDefault, 36.0,
                           ses_shell::kRu3dEMax}) {
        const double k0 = std::sqrt(2.0 * e);
        EXPECT_LT(ses_test::absorber_residue(
                      mask, ax, d.sim_dt(),
                      {ses_shell::kRu3dLaunchX, ses_shell::kRu3dSigma, k0},
                      path / k0),
                  0.01)
            << "E = " << e;
    }
}

// The alpha's dipole acceleration is 2 a: emit P carries Z^2 = 4.
TEST(Rutherford3DDirector, RadiatesWithTheAlphaCharge) {
    const ses_shell::Rutherford3DDirector d;
    EXPECT_DOUBLE_EQ(LayerProbe::charge(d), 2.0);
}

// The streaks show the beam's own speed over the whole slider; no wave on the
// grid is faster than pi/h.
TEST(Rutherford3DDirector, FlowSpeedLimitIsTheGridsBandEdge) {
    const ses_shell::Rutherford3DDirector d;
    const double limit = LayerProbe::flow_limit(d);
    EXPECT_DOUBLE_EQ(limit, std::numbers::pi / d.grid().x.spacing());
    EXPECT_GT(limit, std::sqrt(2.0 * ses_shell::kRu3dEMax));
}

bool contains(const std::string& s, const char* part) {
    return s.find(part) != std::string::npos;
}

// eta = 2Z/v at the alpha's own velocity: E_alpha = 7294.3 v^2 / 2.
TEST(Rutherford3DDirector, TitleNamesTheTargetAndTheEquivalentAlpha) {
    ses_shell::Rutherford3DDirector d;
    EXPECT_TRUE(contains(d.title_text(), "Au(Z=79)"));
    EXPECT_TRUE(contains(d.title_text(), "real 5.0 MeV")) << d.title_text();
    d.set_z(40.0);
    EXPECT_FALSE(contains(d.title_text(), "Au")) << d.title_text();
    d.set_energy(35.0);
    EXPECT_TRUE(contains(d.title_text(), "real 6.9 MeV")) << d.title_text();
}

// No sample yet is not a closest approach of 0; a measured packet is not the
// fired one, so its tallies stop until the next fire.
TEST(Rutherford3DDirector, TitleTalliesBelongToTheFiredPacket) {
    ses_shell::Rutherford3DDirector d;
    EXPECT_TRUE(contains(d.title_text(), "closest <r> = --"))
        << d.title_text();
    EXPECT_FALSE(contains(d.title_text(), "measured"));
    EXPECT_TRUE(contains(d.title_text(), "2=fire")) << d.title_text();
    d.measure_now();
    EXPECT_TRUE(contains(d.title_text(), "measured")) << d.title_text();
    EXPECT_TRUE(contains(d.title_text(), "2=fire")) << d.title_text();
    d.refire();
    EXPECT_FALSE(contains(d.title_text(), "measured")) << d.title_text();
}

}  // namespace
