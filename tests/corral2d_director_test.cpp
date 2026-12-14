// Corral2DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

import ses.scenario.corral2d_director;
import ses.vec;

namespace {

// |psi|^2 on the surface mesh (height ~ density), one entry per vertex.
std::vector<double> relief(ses_shell::Corral2DDirector& d) {
    d.run_frame();  // redraw only, unless a tick is pending
    std::vector<double> z;
    z.reserve(d.mesh().vertices.size());
    for (const ses::Vec3d& v : d.mesh().vertices) {
        z.push_back(v.z);
    }
    return z;
}

// integral |psi_a| |psi_b|: 1 = same shape, an upper bound of |<a|b>|.
double shape_overlap(const std::vector<double>& a, const std::vector<double>& b) {
    double ab = 0.0;
    double aa = 0.0;
    double bb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ab += std::sqrt(a[i] * b[i]);
        aa += a[i];
        bb += b[i];
    }
    return ab / std::sqrt(aa * bb);
}

// fermi_wave() = standing wave at E_F (k_F R = j_{0,3}): the 1993 topograph
// images E_F LDOS, NOT the ground.
TEST(Corral2DDirector, FermiWaveIsQuasiStationary) {
    ses_shell::Corral2DDirector d;
    ses_shell::CorralApi* api = d.corral();
    ASSERT_NE(api, nullptr);
    api->fermi_wave();
    const double conf0 = api->confinement();
    // P(r <= R): only the cos^2 tail past the fence is outside (0.7%).
    EXPECT_GT(conf0, 0.98);
    const std::vector<double> wave = relief(d);
    for (int t = 0; t < 30; ++t) {
        d.tick();
        d.run_frame();
    }
    EXPECT_GT(api->confinement(), 0.8 * conf0);
    // Confined is not stationary: the rings must stay where they are. Python
    // reference at t = 4.8: 0.97, against 0.69 with an antinode on the fence
    // (k_F R = j_{1,3}).
    constexpr double kSameShape = 0.9;
    const std::vector<double> later = relief(d);
    ASSERT_EQ(later.size(), wave.size());
    EXPECT_GT(shape_overlap(wave, later), kSameShape);

    // Control: a packet stays inside as well, but spreads (0.77 at t = 3.2).
    api->fire_packet();
    const std::vector<double> packet = relief(d);
    for (int t = 0; t < 20; ++t) {
        d.tick();
        d.run_frame();
    }
    EXPECT_GT(api->confinement(), 0.8);
    EXPECT_LT(shape_overlap(packet, relief(d)), kSameShape);
}

TEST(Corral2DDirector, RelaxationPacingIsDecoupledFromRealTimeScale) {
    ses_shell::Corral2DDirector d1;
    ses_shell::Corral2DDirector d16;
    ASSERT_TRUE(d1.corral()->relaxing());
    ASSERT_TRUE(d16.corral()->relaxing());
    d1.set_time_scale(1);
    d16.set_time_scale(16);
    d1.tick();
    d1.run_frame();
    d16.tick();
    d16.run_frame();
    EXPECT_DOUBLE_EQ(d1.corral()->confinement(), d16.corral()->confinement());
}

TEST(Corral2DDirector, SetRealTimeExitsRelaxationAndRestoresUnitScale) {
    ses_shell::Corral2DDirector d;
    ASSERT_TRUE(d.corral()->relaxing());
    d.set_time_scale(16);
    (void)d.take_title_dirty();
    d.set_real_time();
    EXPECT_FALSE(d.corral()->relaxing());
    EXPECT_EQ(d.time_scale(), 1);
    EXPECT_TRUE(d.take_title_dirty());
}

// The wave that leaked out must leave the box: the frame may not send it back
// over the ring. P(r <= R) at t = 4.8: 0.81 open, 0.51 with a 3-bohr sin^2 frame.
TEST(Corral2DDirector, OpenFrameDoesNotReturnTheFermiWave) {
    ses_shell::Corral2DDirector d;
    ses_shell::CorralApi* api = d.corral();
    ASSERT_NE(api, nullptr);
    api->set_radius(6.0);
    api->fermi_wave();
    for (int t = 0; t < 30; ++t) {
        d.tick();
        d.run_frame();
    }
    EXPECT_GT(api->confinement(), 0.72);
}

// A closed corral's standing wave has its node ON the fence (an antinode there
// is no mode: 0.06 of the centre density).
TEST(Corral2DDirector, FermiWaveHasItsNodeOnTheFence) {
    ses_shell::Corral2DDirector d;
    ses_shell::CorralApi* api = d.corral();
    ASSERT_NE(api, nullptr);
    api->fermi_wave();
    d.run_frame();
    double top = 0.0;
    double fence = 0.0;
    for (const ses::Vec3d& v : d.mesh().vertices) {
        top = std::max(top, v.z);
        if (std::abs(std::hypot(v.x, v.y) - api->radius()) < 0.05) {
            fence = std::max(fence, v.z);
        }
    }
    ASSERT_GT(top, 0.0);
    EXPECT_LT(fence, 5e-3 * top);
}

// The captured energy is the mode's, not that of the Dirichlet cut's step at
// r = R (which added ~0.3 of the J0 scale in kinetic energy).
TEST(Corral2DDirector, CapturedGroundEnergyIsTheModesOwn) {
    ses_shell::Corral2DDirector d;
    ses_shell::CorralApi* api = d.corral();
    ASSERT_NE(api, nullptr);
    api->set_radius(6.0);
    for (int t = 0; t < 400 && api->relaxing(); ++t) {
        d.tick();
        d.run_frame();
    }
    ASSERT_EQ(api->captured(), 1);
    const double r = api->radius();
    const double e_hard = 2.405 * 2.405 / (2.0 * api->mass() * r * r);
    EXPECT_GT(api->energy(0), e_hard);  // measured 1.108 of the J0 scale
    EXPECT_LT(api->energy(0), 1.15 * e_hard);

    // The next seed sits on no mirror line of the ring, so it overlaps BOTH
    // members of a degenerate pair (cos th, sin th): a y-even seed reached the
    // sin partner only by round-off, states later and out of energy order.
    api->relax_next();
    d.run_frame();  // redraw only: no tick
    double mx = 0.0;
    double my = 0.0;
    for (const ses::Vec3d& v : d.mesh().vertices) {
        mx += v.x * v.z;
        my += v.y * v.z;
    }
    EXPECT_GT(std::abs(my), 0.2 * std::abs(mx));
    EXPECT_GT(std::abs(mx), 0.2 * std::abs(my));
}

}  // namespace
