// DoubleSlit2DDirector contracts (needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

import ses.potential;
import ses.scenario;
import ses.scenario.doubleslit2d_director;

namespace {

struct P3 {
    float x, y, z;
};

// The solenoid overlay ends in its flux arrow: tail, tip, left barb, tip,
// right barb (the core circle comes first).
struct Arrow {
    P3 tail, tip, left, right;
};
Arrow solenoid_arrow(const ses_shell::DoubleSlit2DDirector& d) {
    const ses_shell::OverlayCurve c = d.overlay_curve(1);
    const auto at = [&c](int i) {
        return P3{c.xyz[3 * i], c.xyz[3 * i + 1], c.xyz[3 * i + 2]};
    };
    const int n = c.count;
    return {at(n - 5), at(n - 4), at(n - 3), at(n - 1)};
}

// Signed arrow length is 5 Phi / 2 pi; with no flux there is no direction to
// show, so no arrowhead may be drawn (it used to point up at Phi = 0).
TEST(DoubleSlit2DDirector, SolenoidArrowHasNoHeadWithoutFlux) {
    ses_shell::DoubleSlit2DDirector d;
    ASSERT_EQ(d.slit()->flux(), 0.0);
    const Arrow a = solenoid_arrow(d);
    EXPECT_EQ(a.tip.z, 0.0f);
    for (const P3& barb : {a.left, a.right}) {
        EXPECT_FLOAT_EQ(barb.x, a.tip.x);
        EXPECT_FLOAT_EQ(barb.z, a.tip.z);
    }
}

// The head may not be longer than the shaft: for a small flux its base used
// to sit 0.4 bohr on the far side of the tail.
TEST(DoubleSlit2DDirector, SolenoidArrowHeadStaysOnTheShaft) {
    ses_shell::DoubleSlit2DDirector d;
    for (const double phi : {0.3, -0.3}) {
        d.slit()->set_flux(phi);
        const Arrow a = solenoid_arrow(d);
        const float len = a.tip.z - a.tail.z;
        ASSERT_NE(len, 0.0f);
        for (const P3& barb : {a.left, a.right}) {
            const float along = (barb.z - a.tail.z) / len;  // 0 tail .. 1 tip
            EXPECT_GE(along, 0.0f) << "Phi = " << phi;
            EXPECT_LE(along, 1.0f) << "Phi = " << phi;
        }
    }
}

// A full flux quantum keeps the established look: 5 bohr shaft, head base at
// len - 0.18 len - 0.6, barbs 0.8 bohr out.
TEST(DoubleSlit2DDirector, SolenoidArrowAtOneFluxQuantum) {
    ses_shell::DoubleSlit2DDirector d;
    d.slit()->set_flux(2.0 * std::numbers::pi);
    const Arrow a = solenoid_arrow(d);
    EXPECT_NEAR(a.tip.z, 5.0f, 1e-4f);
    EXPECT_NEAR(a.left.z, 3.5f, 1e-4f);
    EXPECT_NEAR(a.right.z, 3.5f, 1e-4f);
    EXPECT_NEAR(a.tip.x - a.left.x, 0.8f, 1e-4f);
    EXPECT_NEAR(a.right.x - a.tip.x, 0.8f, 1e-4f);
}

// Key 2 / "Fire electron": one more shot on the SAME screen. Only R and an
// edit of the geometry or the flux wipe it.
TEST(DoubleSlit2DDirector, FireKeyKeepsTheAccumulatedScreen) {
    ses_shell::DoubleSlit2DDirector d;
    d.tick();
    d.run_frame();
    const double seen = d.slit()->screen_at(0.0);
    ASSERT_GT(seen, 0.0);  // the launch tail
    ASSERT_TRUE(d.handle_key('2'));
    EXPECT_EQ(d.slit()->screen_at(0.0), seen);
    EXPECT_NE(d.title_text().find("shot 2"), std::string::npos)
        << d.title_text();
    // A drag held in the clamped range sets the value it already has: no edit.
    d.slit()->set_separation(d.slit()->separation());
    d.slit()->set_width(d.slit()->width());
    EXPECT_EQ(d.slit()->screen_at(0.0), seen);
    d.reset_simulation();
    EXPECT_EQ(d.slit()->screen_at(0.0), 0.0);
    EXPECT_NE(d.title_text().find("shot 1"), std::string::npos);
}

// What the right-hand CAP has taken was transmitted: the readout may not fall
// back to 0 as the lobe leaves the box.
TEST(DoubleSlit2DDirector, TransmittedFractionKeepsWhatTheAbsorberTook) {
    ses_shell::DoubleSlit2DDirector d;
    d.set_time_scale(16);
    double top = 0.0;
    while (d.sim_time() < 110.0) {
        d.tick();
        d.run_frame();
        top = std::max(top, d.slit()->transmitted_fraction());
    }
    EXPECT_GT(top, 0.01);
    EXPECT_LT(top, 1.0);
    EXPECT_GT(d.slit()->transmitted_fraction(), 0.99 * top);
    // A new electron starts its own count.
    d.slit()->refire();
    EXPECT_LT(d.slit()->transmitted_fraction(), 1e-3);
}

// The absorbed share comes from the batch ends alone (the GPU path has nothing
// else): it must match the per-step tally to the 0.1 % the panel shows, up to
// the x16 batch.
TEST(DoubleSlit2DDirector, BatchEndQuadratureMatchesThePerStepTally) {
    const ses::Grid3D g{ses::Grid1D{-60.0, 60.0, 256},
                        ses::Grid1D{-30.0, 30.0, 64},
                        ses::Grid1D{-1.0, 1.0, 1}};
    const std::vector<double> mask = ses::quadratic_cap_mask(
        g, ses_shell::kDs2dAbsorb, ses_shell::kDs2dAbsorbW0,
        ses_shell::kDs2dDt);
    const ses::PeierlsLattice2D prop{
        g, std::vector<double>(static_cast<std::size_t>(g.size()), 0.0),
        ses_shell::kDs2dDt};
    const double cut = ses_shell::kDs2dWallHi;
    ses::Field3D psi{g};
    for (int j = 0; j < g.y.n; ++j) {
        for (int i = 0; i < g.x.n; ++i) {
            const double dx = g.x.coord(i) - 15.0;
            const double y = g.y.coord(j);
            psi(i, j, 0) = std::exp(-(dx * dx + y * y) / (4.0 * 5.0 * 5.0)) *
                           std::polar(1.0, ses_shell::kDs2dK0 * dx);
        }
    }
    ses::normalize(psi);
    struct Tally {
        int batch;
        double sum;
        double last;
    };
    Tally tallies[] = {{16, 0.0, 0.0}, {256, 0.0, 0.0}};
    double exact = 0.0;
    for (int s = 1; s <= 6144; ++s) {
        prop.step(psi);
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const double m =
                    mask[static_cast<std::size_t>(g.flat(i, j, 0))];
                if (g.x.coord(i) > cut) {
                    exact += std::norm(psi(i, j, 0)) * (1.0 - m * m) *
                             g.cell_volume();
                }
                psi(i, j, 0) *= m;
            }
        }
        for (Tally& t : tallies) {
            if (s % t.batch == 0) {
                const double fn = ses_shell::cap_loss_right(psi, mask, cut);
                t.sum += ses_shell::batch_sum(t.last, fn, t.batch);
                t.last = fn;
            }
        }
    }
    EXPECT_GT(exact, 0.7);
    for (const Tally& t : tallies) {
        EXPECT_NEAR(t.sum, exact, 5e-4) << "batch " << t.batch;
    }
}

}  // namespace
