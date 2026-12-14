// QPC conductance staircase: transverse modes open every lambda/2 = pi/k0 of
// gap width; a y-even front feeds every other one. Right-cap flux = transmission.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <vector>

import ses.scenario.qpc2d_director;
import ses.field;
import ses.grid;
import ses.potential;
import ses.propagator;

namespace {

TEST(Qpc2d, TransmissionClimbsTheModeStaircase) {
    const ses::Grid3D g{ses::Grid1D{-30.0, 30.0, 256},
                        ses::Grid1D{-20.0, 20.0, 128},
                        ses::Grid1D{0.0, 2.0, 1}};
    const double k0 = 1.0;  // even-mode thresholds 2.42, 8.70
    const double dt = 0.01;
    const std::vector<double> cap = ses::quadratic_cap_mask(g, 5.0, 4.0, dt);
    auto transmission = [&](double gap) {
        const std::vector<double> v =
            ses_shell::qpc_potential(g, gap, 0.0, 1.5, 40.0, 0.8);
        const ses::SplitOperator3D prop{g, v, dt};
        ses::Field3D psi{g};
        for (int j = 0; j < g.y.n; ++j) {
            const double y = g.y.coord(j);
            for (int i = 0; i < g.x.n; ++i) {
                const double x = g.x.coord(i);
                const double dx0 = x + 18.0;
                psi(i, j, 0) =
                    std::exp(-dx0 * dx0 / (4.0 * 4.0 * 4.0) -
                             y * y / (4.0 * 8.0 * 8.0)) *
                    std::complex<double>{std::cos(k0 * x),
                                         std::sin(k0 * x)};
            }
        }
        ses::normalize(psi);
        const double cell = g.cell_volume();
        double transmitted = 0.0;
        for (int s = 0; s < 5000; ++s) {  // t = 50: transit + tail
            prop.step(psi, 1);
            for (int j = 0; j < g.y.n; ++j) {
                for (int i = 0; i < g.x.n; ++i) {
                    const std::size_t c =
                        static_cast<std::size_t>(g.flat(i, j, 0));
                    const double m = cap[c];
                    if (m < 1.0 && g.x.coord(i) > 1.5) {
                        transmitted +=
                            std::norm(psi.data()[c]) * (1.0 - m * m) * cell;
                    }
                    psi.data()[c] *= m;
                }
            }
        }
        return transmitted;
    };
    const double t_closed = transmission(2.0);
    const double t_one = transmission(4.5);
    const double t_plateau = transmission(5.5);
    const double t_two = transmission(8.0);
    std::printf("qpc: T(2.0) %.4f, T(4.5) %.4f, T(5.5) %.4f, T(8.0) %.4f\n",
                t_closed, t_one, t_plateau, t_two);
    EXPECT_LT(t_closed, 0.25 * t_one);
    EXPECT_GT(t_one, 0.02);
    EXPECT_LT(std::abs(t_plateau - t_one),
              0.35 * t_one);
    EXPECT_GT(t_two, 1.4 * t_one);
    // Flux per unit width FALLS on a plateau; a classical slit (T ~ w) keeps it
    // constant, a mode opening between 5.5 and 8.0 would lift it. Measured
    // T/w = 0.0389, 0.0356, 0.0332.
    EXPECT_LT(t_plateau / 5.5, 0.95 * t_one / 4.5);
    EXPECT_LT(t_two / 8.0, 0.97 * t_plateau / 5.5);
}

// The packet is even in y, so it feeds the odd modes only; the sin^2 lip opens
// them at w = 2.42 and 8.70 (hard walls: pi and 3 pi).
TEST(Qpc2d, OpenChannelsCountsTheEvenModesOfTheLippedGap) {
    ses_shell::Qpc2DDirector d;
    ses_shell::QpcApi* qp = d.qpc();
    ASSERT_NE(qp, nullptr);
    struct Case {
        double gap;
        int channels;
    };
    for (const Case& c : {Case{2.0, 0}, Case{3.0, 1}, Case{4.5, 1},
                          Case{8.0, 1}, Case{9.0, 2}}) {
        qp->set_gap(c.gap);
        EXPECT_EQ(qp->open_channels(), c.channels) << "gap " << c.gap;
    }
}

}  // namespace
