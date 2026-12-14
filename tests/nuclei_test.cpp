// The Coulomb scenes tell their nuclei to the emitted-power readout: the list
// must be the one their potential was built from.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

import ses.grid;
import ses.potential;
import ses.scenario.base_director;
import ses.scenario.harmonic_director;
import ses.scenario.hydrogen_director;
import ses.scenario.molecule_director;
import ses.scenario.rutherford3d_director;
import ses.vec;

namespace {

// Never instantiated: names protected members through a derived class.
struct NucleiProbe : ses_shell::BaseDirector {
    static std::vector<ses::Nucleus> listed(const ses_shell::BaseDirector& d) {
        return (d.*(&NucleiProbe::nuclei))();
    }
    static const std::vector<double>& potential(
        const ses_shell::BaseDirector& d) {
        return (d.*(&NucleiProbe::sim_)).potential();
    }
};

// V of the listed nuclei against the scene's, capped where the scene caps its
// own, on every 1009th cell.
void expect_nuclei_make_v(const ses_shell::BaseDirector& d, std::size_t count,
                          double cap) {
    const std::vector<ses::Nucleus> nuclei = NucleiProbe::listed(d);
    ASSERT_EQ(nuclei.size(), count);
    const ses::Grid3D& g = d.grid();
    const std::vector<double>& v = NucleiProbe::potential(d);
    double worst = 0.0;
    double deepest = 0.0;
    for (int i = 0; i < g.size(); i += 1009) {
        const ses::Vec3d r{g.x.coord(i % g.x.n), g.y.coord(i / g.x.n % g.y.n),
                           g.z.coord(i / (g.x.n * g.y.n))};
        double sum = 0.0;
        for (const ses::Nucleus& a : nuclei) {
            sum -= a.z * ses::band_limited_coulomb(ses::length(r - a.at),
                                                   g.x.spacing());
        }
        const double own = v[static_cast<std::size_t>(i)];
        worst = std::max(worst, std::abs(std::clamp(sum, -cap, cap) - own));
        deepest = std::max(deepest, std::abs(own));
    }
    EXPECT_LT(worst, 1e-9 * std::max(1.0, deepest));
    EXPECT_GT(deepest, 0.01);
}

TEST(Nuclei, AreTheOnesThePotentialWasBuiltFrom) {
    const double none = 1e300;
    {
        SCOPED_TRACE("hydrogen");
        expect_nuclei_make_v(ses_shell::HydrogenDirector{}, 1, none);
    }
    {
        SCOPED_TRACE("H2+");
        expect_nuclei_make_v(ses_shell::H2PlusDirector{}, 2, none);
    }
    {
        SCOPED_TRACE("benzene");
        expect_nuclei_make_v(ses_shell::BenzeneDirector{}, 12, none);
    }
    {
        SCOPED_TRACE("Rutherford");
        expect_nuclei_make_v(
            ses_shell::Rutherford3DDirector{}, 1,
            2.0 * ses_shell::kRu3dMaxKickPhase / ses_shell::kRu3dDt);
    }
}

TEST(Nuclei, ATrapHasNone) {
    EXPECT_TRUE(NucleiProbe::listed(ses_shell::HarmonicDirector{}).empty());
}

}  // namespace
