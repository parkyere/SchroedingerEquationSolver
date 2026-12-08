// BenzeneDirector contracts on the CPU path (no engine is initialized here;
// needs the GPU-layer library ses_scenario): the ladder the panel walks, the
// state names, the keys and the nucleus balls.

#include <gtest/gtest.h>

#include <string>

import ses.scenario.molecule_director;
import ses.view_state;

namespace {

float luma(const ses_shell::SceneMarker& m) {
    return 0.2126f * m.r + 0.7152f * m.g + 0.0722f * m.b;
}

// One director for every contract: a 256^3 scene costs seconds.
//  - The ladder is the six carbon 1s cores and the six valence states above
//    them (the ring orbitals); a state has a name before it is relaxed, its
//    sigma / pi tag only afterwards.
//  - At boot the seed is on screen: nothing shown, nothing pending. The
//    chain is GPU-only, so on the CPU path a step is refused -- but E and D
//    are still the scene's keys (the panel buttons read "(E)" and "(D)").
//  - A carbon ball stays inside the 1s core's median radius 1.337 / Z bohr
//    (a ball larger than the orbital hides the state it marks), hydrogen is
//    the smaller and brighter one, and both are translucent by default.
//  - The opacity dial clamps and reaches the marker list.
TEST(BenzeneDirector, LadderNamesKeysAndBallsOnTheCpuPath) {
    ses_shell::BenzeneDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    ASSERT_EQ(ml->state_count(), 12);
    EXPECT_STREQ(ml->orbital_label(0), "C 1s core 1/6");
    EXPECT_STREQ(ml->orbital_label(5), "C 1s core 6/6");
    EXPECT_STREQ(ml->orbital_label(6), "valence 1");
    EXPECT_STREQ(ml->orbital_label(11), "valence 6");

    EXPECT_EQ(ml->shown(), -1);
    EXPECT_EQ(ml->pending(), -1);
    EXPECT_FALSE(ml->excite(ses_shell::Rung::Up));
    EXPECT_FALSE(ml->excite(ses_shell::Rung::Down));
    EXPECT_TRUE(d.handle_key('E'));
    EXPECT_TRUE(d.handle_key('D'));
    EXPECT_NE(d.title_text().find("E/D"), std::string::npos) << d.title_text();

    ASSERT_EQ(d.marker_count(), 12);
    const ses_shell::SceneMarker carbon = d.marker(0);
    const ses_shell::SceneMarker hydrogen = d.marker(6);
    EXPECT_GT(carbon.radius, 0.0f);
    EXPECT_LT(carbon.radius, 1.337f / 6.0f);
    EXPECT_LT(hydrogen.radius, carbon.radius);
    EXPECT_GT(luma(hydrogen) - luma(carbon), 0.3f);
    EXPECT_GT(luma(carbon), 0.3f);  // still there over the dark background
    for (int i = 0; i < 12; ++i) {
        EXPECT_GT(d.marker(i).opacity, 0.0f) << i;
        EXPECT_LT(d.marker(i).opacity, 1.0f) << i;
    }
    EXPECT_FLOAT_EQ(d.marker(0).opacity,
                    static_cast<float>(ml->marker_opacity()));

    ml->set_marker_opacity(7.0);
    EXPECT_DOUBLE_EQ(ml->marker_opacity(), 1.0);
    EXPECT_FLOAT_EQ(d.marker(3).opacity, 1.0f);
    ml->set_marker_opacity(0.0);
    EXPECT_DOUBLE_EQ(ml->marker_opacity(), ses::kMarkerOpacityMin);
    EXPECT_FLOAT_EQ(d.marker(9).opacity,
                    static_cast<float>(ses::kMarkerOpacityMin));
    EXPECT_DOUBLE_EQ(ml->marker_opacity(), 0.0);
    EXPECT_FLOAT_EQ(d.marker(9).opacity, 0.0f);
    ml->set_marker_opacity(0.5);
    ml->set_marker_opacity(-1.0);
    EXPECT_DOUBLE_EQ(ml->marker_opacity(), 0.0);
    EXPECT_FLOAT_EQ(d.marker(9).opacity, 0.0f);
}


// The pi chain: six z-odd rungs after the twelve sigma ones, with names
// before they are relaxed; GPU-only like the sigma chain. The parity probe
// reads the CPU truth (the boot seed is even about the molecular plane).
TEST(BenzeneDirector, PiChainOnTheCpuPath) {
    ses_shell::BenzeneDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    ASSERT_EQ(ml->state_count(), 12);
    ASSERT_EQ(ml->pi_count(), 6);
    EXPECT_STREQ(ml->orbital_label(12), "pi 1");
    EXPECT_STREQ(ml->orbital_label(17), "pi 6");
    EXPECT_STREQ(ml->orbital_label(18), "");
    EXPECT_FALSE(ml->prepared(12));
    EXPECT_EQ(ml->energy(12), 0.0);
    EXPECT_FALSE(ml->converged(12));
    ml->prepare(12);
    EXPECT_EQ(ml->pending(), -1);
    EXPECT_EQ(ml->shown(), -1);
    EXPECT_GT(ml->mirror_parity(2), 0.99);
}

}  // namespace
