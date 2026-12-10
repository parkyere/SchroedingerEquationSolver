// H2PlusDirector contracts on the CPU path (no engine is initialized here;
// needs the GPU-layer library ses_scenario).

#include <gtest/gtest.h>

#include <string>

import ses.scenario.molecule_director;

namespace {

// One director for the three label contracts: a 256^3 scene costs seconds.
//  - At boot the CPU path shows make()'s Gaussian seed: the title must not
//    claim an atlas orbital (the GPU path prepares 1sigma_g in on_gpu_ready).
//    The atlas is loaded first, as the panel does every frame through
//    state_count(): with it still empty the title has no name to print and
//    the check would pass for the wrong reason.
//  - A prepared orbital is named.
//  - A position measurement collapses it into a packet: the name goes. (It
//    also decides what a device-loss fallback restores -- a kept index would
//    put the orbital back over the measured packet.)
TEST(H2PlusDirector, TheTitleNamesAnOrbitalOnlyWhileOneIsShown) {
    ses_shell::H2PlusDirector d;
    const auto names_an_orbital = [&d] {
        return d.title_text().find("showing") != std::string::npos;
    };
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);
    ASSERT_GT(ml->state_count(), 2);  // loads the atlas
    EXPECT_FALSE(names_an_orbital()) << d.title_text();

    ml->prepare(2);
    EXPECT_TRUE(names_an_orbital()) << d.title_text();

    d.measure_now();
    EXPECT_FALSE(names_an_orbital()) << d.title_text();
}

TEST(H2PlusDirector, ShownAndPreparedQueriesTrackPreparedOrbital) {
    ses_shell::H2PlusDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);
    ASSERT_GT(ml->state_count(), 2);
    EXPECT_EQ(ml->shown(), -1);

    ml->prepare(2);
    EXPECT_EQ(ml->shown(), 2);
    EXPECT_TRUE(ml->prepared(2));

    d.measure_now();
    EXPECT_EQ(ml->shown(), -1);
}

}  // namespace
