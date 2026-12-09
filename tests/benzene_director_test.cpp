// BenzeneDirector contracts on the CPU path (no engine is initialized here;
// needs the GPU-layer library ses_scenario): the ladder the panel walks, the
// state names, the keys and the nucleus balls.

#include <gtest/gtest.h>

#include <cmath>
#include <optional>
#include <string>
#include <vector>

import ses.field;
import ses.lcao;
import ses.observables;
import ses.scenario.molecule_director;
import ses.vec;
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

// Every rung of stripped benzene is wired to its exact D2h mirror sector and
// seeds relaxation with its normalized 1st-order LCAO molecular orbital (not a
// lopsided single-quadrant Gaussian blob).
TEST(BenzeneDirector, EveryRungSeedsWithSectorPureFirstOrderLcaoOrbital) {
    ses_shell::BenzeneDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    const int total = ml->state_count() + ml->pi_count();
    ASSERT_EQ(total, ses::kBenzeneOrbitals);
    for (int k = 0; k < total; ++k) {
        EXPECT_FALSE(ml->awaits_relax(k)) << "k=" << k;
        const std::optional<ses::MirrorSector> sec = d.orbital_sector(k);
        ASSERT_TRUE(sec.has_value()) << "k=" << k;
        const ses::BenzeneOrbitalSpec spec = ses::benzene_orbital_spec(k);
        EXPECT_EQ(sec->sx, spec.sector.sx) << "k=" << k;
        EXPECT_EQ(sec->sy, spec.sector.sy) << "k=" << k;
        EXPECT_EQ(sec->sz, spec.sector.sz) << "k=" << k;
    }

    std::vector<ses::Vec3d> carbons;
    carbons.reserve(6);
    for (int i = 0; i < 6; ++i) {
        const ses_shell::SceneMarker m = d.marker(i);
        carbons.push_back({m.x, m.y, m.z});
    }

    // Spot-check core 1 (0), sigma a1g (6), sigma b2u (11), pi a2u (12),
    // and pi e2u (15) on the director's live 256^3 grid.
    for (int k : {0, 6, 11, 12, 15}) {
        const ses::BenzeneOrbitalSpec spec = ses::benzene_orbital_spec(k);
        const ses::Field3D seed = d.orbital_seed(k);
        EXPECT_NEAR(ses::norm_sq(seed), 1.0, 1e-12) << "k=" << k;
        EXPECT_NEAR(ses::mirror_parity(seed, 0),
                    static_cast<double>(spec.sector.sx), 1e-12)
            << "k=" << k;
        EXPECT_NEAR(ses::mirror_parity(seed, 1),
                    static_cast<double>(spec.sector.sy), 1e-12)
            << "k=" << k;
        EXPECT_NEAR(ses::mirror_parity(seed, 2),
                    static_cast<double>(spec.sector.sz), 1e-12)
            << "k=" << k;

        const double near_c = ses::probability_near(seed, carbons, 0.55);
        if (k == 0) {
            EXPECT_GT(near_c, 0.85);
        } else {
            EXPECT_LT(near_c, 0.40) << "k=" << k;
        }
    }
}

// Restored exact D6h nuclear hexagon (no lattice snapping) and CPU-path
// contracts for <Lz> and chiral ring-current superpositions.
TEST(BenzeneDirector, ExactD6hHexagonGeometryAndChiralControlsOnTheCpuPath) {
    ses_shell::BenzeneDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);
    ASSERT_EQ(d.marker_count(), 12);

    constexpr double kRc = 2.63;
    constexpr double kCh = 2.06;
    constexpr double kRh = kRc + kCh;
    const double half = 0.5;
    const double s3 = 0.5 * std::sqrt(3.0);
    const ses::Vec3d unit_hex[6] = {
        {1.0, 0.0, 0.0},   {half, s3, 0.0},   {-half, s3, 0.0},
        {-1.0, 0.0, 0.0},  {-half, -s3, 0.0}, {half, -s3, 0.0},
    };

    std::vector<ses::Vec3d> exact_centers;
    exact_centers.reserve(12);
    double exact_q[12]{};
    for (int i = 0; i < 6; ++i) {
        exact_centers.push_back(kRc * unit_hex[i]);
        exact_q[i] = 6.0;
    }
    for (int i = 0; i < 6; ++i) {
        exact_centers.push_back(kRh * unit_hex[i]);
        exact_q[6 + i] = 1.0;
    }

    // All 6 carbons sit at exact radius 2.63 bohr with uniform 2.63 bohr C-C
    // bonds; all 6 hydrogens sit at exact radius 4.69 bohr with 2.06 bohr C-H
    // bonds (lattice snapping previously distorted radii to 2.6048 / 4.6631).
    for (int i = 0; i < 6; ++i) {
        const ses_shell::SceneMarker cm = d.marker(i);
        const ses_shell::SceneMarker cm_next = d.marker((i + 1) % 6);
        const ses_shell::SceneMarker hm = d.marker(6 + i);
        EXPECT_FLOAT_EQ(cm.z, 0.0f);
        EXPECT_FLOAT_EQ(hm.z, 0.0f);
        EXPECT_NEAR(std::hypot(cm.x, cm.y), kRc, 1e-5) << "C" << i;
        EXPECT_NEAR(std::hypot(hm.x, hm.y), kRh, 1e-5) << "H" << i;
        EXPECT_NEAR(std::hypot(cm_next.x - cm.x, cm_next.y - cm.y), kRc, 1e-5)
            << "C-C " << i;
        EXPECT_NEAR(std::hypot(hm.x - cm.x, hm.y - cm.y), kCh, 1e-5)
            << "C-H " << i;
    }

    // Nuclear repulsion proves the physics potential centers() are exact D6h too.
    double expected_repulsion = 0.0;
    for (std::size_t i = 0; i < 12; ++i) {
        for (std::size_t j = i + 1; j < 12; ++j) {
            expected_repulsion +=
                exact_q[i] * exact_q[j] /
                ses::length(exact_centers[i] - exact_centers[j]);
        }
    }
    EXPECT_NEAR(ml->nuclear_repulsion(), expected_repulsion, 1e-10);

    // Real boot wavepacket has <Lz> == 0 and no active/pending chiral pair.
    EXPECT_NEAR(ml->mean_lz(), 0.0, 1e-13);
    EXPECT_DOUBLE_EQ(ml->live_lz(), 0.0);
    EXPECT_EQ(ml->chiral_pair_base(), -1);
    EXPECT_EQ(ml->chiral_sign(), 0);
    EXPECT_EQ(ml->pending_chiral_sign(), 0);

    // Singlets, zero chirality, and CPU-only chiral requests are refused;
    // hotkeys C and V are claimed by the benzene director.
    EXPECT_FALSE(ml->prepare_chiral(6, +1));
    EXPECT_FALSE(ml->prepare_chiral(12, -1));
    EXPECT_FALSE(ml->prepare_chiral(13, 0));
    EXPECT_FALSE(ml->prepare_chiral(13, +1));
    EXPECT_FALSE(ml->set_chiral(+1));
    EXPECT_FALSE(ml->set_chiral(-1));
    EXPECT_TRUE(d.handle_key('C'));
    EXPECT_TRUE(d.handle_key('V'));
}

}  // namespace
