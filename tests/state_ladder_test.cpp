// Stepwise walk over a deflation chain's states (the benzene Excite /
// De-excite buttons) and the state names. Contract for
// scenario/src/state_ladder.ixx.

#include <gtest/gtest.h>

#include <array>
#include <string>

import ses.scenario.state_ladder;

namespace {

using ses_shell::ladder_certified;
using ses_shell::ladder_down;
using ses_shell::ladder_label;
using ses_shell::ladder_next;
using ses_shell::ladder_up;
using ses_shell::LadderCursor;
using ses_shell::LadderStep;
using ses_shell::z_parity_class;
using ses_shell::LadderTrack;
using ses_shell::ladder_track;
using ses_shell::awaits_relax;
using ses_shell::benzene_degenerate_pair;
using ses_shell::DegeneratePair;
using ses_shell::mirror_sector_id;
using ses_shell::pi_label;
using ses_shell::sector_awaits_relax;
using ses_shell::sector_certified;
using ses_shell::sector_next;
using ses_shell::track_certified;

constexpr int kCount = 12;

TEST(StateLadder, UpFromNothingAsksForTheGroundState) {
    const LadderStep s = ladder_up(-1, -1, kCount);
    EXPECT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 0);
}

TEST(StateLadder, UpStepsOneStateAboveTheOneOnScreen) {
    const LadderStep s = ladder_up(5, -1, kCount);
    EXPECT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 6);
}

TEST(StateLadder, UpIsRefusedAtTheTop) {
    EXPECT_FALSE(ladder_up(kCount - 1, -1, kCount).accepted);
    EXPECT_FALSE(ladder_up(-1, kCount - 1, kCount).accepted);
}

TEST(StateLadder, TheTopRungAndTheGroundCanBeReached) {
    const LadderStep top = ladder_up(kCount - 2, -1, kCount);
    EXPECT_TRUE(top.accepted);
    EXPECT_EQ(top.target, kCount - 1);
    const LadderStep ground = ladder_down(1, -1);
    EXPECT_TRUE(ground.accepted);
    EXPECT_EQ(ground.target, 0);
}

TEST(StateLadder, RepeatedUpDuringARelaxQueuesFromThePendingTop) {
    // Nothing on screen yet, chain already asked for state 2: the next
    // press must ask for 3, not for 0 again.
    const LadderStep s = ladder_up(-1, 2, kCount);
    EXPECT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 3);
    // A cached state on screen does not hold the queue back either.
    EXPECT_EQ(ladder_up(1, 4, kCount).target, 5);
}

TEST(StateLadder, DownStepsOneStateBelowTheOneOnScreen) {
    const LadderStep s = ladder_down(6, -1);
    EXPECT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 5);
}

TEST(StateLadder, DownIsRefusedAtTheGroundAndWithNothingShown) {
    EXPECT_FALSE(ladder_down(0, -1).accepted);
    EXPECT_FALSE(ladder_down(-1, -1).accepted);
    EXPECT_FALSE(ladder_down(-1, 0).accepted);
}

TEST(StateLadder, DownDuringARelaxLowersTheRequest) {
    const LadderStep s = ladder_down(-1, 3);
    EXPECT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 2);
}

TEST(StateLadder, TheChainRelaxesTheLowestMissingStateFirst) {
    std::array<bool, 6> prepared{};
    EXPECT_EQ(ladder_next(prepared, 4), 0);
    prepared[0] = prepared[1] = true;
    EXPECT_EQ(ladder_next(prepared, 4), 2);
    EXPECT_EQ(ladder_next(prepared, 2), 2);   // the requested rung itself
    EXPECT_EQ(ladder_next(prepared, 1), -1);  // everything asked for is there
    prepared[3] = true;                       // a hole below a cached state
    EXPECT_EQ(ladder_next(prepared, 3), 2);
    prepared[2] = true;
    EXPECT_EQ(ladder_next(prepared, 3), -1);
    EXPECT_EQ(ladder_next(prepared, 5), 4);
    EXPECT_EQ(ladder_next(prepared, 99), 4);  // want past the table
    prepared[4] = prepared[5] = true;
    EXPECT_EQ(ladder_next(prepared, 99), -1);
    prepared[5] = false;                      // the last entry of the table
    EXPECT_EQ(ladder_next(prepared, 5), 5);
    EXPECT_EQ(ladder_next(prepared, 99), 5);
}

TEST(StateLadder, ARungIsCertifiedOnlyIfEveryRungUnderItIs) {
    // A rung is relaxed orthogonal to the rungs under it: where one of them
    // missed its tolerance, the residual of the rungs above no longer speaks
    // for the full Hamiltonian.
    const std::array<bool, 5> met{true, true, false, true, true};
    EXPECT_TRUE(ladder_certified(met, 0));
    EXPECT_TRUE(ladder_certified(met, 1));
    EXPECT_FALSE(ladder_certified(met, 2));  // its own miss
    EXPECT_FALSE(ladder_certified(met, 3));  // inherited
    EXPECT_FALSE(ladder_certified(met, 4));
    const std::array<bool, 3> top_missed{true, true, false};
    EXPECT_TRUE(ladder_certified(top_missed, 1));  // a miss above is not its own
    EXPECT_FALSE(ladder_certified(top_missed, 2));
    const std::array<bool, 3> all{true, true, true};
    EXPECT_TRUE(ladder_certified(all, 2));
}

TEST(LadderCursor, BootShowsNothingAndNothingRuns) {
    const LadderCursor c;
    EXPECT_EQ(c.shown, -1);
    EXPECT_EQ(c.pending(), -1);
    EXPECT_EQ(c.up(kCount).target, 0);
    EXPECT_FALSE(c.down().accepted);
}

TEST(LadderCursor, ARelaxHidesTheShownStateUntilItLands) {
    LadderCursor c;
    c.request(2);
    c.relax_started(0);          // psi is the seed of state 0 now
    EXPECT_EQ(c.shown, -1);
    EXPECT_EQ(c.pending(), 2);   // the top asked for, not the one in flight
    EXPECT_EQ(c.target, 0);
    c.relax_landed();
    EXPECT_EQ(c.shown, 0);
    EXPECT_EQ(c.pending(), -1);
    c.relax_started(1);          // the chain climbs on
    EXPECT_EQ(c.shown, -1);
    EXPECT_EQ(c.pending(), 2);
    c.relax_landed();
    c.relax_started(2);
    c.relax_landed();
    EXPECT_EQ(c.shown, 2);
    EXPECT_EQ(c.pending(), -1);
}

TEST(LadderCursor, TheChainStartsTheLowestMissingRungOnce) {
    std::array<bool, 6> prepared{};
    LadderCursor c;
    c.request(3);
    EXPECT_EQ(c.next_relax(prepared), 0);
    c.relax_started(0);
    EXPECT_EQ(c.next_relax(prepared), -1);  // in flight: not started again
    c.request(5);                           // asked for more meanwhile
    EXPECT_EQ(c.next_relax(prepared), -1);
    prepared[0] = true;
    c.relax_landed();
    EXPECT_EQ(c.next_relax(prepared), 1);   // the chain climbs on
    c.relax_started(1);
    c.request(1);                           // down to the rung in flight
    EXPECT_EQ(c.next_relax(prepared), -1);
    c.request(4);                           // and above it again
    EXPECT_EQ(c.next_relax(prepared), -1);
    prepared[1] = true;
    c.relax_landed();
    c.request(1);                           // all of the request is cached
    EXPECT_EQ(c.next_relax(prepared), -1);
    c.request(2);
    EXPECT_EQ(c.next_relax(prepared), 2);
}

TEST(LadderCursor, RepeatedUpPressesQueueOneRungEach) {
    LadderCursor c;
    for (int press = 0; press < 7; ++press) {
        const LadderStep s = c.up(kCount);
        ASSERT_TRUE(s.accepted) << press;
        c.request(s.target);
        if (c.target < 0) {
            c.relax_started(0);  // the first press starts the chain
        }
    }
    EXPECT_EQ(c.want, 6);
    EXPECT_EQ(c.pending(), 6);
}

TEST(LadderCursor, RepeatedUpPressesStartOneRelax) {
    LadderCursor c;
    const std::array<bool, kCount> prepared{};
    int starts = 0;
    for (int press = 0; press < 7; ++press) {
        const LadderStep s = c.up(kCount);
        ASSERT_TRUE(s.accepted) << press;
        c.request(s.target);
        const int next = c.next_relax(prepared);
        if (next >= 0) {
            c.relax_started(next);
            ++starts;
        }
    }
    EXPECT_EQ(starts, 1);  // rung 0, by the first press
    EXPECT_EQ(c.target, 0);
    EXPECT_EQ(c.want, 6);
    EXPECT_EQ(c.pending(), 6);
}

TEST(LadderCursor, WalkingDownShowsEachCachedStateInTurn) {
    LadderCursor c;
    c.request(6);
    c.relax_started(6);
    c.relax_landed();
    for (int expect = 5; expect >= 0; --expect) {
        const LadderStep s = c.down();
        ASSERT_TRUE(s.accepted) << expect;
        ASSERT_EQ(s.target, expect);
        c.request(s.target);
        c.cached_shown(s.target);
        EXPECT_EQ(c.shown, expect);
    }
    EXPECT_FALSE(c.down().accepted);  // the ground state
}

TEST(LadderCursor, DownDuringARelaxStepsFromTheRequestedTop) {
    LadderCursor c;
    c.request(3);
    c.relax_started(0);          // nothing shown, climbing to 3
    const LadderStep s = c.down();
    ASSERT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 2);
}

TEST(LadderCursor, ShowingACachedStateDropsTheRelaxInFlight) {
    LadderCursor c;
    c.request(5);
    c.relax_started(3);
    c.request(1);
    c.cached_shown(1);
    EXPECT_EQ(c.shown, 1);
    EXPECT_EQ(c.pending(), -1);
    EXPECT_EQ(c.target, -1);
}

TEST(LadderCursor, AStoppedRelaxLeavesNothingShownAndNothingPending) {
    LadderCursor c;
    c.request(4);
    c.relax_started(4);
    c.relax_stopped();           // key 1, or a command that failed
    EXPECT_EQ(c.shown, -1);
    EXPECT_EQ(c.pending(), -1);
    // A relax that never started (no tables) leaves the picture alone.
    LadderCursor d;
    d.cached_shown(2);
    d.request(3);
    d.relax_stopped();
    EXPECT_EQ(d.shown, 2);
    EXPECT_EQ(d.pending(), -1);
}

TEST(LadderCursor, ACollapseOrARandomPacketIsNoStateOfTheLadder) {
    LadderCursor c;
    c.cached_shown(7);
    c.psi_replaced();
    EXPECT_EQ(c.shown, -1);
    EXPECT_EQ(c.pending(), -1);
    c.request(9);
    c.relax_started(8);
    c.psi_replaced();            // measured in mid-relax
    EXPECT_EQ(c.shown, -1);
    EXPECT_EQ(c.pending(), -1);
    EXPECT_FALSE(c.down().accepted);  // the dropped request is no rung
}

TEST(StateLadder, ParityClassNeedsANearlyPureState) {
    EXPECT_EQ(z_parity_class(1.0), 1);
    EXPECT_EQ(z_parity_class(0.95), 1);
    EXPECT_EQ(z_parity_class(-1.0), -1);
    EXPECT_EQ(z_parity_class(-0.95), -1);
    EXPECT_EQ(z_parity_class(0.0), 0);
    EXPECT_EQ(z_parity_class(0.5), 0);
    EXPECT_EQ(z_parity_class(-0.5), 0);
}

TEST(StateLadder, LabelsNameTheBandAndTheParity) {
    EXPECT_EQ(ladder_label(0, 6, 1, true), "C 1s core 1/6");
    EXPECT_EQ(ladder_label(5, 6, 1, true), "C 1s core 6/6");
    EXPECT_EQ(ladder_label(6, 6, 1, true), "valence 1 (sigma)");
    EXPECT_EQ(ladder_label(8, 6, -1, true), "valence 3 (pi)");
    EXPECT_EQ(ladder_label(7, 6, 0, true), "valence 2");
}

TEST(StateLadder, ARelaxThatMissedItsToleranceIsLabelledSo) {
    EXPECT_EQ(ladder_label(9, 6, 1, false), "valence 4 (sigma) ~unconverged");
    EXPECT_EQ(ladder_label(2, 6, 1, false), "C 1s core 3/6 ~unconverged");
}


// Two tracks of one chain (benzene): sigma rungs 0..11, then the z-odd (pi)
// rungs 12..17, deflated within their own track.
constexpr LadderTrack kSigma{0, 12};
constexpr LadderTrack kPi{12, 6};

TEST(LadderTrack, HoldsItsOwnRungsOnly) {
    EXPECT_TRUE(kPi.holds(12));
    EXPECT_TRUE(kPi.holds(17));
    EXPECT_FALSE(kPi.holds(11));
    EXPECT_FALSE(kPi.holds(18));
    EXPECT_TRUE(kSigma.holds(0));
    EXPECT_FALSE(kSigma.holds(12));
    EXPECT_FALSE(kSigma.holds(-1));
    EXPECT_EQ(ladder_track(3, 12, 6).base, 0);
    EXPECT_EQ(ladder_track(3, 12, 6).count, 12);
    EXPECT_EQ(ladder_track(12, 12, 6).base, 12);
    EXPECT_EQ(ladder_track(17, 12, 6).count, 6);
}

TEST(LadderTrack, UpEntersAtTheFirstRungAndStopsAtTheTop) {
    LadderCursor c;
    LadderStep s = c.up(kPi);
    ASSERT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 12);
    c.cached_shown(12);
    s = c.up(kPi);
    ASSERT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 13);
    c.cached_shown(17);
    EXPECT_FALSE(c.up(kPi).accepted);
    // A state of the other track counts as nothing shown.
    c.cached_shown(11);
    s = c.up(kPi);
    ASSERT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 12);
    EXPECT_FALSE(c.up(kSigma).accepted);  // the sigma top
}

TEST(LadderTrack, DownStopsAtTheFirstRungOfTheTrack) {
    LadderCursor c;
    c.cached_shown(13);
    LadderStep s = c.down(kPi);
    ASSERT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 12);
    c.cached_shown(12);
    EXPECT_FALSE(c.down(kPi).accepted);
    EXPECT_FALSE(c.down(kSigma).accepted);  // nothing of sigma on screen
}

TEST(LadderTrack, APendingTopOnTheTrackLeadsTheWalk) {
    LadderCursor c;
    c.request(14);
    c.relax_started(12);
    LadderStep s = c.up(kPi);
    ASSERT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 15);
    s = c.down(kPi);
    ASSERT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 13);
    s = c.up(kSigma);  // the pi top is no sigma rung
    ASSERT_TRUE(s.accepted);
    EXPECT_EQ(s.target, 0);
}

TEST(LadderTrack, ChainOrderStaysOnTheTrack) {
    std::array<bool, 18> prepared{};
    LadderCursor c;
    c.request(14);
    EXPECT_EQ(c.next_relax(prepared, kPi), 12);  // no sigma rung first
    prepared[12] = true;
    EXPECT_EQ(c.next_relax(prepared, kPi), 13);
    c.relax_started(13);
    EXPECT_EQ(c.next_relax(prepared, kPi), -1);  // in flight already
    prepared[13] = true;
    prepared[14] = true;
    c.relax_landed();
    EXPECT_EQ(c.next_relax(prepared, kPi), -1);  // all of it cached
    c.request(3);
    EXPECT_EQ(c.next_relax(prepared, kPi), -1);  // a sigma request
    EXPECT_EQ(c.next_relax(prepared, kSigma), 0);
    c.request(14);
    EXPECT_EQ(c.next_relax(prepared, kSigma), -1);  // a pi request
}

TEST(LadderTrack, TheVerdictLooksAtTheTrackItself) {
    std::array<bool, 18> met{};
    met.fill(true);
    met[4] = false;  // a sigma core missed its tolerance
    EXPECT_TRUE(track_certified(met, kPi, 14));
    EXPECT_FALSE(track_certified(met, kSigma, 6));
    EXPECT_TRUE(track_certified(met, kSigma, 3));
    met[13] = false;
    EXPECT_TRUE(track_certified(met, kPi, 12));
    EXPECT_FALSE(track_certified(met, kPi, 13));
    EXPECT_FALSE(track_certified(met, kPi, 17));
}

TEST(LadderTrack, ARungAwaitsTheRelaxOnlyOnTheTrackOfTheTop) {
    EXPECT_TRUE(awaits_relax(12, 14, kPi));
    EXPECT_TRUE(awaits_relax(14, 14, kPi));
    EXPECT_FALSE(awaits_relax(15, 14, kPi));
    EXPECT_FALSE(awaits_relax(3, 14, kSigma));
    EXPECT_FALSE(awaits_relax(13, -1, kPi));  // idle
    EXPECT_TRUE(awaits_relax(3, 5, kSigma));
    EXPECT_FALSE(awaits_relax(13, 5, kPi));
}

TEST(LadderTrack, PiRungsAreNamedByTheirPlaceInTheBand) {
    EXPECT_EQ(pi_label(0, true), "pi 1");
    EXPECT_EQ(pi_label(5, true), "pi 6");
    EXPECT_EQ(pi_label(2, false), "pi 3 ~unconverged");
}

// Benzene's 18 D2h mirror-sector IDs:
//   core 0..5:   +++, -++, +-+, --+, +++, -++
//   sigma 6..11: +++, -++, +-+, --+, +++, +-+
//   pi 12..17:   ++-, -+-, +--, ---, ++-, -+-
constexpr std::array<int, 18> kBenzeneSectors = {
    mirror_sector_id(1, 1, 1),   mirror_sector_id(-1, 1, 1),
    mirror_sector_id(1, -1, 1),  mirror_sector_id(-1, -1, 1),
    mirror_sector_id(1, 1, 1),   mirror_sector_id(-1, 1, 1),
    mirror_sector_id(1, 1, 1),   mirror_sector_id(-1, 1, 1),
    mirror_sector_id(1, -1, 1),  mirror_sector_id(-1, -1, 1),
    mirror_sector_id(1, 1, 1),   mirror_sector_id(1, -1, 1),
    mirror_sector_id(1, 1, -1),  mirror_sector_id(-1, 1, -1),
    mirror_sector_id(1, -1, -1), mirror_sector_id(-1, -1, -1),
    mirror_sector_id(1, 1, -1),  mirror_sector_id(-1, 1, -1),
};

TEST(SectorLadder, MirrorSectorIdBijectsTheEightParities) {
    std::array<bool, 8> seen{};
    for (int sx : {1, -1}) {
        for (int sy : {1, -1}) {
            for (int sz : {1, -1}) {
                const int id = mirror_sector_id(sx, sy, sz);
                ASSERT_GE(id, 0);
                ASSERT_LT(id, 8);
                EXPECT_FALSE(seen[static_cast<std::size_t>(id)]);
                seen[static_cast<std::size_t>(id)] = true;
            }
        }
    }
}

TEST(SectorLadder, RelaxesOnlyUnpreparedPrerequisitesInTheSameSector) {
    std::array<bool, 18> prepared{};

    // pi 4 (k = 15, sector ---) has zero lower states in its sector.
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kPi, 15), 15);

    // pi 6 (k = 17, sector -+-) needs only pi 2 (k = 13), skipping 12,14,15,16.
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kPi, 17), 13);
    prepared[13] = true;
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kPi, 17), 17);
    prepared[17] = true;
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kPi, 17), -1);

    // valence 4 (k = 9, sector --+) needs only core 4 (k = 3), not 0..8.
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kSigma, 9), 3);
    prepared[3] = true;
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kSigma, 9), 9);

    // valence 1 (k = 6, sector +++) walks 0 -> 4 -> 6, skipping 1, 2, 3, 5.
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kSigma, 6), 0);
    prepared[0] = true;
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kSigma, 6), 4);
    prepared[4] = true;
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kSigma, 6), 6);

    // valence 6 (k = 11, sector +-+) walks 2 -> 8 -> 11.
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kSigma, 11), 2);
    prepared[2] = true;
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kSigma, 11), 8);
    prepared[8] = true;
    EXPECT_EQ(sector_next(prepared, kBenzeneSectors, kSigma, 11), 11);
}

TEST(SectorLadder, KeepsSharedInFlightPrerequisiteAndPreemptsUnrelatedSector) {
    std::array<bool, 18> prepared{};
    LadderCursor c;

    // Requesting core 5 (4, +++) starts core 1 (0, +++).
    c.request(4);
    ASSERT_EQ(c.next_relax(prepared, kSigma, kBenzeneSectors), 0);
    c.relax_started(0);

    // Escalating to valence 1 (6, +++) shares the in-flight prerequisite 0.
    c.request(6);
    EXPECT_EQ(c.next_relax(prepared, kSigma, kBenzeneSectors), -1);

    // Switching to valence 4 (9, --+) preempts 0 in favor of core 4 (3, --+).
    c.request(9);
    EXPECT_EQ(c.next_relax(prepared, kSigma, kBenzeneSectors), 3);
}

TEST(SectorLadder, CertificationAndAwaitsRelaxAreScopedToTheTargetSector) {
    std::array<bool, 18> met{};
    // Only sector --+ rungs (3 and 9) converged; other sectors never ran.
    met[3] = true;
    met[9] = true;
    EXPECT_TRUE(sector_certified(met, kBenzeneSectors, kSigma, 9));
    met[3] = false;  // its own sector's core prerequisite missed tolerance
    EXPECT_FALSE(sector_certified(met, kBenzeneSectors, kSigma, 9));

    std::array<bool, 18> prepared{};
    // Pending pi 6 (17, -+-): only 13 and 17 await relaxation.
    for (int k = 12; k < 18; ++k) {
        const bool expect = (k == 13 || k == 17);
        EXPECT_EQ(sector_awaits_relax(prepared, kBenzeneSectors, kPi, 17, k),
                  expect)
            << "k=" << k;
    }
    prepared[13] = true;
    EXPECT_FALSE(sector_awaits_relax(prepared, kBenzeneSectors, kPi, 17, 13));
    EXPECT_TRUE(sector_awaits_relax(prepared, kBenzeneSectors, kPi, 17, 17));
}

TEST(BenzeneDegeneratePairs, MapsTheFourRingPairsAndRejectsCoresAndSinglets) {
    struct ExpectedPair {
        int first;
        int second;
        int index;
        const char* irrep;
    };
    constexpr std::array<ExpectedPair, 4> kExpected = {{
        {7, 8, 0, "e1u"},
        {9, 10, 1, "e2g"},
        {13, 14, 2, "e1g"},
        {15, 16, 3, "e2u"},
    }};

    for (const ExpectedPair& ep : kExpected) {
        for (int k : {ep.first, ep.second}) {
            const DegeneratePair p = benzene_degenerate_pair(k);
            ASSERT_TRUE(p.valid()) << "k=" << k;
            EXPECT_EQ(p.first, ep.first);
            EXPECT_EQ(p.second, ep.second);
            EXPECT_EQ(p.index, ep.index);
            EXPECT_STREQ(p.irrep, ep.irrep);
            EXPECT_TRUE(p.holds(ep.first));
            EXPECT_TRUE(p.holds(ep.second));
            EXPECT_FALSE(p.holds(ep.first - 1));
            EXPECT_EQ(p.partner(ep.first), ep.second);
            EXPECT_EQ(p.partner(ep.second), ep.first);
            EXPECT_EQ(p.partner(ep.first - 1), -1);
        }
    }

    for (int k : {-1, 0, 1, 2, 3, 4, 5, 6, 11, 12, 17, 18}) {
        const DegeneratePair p = benzene_degenerate_pair(k);
        EXPECT_FALSE(p.valid()) << "k=" << k;
        EXPECT_EQ(p.first, -1);
        EXPECT_EQ(p.second, -1);
        EXPECT_EQ(p.index, -1);
        EXPECT_FALSE(p.holds(k));
        EXPECT_EQ(p.partner(k), -1);
    }
}

}  // namespace
