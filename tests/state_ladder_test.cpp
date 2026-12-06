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

}  // namespace
