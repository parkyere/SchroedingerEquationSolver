// Panel decisions (scenario/src/panel_model.ixx): slider edits, the window
// height, the spectrum strip, sentinel text. Contract for what app.imgui_ui
// shows and applies.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <vector>

import ses.scenario.panel_model;

namespace {

using ses_shell::PanelHeight;
using ses_shell::SliderApply;
using ses_shell::SliderHold;
using ses_shell::StripLevels;

constexpr unsigned kId = 7;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

// One slider over a director value. ImGui contract (SliderBehavior): while the
// button is down the widget leaves the cursor's value, whatever it was given.
struct Rig {
    SliderApply apply;
    SliderHold hold{};

    float seed(float truth) const { return hold.seed(kId, truth); }
    std::optional<double> drag(float truth, float cursor) {
        return hold.settle(apply, kId, truth, cursor, true, false);
    }
    std::optional<double> release(float truth) {
        return hold.settle(apply, kId, truth, seed(truth), false, true);
    }
};

// The Controls window over a content of some height. ImGui contract: the
// window takes the height it is given, 32 at least and `longest` at most; an
// edge the user holds stays under the cursor within those limits.
struct Window {
    PanelHeight height{};
    float drawn = 0.0f;

    void frame(float content, float room, float cursor = 0.0f) {
        const bool held = cursor > 0.0f;
        const float wanted = held ? cursor : height.given;
        drawn = std::max(32.0f, std::min(wanted, height.longest));
        height.settle(drawn, content, room, held);
    }

    // Nobody holds it: the first frame measures, the next one fits.
    float at_rest(float content, float room) {
        frame(content, room);
        frame(content, room);
        return drawn;
    }
};

TEST(PanelHeight, FollowsTheContentBothWays) {
    Window w;
    for (const float content : {195.0f, 299.0f, 1128.0f, 61.0f}) {
        EXPECT_EQ(w.at_rest(content, 2000.0f), content);
        EXPECT_FALSE(w.height.scrolls);
    }
}

TEST(PanelHeight, StopsAtTheScreenEdgeAndScrolls) {
    Window w;
    EXPECT_EQ(w.at_rest(900.0f, 752.0f), 752.0f);
    EXPECT_TRUE(w.height.scrolls);
    EXPECT_EQ(w.at_rest(900.0f, 290.0f), 290.0f);
    EXPECT_EQ(w.at_rest(900.0f, 1384.0f), 900.0f);
    EXPECT_FALSE(w.height.scrolls);
}

TEST(PanelHeight, AHeightDraggedShorterStays) {
    Window w;
    w.at_rest(325.0f, 752.0f);
    w.frame(325.0f, 752.0f, 225.0f);
    EXPECT_TRUE(w.height.scrolls);
    for (const float content : {325.0f, 348.0f, 312.0f}) {
        EXPECT_EQ(w.at_rest(content, 752.0f), 225.0f);
        EXPECT_TRUE(w.height.scrolls);
    }
    // A scene with less to show and the edge of the screen only hide it.
    EXPECT_EQ(w.at_rest(120.0f, 752.0f), 120.0f);
    EXPECT_FALSE(w.height.scrolls);
    EXPECT_EQ(w.at_rest(325.0f, 104.0f), 104.0f);
    EXPECT_EQ(w.at_rest(325.0f, 11.0f), 32.0f);
    EXPECT_EQ(w.at_rest(325.0f, 752.0f), 225.0f);
}

// What the user meant by letting go there: a height, the end of the content
// or, with the corner grip, only a width. A narrower text takes more lines, a
// wider one fewer.
TEST(PanelHeight, LettingGoSetsAHeightOnlyWhereMeant) {
    constexpr float kFollows = 1000.0f;
    struct Drag {
        float own;      // height dragged to before, 0 = none
        float content;  // when the edge is taken
        float room;
        float later;    // content while it is held
        float cursor;   // where it is let go
        float after;    // height over a longer content on a tall screen
    };
    for (const Drag& d : {
             // Up to 20 px shorter is the drift of a hand.
             Drag{0.0f, 325.0f, 752.0f, 325.0f, 310.0f, kFollows},
             Drag{0.0f, 325.0f, 752.0f, 325.0f, 295.0f, 295.0f},
             Drag{0.0f, 900.0f, 752.0f, 900.0f, 720.0f, 720.0f},
             Drag{0.0f, 258.0f, 752.0f, 336.0f, 243.0f, kFollows},
             Drag{0.0f, 336.0f, 752.0f, 310.0f, 300.0f, kFollows},
             // Their own height is in hand: every px counts.
             Drag{225.0f, 325.0f, 752.0f, 325.0f, 228.0f, 228.0f},
             Drag{225.0f, 325.0f, 752.0f, 403.0f, 222.0f, 222.0f},
             Drag{225.0f, 325.0f, 752.0f, 325.0f, 300.0f, 300.0f},
             Drag{300.0f, 325.0f, 752.0f, 325.0f, 310.0f, 310.0f},
             Drag{310.0f, 325.0f, 752.0f, 325.0f, 90.0f, 90.0f},
             // The wider text gets shorter than it.
             Drag{225.0f, 325.0f, 752.0f, 200.0f, 229.0f, 229.0f},
             Drag{225.0f, 325.0f, 752.0f, 200.0f, 245.0f, 245.0f},
             Drag{300.0f, 325.0f, 752.0f, 250.0f, 260.0f, 260.0f},
             // To the end. Made longer, nearly will do: the scrollbar itself
             // takes width and makes the text longer.
             Drag{310.0f, 325.0f, 752.0f, 325.0f, 325.0f, kFollows},
             Drag{280.0f, 325.0f, 752.0f, 325.0f, 310.0f, kFollows},
             Drag{225.0f, 900.0f, 400.0f, 900.0f, 390.0f, kFollows},
             Drag{225.0f, 325.0f, 752.0f, 200.0f, 246.0f, kFollows},
             Drag{225.0f, 325.0f, 752.0f, 200.0f, 280.0f, kFollows},
             Drag{225.0f, 325.0f, 104.0f, 351.0f, 300.0f, kFollows},
             // Hidden by less to show or by the screen edge, it is not.
             Drag{225.0f, 120.0f, 752.0f, 133.0f, 123.0f, 225.0f},
             Drag{225.0f, 120.0f, 752.0f, 107.0f, 117.0f, 225.0f},
             Drag{225.0f, 120.0f, 752.0f, 400.0f, 180.0f, 225.0f},
             Drag{225.0f, 325.0f, 104.0f, 351.0f, 103.0f, 225.0f},
             Drag{225.0f, 120.0f, 752.0f, 120.0f, 60.0f, 60.0f},
             // Pulled past it.
             Drag{225.0f, 120.0f, 752.0f, 400.0f, 300.0f, 300.0f},
             Drag{225.0f, 120.0f, 752.0f, 400.0f, 390.0f, kFollows},
         }) {
        Window w;
        w.at_rest(kFollows, 2000.0f);
        if (d.own > 0.0f) {
            w.frame(kFollows, 2000.0f, d.own);
        }
        w.at_rest(d.content, d.room);
        for (int frame = 0; frame < 3; ++frame) {
            w.frame(d.later, d.room, d.cursor);
        }
        w.at_rest(d.later, d.room);
        EXPECT_EQ(w.at_rest(kFollows, 2000.0f), d.after)
            << d.own << ", " << d.content << " -> " << d.later << ", let go at "
            << d.cursor;
    }
}

TEST(PanelHeight, OnlyWhereTheHandLetsGoCounts) {
    Window w;
    w.at_rest(325.0f, 752.0f);
    for (const float cursor : {225.0f, 40.0f, 310.0f}) {
        w.frame(325.0f, 752.0f, cursor);
    }
    EXPECT_EQ(w.at_rest(325.0f, 752.0f), 325.0f);
    // Slowly, while the text gains and loses a line.
    for (int cursor = 325; cursor >= 225; cursor -= 5) {
        w.frame(cursor % 2 == 0 ? 325.0f : 338.0f, 752.0f,
                static_cast<float>(cursor));
    }
    EXPECT_EQ(w.at_rest(325.0f, 752.0f), 225.0f);
    // To the end, though the text grows on that frame and on the next.
    w.frame(364.0f, 752.0f, 500.0f);
    EXPECT_EQ(w.drawn, 325.0f);
    EXPECT_EQ(w.at_rest(378.0f, 752.0f), 378.0f);
    EXPECT_FALSE(w.height.scrolls);
}

// ImGui measures a top border drag from the window's bottom, which a size
// given meanwhile, or a limit below the height, would move.
TEST(PanelHeight, AHeldEdgeIsLeftToTheUser) {
    Window w;
    w.at_rest(286.0f, 752.0f);
    for (float cursor = 284.0f; cursor > 200.0f; cursor -= 4.0f) {
        w.frame(286.0f, 752.0f, cursor);
        EXPECT_EQ(w.drawn, cursor);
        EXPECT_EQ(w.height.given, cursor);
        EXPECT_EQ(w.height.scrolls, cursor < 266.0f) << cursor;
    }
    // It stays and comes back with the hand, though the text gets shorter.
    for (const float cursor : {286.0f, 286.0f, 240.0f, 286.0f}) {
        w.frame(120.0f, 752.0f, cursor);
        EXPECT_EQ(w.drawn, cursor);
    }
    EXPECT_FALSE(w.height.scrolls);
    EXPECT_EQ(w.at_rest(120.0f, 752.0f), 120.0f);
    // Past the content there is nothing to pull.
    w.frame(120.0f, 752.0f, 286.0f);
    EXPECT_EQ(w.drawn, 120.0f);
    EXPECT_EQ(w.at_rest(286.0f, 752.0f), 286.0f);
}

// The scrollbar takes width, and the narrower text takes more lines.
TEST(PanelHeight, TheScrollbarDoesNotFlickerUnderARestingHand) {
    struct Drag {
        float own;
        float content;  // when the edge is taken
        float from;     // where the hand is when the text gets shorter
    };
    for (const Drag& d :
         {Drag{150.0f, 500.0f, 340.0f}, Drag{400.0f, 340.0f, 160.0f}}) {
        for (float hand = 270.0f; hand < 330.0f; ++hand) {
            Window w;
            w.at_rest(500.0f, 752.0f);
            w.frame(500.0f, 752.0f, d.own);
            w.at_rest(d.content, 752.0f);
            int changes = 0;
            for (int frame = 0; frame < 9; ++frame) {
                const bool bar = w.height.scrolls;
                w.frame(bar ? 326.0f : 300.0f, 752.0f,
                        frame == 0 ? d.from : hand);
                changes += w.height.scrolls != bar;
            }
            EXPECT_LE(changes, 2) << d.own << ", " << hand;
        }
    }
}

// There the room under the window's top changes along with its height.
TEST(PanelHeight, AtTheScreenEdgeTheTopBorderSetsTheHeight) {
    Window taller;
    taller.at_rest(478.0f, 360.0f);
    for (const float room : {365.0f, 400.0f, 460.0f}) {
        taller.frame(478.0f, room, room);
        EXPECT_EQ(taller.drawn, room);
        EXPECT_EQ(taller.height.given, room);
    }
    EXPECT_EQ(taller.at_rest(478.0f, 460.0f), 460.0f);
    EXPECT_EQ(taller.at_rest(478.0f, 752.0f), 478.0f);

    for (const float step : {2.0f, 5.0f, 24.0f, 240.0f}) {
        Window shorter;
        shorter.at_rest(900.0f, 752.0f);
        for (float room = 752.0f - step; room >= 512.0f; room -= step) {
            shorter.frame(900.0f, room, room);
        }
        EXPECT_EQ(shorter.at_rest(900.0f, 512.0f), 512.0f);
        EXPECT_EQ(shorter.at_rest(900.0f, 752.0f), 512.0f) << step;
    }
}

// A double in Ha shown in eV: the float round trip misses some 0.01 eV
// detents, and each miss used to re-run the setter on every held frame.
TEST(PanelSlider, AStillCursorAppliesOnceDespiteAUnitRoundTrip) {
    constexpr float ha_to_ev = 27.211386f;
    int stuck = 0;
    for (int cents = 109; cents <= 816; ++cents) {
        Rig r{SliderApply::Live};
        const float cursor = static_cast<float>(cents / 100.0);
        double barrier = 0.12;
        int calls = 0;
        for (int frame = 0; frame < 4; ++frame) {
            const float truth = static_cast<float>(barrier) * ha_to_ev;
            if (const auto v = r.drag(truth, cursor)) {
                barrier = static_cast<float>(*v) / ha_to_ev;
                ++calls;
            }
        }
        stuck += calls > 1 ? 1 : 0;
    }
    EXPECT_EQ(stuck, 0);
}

// The director clamps (slit separation >= width + 1): the cursor stays below.
TEST(PanelSlider, AStillCursorAppliesOnceUnderADirectorClamp) {
    Rig r{SliderApply::Live};
    double sep = 8.0;
    int calls = 0;
    for (int frame = 0; frame < 4; ++frame) {
        if (const auto v = r.drag(static_cast<float>(sep), 4.2f)) {
            sep = std::max(*v, 5.0);
            ++calls;
        }
    }
    EXPECT_EQ(calls, 1);
    r.release(static_cast<float>(sep));
    EXPECT_EQ(r.seed(static_cast<float>(sep)), 5.0f);  // director truth again
}

TEST(PanelSlider, EveryMoveOfALiveSliderIsApplied) {
    Rig r{SliderApply::Live};
    float truth = 1.0f;
    for (const float cursor : {1.5f, 2.0f, 1.5f, 1.0f}) {
        const auto v = r.drag(truth, cursor);
        ASSERT_TRUE(v.has_value()) << cursor;
        EXPECT_EQ(*v, static_cast<double>(cursor));
        truth = cursor;
    }
    EXPECT_FALSE(r.release(truth).has_value());
}

TEST(PanelSlider, AnOnReleaseSliderAppliesTheHeldValueOnce) {
    Rig r{SliderApply::OnRelease};
    EXPECT_FALSE(r.drag(0.25f, 1.0f).has_value());
    EXPECT_FALSE(r.drag(0.25f, 2.0f).has_value());
    EXPECT_EQ(r.seed(0.25f), 2.0f);
    const auto v = r.release(0.25f);
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, 2.0);
    EXPECT_EQ(r.seed(0.5f), 0.5f);
}

TEST(PanelSlider, HoldingOneSliderLeavesTheOthersOnTruth) {
    Rig r{SliderApply::Live};
    r.drag(1.0f, 2.0f);
    EXPECT_EQ(r.hold.seed(kId + 1, 3.0f), 3.0f);
}

// Ctrl+click takes the word "nan"; ImGui's clamp and std::clamp both pass it.
TEST(PanelSlider, NaNIsRefusedAndTheValueKept) {
    for (const SliderApply how : {SliderApply::Live, SliderApply::OnRelease}) {
        Rig r{how};
        EXPECT_FALSE(r.drag(0.5f, kNaN).has_value());
        EXPECT_EQ(r.seed(0.5f), 0.5f);
        EXPECT_FALSE(r.release(0.5f).has_value());
    }
}

// psi is normalized, so a weight is absolute: with the state outside the
// window (omega = 1 cat, <H> ~ 884 eV) the 4e-8 residue must not read as the
// main component.
TEST(StateStrip, AResidueIsNotDrawnAsTheMainComponent) {
    const StripLevels levels{{13.6, 1e-12}, {177.0, 4e-8}};
    EXPECT_TRUE(ses_shell::strip_lines(levels, 200.0).empty());
}

TEST(StateStrip, BrightnessIsTheAbsoluteAmplitude) {
    const StripLevels levels{{10.0, 0.25}, {20.0, 0.0625}, {250.0, 0.6}};
    const auto lines = ses_shell::strip_lines(levels, 200.0);
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_FLOAT_EQ(lines[0].brightness, 0.5f);
    EXPECT_FLOAT_EQ(lines[1].brightness, 0.25f);
}

TEST(StateStrip, FooterStatesTheWeightInsideTheWindow) {
    const StripLevels levels{{10.0, 0.25}, {20.0, 0.17}, {250.0, 0.5}};
    EXPECT_EQ(ses_shell::strip_footer(levels, 200.0), "0-200 eV  in band: 42%");
}

TEST(StateStrip, FooterOfAnUnsettledStateClaimsNoWeight) {
    EXPECT_EQ(ses_shell::strip_footer({}, 200.0), "0-200 eV  settling");
}

// Photon lines of the hydrogen strip: 0.01 eV buckets over (0, emax].
TEST(PhotonStrip, RepeatsMergeAndUnshowableEnergiesAreDropped) {
    const std::vector<double> ev{12.09, 10.2041, kNaN, 10.2039, -1.0, 0.0, 14.0};
    const auto lines = ses_shell::bucket_lines(ev, 13.6);
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_EQ(lines[0].cents, 1020);
    EXPECT_EQ(lines[0].count, 2);
    EXPECT_EQ(lines[1].cents, 1209);
    EXPECT_EQ(lines[1].count, 1);
}

TEST(PhotonStrip, EveryDistinctLineIsKeptInAscendingOrder) {
    std::vector<double> ev;
    for (int k = 70; k >= 1; --k) {
        ev.push_back(0.1 * k);
    }
    const auto lines = ses_shell::bucket_lines(ev, 13.6);
    ASSERT_EQ(lines.size(), ev.size());
    for (std::size_t i = 0; i < lines.size(); ++i) {
        EXPECT_EQ(lines[i].cents, 10 * (static_cast<int>(i) + 1));
        EXPECT_EQ(lines[i].count, 1);
    }
}

// avg_center_fraction() returns -1 until a step was averaged.
TEST(PanelText, CenterRatioWithoutSamplesIsNotANumber) {
    EXPECT_EQ(ses_shell::center_ratio_text(-1.0), "n/a");
    EXPECT_EQ(ses_shell::center_ratio_text(0.0), "0.00");
    EXPECT_EQ(ses_shell::center_ratio_text(1.234), "1.23");
}

}  // namespace
