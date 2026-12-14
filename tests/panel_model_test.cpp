// Panel decisions (scenario/src/panel_model.ixx): slider edits, the spectrum
// strip, sentinel text. Contract for what app.imgui_ui shows and applies.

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
