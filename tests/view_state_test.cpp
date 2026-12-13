// Contract for core/src/view_state.ixx.

#include <gtest/gtest.h>

#include <limits>
#include <span>
#include <vector>

import ses.view_state;

namespace {

using ses::ViewState;

TEST(ViewState, DefaultsMatchTheShell) {
    const ViewState v{};
    EXPECT_FALSE(v.flow);
    EXPECT_DOUBLE_EQ(v.absorbance, 0.68);
}

TEST(ViewState, ToggleFlowFlips) {
    ViewState v{};
    v.toggle_flow();
    EXPECT_TRUE(v.flow);
    v.toggle_flow();
    EXPECT_FALSE(v.flow);
}

TEST(ViewState, SetAbsorbanceClampsToRange) {
    ViewState v{};
    v.set_absorbance(0.0);
    EXPECT_DOUBLE_EQ(v.absorbance, ViewState::kAbsorbMin);
    v.set_absorbance(-3.0);
    EXPECT_DOUBLE_EQ(v.absorbance, ViewState::kAbsorbMin);
    v.set_absorbance(1e9);
    EXPECT_DOUBLE_EQ(v.absorbance, ViewState::kAbsorbMax);
    v.set_absorbance(2.5);
    EXPECT_DOUBLE_EQ(v.absorbance, 2.5);
}

TEST(ViewState, RangeIsTheHistoricalHotkeyRange) {
    EXPECT_DOUBLE_EQ(ViewState::kAbsorbMin, 0.1);
    EXPECT_DOUBLE_EQ(ViewState::kAbsorbMax, 50.0);
    EXPECT_DOUBLE_EQ(ViewState::kAbsorbStep, 1.3);
}

TEST(ViewState, StepAbsorbanceIsMultiplicativeAndClamped) {
    ViewState v{};
    v.set_absorbance(1.0);
    v.step_absorbance(+1);  // ']'
    EXPECT_DOUBLE_EQ(v.absorbance, 1.3);
    v.step_absorbance(-1);  // '['
    EXPECT_DOUBLE_EQ(v.absorbance, 1.0);
    // Stepping past either end saturates instead of escaping the range.
    v.set_absorbance(ViewState::kAbsorbMax);
    v.step_absorbance(+1);
    EXPECT_DOUBLE_EQ(v.absorbance, ViewState::kAbsorbMax);
    v.set_absorbance(ViewState::kAbsorbMin);
    v.step_absorbance(-1);
    EXPECT_DOUBLE_EQ(v.absorbance, ViewState::kAbsorbMin);
}

TEST(ViewState, StepZeroIsANoOp) {
    ViewState v{};
    v.set_absorbance(3.0);
    v.step_absorbance(0);
    EXPECT_DOUBLE_EQ(v.absorbance, 3.0);
}

TEST(FlowAdvectDt, BaselineCrawlAtRealTime) {
    EXPECT_DOUBLE_EQ(ses::flow_advect_dt(1), ses::kFlowCrawlDt);
}

TEST(FlowAdvectDt, ScalesLinearlyWithTheTimeScaleDial) {
    for (int s = 2; s <= 16; ++s) {
        EXPECT_DOUBLE_EQ(ses::flow_advect_dt(s),
                         static_cast<double>(s) * ses::kFlowCrawlDt);
    }
}

TEST(FlowAdvectDt, NonPositiveDialFallsBackToBaseline) {
    EXPECT_DOUBLE_EQ(ses::flow_advect_dt(0), ses::kFlowCrawlDt);
    EXPECT_DOUBLE_EQ(ses::flow_advect_dt(-3), ses::kFlowCrawlDt);
}

TEST(AccumulateFrame, FreezesOnlyWhenTrulyStatic) {
    EXPECT_TRUE(ses::accumulate_frame(true, false, 0));
    EXPECT_FALSE(ses::accumulate_frame(false, false, 0));
    EXPECT_FALSE(ses::accumulate_frame(true, true, 0));
}

TEST(AccumulateFrame, InFlightOverlaysBreakTheFreeze) {
    EXPECT_FALSE(ses::accumulate_frame(true, false, 1));
    EXPECT_FALSE(ses::accumulate_frame(true, false, 16));
}

// A curve that is merely PRESENT (benzene ring, 1D axes, dot rim) must not
// block the average: only a change since the previous frame counts as motion.
TEST(OverlayMotion, AStandingCurveLetsTheFrameAccumulate) {
    const std::vector<float> ring{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    const ses::OverlayCurveView curves[] = {{.xyz = ring, .tint = {0.5f, 0.5f, 0.6f, 0.9f}}};
    ses::OverlayMotion motion;
    EXPECT_FALSE(ses::accumulate_frame(true, false, motion.moved(curves)));  // first sight
    EXPECT_TRUE(ses::accumulate_frame(true, false, motion.moved(curves)));
    EXPECT_TRUE(ses::accumulate_frame(true, false, motion.moved(curves)));
}

TEST(OverlayMotion, AnyVisibleChangeCountsOnce) {
    std::vector<float> xyz{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
    std::vector<float> rgba(8, 0.25f);
    ses::OverlayCurveView c{.xyz = xyz, .rgba = rgba};
    ses::OverlayMotion motion;
    const auto moved = [&] { return motion.moved(std::span{&c, 1}); };
    const auto once = [&](const char* what) {
        EXPECT_TRUE(moved()) << what;
        EXPECT_FALSE(moved()) << what;
    };
    once("first sight");
    xyz[4] = 2.0f;  // in place: same pointer, same count
    once("vertex");
    rgba[7] = 0.5f;
    once("vertex colour");
    c.tint[3] = 0.5f;
    once("tint");
    c.fill = true;
    once("fill");
    c.xyz = std::span{xyz}.first(3);
    once("count");
    c.rgba = {};
    once("colour array dropped");
    xyz[0] = std::numeric_limits<float>::quiet_NaN();  // bytes, not ==
    once("nan");
    EXPECT_TRUE(motion.moved({}));  // a finished streak leaves the screen
    EXPECT_FALSE(motion.moved({}));
}

TEST(MarkerOpacity, ClampsToTheVisibleRange) {
    EXPECT_DOUBLE_EQ(ses::clamp_marker_opacity(0.5), 0.5);
    EXPECT_DOUBLE_EQ(ses::clamp_marker_opacity(1.0), 1.0);
    EXPECT_DOUBLE_EQ(ses::clamp_marker_opacity(7.0), 1.0);
    EXPECT_DOUBLE_EQ(ses::clamp_marker_opacity(0.0), ses::kMarkerOpacityMin);
    EXPECT_DOUBLE_EQ(ses::clamp_marker_opacity(-2.0), ses::kMarkerOpacityMin);
    EXPECT_DOUBLE_EQ(ses::kMarkerOpacityMin, 0.0);
    EXPECT_DOUBLE_EQ(ses::kMarkerOpacityMax, 1.0);
    EXPECT_DOUBLE_EQ(ses::clamp_marker_opacity(0.01), 0.01);
}

}  // namespace
