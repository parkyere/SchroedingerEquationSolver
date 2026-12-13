// The ray-march shader (Slang) mirrors this math; it can't be unit-tested,
// so every formula it uses is verified here first.
//   - ray_box returns the raw [t_near, t_far]; t_near < 0 inside, caller clamps.
//   - phase_lut bakes the TESTED colormap so the GPU samples it, not a re-derived formula.


#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>
import ses.vec;
import ses.colormap;
import ses.volume;


namespace {

using ses::Rgb;
using ses::Vec3d;

const Vec3d kBoxMin{-1.0, -1.0, -1.0};
const Vec3d kBoxMax{1.0, 1.0, 1.0};

TEST(RayBox, HitsHeadOnFromOutside) {
    const ses::RayHit h = ses::ray_box(Vec3d{-3.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0},
                                       kBoxMin, kBoxMax);
    ASSERT_TRUE(h.hit);
    EXPECT_DOUBLE_EQ(h.t_near, 2.0);
    EXPECT_DOUBLE_EQ(h.t_far, 4.0);
}

TEST(RayBox, MissesBesideTheBox) {
    const ses::RayHit h = ses::ray_box(Vec3d{-3.0, 2.0, 0.0}, Vec3d{1.0, 0.0, 0.0},
                                       kBoxMin, kBoxMax);
    EXPECT_FALSE(h.hit);
}

TEST(RayBox, MissesPastTheCorner) {
    // Diagonal exits the y-slab before entering the x-slab: disjoint intervals.
    const double s = 1.0 / std::sqrt(2.0);
    const ses::RayHit h = ses::ray_box(Vec3d{-3.0, 0.0, 0.0}, Vec3d{s, s, 0.0},
                                       kBoxMin, kBoxMax);
    EXPECT_FALSE(h.hit);
}

TEST(RayBox, StartingInsideGivesNegativeEntry) {
    const ses::RayHit h = ses::ray_box(Vec3d{0.0, 0.0, 0.0}, Vec3d{0.0, 0.0, 1.0},
                                       kBoxMin, kBoxMax);
    ASSERT_TRUE(h.hit);
    EXPECT_DOUBLE_EQ(h.t_near, -1.0);
    EXPECT_DOUBLE_EQ(h.t_far, 1.0);
}

TEST(RayBox, DiagonalThroughCorners) {
    const double inv = 1.0 / std::sqrt(3.0);
    const ses::RayHit h = ses::ray_box(Vec3d{-2.0, -2.0, -2.0}, Vec3d{inv, inv, inv},
                                       kBoxMin, kBoxMax);
    ASSERT_TRUE(h.hit);
    EXPECT_NEAR(h.t_near, std::sqrt(3.0), 1e-12);
    EXPECT_NEAR(h.t_far, 3.0 * std::sqrt(3.0), 1e-12);
}

TEST(RaySphere, HitsHeadOn) {
    const ses::RayHit h =
        ses::ray_sphere(Vec3d{-3.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, Vec3d{}, 1.0);
    ASSERT_TRUE(h.hit);
    EXPECT_DOUBLE_EQ(h.t_near, 2.0);
    EXPECT_DOUBLE_EQ(h.t_far, 4.0);
}

TEST(RaySphere, MissesBeside) {
    const ses::RayHit h =
        ses::ray_sphere(Vec3d{-3.0, 2.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, Vec3d{}, 1.0);
    EXPECT_FALSE(h.hit);
}

TEST(RaySphere, TangentTouchesAtOnePoint) {
    const ses::RayHit h =
        ses::ray_sphere(Vec3d{-3.0, 1.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, Vec3d{}, 1.0);
    ASSERT_TRUE(h.hit);
    EXPECT_DOUBLE_EQ(h.t_near, 3.0);
    EXPECT_DOUBLE_EQ(h.t_far, 3.0);
}

TEST(RaySphere, StartingInsideGivesNegativeEntry) {
    const ses::RayHit h =
        ses::ray_sphere(Vec3d{}, Vec3d{0.0, 0.0, 1.0}, Vec3d{}, 1.0);
    ASSERT_TRUE(h.hit);
    EXPECT_DOUBLE_EQ(h.t_near, -1.0);
    EXPECT_DOUBLE_EQ(h.t_far, 1.0);
}

TEST(RaySphere, OffsetCenter) {
    const ses::RayHit h = ses::ray_sphere(Vec3d{0.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0},
                                          Vec3d{5.0, 0.0, 0.0}, 2.0);
    ASSERT_TRUE(h.hit);
    EXPECT_DOUBLE_EQ(h.t_near, 3.0);
    EXPECT_DOUBLE_EQ(h.t_far, 7.0);
}

TEST(SampleAlpha, ZeroDensityIsTransparent) {
    EXPECT_EQ(ses::sample_alpha(0.0, 5.0, 0.1), 0.0);
}

TEST(SampleAlpha, BeerLambertKnownValue) {
    // 1 - exp(-ln 2) = 1/2.
    EXPECT_NEAR(ses::sample_alpha(1.0, std::numbers::ln2, 1.0), 0.5, 1e-12);
}

TEST(SampleAlpha, ExponentIsDensityTimesAbsorbanceTimesStep) {
    EXPECT_NEAR(ses::sample_alpha(0.5, 2.0 * std::numbers::ln2, 0.25),
                1.0 - std::pow(2.0, -0.25), 1e-12);
    // Two half steps absorb what one whole step does.
    const double half = ses::sample_alpha(0.7, 3.0, 0.15);
    EXPECT_NEAR(1.0 - (1.0 - half) * (1.0 - half), ses::sample_alpha(0.7, 3.0, 0.3),
                1e-12);
}

TEST(SampleAlpha, MonotoneInDensity) {
    double prev = -1.0;
    for (int i = 0; i <= 10; ++i) {
        const double a = ses::sample_alpha(i / 10.0, 2.0, 0.5);
        EXPECT_GT(a, prev);
        prev = a;
    }
    EXPECT_LT(prev, 1.0);
}

TEST(CompositeFrontToBack, EmptyIsTransparent) {
    const ses::Rgba out = ses::composite_front_to_back({});
    EXPECT_EQ(out.r, 0.0);
    EXPECT_EQ(out.g, 0.0);
    EXPECT_EQ(out.b, 0.0);
    EXPECT_EQ(out.a, 0.0);
}

TEST(CompositeFrontToBack, OpaqueFrontOccludesBack) {
    const std::vector<ses::VolumeSample> samples = {
        {Rgb{1.0, 0.0, 0.0}, 1.0},
        {Rgb{0.0, 1.0, 0.0}, 1.0},
    };
    const ses::Rgba out = ses::composite_front_to_back(samples);
    EXPECT_DOUBLE_EQ(out.r, 1.0);
    EXPECT_DOUBLE_EQ(out.g, 0.0);
    EXPECT_DOUBLE_EQ(out.a, 1.0);
}

TEST(CompositeFrontToBack, PartialBlendMatchesAnalytic) {
    // C = 0.5 red + 0.5*0.5 green = (0.5, 0.25, 0); A = 0.75.
    const std::vector<ses::VolumeSample> samples = {
        {Rgb{1.0, 0.0, 0.0}, 0.5},
        {Rgb{0.0, 1.0, 0.0}, 0.5},
    };
    const ses::Rgba out = ses::composite_front_to_back(samples);
    EXPECT_DOUBLE_EQ(out.r, 0.5);
    EXPECT_DOUBLE_EQ(out.g, 0.25);
    EXPECT_DOUBLE_EQ(out.b, 0.0);
    EXPECT_DOUBLE_EQ(out.a, 0.75);
}

TEST(PlanMarkers, NearestOpaqueBallEndsTheMarch) {
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{6.0, 0.0, 0.0}, 0.5, 1.0},
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 1.0},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    EXPECT_EQ(p.opaque, 1);
    EXPECT_DOUBLE_EQ(p.t_stop, 5.5);
    EXPECT_TRUE(p.layers.empty());
}

TEST(PlanMarkers, NoHitLeavesTheIntervalAlone) {
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{0.0, 3.0, 0.0}, 0.5, 1.0},
        {Vec3d{0.0, -3.0, 0.0}, 0.5, 0.4},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    EXPECT_EQ(p.opaque, -1);
    EXPECT_DOUBLE_EQ(p.t_stop, 20.0);
    EXPECT_TRUE(p.layers.empty());
}

TEST(PlanMarkers, TranslucentBallsDoNotEndTheMarchAndComeFrontToBack) {
    // Listed back to front on purpose.
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{6.0, 0.0, 0.0}, 0.5, 0.5},
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 0.5},
        {Vec3d{-1.0, 0.0, 0.0}, 0.5, 0.5},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    EXPECT_EQ(p.opaque, -1);
    EXPECT_DOUBLE_EQ(p.t_stop, 20.0);
    ASSERT_EQ(p.layers.size(), 3u);
    EXPECT_EQ(p.layers[0].index, 2);
    EXPECT_DOUBLE_EQ(p.layers[0].t, 2.5);
    EXPECT_EQ(p.layers[1].index, 1);
    EXPECT_DOUBLE_EQ(p.layers[1].t, 5.5);
    EXPECT_EQ(p.layers[2].index, 0);
    EXPECT_DOUBLE_EQ(p.layers[2].t, 9.5);
}

TEST(PlanMarkers, OpaqueBallHidesTheTranslucentOnesBehindIt) {
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{-1.0, 0.0, 0.0}, 0.5, 0.5},  // in front
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 1.0},   // opaque
        {Vec3d{6.0, 0.0, 0.0}, 0.5, 0.5},   // behind
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    EXPECT_EQ(p.opaque, 1);
    EXPECT_DOUBLE_EQ(p.t_stop, 5.5);
    ASSERT_EQ(p.layers.size(), 1u);
    EXPECT_EQ(p.layers[0].index, 0);
}

TEST(PlanMarkers, EqualDepthsKeepTheLowerIndexFirst) {
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 0.3},
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 0.6},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    ASSERT_EQ(p.layers.size(), 2u);
    EXPECT_EQ(p.layers[0].index, 0);
    EXPECT_EQ(p.layers[1].index, 1);
}

TEST(PlanMarkers, ABallAroundTheRayStartIsIgnored) {
    // Entry behind t_near (eye or clip plane inside the ball): the shader's
    // `entry > t_near` test, for both kinds.
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{0.0, 0.0, 0.0}, 1.0, 1.0},
        {Vec3d{0.2, 0.0, 0.0}, 1.0, 0.5},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{0.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    EXPECT_EQ(p.opaque, -1);
    EXPECT_TRUE(p.layers.empty());
}

TEST(PlanMarkers, CapacityKeepsTheNearestLayers) {
    // Benzene edge-on: H, C, C, H on one diameter.
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{4.69, 0.0, 0.0}, 0.1, 0.5},
        {Vec3d{2.63, 0.0, 0.0}, 0.1, 0.5},
        {Vec3d{-2.63, 0.0, 0.0}, 0.1, 0.5},
        {Vec3d{-4.69, 0.0, 0.0}, 0.1, 0.5},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-10.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 30.0, 2);
    ASSERT_EQ(p.layers.size(), 2u);
    EXPECT_EQ(p.layers[0].index, 3);
    EXPECT_EQ(p.layers[1].index, 2);
}

TEST(PlanMarkers, AnInvisibleBallIsNotALayer) {
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 0.0},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    EXPECT_TRUE(p.layers.empty());
}

TEST(PlanMarkers, TheOpaqueThresholdItselfIsOpaque) {
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{2.0, 0.0, 0.0}, 0.5, ses::kMarkerOpaque},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    EXPECT_EQ(p.opaque, 0);
    EXPECT_DOUBLE_EQ(p.t_stop, 5.5);
    EXPECT_TRUE(p.layers.empty());
}

TEST(PlanMarkers, EqualOpaqueDepthsKeepTheLowerIndex) {
    const std::vector<ses::MarkerBall> balls = {
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 1.0},
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 1.0},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, balls, 0.0, 20.0, 8);
    EXPECT_EQ(p.opaque, 0);
}

TEST(PlanMarkers, ALayerAtTheStopDepthOrTheStartDepthIsDropped) {
    // Same sphere as the opaque ball: entry == t_stop, not in front of it.
    const std::vector<ses::MarkerBall> twin = {
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 1.0},
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 0.5},
    };
    const ses::MarkerPlan p = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, twin, 0.0, 20.0, 8);
    EXPECT_EQ(p.opaque, 0);
    EXPECT_TRUE(p.layers.empty());
    // Entry exactly at the interval start (5.5) or end: outside (t_near, t_stop).
    const std::vector<ses::MarkerBall> edge = {
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 0.5},
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 1.0},
    };
    const ses::MarkerPlan at_start = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, edge, 5.5, 20.0, 8);
    EXPECT_EQ(at_start.opaque, -1);
    EXPECT_TRUE(at_start.layers.empty());
    const ses::MarkerPlan at_end = ses::plan_markers(
        Vec3d{-4.0, 0.0, 0.0}, Vec3d{1.0, 0.0, 0.0}, edge, 0.0, 5.5, 8);
    EXPECT_EQ(at_end.opaque, -1);
    EXPECT_TRUE(at_end.layers.empty());
}

TEST(CompositeWithLayers, NoLayersIsThePlainMarch) {
    const std::vector<ses::VolumeSample> plain = {
        {Rgb{1.0, 0.0, 0.0}, 0.5},
        {Rgb{0.0, 1.0, 0.0}, 0.5},
    };
    const std::vector<ses::DepthSample> samples = {
        {1.0, plain[0]},
        {2.0, plain[1]},
    };
    const ses::Rgba a = ses::composite_front_to_back(plain);
    const ses::Rgba b = ses::composite_with_layers(samples, {});
    EXPECT_DOUBLE_EQ(a.r, b.r);
    EXPECT_DOUBLE_EQ(a.g, b.g);
    EXPECT_DOUBLE_EQ(a.b, b.b);
    EXPECT_DOUBLE_EQ(a.a, b.a);
}

TEST(CompositeWithLayers, ALayerSitsBetweenTheSamplesAroundItsDepth) {
    // red cloud (t=1, 0.5), blue ball (t=1.5, 0.5), green cloud (t=2, 0.5):
    // C = 0.5 red + 0.25 blue + 0.125 green, A = 0.875.
    const std::vector<ses::DepthSample> samples = {
        {1.0, {Rgb{1.0, 0.0, 0.0}, 0.5}},
        {2.0, {Rgb{0.0, 1.0, 0.0}, 0.5}},
    };
    const std::vector<ses::DepthSample> layers = {
        {1.5, {Rgb{0.0, 0.0, 1.0}, 0.5}},
    };
    const ses::Rgba out = ses::composite_with_layers(samples, layers);
    EXPECT_DOUBLE_EQ(out.r, 0.5);
    EXPECT_DOUBLE_EQ(out.b, 0.25);
    EXPECT_DOUBLE_EQ(out.g, 0.125);
    EXPECT_DOUBLE_EQ(out.a, 0.875);
}

TEST(CompositeWithLayers, ALayerAtASampleDepthGoesFirst) {
    const std::vector<ses::DepthSample> samples = {
        {1.0, {Rgb{1.0, 0.0, 0.0}, 1.0}},
    };
    const std::vector<ses::DepthSample> layers = {
        {1.0, {Rgb{0.0, 0.0, 1.0}, 0.25}},
    };
    const ses::Rgba out = ses::composite_with_layers(samples, layers);
    EXPECT_DOUBLE_EQ(out.b, 0.25);
    EXPECT_DOUBLE_EQ(out.r, 0.75);
    EXPECT_DOUBLE_EQ(out.a, 1.0);
}

TEST(CompositeWithLayers, LayersBehindTheLastSampleStillComposite) {
    // Ball in empty space behind a thin cloud, and one with no cloud at all.
    const std::vector<ses::DepthSample> samples = {
        {1.0, {Rgb{1.0, 0.0, 0.0}, 0.5}},
    };
    const std::vector<ses::DepthSample> layers = {
        {3.0, {Rgb{0.0, 0.0, 1.0}, 0.5}},
        {4.0, {Rgb{0.0, 1.0, 0.0}, 1.0}},
    };
    const ses::Rgba out = ses::composite_with_layers(samples, layers);
    EXPECT_DOUBLE_EQ(out.r, 0.5);
    EXPECT_DOUBLE_EQ(out.b, 0.25);
    EXPECT_DOUBLE_EQ(out.g, 0.25);
    EXPECT_DOUBLE_EQ(out.a, 1.0);
    const ses::Rgba alone = ses::composite_with_layers({}, layers);
    EXPECT_DOUBLE_EQ(alone.b, 0.5);
    EXPECT_DOUBLE_EQ(alone.g, 0.5);
    EXPECT_DOUBLE_EQ(alone.a, 1.0);
}

TEST(CompositeWithLayers, ASaturatedMarchSkipsLaterSamplesButNotTheOrder) {
    // The opaque sample ends the sampling; the layer in front of it was
    // composited before, the one behind adds nothing.
    const std::vector<ses::DepthSample> samples = {
        {2.0, {Rgb{1.0, 0.0, 0.0}, 1.0}},
        {3.0, {Rgb{0.0, 1.0, 0.0}, 1.0}},
    };
    const std::vector<ses::DepthSample> layers = {
        {1.0, {Rgb{0.0, 0.0, 1.0}, 0.5}},
        {2.5, {Rgb{1.0, 1.0, 1.0}, 0.5}},
    };
    const ses::Rgba out = ses::composite_with_layers(samples, layers);
    EXPECT_DOUBLE_EQ(out.b, 0.5);
    EXPECT_DOUBLE_EQ(out.r, 0.5);
    EXPECT_DOUBLE_EQ(out.g, 0.0);
    EXPECT_DOUBLE_EQ(out.a, 1.0);
}

TEST(CompositeWithLayers, PastTheSaturationCutOnlyLayersStillAdd) {
    // 0.9995 is past the 0.999 cut without being opaque: the sample behind
    // gets nothing, the layer behind gets the 5e-4 that is left.
    const std::vector<ses::DepthSample> samples = {
        {2.0, {Rgb{1.0, 0.0, 0.0}, 0.9995}},
        {3.0, {Rgb{0.0, 1.0, 0.0}, 1.0}},
    };
    const std::vector<ses::DepthSample> layers = {
        {2.5, {Rgb{0.0, 0.0, 1.0}, 0.5}},
    };
    const ses::Rgba out = ses::composite_with_layers(samples, layers);
    EXPECT_DOUBLE_EQ(out.r, 0.9995);
    EXPECT_DOUBLE_EQ(out.g, 0.0);
    EXPECT_NEAR(out.b, 0.5 * (1.0 - 0.9995), 1e-15);
    EXPECT_NEAR(out.a, 0.9995 + 0.5 * (1.0 - 0.9995), 1e-15);
}

// Glass shell of a marker ball (marker.frag mirror): premultiplied RGBA at a
// surface point, facing = |n . view|; the ball's opacity scales all of it.
TEST(GlassShell, AnOpaqueBallShowsRimAndGlint) {
    const Rgb c{0.2, 0.4, 0.8};
    const ses::Rgba rim = ses::glass_shell(0.0, c, 1.0);
    EXPECT_NEAR(rim.a, 0.56, 1e-12);
    EXPECT_NEAR(rim.r, 0.2 * 0.56, 1e-12);
    EXPECT_NEAR(rim.g, 0.4 * 0.56, 1e-12);
    EXPECT_NEAR(rim.b, 0.8 * 0.56, 1e-12);
    const ses::Rgba centre = ses::glass_shell(1.0, c, 1.0);
    EXPECT_NEAR(centre.a, 0.06, 1e-12);
    EXPECT_NEAR(centre.r, (0.2 * 0.35 + 0.9 * 0.6) * 0.06 + 0.25, 1e-12);
    EXPECT_NEAR(centre.g, (0.4 * 0.35 + 0.9 * 0.6) * 0.06 + 0.25, 1e-12);
    EXPECT_NEAR(centre.b, (0.8 * 0.35 + 0.95 * 0.6) * 0.06 + 0.25, 1e-12);
    const ses::Rgba mid = ses::glass_shell(0.5, c, 1.0);
    EXPECT_NEAR(mid.a, 0.06 + 0.50 * 0.125, 1e-12);
    // Glint lobe: facing^48.
    const double s = std::pow(0.98, 48.0);
    const double f = std::pow(0.02, 3.0);
    const ses::Rgba lobe = ses::glass_shell(0.98, c, 1.0);
    EXPECT_NEAR(lobe.r,
                (0.2 * (0.35 + 0.65 * f) + 0.9 * 0.6 * s) * (0.06 + 0.50 * f) + 0.25 * s,
                1e-12);
}

TEST(GlassShell, FadesInProportionToTheOpacity) {
    const Rgb c{0.9, 0.5, 0.1};
    for (const double facing : {0.0, 0.3, 0.8, 1.0}) {
        const ses::Rgba full = ses::glass_shell(facing, c, 1.0);
        const ses::Rgba part = ses::glass_shell(facing, c, 0.25);
        EXPECT_GT(full.a, 0.0) << facing;
        EXPECT_NEAR(part.r, 0.25 * full.r, 1e-12) << facing;
        EXPECT_NEAR(part.g, 0.25 * full.g, 1e-12) << facing;
        EXPECT_NEAR(part.b, 0.25 * full.b, 1e-12) << facing;
        EXPECT_NEAR(part.a, 0.25 * full.a, 1e-12) << facing;
    }
}

TEST(GlassShell, OpacityZeroLeavesNothing) {
    const Rgb c{0.9, 0.5, 0.1};
    for (const double facing : {0.0, 0.3, 0.8, 1.0}) {
        const ses::Rgba none = ses::glass_shell(facing, c, 0.0);
        EXPECT_EQ(none.r, 0.0) << facing;
        EXPECT_EQ(none.g, 0.0) << facing;
        EXPECT_EQ(none.b, 0.0) << facing;
        EXPECT_EQ(none.a, 0.0) << facing;
    }
}

// Render-contract metric over two RGBA8 frames: pixels with a colour channel
// more than `tol` apart (alpha ignored); -1 = sizes differ or not whole RGBA8
// pixels (two empty frames: 0).
TEST(ChangedPixels, CountsPixelsWithAColourChannelPastTheTolerance) {
    const std::vector<std::uint8_t> a = {10, 10, 10, 255, 10,  10, 10, 255,
                                         200, 0, 0,  255, 90,  90, 90, 255};
    const std::vector<std::uint8_t> b = {10, 10, 10, 255, 10,  22, 10, 255,
                                         200, 0, 13, 255, 90,  90, 90, 0};
    EXPECT_EQ(ses::changed_pixels(a, b, 12), 1);
    EXPECT_EQ(ses::changed_pixels(b, a, 12), 1);
    EXPECT_EQ(ses::changed_pixels(a, b, 11), 2);
    EXPECT_EQ(ses::changed_pixels(a, b, 13), 0);
    EXPECT_EQ(ses::changed_pixels(a, a, 0), 0);
}

TEST(ChangedPixels, FramesOfDifferentSizeDoNotCompare) {
    const std::vector<std::uint8_t> a(16, 0);
    const std::vector<std::uint8_t> b(12, 0);
    const std::vector<std::uint8_t> ragged(15, 0);
    EXPECT_EQ(ses::changed_pixels(a, b, 0), -1);
    EXPECT_EQ(ses::changed_pixels(ragged, ragged, 0), -1);
    EXPECT_EQ(ses::changed_pixels({}, {}, 0), 0);
}

TEST(PhaseLut, EntriesAreBinCenterPhaseColors) {
    const int n = 256;
    const std::vector<Rgb> lut = ses::phase_lut(n);
    ASSERT_EQ(lut.size(), static_cast<std::size_t>(n));
    for (int i = 0; i < n; i += 17) {
        const double theta =
            -std::numbers::pi + 2.0 * std::numbers::pi * (i + 0.5) / n;
        const Rgb expected = ses::phase_color(theta);
        EXPECT_DOUBLE_EQ(lut[static_cast<std::size_t>(i)].r, expected.r);
        EXPECT_DOUBLE_EQ(lut[static_cast<std::size_t>(i)].g, expected.g);
        EXPECT_DOUBLE_EQ(lut[static_cast<std::size_t>(i)].b, expected.b);
    }
}

}  // namespace
