// z = 0 stage-plane pick must round-trip through perspective * look_at.

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

import ses.camera;
import ses.vec;

namespace {

TEST(PickPlane, CenterHitsTheOriginAndPointsRoundTrip) {
    const double kPi = std::numbers::pi;
    const double az = 0.35;
    const double el = 0.95;
    const double dist = 75.0;
    const double fovy = 45.0 * kPi / 180.0;
    const double aspect = 16.0 / 9.0;

    const ses::StagePick center =
        ses::unproject_to_z0(az, el, dist, fovy, aspect, 0.0, 0.0);
    ASSERT_TRUE(center.hit);
    EXPECT_NEAR(center.x, 0.0, 1e-9);  // orbit camera looks at the origin
    EXPECT_NEAR(center.y, 0.0, 1e-9);

    const ses::Mat4 proj = ses::perspective(fovy, aspect, 0.1, 500.0);
    const ses::Vec3d eye = ses::orbit_eye(az, el, dist, ses::Vec3d{});
    const ses::Mat4 view =
        ses::look_at(eye, ses::Vec3d{}, ses::Vec3d{0.0, 1.0, 0.0});
    const ses::Vec3d on_stage{7.0, -4.0, 0.0};
    ASSERT_LT(transform_point(view, on_stage).z, 0.0);  // ahead of the camera
    const ses::Vec3d ndc = transform_point(proj * view, on_stage);
    const ses::StagePick pick =
        ses::unproject_to_z0(az, el, dist, fovy, aspect, ndc.x, ndc.y);
    ASSERT_TRUE(pick.hit);
    EXPECT_NEAR(pick.x, on_stage.x, 1e-6);
    EXPECT_NEAR(pick.y, on_stage.y, 1e-6);

    // Degenerate: elevation pi/2 => ray lies in z = 0; must refuse, not divide by zero.
    EXPECT_FALSE(
        ses::unproject_to_z0(0.0, 0.5 * kPi, dist, fovy, aspect, 0.0, 0.0)
            .hit);
    // Off-center click at elevation +-pi/2: eye sits IN z = 0, so no ray picks
    // a stage point (cos(pi/2) round-off must not fake a hit at eye.y).
    EXPECT_FALSE(
        ses::unproject_to_z0(0.0, 0.5 * kPi, dist, fovy, aspect, 0.35, 0.25)
            .hit);
    EXPECT_FALSE(
        ses::unproject_to_z0(0.0, -0.5 * kPi, dist, fovy, aspect, -0.4, -0.3)
            .hit);
    EXPECT_FALSE(
        ses::unproject_to_z0(az, el, 0.0, fovy, aspect, 0.2, 0.3).hit);
}

}  // namespace
