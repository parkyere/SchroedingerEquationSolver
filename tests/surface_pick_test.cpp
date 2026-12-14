// A click on a drawn relief picks the stage point under the visible surface;
// ses.camera's z = 0 plane is only the fallback.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

import ses.camera;
import ses.field;
import ses.grid;
import ses.heightfield;
import ses.marching_cubes;
import ses.surface_pick;
import ses.vec;

namespace {

constexpr double kAzimuth = 0.35;  // qdot2d's default camera
constexpr double kElevation = 0.95;
constexpr double kDistance = 75.0;
constexpr double kAspect = 16.0 / 9.0;

ses::Vec3d project(ses::Vec3d p, double elevation) {
    const ses::Vec3d eye =
        ses::orbit_eye(kAzimuth, elevation, kDistance, ses::Vec3d{});
    return ses::transform_point(
        ses::perspective(ses::kStageFovy, kAspect, 0.1, 500.0) *
            ses::look_at(eye, ses::Vec3d{}, ses::Vec3d{0.0, 1.0, 0.0}),
        p);
}

ses::StagePick pick_at(const ses::Mesh& surface, ses::Vec3d ndc,
                       double elevation = kElevation) {
    return ses::pick_surface(surface, kAzimuth, elevation, kDistance,
                             ses::kStageFovy, kAspect, ndc.x, ndc.y);
}

ses::StagePick plane_at(ses::Vec3d ndc, double elevation = kElevation) {
    return ses::unproject_to_z0(kAzimuth, elevation, kDistance, ses::kStageFovy,
                                kAspect, ndc.x, ndc.y);
}

// |psi|^2 = exp(-r^2 / 18) drawn 6 bohr high: the dot's relief, peak at (0, 0, 6).
ses::Mesh hill() {
    const ses::Grid3D g{ses::Grid1D{-20.0, 20.0, 40},
                        ses::Grid1D{-20.0, 20.0, 40}, ses::Grid1D{-1.0, 1.0, 1}};
    ses::Field3D psi{g};
    for (int j = 0; j < g.y.n; ++j) {
        for (int i = 0; i < g.x.n; ++i) {
            const double x = g.x.coord(i);
            const double y = g.y.coord(j);
            psi(i, j, 0) = std::exp(-(x * x + y * y) / 36.0);
        }
    }
    return ses::heightfield_surface(psi, 6.0, 1.0).mesh;
}

void add_level_square(ses::Mesh& mesh, double z) {
    for (const ses::Vec3d v :
         {ses::Vec3d{-30.0, -30.0, z}, ses::Vec3d{30.0, -30.0, z},
          ses::Vec3d{30.0, 30.0, z}, ses::Vec3d{-30.0, -30.0, z},
          ses::Vec3d{30.0, 30.0, z}, ses::Vec3d{-30.0, 30.0, z}}) {
        mesh.vertices.push_back(v);
    }
}

TEST(SurfacePick, ThePeakPixelPicksThePeak) {
    const ses::Mesh surface = hill();
    const ses::Vec3d peak{0.0, 0.0, 6.0};
    ASSERT_TRUE(std::ranges::any_of(surface.vertices, [&](ses::Vec3d v) {
        return ses::length(v - peak) < 1e-12;
    }));
    const ses::Vec3d ndc = project(peak, kElevation);

    const ses::StagePick pick = pick_at(surface, ndc);
    ASSERT_TRUE(pick.hit);
    EXPECT_NEAR(pick.x, 0.0, 1e-9);
    EXPECT_NEAR(pick.y, 0.0, 1e-9);

    // The same pixel on the z = 0 plane is 10.8 bohr away.
    const ses::StagePick plane = plane_at(ndc);
    ASSERT_TRUE(plane.hit);
    EXPECT_NEAR(std::hypot(plane.x, plane.y), 10.7738, 1e-3);
}

TEST(SurfacePick, TheNearestSheetWins) {
    ses::Mesh sheets;
    add_level_square(sheets, 1.0);
    add_level_square(sheets, 3.0);
    add_level_square(sheets, 2.0);
    const ses::StagePick pick =
        pick_at(sheets, project(ses::Vec3d{2.0, 1.0, 3.0}, kElevation));
    ASSERT_TRUE(pick.hit);
    EXPECT_NEAR(pick.x, 2.0, 1e-9);
    EXPECT_NEAR(pick.y, 1.0, 1e-9);
}

TEST(SurfacePick, OffTheSurfaceFallsBackToTheStagePlane) {
    const ses::Vec3d ndc = project(ses::Vec3d{3.0, -2.0, 0.0}, kElevation);
    const ses::StagePick plane = plane_at(ndc);
    const ses::StagePick pick = pick_at(ses::Mesh{}, ndc);
    ASSERT_TRUE(pick.hit);
    EXPECT_EQ(pick.x, plane.x);
    EXPECT_EQ(pick.y, plane.y);
    EXPECT_FALSE(ses::pick_surface(hill(), kAzimuth, kElevation, 0.0,
                                   ses::kStageFovy, kAspect, 0.0, 0.0)
                     .hit);
}

// Near the pole the eye sits below the peak: the pixel's ray never meets
// z = 0 ahead of the camera, yet the peak is in view.
TEST(SurfacePick, ASurfaceAboveTheHorizonIsStillPicked) {
    const double steep = 1.5;
    const ses::Vec3d ndc = project(ses::Vec3d{0.0, 0.0, 6.0}, steep);
    ASSERT_FALSE(plane_at(ndc, steep).hit);
    const ses::StagePick pick = pick_at(hill(), ndc, steep);
    ASSERT_TRUE(pick.hit);
    EXPECT_NEAR(pick.x, 0.0, 1e-9);
    EXPECT_NEAR(pick.y, 0.0, 1e-9);
}

}  // namespace
