// The renderer's decisions that need no device: which frames join the temporal
// average, how far the far plane reaches, how buffers grow, and the corner
// gizmo's framing. Contract for viz/src/vk_render.ixx.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

import ses.camera;
import ses.grid;
import ses.marching_cubes;
import ses.photon_display;
import ses.vec;
import ses.vk.render;

namespace {

using FrameInput = ses_vk::SceneRenderer::FrameInput;

TEST(SceneFrame, StaticSceneJoinsTheAverage) {
    FrameInput in;
    EXPECT_FALSE(in.averaged());
    in.accumulate = true;
    EXPECT_TRUE(in.averaged());
}

// A frame that carries an upload shows a new picture.
TEST(SceneFrame, UploadedPictureStaysOutOfTheAverage) {
    const ses::Mesh mesh;
    FrameInput with_mesh;
    with_mesh.accumulate = true;
    with_mesh.mesh = &mesh;
    EXPECT_FALSE(with_mesh.averaged());

    const std::vector<float> psi;
    FrameInput with_volume;
    with_volume.accumulate = true;
    with_volume.volume_staging = &psi;
    EXPECT_FALSE(with_volume.averaged());
}

const ses::Grid1D kTrapAxis{-20.0, 20.0, 64};
const ses::Grid3D kTrapBox{kTrapAxis, kTrapAxis, kTrapAxis};

TEST(SceneFarPlane, HoldsTheBoxCorner) {
    FrameInput in;
    in.distance = 60.0;
    EXPECT_GE(ses_vk::SceneRenderer::far_plane(kTrapBox, in),
              60.0 + 20.0 * std::sqrt(3.0));
}

// A photon streak is still opaque far outside the box: the far plane holds
// it in every direction, also straight away from the eye.
TEST(SceneFarPlane, HoldsAPhotonStreakOutsideTheBox) {
    const ses::PhotonRecord photon{ses::Vec3d{0.0, 0.0, 1.0}, +1};
    const double delta_e = 0.375;
    const double progress = 0.7;
    ASSERT_DOUBLE_EQ(ses::photon_streak_alpha(progress), 1.0);
    std::vector<float> xyz;
    double reach = 0.0;
    for (const ses::Vec3d& v :
         ses::photon_streak_vertices(photon, delta_e, progress)) {
        xyz.insert(xyz.end(), {static_cast<float>(v.x), static_cast<float>(v.y),
                               static_cast<float>(v.z)});
        reach = std::max(reach, std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z));
    }
    ASSERT_GT(reach, 20.0 * std::sqrt(3.0));

    FrameInput in;
    in.distance = 60.0;
    in.overlay[0].xyz = xyz.data();
    in.overlay[0].count = static_cast<int>(xyz.size() / 3);
    in.overlay_count = 1;
    EXPECT_GE(ses_vk::SceneRenderer::far_plane(kTrapBox, in), 60.0 + reach);
}

// A trail that gains one vertex a frame: each regrow idles the device, so
// 900 frames may cost only a logarithmic number of them.
TEST(SceneBufferGrowth, GrowingTrailRarelyReallocates) {
    const std::uint64_t vertex = 3 * sizeof(float);
    std::uint64_t capacity = 48;
    int regrows = 0;
    for (std::uint64_t n = 1; n <= 900; ++n) {
        const std::uint64_t need = n * vertex;
        if (need > capacity) {
            capacity = ses_vk::SceneRenderer::grown_bytes(capacity, need);
            ASSERT_GE(capacity, need);
            ++regrows;
        }
    }
    EXPECT_LE(regrows, 10);
    EXPECT_GE(ses_vk::SceneRenderer::grown_bytes(48, 1'000'000), 1'000'000u);
}

// The gizmo has its own square viewport: a vertex outside NDC is cut off.
TEST(SceneGizmo, ZLabelStaysInsideTheViewportFromEveryAngle) {
    using Renderer = ses_vk::SceneRenderer;
    const double deg = std::acos(-1.0) / 180.0;
    double worst = 0.0;
    int worst_az = 0;
    int worst_el = 0;
    for (int az = -180; az < 180; az += 2) {
        for (int el = -88; el <= 88; el += 2) {
            const Renderer::GizmoCamera cam =
                Renderer::gizmo_camera(az * deg, el * deg);
            const Renderer::ZLabelVerts verts =
                Renderer::build_z_label_verts(cam.view, cam.eye);
            for (std::size_t i = 0; i < verts.size();
                 i += Renderer::kMeshVertexFloats) {
                const ses::Vec3d ndc = ses::transform_point(
                    cam.mvp, ses::Vec3d{verts[i], verts[i + 1], verts[i + 2]});
                const double out = std::max(std::abs(ndc.x), std::abs(ndc.y));
                if (out > worst) {
                    worst = out;
                    worst_az = az;
                    worst_el = el;
                }
            }
        }
    }
    EXPECT_LE(worst, 1.0) << "azimuth " << worst_az << " deg, elevation "
                          << worst_el << " deg";
}

}  // namespace
