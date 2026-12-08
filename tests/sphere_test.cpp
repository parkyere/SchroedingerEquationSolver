// RED: symbolic nucleus marker (nucleus invisible at scene scale).


#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <tuple>
#include <utility>
#include <vector>
import ses.vec;
import ses.marching_cubes;
import ses.sphere;

namespace {

using ses::Mesh;
using ses::Vec3d;

const Vec3d kCenter{1.0, -2.0, 3.0};
constexpr double kRadius = 0.35;

Mesh make_sphere() { return ses::sphere_mesh(kCenter, kRadius, 12, 16); }

TEST(SphereMesh, IsANonEmptyTriangleSoup) {
    const Mesh m = make_sphere();
    ASSERT_GT(m.vertices.size(), 0u);
    EXPECT_EQ(m.vertices.size() % 3, 0u);
    EXPECT_EQ(m.normals.size(), m.vertices.size());
}

TEST(SphereMesh, VerticesLieExactlyOnTheSphere) {
    const Mesh m = make_sphere();
    for (const Vec3d& v : m.vertices) {
        const Vec3d d{v.x - kCenter.x, v.y - kCenter.y, v.z - kCenter.z};
        EXPECT_NEAR(std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z), kRadius, 1e-12);
    }
}

TEST(SphereMesh, NormalsAreUnitOutwardRadials) {
    const Mesh m = make_sphere();
    for (std::size_t i = 0; i < m.vertices.size(); ++i) {
        const Vec3d& v = m.vertices[i];
        const Vec3d& n = m.normals[i];
        EXPECT_NEAR(std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z), 1.0, 1e-12);
        const Vec3d r{(v.x - kCenter.x) / kRadius, (v.y - kCenter.y) / kRadius,
                      (v.z - kCenter.z) / kRadius};
        EXPECT_NEAR(n.x, r.x, 1e-12);
        EXPECT_NEAR(n.y, r.y, 1e-12);
        EXPECT_NEAR(n.z, r.z, 1e-12);
    }
}

TEST(SphereMesh, IsWatertight) {
    const Mesh m = make_sphere();
    auto key = [](const Vec3d& v) {
        return std::tuple<std::int64_t, std::int64_t, std::int64_t>{
            std::llround(v.x * 1e9), std::llround(v.y * 1e9), std::llround(v.z * 1e9)};
    };
    using VKey = std::tuple<std::int64_t, std::int64_t, std::int64_t>;
    std::map<std::pair<VKey, VKey>, int> edge_count;
    for (std::size_t t = 0; t + 2 < m.vertices.size(); t += 3) {
        for (int e = 0; e < 3; ++e) {
            VKey a = key(m.vertices[t + static_cast<std::size_t>(e)]);
            VKey b = key(m.vertices[t + static_cast<std::size_t>((e + 1) % 3)]);
            if (b < a) {
                std::swap(a, b);
            }
            ++edge_count[{a, b}];
        }
    }
    for (const auto& [edge, count] : edge_count) {
        ASSERT_EQ(count, 2) << "open or non-manifold edge";
    }
}

TEST(ArrowMesh, IsANonEmptyTriangleSoupWithUnitNormals) {
    const Mesh a = ses::arrow_mesh(Vec3d{0.0, 0.0, 1.0}, 1.0, 0.05, 0.12, 0.3, 12);
    ASSERT_GT(a.vertices.size(), 0u);
    EXPECT_EQ(a.vertices.size() % 3, 0u);
    EXPECT_EQ(a.normals.size(), a.vertices.size());
    for (const Vec3d& n : a.normals) {
        EXPECT_NEAR(std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z), 1.0, 1e-9);
    }
}

TEST(ArrowMesh, TipReachesTheLengthAndStaysWithinTheHead) {
    const double len = 1.0, head_r = 0.12, shaft_r = 0.05;
    const Mesh a = ses::arrow_mesh(Vec3d{0.0, 0.0, 1.0}, len, shaft_r, head_r, 0.3, 16);
    double max_z = -1e9, min_z = 1e9, max_r = 0.0;
    for (const Vec3d& v : a.vertices) {
        max_z = std::max(max_z, v.z);
        min_z = std::min(min_z, v.z);
        max_r = std::max(max_r, std::sqrt(v.x * v.x + v.y * v.y));
    }
    EXPECT_NEAR(max_z, len, 1e-9);
    EXPECT_NEAR(min_z, 0.0, 1e-9);
    EXPECT_LE(max_r, head_r + 1e-9);
    EXPECT_GT(max_r, shaft_r);
}

// Glass-shell vertex stream of the marker balls: xyz, normal, rgb, opacity.
TEST(ShellSoup, CarriesPositionNormalColourAndOpacityPerVertex) {
    const ses::ShellBall ball{kCenter, kRadius, 0.2f, 0.4f, 0.8f, 0.3f};
    const std::vector<float> soup =
        ses::shell_soup(std::span<const ses::ShellBall>(&ball, 1), 12, 16);
    const Mesh m = make_sphere();
    ASSERT_EQ(ses::kShellStride, 10);
    ASSERT_EQ(soup.size(), m.vertices.size() * 10u);
    for (std::size_t i = 0; i < m.vertices.size(); ++i) {
        const float* v = soup.data() + i * 10;
        EXPECT_EQ(v[0], static_cast<float>(m.vertices[i].x)) << i;
        EXPECT_EQ(v[1], static_cast<float>(m.vertices[i].y)) << i;
        EXPECT_EQ(v[2], static_cast<float>(m.vertices[i].z)) << i;
        EXPECT_EQ(v[3], static_cast<float>(m.normals[i].x)) << i;
        EXPECT_EQ(v[4], static_cast<float>(m.normals[i].y)) << i;
        EXPECT_EQ(v[5], static_cast<float>(m.normals[i].z)) << i;
        EXPECT_EQ(v[6], 0.2f) << i;
        EXPECT_EQ(v[7], 0.4f) << i;
        EXPECT_EQ(v[8], 0.8f) << i;
        EXPECT_EQ(v[9], 0.3f) << i;
    }
}

TEST(ShellSoup, ABallOfOpacityZeroOrLessHasNoShell) {
    const ses::ShellBall balls[3] = {
        {kCenter, kRadius, 1.0f, 0.0f, 0.0f, 0.0f},
        {Vec3d{0.0, 0.0, 0.0}, 0.5, 0.0f, 1.0f, 0.0f, 1.0f},
        {Vec3d{2.0, 0.0, 0.0}, 0.5, 0.0f, 0.0f, 1.0f, -0.5f},
    };
    const std::vector<float> soup = ses::shell_soup(balls, 12, 16);
    const std::vector<float> alone = ses::shell_soup(
        std::span<const ses::ShellBall>(&balls[1], 1), 12, 16);
    EXPECT_FALSE(alone.empty());
    EXPECT_EQ(soup, alone);
}

TEST(ShellSoup, BallsFollowInListOrder) {
    const ses::ShellBall balls[2] = {
        {kCenter, kRadius, 1.0f, 0.0f, 0.0f, 0.7f},
        {Vec3d{0.0, 0.0, 0.0}, 0.5, 0.0f, 1.0f, 0.0f, 0.2f},
    };
    const std::vector<float> soup = ses::shell_soup(balls, 12, 16);
    std::vector<float> joined = ses::shell_soup(
        std::span<const ses::ShellBall>(&balls[0], 1), 12, 16);
    const std::vector<float> second = ses::shell_soup(
        std::span<const ses::ShellBall>(&balls[1], 1), 12, 16);
    joined.insert(joined.end(), second.begin(), second.end());
    EXPECT_EQ(soup, joined);
    EXPECT_TRUE(ses::shell_soup({}, 12, 16).empty());
}

TEST(ArrowMesh, OrientsAlongAnArbitraryAxis) {
    const Mesh a = ses::arrow_mesh(Vec3d{1.0, 0.0, 0.0}, 2.0, 0.05, 0.12, 0.3, 8);
    double max_x = -1e9;
    for (const Vec3d& v : a.vertices) {
        max_x = std::max(max_x, v.x);
    }
    EXPECT_NEAR(max_x, 2.0, 1e-9);
}

}  // namespace
