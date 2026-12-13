module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <vector>
export module ses.sphere;
export import ses.marching_cubes;
export import ses.vec;


// UV-sphere triangle soup; shared directions (j % segments wrap) weld the
// seam bitwise; the per-segment pole vertices agree only to rounding
// (sin(pi) != 0).


export namespace ses {

inline Mesh sphere_mesh(Vec3d center, double radius, int rings, int segments) {
    std::vector<Vec3d> dir(static_cast<std::size_t>((rings + 1) * segments));
    for (int i = 0; i <= rings; ++i) {
        const double theta = std::numbers::pi * i / rings;
        const double st = std::sin(theta);
        const double ct = std::cos(theta);
        for (int j = 0; j < segments; ++j) {
            const double phi = 2.0 * std::numbers::pi * j / segments;
            dir[static_cast<std::size_t>(i * segments + j)] =
                Vec3d{st * std::cos(phi), st * std::sin(phi), ct};
        }
    }
    auto at = [&](int i, int j) {
        return dir[static_cast<std::size_t>(i * segments + (j % segments))];
    };

    Mesh m;
    auto emit = [&](Vec3d u) {
        m.vertices.push_back(center + radius * u);
        m.normals.push_back(u);
    };

    for (int j = 0; j < segments; ++j) {
        // top cap
        emit(at(0, j));
        emit(at(1, j));
        emit(at(1, j + 1));
        // middle bands
        for (int i = 1; i + 1 < rings; ++i) {
            const Vec3d a = at(i, j);
            const Vec3d b = at(i + 1, j);
            const Vec3d c = at(i + 1, j + 1);
            const Vec3d d = at(i, j + 1);
            emit(a);
            emit(b);
            emit(c);
            emit(a);
            emit(c);
            emit(d);
        }
        // bottom cap
        emit(at(rings - 1, j));
        emit(at(rings, j));
        emit(at(rings - 1, j + 1));
    }
    return m;
}

// CPU reference only: the renderer instances one unit sphere instead
// (vk_render ensure_marker_vbuf), so this layout reaches no screen.
struct ShellBall {
    Vec3d center;
    double radius{};
    float r{1.0f};
    float g{1.0f};
    float b{1.0f};
    float opacity{1.0f};
};

inline constexpr int kShellStride = 10;  // xyz, normal, rgb, opacity

// Vertex stream of the shells, list order; a ball of opacity <= 0 has none.
inline std::vector<float> shell_soup(std::span<const ShellBall> balls, int rings,
                                     int segments) {
    const auto lit = [](const ShellBall& b) { return b.opacity > 0.0f; };
    const auto n_lit =
        static_cast<std::size_t>(std::ranges::count_if(balls, lit));
    std::vector<float> out;
    for (const ShellBall& ball : balls) {
        if (!lit(ball)) {
            continue;
        }
        const Mesh m = sphere_mesh(ball.center, ball.radius, rings, segments);
        if (out.empty()) {
            // same rings x segments for every ball: one allocation
            out.reserve(n_lit * m.vertices.size() * kShellStride);
        }
        for (std::size_t i = 0; i < m.vertices.size(); ++i) {
            const Vec3d& p = m.vertices[i];
            const Vec3d& n = m.normals[i];
            out.insert(out.end(),
                       {static_cast<float>(p.x), static_cast<float>(p.y),
                        static_cast<float>(p.z), static_cast<float>(n.x),
                        static_cast<float>(n.y), static_cast<float>(n.z), ball.r,
                        ball.g, ball.b, ball.opacity});
        }
    }
    return out;
}

// Unit OUTWARD normals (shaft radial, base caps -d, cone head); triangles CCW
// from outside. mesh.frag's diffuse uses abs(dot(n, view)); its specular
// max(dot(n, view), 0) needs the outward sign.
inline Mesh arrow_mesh(Vec3d dir, double len, double shaft_r, double head_r,
                       double head_frac, int segments) {
    const Vec3d d = normalized(dir);
    // helper not near-parallel to d, so cross(helper,d) is stable
    const Vec3d helper =
        (std::abs(d.x) < 0.9) ? Vec3d{1.0, 0.0, 0.0} : Vec3d{0.0, 1.0, 0.0};
    const Vec3d u = normalized(cross(helper, d));
    const Vec3d v = cross(d, u);
    const double shaft_len = len * (1.0 - head_frac);
    const double head_len = len * head_frac;
    const Vec3d neck = shaft_len * d;
    const Vec3d tip = len * d;
    const Vec3d back = -1.0 * d;

    Mesh m;
    auto emit = [&](Vec3d p, Vec3d n) {
        m.vertices.push_back(p);
        m.normals.push_back(n);
    };
    auto radial = [&](int k) {
        const double a = 2.0 * std::numbers::pi * k / segments;
        return std::cos(a) * u + std::sin(a) * v;
    };

    for (int k = 0; k < segments; ++k) {
        const Vec3d r0 = radial(k);
        const Vec3d r1 = radial(k + 1);
        // shaft side
        const Vec3d b0 = shaft_r * r0;
        const Vec3d b1 = shaft_r * r1;
        const Vec3d t0 = neck + shaft_r * r0;
        const Vec3d t1 = neck + shaft_r * r1;
        emit(b0, r0);
        emit(b1, r1);
        emit(t1, r1);
        emit(b0, r0);
        emit(t1, r1);
        emit(t0, r0);
        // shaft base cap
        emit(Vec3d{0.0, 0.0, 0.0}, back);
        emit(b1, back);
        emit(b0, back);
        // head base disk
        const Vec3d h0 = neck + head_r * r0;
        const Vec3d h1 = neck + head_r * r1;
        emit(neck, back);
        emit(h1, back);
        emit(h0, back);
        // cone side
        const Vec3d n0 = normalized(head_len * r0 + head_r * d);
        const Vec3d n1 = normalized(head_len * r1 + head_r * d);
        emit(h0, n0);
        emit(h1, n1);
        emit(tip, normalized(n0 + n1));
    }
    return m;
}

}  // namespace ses
