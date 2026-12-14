module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>
export module ses.surface_pick;
export import ses.camera;
export import ses.marching_cubes;
import ses.vec;

export namespace ses {

namespace pick_detail {

// Moller-Trumbore, two-sided: ray parameter t > 0, infinity on a miss.
inline double ray_triangle(Vec3d eye, Vec3d dir, Vec3d a, Vec3d b,
                           Vec3d c) noexcept {
    constexpr double kMiss = std::numeric_limits<double>::infinity();
    constexpr double kEdge = 1e-9;  // a ray through a shared edge hits
    const Vec3d e1 = b - a;
    const Vec3d e2 = c - a;
    const Vec3d p = cross(dir, e2);
    const double det = dot(e1, p);
    if (det == 0.0) {
        return kMiss;
    }
    const Vec3d s = eye - a;
    const Vec3d q = cross(s, e1);
    const double u = dot(s, p) / det;
    const double v = dot(dir, q) / det;
    const double t = dot(e2, q) / det;
    return u >= -kEdge && v >= -kEdge && u + v <= 1.0 + kEdge && t > 0.0
               ? t
               : kMiss;
}

}  // namespace pick_detail

// Stage (x, y) under the NDC point: the nearest hit on the drawn triangle
// soup, else the z = 0 plane. Contract: tests/surface_pick_test.cpp.
inline StagePick pick_surface(const Mesh& surface, double azimuth,
                              double elevation, double distance, double fovy,
                              double aspect, double ndc_x,
                              double ndc_y) noexcept {
    if (!(distance > 0.0) || !(fovy > 0.0) || !(aspect > 0.0)) {
        return {};
    }
    const Vec3d eye = orbit_eye(azimuth, elevation, distance, Vec3d{});
    // View rows = camera right, up, back.
    const Mat4 view = look_at(eye, Vec3d{}, Vec3d{0.0, 1.0, 0.0});
    const double tf = std::tan(0.5 * fovy);
    const double cx = ndc_x * tf * aspect;
    const double cy = ndc_y * tf;
    const Vec3d dir{cx * view.m[0] + cy * view.m[1] - view.m[2],
                    cx * view.m[4] + cy * view.m[5] - view.m[6],
                    cx * view.m[8] + cy * view.m[9] - view.m[10]};
    double nearest = std::numeric_limits<double>::infinity();
    const auto& v = surface.vertices;
    for (std::size_t i = 0; i + 2 < v.size(); i += 3) {
        nearest = std::min(nearest, pick_detail::ray_triangle(
                                        eye, dir, v[i], v[i + 1], v[i + 2]));
    }
    if (std::isfinite(nearest)) {
        return {true, eye.x + nearest * dir.x, eye.y + nearest * dir.y};
    }
    return unproject_to_z0(azimuth, elevation, distance, fovy, aspect, ndc_x,
                           ndc_y);
}

}  // namespace ses
