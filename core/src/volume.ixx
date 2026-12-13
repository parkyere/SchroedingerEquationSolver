module;
#include <utility>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <span>
#include <vector>
export module ses.volume;

import ses.colormap;
import ses.vec;


// Shader ray marcher mirrors these formulas; correctness pinned here
// (tests/volume_test.cpp) since shaders can't be unit-tested.


export namespace ses {

struct RayHit {
    bool hit{};
    double t_near{};
    double t_far{};
};

// Slab method. Raw interval: t_near < 0 means origin inside; caller clamps max(t_near, 0).
inline constexpr RayHit ray_box(Vec3d origin, Vec3d dir, Vec3d box_min, Vec3d box_max) noexcept {
    double t_near = -std::numeric_limits<double>::infinity();
    double t_far = std::numeric_limits<double>::infinity();

    const double o[3] = {origin.x, origin.y, origin.z};
    const double d[3] = {dir.x, dir.y, dir.z};
    const double lo[3] = {box_min.x, box_min.y, box_min.z};
    const double hi[3] = {box_max.x, box_max.y, box_max.z};

    for (int axis = 0; axis < 3; ++axis) {
        if (d[axis] == 0.0) {
            if (o[axis] < lo[axis] || o[axis] > hi[axis]) {
                return RayHit{false, 0.0, 0.0};
            }
            continue;
        }
        double t1 = (lo[axis] - o[axis]) / d[axis];
        double t2 = (hi[axis] - o[axis]) / d[axis];
        if (t1 > t2) {
            std::swap(t1, t2);
        }
        t_near = std::max(t_near, t1);
        t_far = std::min(t_far, t2);
        if (t_near > t_far) {
            return RayHit{false, 0.0, 0.0};
        }
    }
    return RayHit{true, t_near, t_far};
}

// dir must be unit length. Raw interval: t_near < 0 when origin inside; tangent -> t_near == t_far.
inline RayHit ray_sphere(Vec3d origin, Vec3d dir, Vec3d center, double radius) noexcept {
    const Vec3d oc = origin - center;
    const double b = dot(oc, dir);
    const double c = dot(oc, oc) - radius * radius;
    const double disc = b * b - c;
    if (disc < 0.0) {
        return RayHit{false, 0.0, 0.0};
    }
    const double s = std::sqrt(disc);
    return RayHit{true, -b - s, -b + s};
}

// Beer-Lambert opacity of one step.
inline double sample_alpha(double density01, double absorbance, double step) noexcept {
    return 1.0 - std::exp(-absorbance * density01 * step);
}

struct Rgba {
    double r{};
    double g{};
    double b{};
    double a{};
};

struct VolumeSample {
    Rgb color;
    double alpha{};
};

inline constexpr double kAlphaSaturated = 0.999;  // march early-out: drops <= 1e-3 of alpha

// Premultiplied front-to-back "over": s goes behind what `out` already holds.
inline constexpr void composite_over(Rgba& out, const VolumeSample& s) noexcept {
    const double w = (1.0 - out.a) * s.alpha;
    out.r += w * s.color.r;
    out.g += w * s.color.g;
    out.b += w * s.color.b;
    out.a += w;
}

inline Rgba composite_front_to_back(std::span<const VolumeSample> samples) noexcept {
    Rgba out{};
    for (const VolumeSample& s : samples) {
        composite_over(out, s);
        if (out.a >= kAlphaSaturated) {
            break;
        }
    }
    return out;
}

// Marker ball as the ray marcher sees it. opacity >= kMarkerOpaque:
// the ball ends the march at its entry; in (0, kMarkerOpaque): a translucent
// layer there; <= 0: no ball.
struct MarkerBall {
    Vec3d center;
    double radius{};
    double opacity{1.0};
};

struct MarkerLayer {
    double t{};
    int index{};
};

struct MarkerPlan {
    int opaque{-1};                   // ball ending the march, -1 = none
    double t_stop{};                  // its entry depth, else t_far
    std::vector<MarkerLayer> layers;  // translucent entries, front to back
};

inline constexpr double kMarkerOpaque = 0.999;

// A ball of opacity > 0 counts when its entry lies in (t_near, t_stop): eye
// or clip at t_near in a ball -> ignored. Equal depths: lower index first.
// Only the `capacity` nearest layers are kept.
inline MarkerPlan plan_markers(Vec3d origin, Vec3d dir,
                               std::span<const MarkerBall> balls, double t_near,
                               double t_far, int capacity) {
    MarkerPlan plan;
    plan.t_stop = t_far;
    const int n = static_cast<int>(balls.size());
    for (int i = 0; i < n; ++i) {
        const MarkerBall& b = balls[static_cast<std::size_t>(i)];
        if (b.opacity < kMarkerOpaque) {
            continue;
        }
        const RayHit h = ray_sphere(origin, dir, b.center, b.radius);
        if (h.hit && h.t_near > t_near && h.t_near < plan.t_stop) {
            plan.opaque = i;
            plan.t_stop = h.t_near;
        }
    }
    for (int i = 0; i < n; ++i) {
        const MarkerBall& b = balls[static_cast<std::size_t>(i)];
        if (b.opacity >= kMarkerOpaque || b.opacity <= 0.0) {
            continue;
        }
        const RayHit h = ray_sphere(origin, dir, b.center, b.radius);
        if (!h.hit || h.t_near <= t_near || h.t_near >= plan.t_stop) {
            continue;
        }
        std::size_t at = plan.layers.size();
        while (at > 0 && plan.layers[at - 1].t > h.t_near) {
            --at;
        }
        plan.layers.insert(plan.layers.begin() + static_cast<std::ptrdiff_t>(at),
                           MarkerLayer{h.t_near, i});
        if (static_cast<int>(plan.layers.size()) > capacity) {
            plan.layers.pop_back();
        }
    }
    return plan;
}

struct DepthSample {
    double t{};
    VolumeSample sample;
};

// Cloud samples and marker layers, each front to back: a layer composites
// ahead of every sample at t >= its depth; the rest after the last sample
// (the march may saturate or skip past a layer without visiting it).
inline Rgba composite_with_layers(std::span<const DepthSample> samples,
                                  std::span<const DepthSample> layers) noexcept {
    Rgba out{};
    std::size_t next = 0;
    for (const DepthSample& s : samples) {
        while (next < layers.size() && layers[next].t <= s.t) {
            composite_over(out, layers[next].sample);
            ++next;
        }
        composite_over(out, s.sample);
        if (out.a >= kAlphaSaturated) {
            break;
        }
    }
    while (next < layers.size()) {
        composite_over(out, layers[next].sample);
        ++next;
    }
    return out;
}

// Glass shell of a marker ball at a surface point (marker.frag mirror),
// premultiplied; facing = |n . view| in [0, 1]. Rim alpha 0.56, centre 0.06
// under a white glint; the ball's opacity scales all of it.
inline Rgba glass_shell(double facing, Rgb color, double opacity) noexcept {
    const double fres = std::pow(1.0 - facing, 3.0);
    const double spec = std::pow(facing, 48.0);
    const double alpha = 0.06 + 0.50 * fres;
    const double tint = 0.35 + 0.65 * fres;
    const double glint = 0.6 * spec;
    const double halo = 0.25 * spec;
    return {opacity * ((color.r * tint + 0.9 * glint) * alpha + halo),
            opacity * ((color.g * tint + 0.9 * glint) * alpha + halo),
            opacity * ((color.b * tint + 0.95 * glint) * alpha + halo),
            opacity * alpha};
}

// Render-contract metric over two RGBA8 frames: pixels with a colour channel
// more than `tol` apart (alpha ignored). -1: sizes differ or not whole RGBA8
// pixels.
inline int changed_pixels(std::span<const std::uint8_t> a,
                          std::span<const std::uint8_t> b, int tol) noexcept {
    if (a.size() != b.size() || a.size() % 4 != 0) {
        return -1;
    }
    int changed = 0;
    for (std::size_t p = 0; p < a.size(); p += 4) {
        bool moved = false;
        for (std::size_t c = 0; c < 3; ++c) {
            const int d = static_cast<int>(a[p + c]) - static_cast<int>(b[p + c]);
            moved = moved || d > tol || -d > tol;
        }
        changed += moved ? 1 : 0;
    }
    return changed;
}

// phase_color baked to a LUT at bin centers so the GPU samples verified colors, not a re-derived formula.
inline std::vector<Rgb> phase_lut(int n) {
    std::vector<Rgb> lut(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double theta =
            -std::numbers::pi + 2.0 * std::numbers::pi * (i + 0.5) / n;
        lut[static_cast<std::size_t>(i)] = phase_color(theta);
    }
    return lut;
}

}  // namespace ses
