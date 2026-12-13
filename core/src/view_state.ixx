module;
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <span>
#include <vector>
export module ses.view_state;

// Shell view state behind the F / [ ] hotkeys and their panel widgets: flow
// tracer toggle + Beer-Lambert fog absorbance (clamped, multiplicative hotkey
// step) + streakline advection step. Pure value type; the shell and ImGui
// panel are glue over it. Contract: tests/view_state_test.cpp.

export namespace ses {

// Streakline advection step per ticked frame (au): x1 readable-crawl
// baseline scaled by the pacing dial (tracer speed tracks sim speed).
inline constexpr double kFlowCrawlDt = 0.18;

inline constexpr double flow_advect_dt(int time_scale) noexcept {
    return kFlowCrawlDt * static_cast<double>(std::max(time_scale, 1));
}

// Temporal-accumulation gate: average only while NOTHING moves on screen --
// animating flow streaks AND in-flight overlay curves (photon streaks) must
// break the freeze, or their motion smears into the average.
inline constexpr bool accumulate_frame(bool scene_static, bool flow_animating,
                                       int moving_overlays) noexcept {
    return scene_static && !flow_animating && moving_overlays == 0;
}

struct OverlayCurveView {
    std::span<const float> xyz;
    std::span<const float> rgba;  // per-vertex colour, empty = tint
    std::array<float, 4> tint{};
    bool fill = false;
};

// Did the overlay polylines change since the previous call? Compares contents,
// so no producer has to report its edits. Ask only on frames that would
// otherwise accumulate: any other frame restarts the average anyway.
class OverlayMotion {
public:
    bool moved(std::span<const OverlayCurveView> curves) {
        if (std::ranges::equal(seen_, curves, same)) {
            return false;
        }
        seen_.resize(curves.size());
        for (std::size_t i = 0; i < curves.size(); ++i) {
            const OverlayCurveView& c = curves[i];
            seen_[i].xyz.assign(c.xyz.begin(), c.xyz.end());
            seen_[i].rgba.assign(c.rgba.begin(), c.rgba.end());
            seen_[i].tint = c.tint;
            seen_[i].fill = c.fill;
        }
        return true;
    }

private:
    struct Seen {
        std::vector<float> xyz;
        std::vector<float> rgba;
        std::array<float, 4> tint{};
        bool fill = false;
    };

    // Bytewise: a NaN vertex must not read as perpetual motion.
    static bool same_bytes(std::span<const float> a, std::span<const float> b) {
        return a.size() == b.size() &&
               (a.empty() ||
                std::memcmp(a.data(), b.data(), a.size_bytes()) == 0);
    }
    static bool same(const Seen& s, const OverlayCurveView& c) {
        return s.fill == c.fill && s.tint == c.tint &&
               same_bytes(s.xyz, c.xyz) && same_bytes(s.rgba, c.rgba);
    }

    std::vector<Seen> seen_;
};

// Nucleus-ball opacity dial.
inline constexpr double kMarkerOpacityMin = 0.0;  // no ball and no shell
inline constexpr double kMarkerOpacityMax = 1.0;  // the ball ends the ray march

inline constexpr double clamp_marker_opacity(double a) noexcept {
    return std::clamp(a, kMarkerOpacityMin, kMarkerOpacityMax);
}

struct ViewState {
    static constexpr double kAbsorbMin = 0.1;
    static constexpr double kAbsorbMax = 50.0;
    static constexpr double kAbsorbStep = 1.3;  // '[' divides, ']' multiplies

    bool flow = false;         // Key F: probability-current flow particles
    double absorbance = 0.68;  // Beer-Lambert opacity of the |psi|^2 fog

    void toggle_flow() noexcept { flow = !flow; }

    void set_absorbance(double a) noexcept {
        absorbance = std::clamp(a, kAbsorbMin, kAbsorbMax);
    }

    // dir > 0: one hotkey step denser (']'), dir < 0: one step thinner ('['),
    // 0: no-op. Saturates at the range ends.
    void step_absorbance(int dir) noexcept {
        if (dir > 0) {
            set_absorbance(absorbance * kAbsorbStep);
        } else if (dir < 0) {
            set_absorbance(absorbance / kAbsorbStep);
        }
    }
};

}  // namespace ses
