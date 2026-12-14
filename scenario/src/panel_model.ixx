module;
#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
export module ses.scenario.panel_model;

// Decisions behind the ImGui panels (app.imgui_ui is layout glue over them).
// CONTRACT: tests/panel_model_test.cpp.

export namespace ses_shell {

enum class SliderApply { Live, OnRelease };

// A Ctrl+click field parses "nan", which ImGui's clamp and std::clamp pass.
inline float keep_finite(float edited, float before) noexcept {
    return std::isfinite(edited) ? edited : before;
}

// The one slider the user holds (ImGui has a single active item). It keeps
// the user's value until released: ImGui reports an edit on every frame whose
// *v differs from the cursor's value, so *v re-read from a setter that clamps
// or converts units would re-run that setter each frame.
struct SliderHold {
    unsigned id = 0;  // ImGuiID; 0 = none
    float value = 0.0f;

    // Value to hand to the widget this frame.
    float seed(unsigned slider, float truth) const noexcept {
        return slider == id ? value : truth;
    }

    // After the widget ran (it left `shown`): the edit to apply, if any.
    std::optional<double> settle(SliderApply apply, unsigned slider,
                                 float truth, float shown, bool active,
                                 bool released) noexcept {
        const float seeded = seed(slider, truth);
        const float kept = keep_finite(shown, seeded);
        if (active) {
            id = slider;
            value = kept;
        } else if (slider == id) {
            id = 0;
        }
        const bool edit = apply == SliderApply::Live
                              ? kept != seeded
                              : released && kept != truth;
        return edit ? std::optional<double>{kept} : std::nullopt;
    }
};

// {E (eV), |c_n|^2} per basis level.
using StripLevels = std::vector<std::pair<double, double>>;

struct StripLine {
    double ev;
    float brightness;  // |c_n|, absolute: psi is normalized
};

inline bool strip_shows(double ev, double w, double emax_ev) noexcept {
    return std::isfinite(ev) && ev >= 0.0 && ev <= emax_ev &&
           std::isfinite(w) && w > 0.0;
}

// Visible lines of the state-spectrum strip over 0..emax_ev.
inline std::vector<StripLine> strip_lines(const StripLevels& levels,
                                          double emax_ev) {
    std::vector<StripLine> lines;
    for (const auto& [ev, w] : levels) {
        if (!strip_shows(ev, w, emax_ev)) {
            continue;
        }
        const float b = std::min(static_cast<float>(std::sqrt(w)), 1.0f);
        if (b >= 0.02f) {
            lines.push_back({ev, b});
        }
    }
    return lines;
}

// The weight the window holds; no levels = psi is still settling.
inline std::string strip_footer(const StripLevels& levels, double emax_ev) {
    if (levels.empty()) {
        return std::format("0-{:.0f} eV  settling", emax_ev);
    }
    double in_band = 0.0;
    for (const auto& [ev, w] : levels) {
        in_band += strip_shows(ev, w, emax_ev) ? w : 0.0;
    }
    return std::format("0-{:.0f} eV  in band: {:.0f}%", emax_ev,
                       100.0 * in_band);
}

struct SpectralLine {
    int cents;  // 0.01 eV
    int count;
};

// Photon energies (eV) as ascending 0.01 eV lines over (0, emax].
inline std::vector<SpectralLine> bucket_lines(std::span<const double> ev,
                                              double emax) {
    std::map<int, int> counts;
    for (const double e : ev) {
        if (std::isfinite(e) && e > 0.0 && e <= emax) {
            ++counts[static_cast<int>(std::lround(e * 100.0))];
        }
    }
    std::vector<SpectralLine> lines;
    lines.reserve(counts.size());
    for (const auto& [cents, count] : counts) {
        lines.push_back({cents, count});
    }
    return lines;
}

// BilliardApi::avg_center_fraction for display.
inline std::string center_ratio_text(double ratio) {
    return ratio < 0.0 ? "n/a" : std::format("{:.2f}", ratio);
}

}  // namespace ses_shell
