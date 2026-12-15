module;
#include <imgui.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
export module app.imgui_ui;
export import ses.scenario;
import ses.scenario.panel_model;
import ses.scenario.anderson1d_director;
import ses.scenario.bloch1d_director;
import ses.scenario.corral2d_director;
import ses.scenario.doubleslit2d_director;
import ses.scenario.doublewell1d_director;
import ses.scenario.harmonic1d_director;
import ses.scenario.landau2d_director;
import ses.scenario.qdot2d_director;
import ses.scenario.qpc2d_director;
import ses.view_state;


export namespace app {

constexpr double kHaToEv = ses_shell::kHaToEv;
// CODATA atomic unit of electric field, E_h / (e a0).
constexpr double kAuEfieldToVm = 5.14220674e11;

constexpr const char* kAxisNames[3] = {"x", "y", "z"};
constexpr const char* kBAxisNames[3] = {"Bx", "By", "Bz"};

struct UiState {
    ses::CrossSection section;
    ses_shell::SliderHold held;
};

// Button on the current row, or on the next one when the window is too narrow.
inline bool row_button(const char* label) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const float width = ImGui::CalcTextSize(label, nullptr, true).x +
                        2.0f * style.FramePadding.x;
    const float right =
        ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    if (ImGui::GetItemRectMax().x + style.ItemSpacing.x + width <= right) {
        ImGui::SameLine();
    }
    return ImGui::Button(label);
}

inline void draw_axis_cycle(const char* id, int& axis) {
    const char* name = kAxisNames[axis];
    ImGui::PushID(id);
    if (ImGui::Button(name)) {
        axis = (axis + 1) % 3;
    }
    ImGui::PopID();
}

// Slider over a value the panel owns.
inline void panel_slider(const char* label, float& value, float lo, float hi,
                         const char* fmt) {
    const float before = value;
    ImGui::SliderFloat(label, &value, lo, hi, fmt,
                       ImGuiSliderFlags_AlwaysClamp);
    value = ses_shell::keep_finite(value, before);
}

// Slider over a value the director owns; the result is the edit to apply.
inline std::optional<double> director_slider(
    UiState& ui, const char* label, double truth, double lo, double hi,
    const char* fmt, ImGuiSliderFlags flags = 0,
    ses_shell::SliderApply apply = ses_shell::SliderApply::Live) {
    const ImGuiID id = ImGui::GetID(label);
    const float now = static_cast<float>(truth);
    float shown = ui.held.seed(id, now);
    ImGui::SliderFloat(label, &shown, static_cast<float>(lo),
                       static_cast<float>(hi), fmt,
                       flags | ImGuiSliderFlags_AlwaysClamp);
    return ui.held.settle(apply, id, now, shown, ImGui::IsItemActive(),
                          ImGui::IsItemDeactivatedAfterEdit());
}

// The same over an energy: Ha in and out, eV on screen.
inline std::optional<double> ev_slider(UiState& ui, const char* label,
                                       double truth_ha, double lo_ha,
                                       double hi_ha, const char* fmt,
                                       ses_shell::SliderApply apply =
                                           ses_shell::SliderApply::Live) {
    const float ev = static_cast<float>(kHaToEv);
    const auto v = director_slider(ui, label, static_cast<float>(truth_ha) * ev,
                                   static_cast<float>(lo_ha) * ev,
                                   static_cast<float>(hi_ha) * ev, fmt, 0, apply);
    return v ? std::optional<double>{static_cast<float>(*v) / ev} : v;
}

template <typename ShellT>
void draw_cross_section(ShellT& shell, UiState& ui) {
    ses::CrossSection& cut = ui.section;
    const double box = shell.box_half_extent();  // Bohr, live grid
    ImGui::Checkbox("Clip plane", &cut.clip_on);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Cut the cloud open along a plane through the "
                          "nucleus to see the interior.");
    }
    if (cut.clip_on) {
        ImGui::SameLine();
        draw_axis_cycle("clipax", cut.clip_axis);
        ImGui::SameLine();
        if (ImGui::Button(cut.clip_sign > 0 ? "side +" : "side -")) {
            cut.clip_sign = -cut.clip_sign;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(140.0f);
        const float fbox = static_cast<float>(box);
        cut.clip_offset = std::clamp(cut.clip_offset, -fbox, fbox);
        panel_slider("clip @", cut.clip_offset, -fbox, fbox, "%.0f a0");
    }
    ImGui::Checkbox("Slice", &cut.slice_on);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Paint psi on a plane through the nucleus -- a "
                          "cross-section sheet. Nodal planes show as dark "
                          "bands.");
    }
    if (cut.slice_on) {
        ImGui::SameLine();
        draw_axis_cycle("sliceax", cut.slice_axis);
        ImGui::SameLine();
        ImGui::SetNextItemWidth(120.0f);
        int map = static_cast<int>(cut.slice_map);
        if (ImGui::Combo("map", &map, "Density\0Re(psi)\0Phase\0")) {
            cut.slice_map = static_cast<ses::SliceMap>(map);
        }
        ImGui::SetNextItemWidth(220.0f);
        const float fbox = static_cast<float>(box);
        cut.slice_offset = std::clamp(cut.slice_offset, -fbox, fbox);
        panel_slider("slice @", cut.slice_offset, -fbox, fbox, "%.0f a0");
    }
}

template <typename ShellT>
void draw_scene_picker(ShellT& shell) {
    int cur = shell.scene_index();
    ImGui::SetNextItemWidth(200.0f);
    // Labels come from the shell's scene table so the combo can never drift
    // out of sync with the registered scenes.
    std::vector<const char*> labels;
    labels.reserve(static_cast<std::size_t>(shell.scene_count()));
    for (int i = 0; i < shell.scene_count(); ++i) {
        labels.push_back(shell.scene_label(i));
    }
    if (ImGui::Combo("Scene", &cur, labels.data(),
                     static_cast<int>(labels.size()))) {
        shell.request_scene(cur);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Switch the active quantum scene live (%d 1D/2D/3D "
                          "and spin scenarios).",
                          shell.scene_count());
    }
    ImGui::Separator();
}

template <typename ShellT>
void draw_perf_readout(ShellT& shell) {
    const double rate = shell.sim_rate();
    const double base = shell.baseline_sim_rate();
    ImGui::Text("%.1f fps   %.2f au/s%s", ImGui::GetIO().Framerate, rate,
                base > 0.0 ? "" : " (warming up)");
    if (base > 0.0) {
        ImGui::SameLine();
        ImGui::Text("(x%.1f)", rate / base);
    }
    ImGui::Separator();
}

template <typename ShellT>
void draw_time_scale(ShellT& shell) {
    int scale = shell.time_scale();
    if (ImGui::SliderInt("Time scale", &scale, 1,
                         ses_shell::kTimeScaleMax, "x%d",
                         ImGuiSliderFlags_AlwaysClamp)) {
        shell.set_time_scale(scale);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Run N integrator steps per rendered frame (same "
                          "dt -- accuracy is unchanged).\nWhen the GPU "
                          "saturates, the frame rate drops instead.");
    }
}

constexpr float kPanelMargin = 8.0f;

// The one Controls window: PanelHeight sets its height, the user its width.
inline void open_controls(const ses_shell::PanelHeight& height) {
    ImGui::SetNextWindowPos(ImVec2(kPanelMargin, kPanelMargin),
                            ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(430, 0), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(0, 0),
                                        ImVec2(FLT_MAX, height.longest));
    // ImGui compares the content with the LAST frame's size: without the flag
    // a scrollbar flashes whenever the content grows.
    ImGui::Begin("Controls", nullptr,
                 ImGuiWindowFlags_NoCollapse |
                     (height.scrolls ? ImGuiWindowFlags_None
                                     : ImGuiWindowFlags_NoScrollbar));
}

// Whether the user has hold of the upper or lower edge: with the mouse, for
// which ImGui shapes the cursor, or with Shift + arrows after Ctrl+Tab, for
// which any Ctrl + Shift is taken.
inline bool height_held() {
    const ImGuiIO& io = ImGui::GetIO();
    const ImGuiMouseCursor cursor = ImGui::GetMouseCursor();
    const bool resizes = cursor == ImGuiMouseCursor_ResizeNS ||
                         cursor == ImGuiMouseCursor_ResizeNESW ||
                         cursor == ImGuiMouseCursor_ResizeNWSE;
    return (resizes && ImGui::IsMouseDown(ImGuiMouseButton_Left)) ||
           (io.KeyCtrl && io.KeyShift);
}

inline void close_controls(ses_shell::PanelHeight& height) {
    const ImGuiStyle& style = ImGui::GetStyle();
    const ImGuiViewport* screen = ImGui::GetMainViewport();
    const float content =
        ImGui::GetCursorPosY() - style.ItemSpacing.y + style.WindowPadding.y;
    const float room = screen->WorkPos.y + screen->WorkSize.y - kPanelMargin -
                       ImGui::GetWindowPos().y;
    height.settle(ImGui::GetWindowHeight(), content, room, height_held());
    ImGui::SetWindowSize(ImVec2(ImGui::GetWindowWidth(), height.given));
    ImGui::End();
}

// Shared panel chrome: picker + perf on top, time scale + wrapped status at
// the bottom (hydrogen keeps a custom tail and only uses begin_panel).
template <typename ShellT>
void begin_panel(ShellT& shell) {
    open_controls(shell.panel_height());
    draw_scene_picker(shell);
    draw_perf_readout(shell);
}

template <typename ShellT>
void end_panel(ShellT& shell) {
    draw_time_scale(shell);
    ImGui::Separator();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(shell.status_text().c_str());
    ImGui::PopTextWrapPos();
    close_controls(shell.panel_height());
}

// Replaces the scene's panel once the GPU is lost: the notice alone.
template <typename ShellT>
void draw_halt_panel(ShellT& shell) {
    open_controls(shell.panel_height());
    ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(255, 110, 90, 255));
    ImGui::TextWrapped("%s", shell.status_text().c_str());
    ImGui::PopStyleColor();
    close_controls(shell.panel_height());
}

// Shell-wide view controls mirroring the global hotkeys F and [ ].
template <typename ShellT>
void draw_view_controls(ShellT& shell, UiState& ui) {
    if (ImGui::Button(shell.flow_on() ? "Flow off (F)" : "Flow (F)")) {
        shell.toggle_flow();
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Probability-current flow tracers (Bohmian "
                          "velocity field) over the cloud view.");
    }
    ImGui::SameLine();
    // Fill the rest of the row; the label rides INSIDE the slider so it can
    // never clip past the window edge.
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (const auto v =
            director_slider(ui, "##fog", shell.absorbance(),
                            ses::ViewState::kAbsorbMin,
                            ses::ViewState::kAbsorbMax,
                            "Fog ([ ]) %.2f", ImGuiSliderFlags_Logarithmic)) {
        shell.set_absorbance(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Beer-Lambert absorbance of the |psi|^2 fog "
                          "(hotkeys [ / ] step it by %.1fx).",
                          ses::ViewState::kAbsorbStep);
    }
}

// Vertical energy spectrometer chrome: a right-side floating window with a
// rainbow ENERGY-SCALE decoration (red = bottom/low E, violet = top/high E;
// not physical color -- most H lines are UV/IR) and 0..emax axis ticks.
// plot(dl, bx, bw, by, bh, emax) stamps the scene's spectral lines as
// horizontal ticks over the bar (low E at the bottom); footer sits below it.
template <typename PlotFn>
inline void draw_energy_spectrometer(const char* title, double emax,
                                     const char* footer, PlotFn plot) {
    const ImGuiIO& io = ImGui::GetIO();
    const float win_w = 190.0f;
    const float win_h = io.DisplaySize.y * 0.78f;
    ImGui::SetNextWindowPos(
        ImVec2(io.DisplaySize.x - win_w - 10.0f, 48.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(win_w, win_h), ImGuiCond_Always);
    ImGui::Begin(title, nullptr,
                 ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                     ImGuiWindowFlags_NoMove);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 origin = ImGui::GetCursorScreenPos();
    const float bx = origin.x + 4.0f;
    const float bw = 30.0f;
    const float by = origin.y + 12.0f;
    // The bar takes what the axis margin and the footer line leave.
    const float axis_margin = 20.0f;
    const float bh = ImGui::GetContentRegionAvail().y - axis_margin -
                     ImGui::GetTextLineHeightWithSpacing();
    // Rainbow scale, 7 stops red(bottom) -> violet(top).
    const ImU32 stops[7] = {
        IM_COL32(225, 40, 40, 255),  IM_COL32(235, 140, 35, 255),
        IM_COL32(235, 215, 45, 255), IM_COL32(60, 195, 85, 255),
        IM_COL32(55, 130, 235, 255), IM_COL32(45, 60, 180, 255),
        IM_COL32(150, 60, 220, 255)};
    for (int s = 0; s < 6; ++s) {
        const float y_lo = by + bh * (1.0f - s / 6.0f);
        const float y_hi = by + bh * (1.0f - (s + 1) / 6.0f);
        dl->AddRectFilledMultiColor(ImVec2(bx, y_hi), ImVec2(bx + bw, y_lo),
                                    stops[s + 1], stops[s + 1], stops[s],
                                    stops[s]);
    }
    dl->AddRect(ImVec2(bx - 1, by - 1), ImVec2(bx + bw + 1, by + bh + 1),
                IM_COL32(200, 200, 210, 160));
    char buf[32];
    for (int t = 0; t <= 4; ++t) {
        const double ev = emax * t / 4.0;
        const float y = by + bh * static_cast<float>(1.0 - ev / emax);
        dl->AddLine(ImVec2(bx + bw, y), ImVec2(bx + bw + 4, y),
                    IM_COL32(200, 200, 210, 160));
        std::snprintf(buf, sizeof(buf), "%.1f", ev);
        dl->AddText(ImVec2(bx + bw + 6, y - 7), IM_COL32(180, 180, 190, 200),
                    buf);
    }
    plot(dl, bx, bw, by, bh, emax);
    ImGui::Dummy(ImVec2(win_w - 20.0f, bh + axis_margin));
    ImGui::TextDisabled("%s", footer);
    ImGui::End();
}

// Hydrogen emission spectrometer: discrete emitted-photon lines over time.
inline void draw_spectrometer(ses_shell::HydrogenApi& hy) {
    const double emax = hy.spectro_max_ev();
    if (!(std::isfinite(emax) && emax > 0.0)) {
        return;  // HydrogenApi default: 0 hides the strip
    }
    std::vector<double> ev(static_cast<std::size_t>(hy.spectro_count()));
    for (std::size_t i = 0; i < ev.size(); ++i) {
        ev[i] = hy.spectro_ev(static_cast<int>(i));
    }
    const std::vector<ses_shell::SpectralLine> lines =
        ses_shell::bucket_lines(ev, emax);
    char footer[32];
    std::snprintf(footer, sizeof(footer), "photons: %d", hy.spectro_count());
    draw_energy_spectrometer(
        "Spectrometer", emax, footer,
        [&lines](ImDrawList* dl, float bx, float bw, float by, float bh,
                 double emax_ev) {
            char lbl[32];
            for (const ses_shell::SpectralLine& line : lines) {
                const double line_ev = line.cents / 100.0;
                const float y =
                    by + bh * static_cast<float>(1.0 - line_ev / emax_ev);
                // Repeats brighten.
                const int a = line.count > 2 ? 255 : 160 + 32 * line.count;
                dl->AddRectFilled(ImVec2(bx - 3, y - 1),
                                  ImVec2(bx + bw + 3, y + 1),
                                  IM_COL32(255, 255, 255, a));
                std::snprintf(lbl, sizeof(lbl), "%.2f eV x%d", line_ev,
                              line.count);
                dl->AddText(ImVec2(bx + bw + 34, y - 7),
                            IM_COL32(255, 255, 255, 230), lbl);
            }
        });
}

template <typename ShellT>
void draw_hydrogen_panel(ShellT& shell, UiState& ui, ses_shell::HydrogenApi& hy) {
    begin_panel(shell);

    // Rows kept to <=4 buttons so they fit the 430 px window without the
    // user having to widen it (5 clipped "Face z" off the edge).
    if (ImGui::Button("Measure (M)")) shell.measure_now();
    ImGui::SameLine();
    if (ImGui::Button("Measure nlm (E)")) hy.measure_energy_now();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Maximal measurement of H, L^2 and L_z: collapse "
                          "onto one |n, l, m>\nwith signed m.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset (R)")) shell.reset_simulation();

    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    ImGui::SameLine();
    if (ImGui::Button("Face z")) shell.snap_camera_z();
    ImGui::SameLine();
    if (ImGui::Button("Cloud/Surface (Tab)")) shell.toggle_view_mode();

    if (ImGui::Button("Measure n")) hy.measure_n_shell_now();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("True energy measurement: project onto one n "
                          "SHELL.\nDegenerate l,m superpositions inside the "
                          "shell survive (2s+2p stays 2s+2p).");
    }
    ImGui::SameLine();
    if (ImGui::Button("Measure l")) hy.measure_l_now();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Measure L^2: project onto one l.\nSuperpositions "
                          "across n and m survive (partial collapse).");
    }
    ImGui::SameLine();
    if (ImGui::Button("Measure m")) hy.measure_m_now();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Measure L_z: project onto one signed m.\nA p_x "
                          "lobe collapses to a rotating |m|=1 ring -- and a "
                          "repeat measurement agrees with certainty.");
    }

    if (ImGui::Button("Real time (1)")) shell.set_real_time();
    ImGui::SameLine();
    if (ImGui::Button("Relax 1s (2)")) hy.set_relaxing();
    ImGui::SameLine();
    if (ImGui::Button("Relax 2p (3)")) hy.relax_to_excited();
    ImGui::SameLine();
    if (ImGui::Button("Relax 2s (4)")) hy.relax_to_2s();

    if (ImGui::Button("Excite n=3/4 (5)")) hy.excite_n3();
    ImGui::SameLine();
    if (ImGui::Button("Kepler packet (K)")) hy.seed_kepler();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Circular-state Rydberg packet: the density lobe\n"
                          "orbits the nucleus at the classical Kepler rate\n"
                          "1/n^3, disperses, and partially revives.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Decay (D)")) hy.toggle_decay();
    ImGui::SameLine();
    if (ImGui::Button("Laser (L)")) hy.toggle_laser();

    draw_view_controls(shell, ui);

    // Both static fields: SIGNED slider (either direction is a real field)
    // + an axis button. Sliders read director truth first so R / Laser
    // zeroing a field never leaves a stale knob (cf. time scale).
    // The fields act through the GPU half-potential tables only.
    const bool cpu_fallback =
        shell.director().compute_attempted() && !shell.director().gpu_ok();
    ImGui::BeginDisabled(cpu_fallback);
    ImGui::PushID("efield");
    if (ImGui::Button(kAxisNames[hy.efield_axis()])) {
        hy.toggle_efield_axis();
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("E-field axis (cycles z -> x -> y).");
    }
    ImGui::SameLine();
    if (const auto v = director_slider(ui, "E-field (au)", hy.efield_e0(),
                                       -0.1f, 0.1f, "%+.3f")) {
        hy.set_efield_e0(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Static uniform E-field along the chosen axis "
                          "(Stark). Sign = direction.\n0 = off; |0.1| au ~ "
                          "5.1e10 V/m. The 1s barely moves below ~0.03 au, "
                          "then field-ionizes.");
    }
    ImGui::PopID();
    if (hy.efield_e0() != 0.0) {
        ImGui::Text("E = %+.1e V/m", hy.efield_e0() * kAuEfieldToVm);
    }

    ImGui::PushID("bfield");
    if (ImGui::Button(kAxisNames[hy.bfield_axis()])) {
        hy.toggle_bfield_axis();
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("B-field axis (cycles z -> x -> y).");
    }
    ImGui::SameLine();
    if (const auto v = director_slider(ui, "B-field (au)", hy.bfield_b(),
                                       -0.2f, 0.2f, "%+.3f")) {
        hy.set_bfield_b(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Magnetic field along the chosen axis. The cloud "
                          "precesses (Larmor) at omega = B/2; the SIGN sets "
                          "the sense of rotation.\nPrepare a p_x / d_xy state "
                          "to see it rotate; s and p_z do not precess about z.");
    }
    ImGui::PopID();
    ImGui::EndDisabled();
    if (cpu_fallback) {
        ImGui::TextUnformatted("E / B need the GPU path (now on the CPU)");
    }

    draw_time_scale(shell);

    bool mcwf = hy.mcwf_damping();
    if (ImGui::Checkbox("MCWF damping", &mcwf)) {
        hy.set_mcwf_damping(mcwf);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Between jumps, drain excited amplitudes as "
                          "e^(-gamma t/2) conditioned on no photon\n"
                          "(Monte Carlo wave function). Watch a superposition's "
                          "beat fade as it emits.\nAuto-skipped while the laser "
                          "drives (the accelerated gammas would swamp the "
                          "flop).");
    }

    ImGui::Separator();
    if (shell.cloud_view()) {
        draw_cross_section(shell, ui);
        ImGui::Separator();
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(shell.status_text().c_str());
    ImGui::PopTextWrapPos();
    close_controls(shell.panel_height());
    draw_spectrometer(hy);
}

// Curve: the scene draws no cloud and has no position measurement.
enum class GenericView { Volume, Curve };

template <typename ShellT>
void draw_generic_panel(ShellT& shell, UiState& ui,
                        std::initializer_list<std::pair<const char*, char>>
                            scene_keys,
                        GenericView view = GenericView::Volume) {
    const bool volume = view == GenericView::Volume;
    begin_panel(shell);
    if (ImGui::Button("Real time (1)")) shell.set_real_time();
    for (const auto& k : scene_keys) {
        if (row_button(k.first)) shell.press(k.second);
    }
    if (volume && row_button("Measure (M)")) shell.measure_now();
    if (ImGui::Button("Reset (R)")) shell.reset_simulation();
    if (volume && row_button("Cloud/Surface (Tab)")) shell.toggle_view_mode();
    if (row_button("Pause (Space)")) shell.toggle_pause();
    if (row_button("Face z (Z)")) shell.snap_camera_z();
    if (volume) {
        draw_view_controls(shell, ui);
    }
    end_panel(shell);
}

// State-decomposition spectrum |c_n|^2 over the eigenbasis, drawn like the
// hydrogen spectrometer: right-side vertical window, 0..200 eV rising bottom
// -> top. brightness = sqrt(weight): faint components still read.
template <typename ApiT>
ses_shell::StripLevels state_levels(ApiT& api) {
    ses_shell::StripLevels levels;
    const int n = api.spectrum_count();
    levels.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        levels.emplace_back(api.spectrum_ev(i), api.spectrum_weight(i));
    }
    return levels;
}

inline void draw_state_spectrometer(const ses_shell::StripLevels& levels) {
    const std::string footer =
        ses_shell::strip_footer(levels, ses_shell::kStateSpectrumMaxEv);
    draw_energy_spectrometer(
        "State spectrum", ses_shell::kStateSpectrumMaxEv, footer.c_str(),
        [&levels](ImDrawList* dl, float bx, float bw, float by, float bh,
                  double emax_ev) {
            for (const auto& [ev, b] :
                 ses_shell::strip_lines(levels, emax_ev)) {
                const float y =
                    by + bh * static_cast<float>(1.0 - ev / emax_ev);
                dl->AddRectFilled(
                    ImVec2(bx - 3, y - 1), ImVec2(bx + bw + 3, y + 1),
                    IM_COL32(90 + static_cast<int>(160.0f * b), 220, 255,
                             40 + static_cast<int>(215.0f * b)));
            }
        });
}

template <typename ShellT>
void draw_ladder1d_panel(ShellT& shell, UiState& ui, ses_shell::Ladder1dApi& ld) {
    begin_panel(shell);
    if (ImGui::Button("Ladder up (U)")) ld.ladder(ses_shell::Rung::Up);
    if (row_button("Ladder down (D)")) ld.ladder(ses_shell::Rung::Down);
    if (row_button("Random mix (S)")) ld.random_superposition();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Random coherent superposition over n = 0..5 (a "
                          "pure state).\nThe phasor curve sloshes -- watch "
                          "the ladder act on EVERY component.");
    }
    if (row_button("Ground (2)")) shell.reset_simulation();
    if (ImGui::Button("Cat (C)")) ld.cat();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Schrodinger cat |a> + |-a>: two coherent lobes.\n"
                          "Interference fringes appear when they cross the\n"
                          "trap center.");
    }
    if (row_button(ld.loss_on() ? "Loss off (X)" : "Photon loss (X)")) {
        ld.toggle_loss();
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Cavity decay as an MCWF unraveling: each lost\n"
                          "photon FLIPS the cat's fringe parity while <n>\n"
                          "bleeds at kappa -- decoherence, one quantum\n"
                          "trajectory at a time.");
    }
    if (ld.loss_on()) {
        ImGui::SameLine();
        ImGui::Text("photons lost: %lld", ld.jump_count());
    }
    if (ImGui::Button("Reset (R)")) shell.reset_simulation();
    if (row_button("Pause (Space)")) shell.toggle_pause();
    if (row_button("Face z (Z)")) shell.snap_camera_z();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Snap the camera onto the +z axis: the textbook "
                          "straight-on view\n(x right, y up; the phasor "
                          "twist goes into the screen).");
    }
    // Apply on release, not per drag frame: each omega re-sweeps the whole
    // Hermite chain (~19000 levels at the stiff stop) -- too costly at 60 Hz.
    if (const auto v = director_slider(ui, "Well omega (au)", ld.omega(),
                                       ses_shell::kHo1dOmegaMin,
                                       ses_shell::kHo1dOmegaMax, "%.2f", 0,
                                       ses_shell::SliderApply::OnRelease)) {
        ld.set_omega(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Well stiffness w (width ~ 1/sqrt(w)); applies "
                          "when released.\nChanging it is a sudden QUENCH: "
                          "psi is kept and breathes in\nthe new well. The "
                          "ladder cap is the box ceiling (turning points\n"
                          "must fit +-100 Bohr), so it RISES with w -- now "
                          "n <= %d.",
                          ld.max_level());
    }
    end_panel(shell);
    draw_state_spectrometer(state_levels(ld));  // right-side strip (own window)
}

template <typename ShellT>
void draw_doublewell_panel(ShellT& shell, UiState& ui,
                           ses_shell::DoubleWellApi& dw) {
    begin_panel(shell);
    if (ImGui::Button("Reset (R)")) shell.reset_simulation();
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    ImGui::SameLine();
    if (ImGui::Button("Face z (Z)")) shell.snap_camera_z();
    if (const auto v = ev_slider(ui, "Barrier Vb (eV)", dw.barrier(),
                                 ses_shell::kDw1dBarrierMin,
                                 ses_shell::kDw1dBarrierMax, "%.2f",
                                 ses_shell::SliderApply::OnRelease)) {
        dw.set_barrier(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("dE is exponential in the barrier: raising it "
                          "makes the\nleft<->right oscillation crawl. Releasing "
                          "the slider re-prepares\nthe left-well state "
                          "(currently dE = %.2e eV).",
                          dw.splitting() * kHaToEv);
    }
    end_panel(shell);
}

template <typename ShellT>
void draw_h2plus_panel(ShellT& shell, UiState& ui, ses_shell::MoleculeApi& ml,
                       ses_shell::RotorApi& ro) {
    begin_panel(shell);
    const int nmo = ml.state_count();
    ImGui::TextUnformatted("Known orbitals (exact prolate-spheroidal atlas):");
    if (ImGui::BeginListBox("##h2p_orbitals", ImVec2(-1.0f, 160.0f))) {
        for (int k = 0; k < nmo; ++k) {
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "%2d  %-18s  E = %.2f eV", k + 1,
                          ml.orbital_label(k), ml.energy(k) * kHaToEv);
            if (ImGui::Selectable(lbl)) {
                // Direct, not shell.press('2' + k): the digit hotkeys stop at
                // '9' (states 0..7) and the list holds up to 25 orbitals.
                ml.prepare(k);
            }
        }
        ImGui::EndListBox();
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("The known H2+ molecular orbitals, synthesized from "
                          "the exact\nprolate-spheroidal solution (baked "
                          "atlas). Click to show one.");
    }
    if (ImGui::Button("Random wavefunction (S)")) ml.seed_random();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Drop an arbitrary normalized state of random "
                          "shape and watch it evolve\n(a superposition of "
                          "orbitals -- it beats and disperses).");
    }
    ImGui::SameLine();
    if (ImGui::Button("Reset (R)")) shell.reset_simulation();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    ImGui::SameLine();
    if (ImGui::Button("Face z (Z)")) shell.snap_camera_z();
    ImGui::PushTextWrapPos(0.0f);
    // No bond-length slider: rigid Born-Oppenheimer, R = the baked atlas R.
    if (ml.prepared(0)) {
        ImGui::Text("R fixed at 1.875 bohr (atlas R; R_e = 1.997); "
                    "E_total(1s sigma_g) = %.2f eV",
                    (ml.energy(0) + ml.nuclear_repulsion()) * kHaToEv);
    }
    ImGui::Separator();
    ImGui::TextUnformatted("Rigid rotation (Ehrenfest nuclei, real proton mass; "
                           "the electron follows in the moving potential)");
    const int jm = ro.j_max();
    if (jm <= 0) {
        ImGui::TextUnformatted("J_max: computing from the exact E(R)...");
    } else {
        ImGui::Text("J = %.1f hbar  (J_max %d = dissociation cap of the "
                    "1s sigma_g curve)",
                    ro.j(), jm);
    }
    char turn[32] = "at rest";
    if (std::isfinite(ro.period())) {
        std::snprintf(turn, sizeof(turn), "T = %.0f au", ro.period());
    }
    const double gap = ro.coriolis_gap();
    char coriolis[48] = "n/a";
    if (std::isfinite(gap)) {
        std::snprintf(coriolis, sizeof(coriolis), "%.3f (dE = %.3f Ha)",
                      ro.omega() / gap, gap);
    }
    ImGui::Text("omega = %.4f au   %s   Coriolis omega/dE = %s", ro.omega(),
                turn, coriolis);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Coriolis coupling -omega.L keeps g/u: 1s sigma_g "
                          "mixes first with 3d pi_g (0.91 Ha),\n3d sigma_g with "
                          "3d pi_g (8 mHa). omega/dE << 1 = the orbital "
                          "follows the axis.\nJ_max needs a few minutes per "
                          "turn at 256^3: many quanta per kick makes it "
                          "watchable.");
    }
    const auto kick_button = [&ro](const char* label, int axis, double dJ) {
        if (ImGui::Button(label)) {
            ro.kick(axis, dJ);
        }
        ImGui::SameLine();
    };
    ImGui::BeginDisabled(jm <= 0);  // every kick is refused until the cap is known
    if (const std::optional<double> v =
            director_slider(ui, "hbar per kick", ro.kick_quantum(), 1.0,
                            std::max(1, jm), "%.0f")) {
        ro.set_kick_quantum(*v);
    }
    const double dj = ro.kick_quantum();
    kick_button("+Lx", 0, dj);
    kick_button("-Lx", 0, -dj);
    kick_button("+Ly", 1, dj);
    kick_button("-Ly", 1, -dj);
    ImGui::EndDisabled();
    ImGui::TextUnformatted("(X / Y keys: +Lx / +Ly)");
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Add nuclear angular momentum about the lab x / y "
                          "axis.\nA linear molecule carries none along its own "
                          "axis (that is the electron's Lambda).");
    }
    if (ro.kick_refused()) {
        ImGui::TextUnformatted("last kick refused: J_max not known yet, |L| "
                               "would pass it, or the ion is not in real time "
                               "on the GPU");
    }
    ImGui::TextUnformatted("residual grid egg-box (h = 0.31): <H_el> wobbles "
                           "~0.3 mHa; J conserved to 0.2% per quarter turn for "
                           "J >= 20; below J ~ 1.3 the ion only librates in "
                           "the egg-box (0.25 mHa)");
    ImGui::PopTextWrapPos();
    end_panel(shell);
}

template <typename ShellT>
void draw_benzene_panel(ShellT& shell, UiState& ui, ses_shell::MoleculeApi& ml) {
    begin_panel(shell);
    if (ImGui::Button("Excite (E)")) ml.excite(ses_shell::Rung::Up);
    ImGui::SameLine();
    if (ImGui::Button("De-excite (D)")) ml.excite(ses_shell::Rung::Down);
    ImGui::SameLine();
    if (ImGui::Button("Reset (R)")) shell.reset_simulation();
    const int shown = ml.shown();
    const int pending = ml.pending();
    // Every rung in view: the lists are the ladder's progress display.
    const auto rungs = [&](const char* id, int first, int count) {
        const float height =
            static_cast<float>(count) * ImGui::GetTextLineHeightWithSpacing() +
            2.0f * ImGui::GetStyle().FramePadding.y;
        if (!ImGui::BeginListBox(id, ImVec2(-1.0f, height))) {
            return;
        }
        for (int k = first; k < first + count; ++k) {
            char lbl[96];
            if (ml.prepared(k)) {
                std::snprintf(lbl, sizeof(lbl), "%2d  %-18s  E = %.2f eV",
                              k - first + 1, ml.orbital_label(k),
                              ml.energy(k) * kHaToEv);
            } else {
                std::snprintf(lbl, sizeof(lbl), "%2d  %-18s  %s", k - first + 1,
                              ml.orbital_label(k),
                              ml.awaits_relax(k) ? "relaxing..." : "");
            }
            if (ImGui::Selectable(lbl, k == shown)) {
                ml.prepare(k);  // direct: the digit hotkeys stop at state 8
            }
        }
        ImGui::EndListBox();
    };
    rungs("##bz_states", 0, ml.state_count());
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("1st-order LCAO seed + sector-scoped relaxation: six "
                          "carbon 1s cores,\nthen the sigma ring valence band. "
                          "Only same-symmetry prerequisites relax.");
    }
    if (ml.pi_count() > 0) {
        ImGui::TextUnformatted("z-odd chain (pi band):");
        rungs("##bz_pi", ml.state_count(), ml.pi_count());
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("The six pi orbitals (z-odd), each seeded from "
                              "its 1st-order LCAO\norbital and relaxed in its "
                              "D2h mirror sector. E / D walk the active track.");
        }
    }
    const int pair_base = ml.chiral_pair_base();
    const int ch_sign = ml.chiral_sign();
    const int ch_pend = ml.pending_chiral_sign();
    ImGui::BeginDisabled(pair_base < 0);
    if (ImGui::Button(ch_sign > 0 ? "[Chiral +] (C)"
                                  : (ch_pend > 0 ? "Chiral +... (C)"
                                                 : "Chiral + (C)"))) {
        ml.set_chiral(+1);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Chiral ring-current state (psi_a + i s psi_b)/sqrt(2) "
                          "of the active\ndegenerate pair (valence 2/3, 4/5 or "
                          "pi 2/3, 4/5), sign-locked to <Lz> > 0.\nRelaxes any "
                          "missing partner automatically.");
    }
    ImGui::SameLine();
    if (ImGui::Button(ch_sign < 0 ? "[Chiral -] (V)"
                                  : (ch_pend < 0 ? "Chiral -... (V)"
                                                 : "Chiral - (V)"))) {
        ml.set_chiral(-1);
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("Opposite-chirality ring current (psi_a - i s psi_b)/"
                          "sqrt(2),\nsign-locked to <Lz> < 0. Click any orbital "
                          "row to return to a\nreal standing wave (<Lz> = 0).");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const double lz = ml.live_lz();
    if (std::isfinite(lz)) {
        ImGui::Text("<Lz> = %+.3f hbar", lz);
    } else {
        ImGui::TextUnformatted("<Lz> = n/a");
    }
    ImGui::BeginDisabled(pending >= 0);  // a relax keeps the cloud view
    if (ImGui::Button("Cloud/Surface (Tab)")) shell.toggle_view_mode();
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    ImGui::SameLine();
    if (ImGui::Button("Face z (Z)")) shell.snap_camera_z();
    draw_view_controls(shell, ui);
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (const auto v =
            director_slider(ui, "##atoms", ml.marker_opacity(),
                            ses::kMarkerOpacityMin, ses::kMarkerOpacityMax,
                            "Atoms opacity %.2f")) {
        ml.set_marker_opacity(*v);
    }
    end_panel(shell);
}

template <typename ShellT>
void draw_doubleslit_panel(ShellT& shell, UiState& ui,
                           ses_shell::SlitApi& sl) {
    begin_panel(shell);
    if (ImGui::Button("Fire electron (2)")) sl.refire();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("One electron per shot; the screen keeps\n"
                          "accumulating arrivals shot after shot.\n"
                          "Electrons don't interact -- a new shot replaces\n"
                          "the one in flight. R or a slider clears the screen.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    ImGui::SameLine();
    if (ImGui::Button("Face z (Z)")) shell.snap_camera_z();
    if (const auto v = director_slider(ui, "Slit separation d", sl.separation(),
                                       ses_shell::kDs2dSepMin,
                                       ses_shell::kDs2dSepMax, "%.1f")) {
        sl.set_separation(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Fringe spacing on the screen goes as 1/d.");
    }
    if (const auto v = director_slider(ui, "Slit width w", sl.width(),
                                       ses_shell::kDs2dWidthMin,
                                       ses_shell::kDs2dWidthMax, "%.1f")) {
        sl.set_width(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Single-slit envelope width goes as 1/w.");
    }
    if (const auto v = director_slider(ui, "Solenoid flux (pi)",
                                       sl.flux() / std::numbers::pi,
                                       -2.0f, 2.0f, "%.2f")) {
        sl.set_flux(*v * std::numbers::pi);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Aharonov-Bohm: a solenoid behind the wall "
                          "between the slits.\nFringes SLIDE, the envelope "
                          "stays -- period 2 pi (one flux quantum).\nB = 0 "
                          "everywhere the electron goes.");
    }
    ImGui::Text("Transmitted: %.1f%%", 100.0 * sl.transmitted_fraction());
    end_panel(shell);
}

template <typename ShellT>
void draw_landau_panel(ShellT& shell, UiState& ui, ses_shell::LandauApi& la) {
    begin_panel(shell);
    if (ImGui::Button("Refire (2)")) la.refire();
    if (row_button("Ladder +B (3)")) la.ladder(ses_shell::Rung::Up);
    if (row_button("Ladder -B (4)")) la.ladder(ses_shell::Rung::Down);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip(
            "a-dag / a: one cyclotron quantum on a Landau level\n"
            "(E_n = B(n + 1/2)); a packet's <n> moves by a state-dependent\n"
            "amount. Up refuses past the lattice band ceiling, when the orbit\n"
            "would reach the absorber frame, or once band-edge noise shows;\n"
            "down refuses once a removes nothing (a|alpha> = alpha|alpha>);\n"
            "the launch packet still gives up ~0.3.");
    }
    if (row_button("Pause (Space)")) shell.toggle_pause();
    if (row_button("Face z (Z)")) shell.snap_camera_z();
    if (const auto v = director_slider(ui, "Field B (au)", la.field(),
                                       ses_shell::kLd2dBMin,
                                       ses_shell::kLd2dBMax, "%.2f")) {
        la.set_field(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Uniform B along z (exact plaquette flux).\n"
                          "omega_c = B; Landau levels E_n = B(n + 1/2).");
    }
    if (const auto v = director_slider(ui, "Launch k0 (au)", la.k0(),
                                       ses_shell::kLd2dK0Min,
                                       ses_shell::kLd2dK0Max, "%.2f")) {
        la.set_k0(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Cyclotron radius r = k0 / B: the amber circle "
                          "is the prediction,\nthe white trail is the "
                          "measured <r>(t).");
    }
    ImGui::Text("omega_c = %.2f, r = %.2f, <n> = %.1f", la.omega_c(),
                la.radius_pred(), la.mean_n());
    end_panel(shell);
}

template <typename ShellT>
void draw_bloch_panel(ShellT& shell, UiState& ui, ses_shell::BlochApi& bl) {
    begin_panel(shell);
    if (ImGui::Button("Refire (2)")) bl.refire();
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    ImGui::SameLine();
    if (ImGui::Button("Face z (Z)")) shell.snap_camera_z();
    if (const auto v = ev_slider(ui, "Lattice V0 (eV)", bl.depth(),
                                 ses_shell::kBl1dV0Min,
                                 ses_shell::kBl1dV0Max, "%.2f")) {
        bl.set_depth(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("V0 sin^2(kL x) -- smooth (spectral accuracy; a "
                          "Kronig-Penney\nstep would Gibbs-ring in the FFT "
                          "basis). Deeper -> flatter bands,\nwider gaps "
                          "(first gap ~ V0/2 when weak).");
    }
    if (const auto v = director_slider(ui, "Tilt force F", bl.force(),
                                       0.0, ses_shell::kBl1dFMax, "%.3f")) {
        bl.set_force(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Uniform force (comoving gauge, exact): q sweeps "
                          "the zone at rate F.\nInstead of accelerating "
                          "away the packet OSCILLATES -- Bloch\nperiod "
                          "T_B = 2 kL / F. Watch the cyan marker wrap the "
                          "inset.");
    }
    if (bl.force() > 0.0) {
        ImGui::Text("T_Bloch = %.0f au, q = %+.2f, max |dx| = %.1f",
                    bl.bloch_period(), bl.quasimomentum(), bl.excursion());
    } else {
        ImGui::Text("No tilt: band-limited dispersion only");
    }
    end_panel(shell);
}

template <typename ShellT>
void draw_corral_panel(ShellT& shell, UiState& ui, ses_shell::CorralApi& cr) {
    begin_panel(shell);
    if (ImGui::Button("Ground (2)")) shell.reset_simulation();
    if (row_button("Next state (3)")) cr.relax_next();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Relax the next standing-wave mode (deflated "
                          "against the captured\nones): the higher ripple "
                          "patterns of the STM image.");
    }
    if (row_button("Fermi wave (5)")) cr.fermi_wave();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip(
            "The state the STM actually images: the standing wave AT the\n"
            "Fermi energy (k_F R = 8.65, the 3rd zero of J0: a node on the\n"
            "fence), not the ground.");
    }
    if (row_button("Packet (F)")) cr.fire_packet();
    if (row_button("Pause (Space)")) shell.toggle_pause();
    if (row_button("Face z (Z)")) shell.snap_camera_z();
    if (const auto v = director_slider(ui, "Ring radius (Bohr)", cr.radius(),
                                       ses_shell::kCr2dRMin,
                                       ses_shell::kCr2dRMax, "%.1f", 0,
                                       ses_shell::SliderApply::OnRelease)) {
        cr.set_radius(*v);
    }
    ImGui::Text("States %d%s, P(inside) = %.2f", cr.captured(),
                cr.relaxing() ? " (relaxing...)" : "", cr.confinement());
    end_panel(shell);
}

template <typename ShellT>
void draw_spin_panel(ShellT& shell, UiState& ui, ses_shell::SpinApi& sp) {
    begin_panel(shell);
    if (ImGui::Button("Reset (2)")) shell.reset_simulation();
    ImGui::SameLine();
    if (ImGui::Button("pi/2 (3)")) sp.pulse(ses_shell::Pulse::Half);
    ImGui::SameLine();
    if (ImGui::Button("pi (4)")) sp.pulse(ses_shell::Pulse::Pi);
    ImGui::SameLine();
    if (ImGui::Button("Spin echo (5)")) sp.spin_echo();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("64 detuned spins: pi/2, fan out for tau, pi,\n"
                          "refocus -- the mean arrow collapses and comes\n"
                          "BACK (Hahn echo).");
    }
    if (ImGui::Button(sp.rf_on() ? "RF off (L)" : "RF drive (L)")) {
        sp.toggle_rf();
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Co-rotating circular drive locked to omega_L at\n"
                          "toggle time: resonant Rabi nutation (NMR).");
    }
    ImGui::SameLine();
    if (ImGui::Button("Measure (M)")) shell.measure_now();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Born projection along B_hat: the arrow snaps\n"
                          "with |<+B|psi>|^2 to aligned, else anti.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    for (int a = 0; a < 3; ++a) {
        if (const auto v = director_slider(ui, kBAxisNames[a], sp.b(a), -1.0f,
                                           1.0f, "%.2f")) {
            sp.set_b(a, *v);
        }
    }
    const char* eaxes[3] = {"Ex", "Ey", "Ez"};
    for (int a = 0; a < 3; ++a) {
        if (const auto v = director_slider(ui, eaxes[a], sp.e(a), -1.0f, 1.0f,
                                           "%.2f")) {
            sp.set_e(a, *v);
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("A pinned spin has no electric dipole: E only\n"
                              "rides as the red flux (plus a global phase).");
        }
    }
    ImGui::Text("<s> = (%+.2f, %+.2f, %+.2f)   echo peak %.2f",
                sp.bloch_x(), sp.bloch_y(), sp.bloch_z(), sp.echo_peak());
    end_panel(shell);
}

template <typename ShellT>
void draw_spins_panel(ShellT& shell, UiState& ui, ses_shell::SpinsApi& sn) {
    begin_panel(shell);
    if (ImGui::Button("Random (2)")) sn.seed_random();
    ImGui::SameLine();
    if (ImGui::Button("Ferro seed (3)")) sn.seed_ferro();
    ImGui::SameLine();
    if (ImGui::Button("Neel seed (4)")) sn.seed_neel();
    ImGui::SameLine();
    if (ImGui::Button("Measure (M)")) shell.measure_now();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Born-project EVERY site onto +-B_hat.");
    }
    if (ImGui::Button(sn.exact_mode() ? "Mean-field (X)" : "Exact (X)")) {
        sn.set_exact(!sn.exact_mode());
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Switch the engine:\n"
                          "Mean-field = product ansatz, arrows stay unit "
                          "length (no entanglement).\n"
                          "Exact = the full 2^16 wavefunction. Entanglement "
                          "is real, so the arrows SHRINK\n(mean |<s>| < 1) "
                          "as the sites correlate -- the thing mean-field "
                          "cannot show.");
    }
    ImGui::SameLine();
    ImGui::TextUnformatted(sn.exact_mode() ? "[EXACT 2^16]"
                                           : "[mean-field]");
    if (const auto v = director_slider(ui, "Exchange J", sn.j(),
                                       -1.0f, 1.0f, "%.2f")) {
        sn.set_j(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("J > 0: neighbors align (ferromagnet).\n"
                          "J < 0: they anti-align (Neel checkerboard).");
    }
    if (const auto v = director_slider(ui, "Damping alpha", sn.alpha(),
                                       0.0f, 0.3f, "%.2f")) {
        sn.set_alpha(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Gilbert damping: 0 = spin waves ripple "
                          "forever;\n> 0 = the lattice anneals into its "
                          "ordered ground.");
    }
    for (int a = 0; a < 3; ++a) {
        if (const auto v = director_slider(ui, kBAxisNames[a], sn.b(a), -1.0f,
                                           1.0f, "%.2f")) {
            sn.set_b(a, *v);
        }
    }
    ImGui::Text("|M| = %.2f   Neel = %.2f   mean |<s>| = %.2f",
                sn.magnetization(), sn.staggered(), sn.arrow_mean());
    if (sn.exact_mode() && ImGui::IsItemHovered()) {
        ImGui::SetTooltip("mean |<s>| < 1 = the sites are ENTANGLED "
                          "(exact only).");
    }
    end_panel(shell);
}

template <typename ShellT>
void draw_anderson_panel(ShellT& shell, UiState& ui,
                         ses_shell::AndersonApi& an) {
    begin_panel(shell);
    if (ImGui::Button("Refire (2)")) an.refire();
    ImGui::SameLine();
    if (ImGui::Button("New landscape (5)")) an.reroll();
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    if (const auto v = ev_slider(ui, "Disorder W (eV)", an.disorder(), 0.0,
                                 ses_shell::kAn1dWMax, "%.2f")) {
        an.set_disorder(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Speckle strength. W = 0: the wire conducts\n"
                          "(ballistic flight). W ~ E: coherent multiple\n"
                          "scattering freezes the packet -- in 1D every\n"
                          "state is exponentially localized (Anderson).");
    }
    ImGui::Text("transmitted %.1f%%   on stage %.1f%%",
                100.0 * an.transmitted(), 100.0 * an.survived());
    end_panel(shell);
}

template <typename ShellT>
void draw_qpc_panel(ShellT& shell, UiState& ui, ses_shell::QpcApi& qp) {
    begin_panel(shell);
    if (ImGui::Button("Fire (2)")) qp.fire();
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    if (const auto v = director_slider(ui, "Gap width", qp.gap(),
                                       ses_shell::kQp2dGapMin,
                                       ses_shell::kQp2dGapMax, "%.1f")) {
        qp.set_gap(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("The packet is even in y, so it feeds every other "
                          "transverse\nmode: steps near w = 2.4 and 8.7 Bohr "
                          "(one wavelength apart).");
    }
    ImGui::Text("even channels open: %d   transmitted: %.1f%%",
                qp.open_channels(), 100.0 * qp.transmitted());
    end_panel(shell);
}

template <typename ShellT>
void draw_rutherford_panel(ShellT& shell, UiState& ui,
                           ses_shell::RutherfordApi& rf) {
    begin_panel(shell);
    if (ImGui::Button("Fire alpha (2)")) rf.refire();
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    if (const auto v = ev_slider(ui, "Incident E (eV)", rf.energy(),
                                 rf.energy_min(), rf.energy_max(), "%.0f")) {
        rf.set_energy(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Beam energy at infinity. Lower E "
                          "turns around FARTHER out\n(r_min = 2Z/E) -- the "
                          "closest approach grows as the alpha slows.");
    }
    if (const auto v = director_slider(ui, "Target Z (repulsion)", rf.z(),
                                       5.0f, 100.0f, "%.0f")) {
        rf.set_z(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Nuclear charge of the target (default 79 = gold). "
                          "The repulsive\nCoulomb barrier V = +2Z/r; the "
                          "alpha projectile carries charge 2.");
    }
    ImGui::Text("r_min = 2Z/E = %.1f bohr", rf.turning_point());
    ImGui::SameLine();
    if (rf.tallies_live()) {
        ImGui::Text("backscattered: %.0f%%",
                    100.0 * rf.backscattered_fraction());
    } else {
        ImGui::TextUnformatted("backscattered: --");
    }
    end_panel(shell);
}

template <typename ShellT>
void draw_billiard_panel(ShellT& shell, ses_shell::BilliardApi& bl) {
    begin_panel(shell);
    if (ImGui::Button("Fire packet (2)")) bl.fire();
    ImGui::SameLine();
    if (ImGui::Button(bl.stadium() ? "Circle (5)" : "Stadium (5)")) {
        bl.toggle_shape();
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Circle: integrable -- |L| is conserved, the\n"
                          "orbit keeps a caustic hole. Stadium: chaotic --\n"
                          "the flat walls break L and the orbit fills the\n"
                          "table (Bunimovich).");
    }
    ImGui::SameLine();
    if (ImGui::Button(bl.avg_view() ? "Live view (A)" : "Average view (A)")) {
        bl.toggle_avg_view();
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Time-averaged density: the caustic ring in the\n"
                          "circle, ergodic fill (with scars) in the stadium.");
    }
    ImGui::Text("center/interior avg: %s",
                ses_shell::center_ratio_text(bl.avg_center_fraction()).c_str());
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    end_panel(shell);
}

template <typename ShellT>
void draw_qdot_panel(ShellT& shell, UiState& ui, ses_shell::QdotApi& qd) {
    begin_panel(shell);
    if (ImGui::Button("Relax ground (2)")) qd.relax_ground();
    ImGui::SameLine();
    if (ImGui::Button("Displace (F)")) qd.fire_displaced();
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Shift the relaxed ground sideways: a coherent "
                          "state. At B = 0 it\nswings at w0; with B it "
                          "traces the two-frequency Fock-Darwin\nrosette "
                          "(omega_pm = Omega -+ B/2), breadcrumbed white.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Random packet (S)")) qd.random_packet();
    if (ImGui::Button("Ladder +w (3)")) qd.ho_ladder(ses_shell::Rung::Up);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Circular a_R-dag: +one w0 quantum, +1 L_z.\n"
                          "Needs B = 0 (the lattice gauge is not the\n"
                          "symmetric gauge the circular ladder lives in).\n"
                          "Refused past the lattice band or the box, or once\n"
                          "band-edge noise shows.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Ladder -w (4)")) qd.ho_ladder(ses_shell::Rung::Down);
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Circular a_R: -one w0 quantum, -1 L_z (refused on\n"
                          "the ground, a|0> = 0, and on a coherent packet:\n"
                          "no quantum to remove). Needs B = 0, like +w.");
    }
    ImGui::SameLine();
    if (ImGui::Button("Pause (Space)")) shell.toggle_pause();
    ImGui::SameLine();
    if (ImGui::Button("Face z (Z)")) shell.snap_camera_z();
    if (const auto v = director_slider(ui, "Dot stiffness w0", qd.omega0(),
                                       ses_shell::kQd2dW0Min,
                                       ses_shell::kQd2dW0Max, "%.2f")) {
        qd.set_omega0(*v);
    }
    if (const auto v = director_slider(ui, "Field B", qd.field(),
                                       0.0, ses_shell::kQd2dBMax, "%.2f")) {
        qd.set_field(*v);
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Uniform B along z: the ground energy must land "
                          "at the\nFock-Darwin Omega = sqrt(w0^2 + B^2/4).");
    }
    ImGui::Text("E = %.3f eV vs hbar*Omega = %.3f eV%s",
                qd.energy_meas() * kHaToEv, qd.energy_pred() * kHaToEv,
                qd.relaxing() ? " (relaxing...)" : "");
    end_panel(shell);
    // Mid-relax and mid-grab the director still holds the previous lines.
    const bool settling = qd.relaxing() || qd.grabbing();
    draw_state_spectrometer(settling ? ses_shell::StripLevels{}
                                     : state_levels(qd));
}

}  // namespace app
