// Humble Object shell: owns window+input (SDL3), device+swapchain+main loop
// (ses.vk), and the ImGui panel. No domain logic -- scenes live behind
// ses_shell::ScenarioDirector, --scene= picks one (docs/ARCHITECTURE.md).

// Std headers first, in full: a FIRST textual include after the ses.* module
// imports' GMFs would C2572 (MSVC C++20-modules ordering).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <boost/program_options.hpp>

// volk before SDL/ImGui: it owns the vulkan.h include (VK_NO_PROTOTYPES).
// Single VMA_IMPLEMENTATION TU lives in solver/src/vma_impl.cpp (not here).
#include <volk.h>  // VK_* macros: modules cannot export them

#include <blit_frag_spv.h>
#include <blit_vert_spv.h>

#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <SDL3/SDL_main.h>
import ses.scenario.anderson1d_director;
import ses.scenario.billiard2d_director;
import ses.scenario.bouncer1d_director;
import ses.scenario.carpet1d_director;
import ses.scenario.qpc2d_director;
import ses.scenario.spin_director;
import ses.scenario.spins_director;
import ses.scenario.bloch1d_director;
import ses.scenario.corral2d_director;
import ses.scenario.doubleslit2d_director;
import ses.scenario.landau2d_director;
import ses.scenario.qdot2d_director;
import ses.scenario.rutherford3d_director;
import ses.scenario.tunneling_director;

import ses.scenario.scheduler;
import ses.scenario.doublewell1d_director;
import ses.scenario.harmonic_director;
import ses.scenario.harmonic1d_director;
import ses.scenario.hydrogen_director;
import ses.scenario.molecule_director;
import ses.scenario.morse1d_director;
import ses.scenario.ptwell1d_director;
import ses.scenario.tunneling1d_director;
import ses.scenario.selftest_arcs;
import ses.camera;
import ses.view_state;
import ses.vk.render_blobs;
import app.imgui_ui;
import ses.vk.present;
import ses.vk.vram_probe;

namespace {

bool g_headless_mode = false;

[[noreturn]] void fatal_shell_error(const char* stage, const char* detail) {
    std::fprintf(stderr, "%s: %s\n", stage, detail);
    if (!g_headless_mode) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, stage, detail, nullptr);
    }
    std::exit(EXIT_FAILURE);
}

// The ImGui backend ignores its own Vulkan failures and goes on with null
// handles unless this stops it.
void check_imgui_vk_result(VkResult r) {
    if (r < VK_SUCCESS) {
        fatal_shell_error("ImGui Vulkan backend", ses_vk::vk_result_str(r));
    }
}

constexpr std::uint64_t kTickMs = 16;
constexpr int kExitInterrupted = 130;  // 128 + SIGINT

bool is_headless_flag(std::string_view arg) {
    return arg.starts_with("--selftest-") || arg.starts_with("--dump-frame");
}

// Scene registry: ONE row per scene -- --scene name, combo label, director
// factory, per-frame panel. The table lives AFTER Shell (panel thunks call
// into it); these accessors front it.
class Shell;
struct SceneEntry {
    const char* name;
    const char* label;
    std::unique_ptr<ses_shell::ScenarioDirector> (*factory)();
    void (*panel)(Shell&);
};
int scene_table_count();
const char* scene_table_name(int idx);
const char* scene_table_label(int idx);
// --scene name -> combo index, or -1 if unknown.
int scene_index_of(const std::string& name);
// Out-of-range idx boots the default scene (hydrogen, row 0).
std::unique_ptr<ses_shell::ScenarioDirector> make_scene_director(int idx);
void draw_scene_panel(int idx, Shell& shell);

class Shell {
public:
    Shell(int scene_index, std::vector<std::string> args)
        : director_(make_scene_director(scene_index)),
          scene_index_(scene_index),
          args_(std::move(args)) {
        distance_ = director_->default_camera_distance();
        azimuth_ = director_->default_camera_azimuth();
        elevation_ = director_->default_camera_elevation();
        // Verification arcs run HEADLESS (no window/surface/swapchain/ImGui):
        // presenting would tie the loop to vsync + Windows' occlusion throttle,
        // which strangles the sim rate and false-fails wall-clock verdicts.
        // A render arc (ArcSpec::render) still renders, but OFFSCREEN.
        for (const std::string& a : args_) {
            if (is_headless_flag(a)) {
                headless_ = true;
                g_headless_mode = true;
            }
        }
        for (const ses_shell::ArcSpec& arc : ses_shell::kArcSpecs) {
            if (arc.render && has_arg((std::string("--") + arc.flag).c_str())) {
                needs_render_ = true;
            }
        }
        view_.flow = has_arg("--flow");
        if (has_arg("--face-z")) {
            snap_camera_z();
        }
    }

    void init() {
        // SES_VK_VALIDATION=1 enables Khronos validation layers in both
        // headless and windowed runs (dynamic rendering, swapchain, sync2).
        const char* venv = std::getenv("SES_VK_VALIDATION");
        const bool want_validation = (venv != nullptr && venv[0] == '1');
        if (headless_) {
            if (!SDL_Init(SDL_INIT_EVENTS)) {  // SDL_GetTicks + event drain
                fail_fatal("SDL init", SDL_GetError());
            }
            sdl_ready_ = true;
            const ses_vk::Boot boot = vk_ctx_.create(want_validation);
            if (boot != ses_vk::Boot::ok) {
                fail_fatal("Vulkan device",
                           boot == ses_vk::Boot::no_driver
                               ? "no Vulkan runtime on this machine"
                               : "Vulkan device creation failed");
            }
            std::fprintf(stderr, "vk: device %s (headless)%s\n",
                         vk_ctx_.device_name,
                         vk_ctx_.validation_active ? " [validation ON]" : "");
            if (needs_render_ &&
                !vk_renderer_.initialize(vk_ctx_, director_->grid(),
                                         ses_vk::render_blobs())) {
                fail_fatal("render resources",
                           "ses_vk renderer initialization failed");
            }
            refresh_status();
            headless_now_ms_ = 0;
            sched_.poll(0);  // virtual epoch = 0 (unthrottled headless ticks)
            return;
        }

        if (!SDL_Init(SDL_INIT_VIDEO)) {
            fail_fatal("SDL init", SDL_GetError());
        }
        sdl_ready_ = true;
        // 1920: FHD-standard width; the ImGui panel stays clear of the cloud.
        window_ = SDL_CreateWindow(
            "Electron wavepacket near a hydrogen nucleus", 1920, 768,
            SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE |
                SDL_WINDOW_HIGH_PIXEL_DENSITY);
        if (window_ == nullptr) {
            fail_fatal("SDL window", SDL_GetError());
        }

        Uint32 n_ext = 0;
        const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&n_ext);
        if (sdl_exts == nullptr) {
            fail_fatal("Vulkan surface extensions", SDL_GetError());
        }
        const std::vector<const char*> exts{sdl_exts, sdl_exts + n_ext};
        if (vk_ctx_.create_instance(want_validation, exts) != ses_vk::Boot::ok) {
            fail_fatal("Vulkan instance",
                       "no Vulkan runtime on this machine");
        }
        if (!SDL_Vulkan_CreateSurface(window_, vk_ctx_.instance, nullptr,
                                      &surface_)) {
            fail_fatal("Vulkan surface", SDL_GetError());
        }
        // The message box is the only diagnostic a GUI-subsystem build shows,
        // so name every requirement create_device can refuse on.
        const ses_vk::Boot dev = vk_ctx_.create_device(surface_);
        if (dev != ses_vk::Boot::ok) {
            fail_fatal(
                "Vulkan device",
                dev == ses_vk::Boot::no_driver
                    ? "no Vulkan device on this machine"
                    : "Vulkan device creation failed (needs Vulkan 1.3 with "
                      "synchronization2 + dynamicRendering and a "
                      "compute+present queue family)");
        }
        std::fprintf(stderr, "vk: device %s%s\n", vk_ctx_.device_name,
                     vk_ctx_.validation_active ? " [validation ON]" : "");

        if (!vk_renderer_.initialize(vk_ctx_, director_->grid(),
                                     ses_vk::render_blobs())) {
            fail_fatal("render resources",
                       "ses_vk renderer initialization failed");
        }
        // On Wayland the surface has no size of its own: the swapchain takes
        // the window's pixel size.
        int win_w = 0;
        int win_h = 0;
        SDL_GetWindowSizeInPixels(window_, &win_w, &win_h);
        presenter_.set_window_extent(
            static_cast<std::uint32_t>(std::max(win_w, 0)),
            static_cast<std::uint32_t>(std::max(win_h, 0)));
        if (!presenter_.init(vk_ctx_, surface_, k_blit_vert_spv,
                             k_blit_vert_spv_size, k_blit_frag_spv,
                             k_blit_frag_spv_size)) {
            fail_fatal("render resources",
                       "swapchain presenter initialization failed");
        }
        init_imgui();
        refresh_status();
        // Scheduler epoch = end of init: the arcs register right after this,
        // and their after(ms) delays must not be eaten by the seconds spent
        // here (SDL_GetTicks counts from SDL_Init).
        sched_.poll(SDL_GetTicks());
        // Compute init is DEFERRED into the loop: VkFFT plan compile + radial
        // solve block for seconds, and the window must present a frame first,
        // not sit black behind them.
    }

    ~Shell() { shutdown(); }
    Shell(const Shell&) = delete;
    Shell& operator=(const Shell&) = delete;

    void shutdown() {
        if (shutdown_done_) {
            return;
        }
        shutdown_done_ = true;
        if (vk_ctx_.device != VK_NULL_HANDLE &&
            vkDeviceWaitIdle(vk_ctx_.device) != VK_SUCCESS) {
            // Device lost: no idle guarantee, but we are exiting anyway.
            std::fprintf(stderr, "vk: wait-idle failed at shutdown\n");
        }
        if (imgui_ready_) {
            ImGui_ImplVulkan_Shutdown();
            ImGui_ImplSDL3_Shutdown();
            ImGui::DestroyContext();
            imgui_ready_ = false;
        }
        if (!headless_) {
            presenter_.release();
        }
        vk_renderer_.destroy();
        if (director_) {
            director_->release_gpu();
        }
        if (surface_ != VK_NULL_HANDLE) {
            SDL_Vulkan_DestroySurface(vk_ctx_.instance, surface_, nullptr);
            surface_ = VK_NULL_HANDLE;
        }
        vk_ctx_.destroy();
        if (window_ != nullptr) {
            SDL_DestroyWindow(window_);
            window_ = nullptr;
        }
        if (sdl_ready_) {
            SDL_Quit();
            sdl_ready_ = false;
        }
    }

    int run() {
        last_tick_ = headless_ ? 0 : SDL_GetTicks();
        while (!exit_requested_) {
            pump_events();
            // Engine-only latch in a window: the scene goes on on the CPU and the
            // panel still draws. Nothing can be shown, or judged, here.
            if (headless_ ? vk_ctx_.device_lost : presenter_.stalled()) {
                fail_fatal("Vulkan device",
                           "The GPU device was lost or stopped responding. "
                           "Please restart the program.");
            }
            apply_pending_scene();
            // The window flag, not the pixel size: SDL on Windows reports the
            // LAST size while minimized.
            const bool minimized =
                !headless_ &&
                (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) != 0;
            // Acquire EARLY so the vsync wait overlaps the sim batch + render
            // below instead of stalling in present().
            const bool can_present =
                !headless_ && !minimized && presenter_.acquire();
            if (headless_ && compute_init_done_) {
                headless_now_ms_ += kTickMs;
            }
            const std::uint64_t now =
                headless_ ? headless_now_ms_ : SDL_GetTicks();
            // Fixed 16 ms ticks; coalesce after a stall instead of spiraling.
            if (now - last_tick_ > 8 * kTickMs) {
                last_tick_ = now - kTickMs;
            }
            ticked_ = false;
            while (now - last_tick_ >= kTickMs) {
                last_tick_ += kTickMs;
                // No ticks before init_compute: a fresh 3D director would
                // take a 256^3 CPU-fallback step on this thread that its GPU
                // path discards a moment later (ticks are dropped, not owed).
                if (!paused_ && compute_init_done_) {
                    director_->tick();
                    ticked_ = true;
                }
            }
            sched_.poll(now);
            if (exit_requested_) {
                break;
            }

            // Deferred compute init: headless goes immediately; windowed waits
            // for one presented frame so the seconds-long init isn't behind a
            // black window.
            if (!compute_init_done_ && (headless_ || presented_once_)) {
                director_->init_compute(
                    vk_ctx_, true,
                    ses_shell::query_free_vram_bytes(vk_ctx_.phys_dev));
                compute_init_done_ = true;
                refresh_status();
            }

            if (compute_init_done_) {
                // Compute half runs before any render (offscreen engine frames
                // must not interleave a render), once per frame even while
                // paused (Key E works paused). Physics arcs skip rendering.
                director_->run_frame();
                if (director_->take_title_dirty()) {
                    refresh_status();
                }
                if (can_present || (headless_ && needs_render_)) {
                    render_scene_offscreen();
                }
            }

            if (headless_) {
                continue;
            }

            // Achieved sim rate over a ~1 s rolling window (panel readout).
            if (now - perf_last_ms_ >= 1000) {
                const double st = director_->sim_time();
                // A scene switch or Reset restarts the director clock: keep
                // the last rate for that window instead of a negative one.
                if (st >= perf_last_sim_t_) {
                    perf_sim_rate_ = (st - perf_last_sim_t_) * 1000.0 /
                                     static_cast<double>(now - perf_last_ms_);
                }
                perf_last_sim_t_ = st;
                perf_last_ms_ = now;
            }

            if (minimized) {
                SDL_Delay(10);
                continue;
            }

            // UI + present: the scene blits in the presenter's pass, ImGui
            // rides the same pass after it.
            ImGui_ImplVulkan_NewFrame();
            ImGui_ImplSDL3_NewFrame();
            ImGui::NewFrame();
            draw_scene_panel(scene_index_, *this);
            // Refresh when a panel/key control dirtied the director or interacted
            // while paused, without re-evaluating title_text() on every idle frame.
            if (director_->take_title_dirty() || ImGui::IsAnyItemActive() ||
                status_text_.empty()) {
                refresh_status();
            }
            ImGui::Render();
            ImDrawData* dd = ImGui::GetDrawData();
            const bool presented = presenter_.present(
                // A resized target is unwritten until a render succeeds.
                last_render_ok_ ? vk_renderer_.color_view() : VK_NULL_HANDLE,
                [dd](VkCommandBuffer cb) {
                    ImGui_ImplVulkan_RenderDrawData(dd, cb);
                });
            if (presented) {
                presented_once_ = true;
            } else {
                SDL_Delay(10);  // swapchain rebuilding
            }
        }
        return exit_code_;
    }

    // Generic control entry points; scenario-specific ones live behind
    // director capability interfaces (hy(), ml(), qd(), ...).
    void toggle_pause() { paused_ = !paused_; }
    void set_real_time() {
        director_->set_real_time();
        refresh_status();
    }
    void reset_simulation() {
        grab_pixels_ = 0.0;
        director_->reset_simulation();
        refresh_status();
    }
    void measure_now() {
        director_->measure_now();
        refresh_status();
    }
    void toggle_view_mode() {
        director_->toggle_view_mode();
        refresh_status();
    }
    // Key Z: face +z (azimuth 0, elevation 0) so the 1D scenes' xy sheet
    // spans the screen plane.
    void snap_camera_z() {
        azimuth_ = 0.0;
        elevation_ = 0.0;
    }
    bool cloud_view() const { return director_ && director_->cloud(); }
    // Flow tracers (Key F) and fog absorbance (Keys [ ]) -- exposed so every
    // scene panel can offer a button/slider for what the hotkeys do. Logic
    // lives in ses::ViewState (tests/view_state_test.cpp); this is glue.
    bool flow_on() const { return view_.flow; }
    void toggle_flow() { view_.toggle_flow(); }
    double absorbance() const { return view_.absorbance; }
    void set_absorbance(double a) { view_.set_absorbance(a); }
    // Selftest hook: z-normal density slice sheet through z = 0.
    void enable_cross_section_demo() {
        ui_.slice_on = true;
        ui_.slice_axis = 2;
        ui_.slice_map = 0;     // density
    }
    void set_time_scale(int scale) {
        director_->set_time_scale(scale);
        refresh_status();
    }
    // Director truth for the panel slider: programmatic changes (set_real_time
    // reset, clamping) must show, not the last drag.
    int time_scale() const { return director_->time_scale(); }
    // Panel readout: achieved au/s and the x1 baseline it's measured against.
    double sim_rate() const { return perf_sim_rate_; }
    double baseline_sim_rate() const {
        return (1000.0 / kTickMs) * director_->sim_dt() *
               director_->steps_per_tick_x1();
    }

    // ImGui panel entry point: feed a scenario key as if typed.
    void press(char ch) {
        if (director_->handle_key(ch)) {
            refresh_status();
        }
    }

    int scene_index() const { return scene_index_; }
    static int scene_count() { return scene_table_count(); }
    static const char* scene_label(int i) { return scene_table_label(i); }
    void request_scene(int idx) {
        if (idx >= 0 && idx < scene_table_count()) {
            pending_scene_ = idx;
        }
    }
    // Panel thunks (scene table rows) reach the slider state through this.
    app::UiState& ui() { return ui_; }
    // Cross-section slider range; grids are symmetric (+-L on every axis).
    double box_half_extent() const { return director_->grid().x.xmax; }
    // Arcs hop by NAME; kScenes stays the single source of the order.
    void request_scene(const char* name) {
        const int idx = scene_index_of(name);
        if (idx < 0) {
            std::fprintf(stderr, "request_scene: unknown scene '%s'\n", name);
            return;
        }
        request_scene(idx);
    }

    // Scenario + capability seams (single accessors); the arcs call e.g.
    // hy()->channel_a().
    ses_shell::ScenarioDirector& director() { return *director_; }
    ses_shell::HydrogenApi* hy() { return director_->hydrogen(); }
    ses_shell::TunnelApi* tn() { return director_->tunnel(); }
    ses_shell::Ladder1dApi* ln() { return director_->ladder1d(); }
    ses_shell::DoubleWellApi* dw() { return director_->doublewell(); }
    ses_shell::ReflectApi* rf() { return director_->reflect(); }
    ses_shell::MorseApi* mo() { return director_->morse(); }
    ses_shell::MoleculeApi* ml() { return director_->molecule(); }
    ses_shell::RotorApi* ro() { return director_->rotor(); }
    ses_shell::SlitApi* sl() { return director_->slit(); }
    ses_shell::LandauApi* la() { return director_->landau(); }
    ses_shell::BlochApi* bl() { return director_->bloch(); }
    ses_shell::CorralApi* cr() { return director_->corral(); }
    ses_shell::QdotApi* qd() { return director_->qdot(); }
    ses_shell::BilliardApi* bd() { return director_->billiard(); }
    ses_shell::AndersonApi* an() { return director_->anderson(); }
    ses_shell::CarpetApi* cp() { return director_->carpet(); }
    ses_shell::QpcApi* qp() { return director_->qpc(); }
    ses_shell::BouncerApi* bo() { return director_->bouncer(); }
    ses_shell::SpinApi* sp() { return director_->spin(); }
    ses_shell::SpinsApi* sn() { return director_->spins(); }
    bool manifold_ready() const { return director_->scene_ready(); }
    void debug_set_camera_distance(double d) {
        distance_ = std::clamp(d, 4.0, 300.0);
    }

    // Validation-layer errors so far (0 without SES_VK_VALIDATION=1).
    int validation_errors() const { return vk_ctx_.validation_errors.load(); }

    ses_shell::Scheduler& sched() { return sched_; }
    void request_exit(int code) {
        exit_code_ = code;
        exit_requested_ = true;
    }
    bool has_arg(const char* name) const {
        for (const std::string& a : args_) {
            if (a == name) {
                return true;
            }
        }
        return false;
    }
    bool dump_frame_bmp(const char* path) {
        return last_render_ok_ &&
               ses_shell::dump_scene_bmp(vk_ctx_, vk_renderer_.color_image(),
                                         vk_renderer_.width(),
                                         vk_renderer_.height(), path);
    }
    // Last rendered scene frame, RGBA8, top row first (render arcs).
    bool grab_frame(std::vector<std::uint8_t>* rgba) {
        return last_render_ok_ &&
               ses_shell::read_scene_rgba(vk_ctx_, vk_renderer_.color_image(),
                                          vk_renderer_.width(),
                                          vk_renderer_.height(), rgba);
    }
    std::uint32_t frame_width() const { return vk_renderer_.width(); }
    std::uint32_t frame_height() const { return vk_renderer_.height(); }
    const std::string& status_text() const { return status_text_; }
    // --selftest-probe-fault: the next one-shot begin fails (fault seam).
    void arm_begin_fault(bool on) { vk_ctx_.fault.begin = on; }
    bool begin_fault_armed() const { return vk_ctx_.fault.begin; }
    // --selftest-project-fault: the first project_psi to reach its begin
    // fails there.
    void arm_project_fault(bool on) { vk_ctx_.fault.project = on; }
    bool project_fault_armed() const { return vk_ctx_.fault.project; }

private:
    [[noreturn]] void fail_fatal(const char* stage, const char* detail) {
        std::fprintf(stderr, "%s: %s\n", stage, detail);
        if (!headless_) {
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, stage, detail,
                                     window_);
        }
        shutdown();
        std::exit(EXIT_FAILURE);
    }

    // Deferred scene switch: director owns live GPU work, so wait for compute
    // init, idle the device before teardown, then re-run the SAME deferred
    // compute-init path. presented_once_ is already set, so that runs in this
    // same iteration: the blocking init (plan compile, radial solve) freezes
    // the old scene's last frame; only the chunked atlas build stays live.
    void apply_pending_scene() {
        if (pending_scene_ < 0 || !compute_init_done_) {
            return;
        }
        const int idx = pending_scene_;
        pending_scene_ = -1;
        if (idx == scene_index_) {
            return;
        }
        if (vk_ctx_.device_lost) {  // no renderer can be built any more
            std::fprintf(stderr, "scene: GPU lost -- staying in %s\n",
                         scene_table_name(scene_index_));
            return;
        }
        std::fprintf(stderr, "scene: switching to %s\n", scene_table_name(idx));
        if (vkDeviceWaitIdle(vk_ctx_.device) != VK_SUCCESS) {
            // No idle guarantee (device lost): tearing down live resources
            // would be UB.
            fail_fatal("Vulkan device",
                       "wait-idle failed before scene switch");
        }
        director_->release_gpu();
        director_ = make_scene_director(idx);
        scene_index_ = idx;
        last_render_ok_ = false;
        if (!headless_ || needs_render_) {
            // Grid-shaped resources must match the new scene: full renderer
            // rebuild (destroy() resets its memos -- reinit-safety pinned by
            // the --dump-frame-switch arc).
            vk_renderer_.destroy();
            if (!vk_renderer_.initialize(vk_ctx_, director_->grid(),
                                         ses_vk::render_blobs())) {
                fail_fatal("render resources",
                           "renderer re-init after scene switch failed");
            }
        }
        ui_ = app::UiState{};  // sliders must not carry stale field values
        distance_ = director_->default_camera_distance();
        azimuth_ = director_->default_camera_azimuth();
        elevation_ = director_->default_camera_elevation();
        acc_prev_ = {};
        paused_ = false;
        compute_init_done_ = false;
        refresh_status();
    }

    void init_imgui() {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;  // no imgui.ini litter
        ImGui::StyleColorsDark();
        ImGui_ImplSDL3_InitForVulkan(window_);

        ImGui_ImplVulkan_InitInfo info{};
        info.ApiVersion = ses_vk::kInstanceApiVersion;  // the instance's version
        info.Instance = vk_ctx_.instance;
        info.PhysicalDevice = vk_ctx_.phys_dev;
        info.Device = vk_ctx_.device;
        info.QueueFamily = vk_ctx_.queue_family;
        info.Queue = vk_ctx_.queue;
        // ImGui 1.92 backend allocates SAMPLED_IMAGE + SAMPLER (not COMBINED):
        // DescriptorPoolSize > 0 with DescriptorPool null lets it own a
        // correctly typed pool (freed in ImGui_ImplVulkan_Shutdown).
        info.DescriptorPoolSize = 16;
        // Dynamic rendering (no VkRenderPass): the UI pipeline declares the
        // swapchain color format. ImGui 1.92 deep-copies the format array in
        // Init, so a local is safe.
        info.UseDynamicRendering = true;
        info.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        const VkFormat ui_color_fmt = presenter_.color_format();
        info.PipelineInfoMain.PipelineRenderingCreateInfo.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        info.PipelineInfoMain.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
        info.PipelineInfoMain.PipelineRenderingCreateInfo.pColorAttachmentFormats =
            &ui_color_fmt;
        info.MinImageCount = presenter_.min_image_count();
        info.ImageCount = std::max(presenter_.image_count(),
                                   presenter_.min_image_count());
        info.CheckVkResultFn = check_imgui_vk_result;
        if (!ImGui_ImplVulkan_Init(&info)) {
            ImGui_ImplSDL3_Shutdown();
            ImGui::DestroyContext();
            fail_fatal("render resources", "ImGui Vulkan init failed");
        }
        imgui_ready_ = true;
    }

    void pump_events() {
        if (headless_) {  // no window, no ImGui context: just drain the queue
            SDL_Event e;
            while (SDL_PollEvent(&e)) {
                if (e.type == SDL_EVENT_QUIT) {  // SIGINT/SIGTERM: no verdict
                    request_exit(kExitInterrupted);
                }
            }
            return;
        }
        ImGuiIO& io = ImGui::GetIO();
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            ImGui_ImplSDL3_ProcessEvent(&e);
            switch (e.type) {
                case SDL_EVENT_QUIT:
                    request_exit(exit_code_);
                    break;
                case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                    // data1 x data2 = the new size in pixels
                    presenter_.set_window_extent(
                        static_cast<std::uint32_t>(std::max(e.window.data1, 0)),
                        static_cast<std::uint32_t>(std::max(e.window.data2, 0)));
                    presenter_.request_resize();
                    break;
                case SDL_EVENT_WINDOW_FOCUS_LOST:
                case SDL_EVENT_WINDOW_HIDDEN:
                case SDL_EVENT_WINDOW_MINIMIZED:
                    if (auto* qd = director_->qdot();
                        qd != nullptr && qd->grabbing()) {
                        qd->end_grab();
                        grab_pixels_ = 0.0;
                    }
                    break;
                case SDL_EVENT_KEY_DOWN:
                    if (!io.WantCaptureKeyboard && !e.key.repeat) {
                        handle_key(e.key.key);
                    }
                    break;
                case SDL_EVENT_MOUSE_BUTTON_DOWN:
                    // RIGHT-drag on a 2D-HO surface point: grab the cloud
                    // (pulling UP gathers the packet).
                    if (!io.WantCaptureMouse &&
                        e.button.button == SDL_BUTTON_RIGHT) {
                        if (auto* qd = director_->qdot()) {
                            double gx = 0.0;
                            double gy = 0.0;
                            const double box = box_half_extent();
                            if (pick_stage(e.button.x, e.button.y, &gx,
                                           &gy) &&
                                std::abs(gx) <= box && std::abs(gy) <= box) {
                                qd->begin_grab(gx, gy);
                                grab_pixels_ = 0.0;
                            }
                        }
                    }
                    break;
                case SDL_EVENT_MOUSE_BUTTON_UP:
                    if (e.button.button == SDL_BUTTON_RIGHT) {
                        if (auto* qd = director_->qdot()) {
                            qd->end_grab();
                            grab_pixels_ = 0.0;
                        }
                    }
                    break;
                case SDL_EVENT_MOUSE_MOTION:
                    if (auto* qd = director_->qdot();
                        qd != nullptr && qd->grabbing()) {
                        if ((e.motion.state & SDL_BUTTON_RMASK) == 0) {
                            qd->end_grab();
                            grab_pixels_ = 0.0;
                            break;
                        }
                        // Clamped, so a reversed drag acts at once.
                        grab_pixels_ = std::clamp(
                            grab_pixels_ - e.motion.yrel,  // up = gather
                            0.0, kGrabFullPixels);
                        qd->update_grab(grab_pixels_ / kGrabFullPixels);
                        break;
                    }
                    if (!io.WantCaptureMouse &&
                        (e.motion.state & SDL_BUTTON_LMASK) != 0) {
                        azimuth_ -= 0.01 * e.motion.xrel;
                        elevation_ += 0.01 * e.motion.yrel;
                        elevation_ = std::clamp(elevation_, -1.5, 1.5);
                    }
                    break;
                case SDL_EVENT_MOUSE_WHEEL:
                    if (!io.WantCaptureMouse) {
                        // Per-notch zoom: SDL gives ~1 unit/notch; 120 sets
                        // ~11% per notch.
                        distance_ *=
                            std::pow(0.999, 120.0 * e.wheel.y);
                        distance_ = std::clamp(distance_, 4.0, 300.0);
                    }
                    break;
                default:
                    break;
            }
        }
    }

    // Window point -> z=0 stage plane via the orbit camera (ses.camera
    // unproject_to_z0; CONTRACT: pick_test).
    bool pick_stage(float mx, float my, double* out_x, double* out_y) {
        int w = 0;
        int h = 0;
        SDL_GetWindowSize(window_, &w, &h);
        if (w <= 0 || h <= 0) {
            return false;
        }
        const double ndc_x = 2.0 * mx / w - 1.0;
        const double ndc_y = 1.0 - 2.0 * my / h;
        const ses::StagePick p =
            ses::unproject_to_z0(azimuth_, elevation_, distance_,
                                 ses::kStageFovy,  // the renderer's projection
                                 static_cast<double>(w) / h, ndc_x, ndc_y);
        if (p.hit) {
            *out_x = p.x;
            *out_y = p.y;
        }
        return p.hit;
    }

    // Generic keys handled here; anything else is offered to the scenario as
    // a plain ASCII key.
    void handle_key(SDL_Keycode key) {
        switch (key) {
            case SDLK_SPACE:
                toggle_pause();
                return;
            case SDLK_1:
                set_real_time();
                return;
            case SDLK_R:
                reset_simulation();
                return;
            case SDLK_M:
                measure_now();
                return;
            case SDLK_F:
                // Scene hotkey first; an unhandled F toggles the flow tracers
                // (Bohmian current).
                if (director_->handle_key('F')) {
                    refresh_status();  // as the Z branch and the generic path do
                    return;
                }
                toggle_flow();
                return;
            case SDLK_TAB:
                toggle_view_mode();
                return;
            case SDLK_Z:
                // Scene hotkey first (hydrogen z-rotation); unhandled Z snaps
                // the camera.
                if (director_->handle_key('Z')) {
                    refresh_status();
                    return;
                }
                snap_camera_z();
                return;
            case SDLK_LEFTBRACKET:
                view_.step_absorbance(-1);
                return;
            case SDLK_RIGHTBRACKET:
                view_.step_absorbance(+1);
                return;
            default:
                break;
        }
        char ch = '\0';
        if (key >= SDLK_0 && key <= SDLK_9) {
            ch = static_cast<char>('0' + (key - SDLK_0));
        } else if (key >= SDLK_A && key <= SDLK_Z) {
            ch = static_cast<char>('A' + (key - SDLK_A));
        }
        if (ch != '\0' && director_->handle_key(ch)) {
            refresh_status();
        }
    }

    void refresh_status() { status_text_ = director_->title_text(); }

    // The DRAW half (ses_vk): render() is synchronous -- the presenter
    // samples afterwards.
    void render_scene_offscreen() {
        int pw = 1024;  // headless --dump-frame: no window, fixed extent
        int ph = 768;
        if (window_ != nullptr) {
            SDL_GetWindowSizeInPixels(window_, &pw, &ph);
            if (pw <= 0 || ph <= 0) {
                return;  // minimized: keep offscreen targets and dirty flags
            }
        }
        const std::uint32_t w = static_cast<std::uint32_t>(std::max(1, pw));
        const std::uint32_t h = static_cast<std::uint32_t>(std::max(1, ph));
        if (!vk_renderer_.resize(w, h)) {
            last_render_ok_ = false;
            return;
        }

        ses_vk::SceneRenderer::FrameInput in;
        in.cloud = director_->cloud();
        in.azimuth = azimuth_;
        in.elevation = elevation_;
        in.distance = distance_;
        in.peak = director_->peak();
        in.absorbance = view_.absorbance;
        in.flash = director_->next_flash_intensity();
        // Flow particles (Key F): over the cloud, one advection step per
        // frame that ticked (pending_after_tick supplies at most one tick's
        // steps to a frame, whatever the refresh rate).
        in.flow = view_.flow && in.cloud;
        in.flow_animate = ticked_;
        in.flow_dt =
            static_cast<float>(ses::flow_advect_dt(director_->time_scale()));
        in.clip_on = ui_.clip_on;
        in.clip_axis = ui_.clip_axis;
        in.clip_sign = ui_.clip_sign;
        in.clip_offset = ui_.clip_offset;
        in.slice_on = ui_.slice_on;
        in.slice_axis = ui_.slice_axis;
        in.slice_offset = ui_.slice_offset;
        in.slice_map = ui_.slice_map;
        // Field-compared (a packed weighted sum could alias two simultaneous
        // control edits and freeze the accumulator).
        const PlaneState plane{ui_.clip_on,      ui_.clip_axis,
                               ui_.clip_sign,    ui_.clip_offset,
                               ui_.slice_on,     ui_.slice_axis,
                               ui_.slice_offset, ui_.slice_map};
        // Overlay polylines (1D phasor curves, photon streaks).
        const int nov = std::min(director_->overlay_curve_count(),
                                 ses_vk::SceneRenderer::kMaxOverlayCurves);
        for (int c = 0; c < nov; ++c) {
            const ses_shell::OverlayCurve oc = director_->overlay_curve(c);
            // Designated: a field reorder in either struct is a compile error,
            // not a silent positional mix-up.
            in.overlay[c] = {.xyz = oc.xyz, .count = oc.count, .r = oc.r,
                             .g = oc.g, .b = oc.b, .a = oc.a, .fill = oc.fill,
                             .rgba = oc.rgba};
        }
        in.overlay_count = nov;
        const int nmk = std::min(director_->marker_count(),
                                 ses_vk::SceneRenderer::kMaxMarkers);
        for (int m = 0; m < nmk; ++m) {
            const ses_shell::SceneMarker mk = director_->marker(m);
            in.markers[m] = {.x = mk.x, .y = mk.y, .z = mk.z,
                             .radius = mk.radius, .r = mk.r, .g = mk.g,
                             .b = mk.b, .opacity = mk.opacity};
        }
        in.marker_count = nmk;
        const std::optional<ses_shell::Slab> slab = director_->barrier_slab();
        in.barrier_on = slab.has_value();
        in.barrier_lo = static_cast<float>(slab ? slab->lo : 0.0);
        in.barrier_hi = static_cast<float>(slab ? slab->hi : 0.0);
        // Psi display volume: the engine's GPU bridge image; null falls back
        // to the renderer's CPU-staged texture.
        in.psi_volume = director_->psi_volume_view();
        in.flow_velocity = director_->flow_velocity_view();
        if (in.cloud) {
            if (director_->take_volume_dirty()) {
                // Until compute init has been ATTEMPTED, don't allocate the
                // 268 MB fallback texture -- it would be orphaned and deflate
                // the VRAM-budget probe.
                if (director_->compute_attempted() && !director_->gpu_ok()) {
                    in.volume_staging = &director_->psi_staging();
                }
            }
        } else if (director_->surface_vbuf() != VK_NULL_HANDLE) {
            // GPU-extracted isosurface: drawn indirect, no host mesh upload.
            in.gpu_mesh_vbuf = director_->surface_vbuf();
            in.gpu_mesh_indirect = director_->surface_indirect();
        } else if (director_->take_mesh_dirty()) {
            in.mesh = &director_->mesh();
            in.mesh_colors = &director_->colors();
        }
        // Temporal accumulation: average only while NOTHING changed (camera,
        // display params, flash, psi volume, animating particles).
        in.frame_index = static_cast<float>(frame_index_++ % 4096);
        const bool volume_written = director_->take_volume_written();
        const bool scene_static =
            !volume_written && in.mesh == nullptr &&
            azimuth_ == acc_prev_.azimuth &&
            elevation_ == acc_prev_.elevation &&
            distance_ == acc_prev_.distance && in.peak == acc_prev_.peak &&
            view_.absorbance == acc_prev_.absorbance && in.flash == 0.0f &&
            acc_prev_.flash == 0.0f && in.cloud == acc_prev_.cloud &&
            plane == acc_prev_.plane &&
            // A flow toggle (F) redraws the streaks even on a paused frame;
            // averaged in, it would fade in at 1/N or be skipped once converged.
            in.flow == acc_prev_.flow;
        if (!scene_static) {
            props_prev_.clear();
        }
        in.accumulate = ses::accumulate_frame(
            scene_static && !props_moved(in), in.flow && in.flow_animate,
            /*overlay_curves=*/0);
        // Occupancy + self-shadow rebuild when the field or the absorbance
        // dial (baked into the shadow transmittance) moved.
        in.volume_changed =
            volume_written || view_.absorbance != acc_prev_.absorbance;
        acc_prev_ = {azimuth_, elevation_, distance_, in.peak, view_.absorbance,
                     in.flash, in.cloud, plane, in.flow};
        last_render_ok_ = vk_renderer_.render(in);
    }

    // Overlay curves or marker balls changed since the last call. Compares the
    // vertices: a flying photon streak keeps its buffer, a resting frame line
    // (1D/2D/spin scenes) must not block the averaging.
    bool props_moved(const ses_vk::SceneRenderer::FrameInput& in) {
        props_now_.clear();
        const auto add = [this](const float* v, int n) {
            props_now_.insert(props_now_.end(), v, v + n);
        };
        for (int c = 0; c < in.overlay_count; ++c) {
            const ses_vk::SceneRenderer::OverlayCurve& oc = in.overlay[c];
            props_now_.insert(props_now_.end(),
                              {static_cast<float>(oc.count), oc.r, oc.g, oc.b,
                               oc.a, oc.fill ? 1.0f : 0.0f,
                               oc.rgba != nullptr ? 1.0f : 0.0f});
            add(oc.xyz, 3 * oc.count);
            if (oc.rgba != nullptr) {
                add(oc.rgba, 4 * oc.count);
            }
        }
        for (int m = 0; m < in.marker_count; ++m) {
            const ses_vk::SceneRenderer::Marker& mk = in.markers[m];
            props_now_.insert(props_now_.end(),
                              {mk.x, mk.y, mk.z, mk.radius, mk.r, mk.g, mk.b,
                               mk.opacity});
        }
        const bool moved = props_now_ != props_prev_;
        props_prev_.swap(props_now_);
        return moved;
    }

    // Context declared FIRST: members destroy in reverse order and all
    // allocate from its VMA allocator, so it must outlive them.
    ses_vk::DeviceContext vk_ctx_;
    ses_vk::SceneRenderer vk_renderer_;
    ses_shell::SwapchainPresenter presenter_;

    std::unique_ptr<ses_shell::ScenarioDirector> director_;
    int scene_index_ = 0;
    int pending_scene_ = -1; // panel-requested switch, applied at frame top

    SDL_Window* window_ = nullptr;
    // Grab drag height (px, up = positive); fully gathered at the top.
    static constexpr double kGrabFullPixels = 250.0;
    double grab_pixels_ = 0.0;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;

    std::vector<std::string> args_;
    ses_shell::Scheduler sched_;
    app::UiState ui_;
    std::string status_text_;
    double perf_sim_rate_ = 0.0;     // achieved au/s, ~1 s rolling window
    double perf_last_sim_t_ = 0.0;
    std::uint64_t perf_last_ms_ = 0;
    bool headless_ = false;      // --selftest-*/--dump-frame: no window/ImGui
    bool needs_render_ = false;  // a render arc (ArcSpec::render): offscreen frames
    bool compute_init_done_ = false;
    bool presented_once_ = false;     // gates the deferred compute init
    bool sdl_ready_ = false;
    bool imgui_ready_ = false;
    bool shutdown_done_ = false;
    bool last_render_ok_ = false;
    bool exit_requested_ = false;
    bool ticked_ = false;  // the sim advanced in this loop iteration
    int exit_code_ = 0;
    std::uint64_t last_tick_ = 0;
    std::uint64_t headless_now_ms_ = 0;

    // Cross-section controls snapshot for the accumulation early-out.
    struct PlaneState {
        bool clip_on = false;
        int clip_axis = 0;
        int clip_sign = 0;
        float clip_offset = 0.0f;
        bool slice_on = false;
        int slice_axis = 0;
        float slice_offset = 0.0f;
        int slice_map = 0;
        bool operator==(const PlaneState&) const = default;
    };
    struct AccumPrev {
        double azimuth = 1e9, elevation = 0, distance = 0, peak = 0,
               absorbance = 0;
        float flash = 0.0f;
        bool cloud = true;
        PlaneState plane;
        bool flow = false;
    } acc_prev_;
    std::vector<float> props_prev_;  // props_moved: last static frame's props
    std::vector<float> props_now_;
    long long frame_index_ = 0;
    ses::ViewState view_;  // flow tracers (F) + fog absorbance ([ ])
    bool paused_ = false;

    double azimuth_ = 0.6;
    double elevation_ = 0.4;
    double distance_ = 150.0;  // frames ~+-62 Bohr at 45 deg fovy (n<=6 body)
};

template <typename DirectorT>
std::unique_ptr<ses_shell::ScenarioDirector> make_director() {
    return std::make_unique<DirectorT>();
}

// Panel-combo order. Factory and panel share the row, so a panel can deref
// its scene's capability directly.
constexpr SceneEntry kScenes[] = {
    {"hydrogen", "Hydrogen atom", make_director<ses_shell::HydrogenDirector>,
     [](Shell& s) { app::draw_hydrogen_panel(s, s.ui(), *s.hy()); }},
    {"harmonic", "Harmonic trap", make_director<ses_shell::HarmonicDirector>,
     [](Shell& s) {
         app::draw_generic_panel(s, s.ui(),
                                 {{"Relax to ground (2)", '2'},
                                  {"Excite N (5)", '5'},
                                  {"Decay (D)", 'D'},
                                  {"Measure E (E)", 'E'}});
     }},
    {"tunnel", "Tunneling barrier", make_director<ses_shell::TunnelingDirector>,
     [](Shell& s) { app::draw_generic_panel(s, s.ui(), {}); }},
    {"harmonic1d", "1D harmonic oscillator",
     make_director<ses_shell::Harmonic1DDirector>,
     [](Shell& s) { app::draw_ladder1d_panel(s, s.ui(), *s.ln()); }},
    {"tunnel1d", "1D tunneling barrier",
     make_director<ses_shell::Tunneling1DDirector>,
     [](Shell& s) {
         app::draw_generic_panel(s, s.ui(), {}, app::GenericView::Curve);
     }},
    {"doublewell1d", "1D double well",
     make_director<ses_shell::DoubleWell1DDirector>,
     [](Shell& s) { app::draw_doublewell_panel(s, s.ui(), *s.dw()); }},
    {"ptwell1d", "1D reflectionless well",
     make_director<ses_shell::PtWell1DDirector>,
     [](Shell& s) {
         app::draw_generic_panel(s, s.ui(), {{"Swap well (W)", 'W'}},
                                 app::GenericView::Curve);
     }},
    {"morse1d", "1D Morse well", make_director<ses_shell::Morse1DDirector>,
     [](Shell& s) {
         app::draw_generic_panel(s, s.ui(),
                                 {{"Jump up (U)", 'U'},
                                  {"Jump down (D)", 'D'},
                                  {"Pair beat (S)", 'S'},
                                  {"Ground (2)", '2'}},
                                 app::GenericView::Curve);
     }},
    {"h2plus", "H2+ molecular ion", make_director<ses_shell::H2PlusDirector>,
     [](Shell& s) { app::draw_h2plus_panel(s, s.ui(), *s.ml(), *s.ro()); }},
    {"benzene", "Stripped benzene (1e)",
     make_director<ses_shell::BenzeneDirector>,
     [](Shell& s) { app::draw_benzene_panel(s, s.ui(), *s.ml()); }},
    {"doubleslit2d", "2D double slit + AB",
     make_director<ses_shell::DoubleSlit2DDirector>,
     [](Shell& s) { app::draw_doubleslit_panel(s, s.ui(), *s.sl()); }},
    {"landau2d", "2D Landau / cyclotron",
     make_director<ses_shell::Landau2DDirector>,
     [](Shell& s) { app::draw_landau_panel(s, s.ui(), *s.la()); }},
    {"bloch1d", "1D crystal lattice (Bloch)",
     make_director<ses_shell::Bloch1DDirector>,
     [](Shell& s) { app::draw_bloch_panel(s, s.ui(), *s.bl()); }},
    {"corral2d", "2D quantum corral",
     make_director<ses_shell::Corral2DDirector>,
     [](Shell& s) { app::draw_corral_panel(s, s.ui(), *s.cr()); }},
    {"qdot2d", "2D quantum dot", make_director<ses_shell::Qdot2DDirector>,
     [](Shell& s) { app::draw_qdot_panel(s, s.ui(), *s.qd()); }},
    {"billiard2d", "2D quantum billiard",
     make_director<ses_shell::Billiard2DDirector>,
     [](Shell& s) { app::draw_billiard_panel(s, s.ui(), *s.bd()); }},
    {"anderson1d", "1D Anderson localization",
     make_director<ses_shell::Anderson1DDirector>,
     [](Shell& s) { app::draw_anderson_panel(s, s.ui(), *s.an()); }},
    {"carpet1d", "1D quantum carpet",
     make_director<ses_shell::Carpet1DDirector>,
     [](Shell& s) {
         app::draw_generic_panel(s, s.ui(), {{"Refire (2)", '2'}},
                                 app::GenericView::Curve);
     }},
    {"qpc2d", "2D quantum point contact",
     make_director<ses_shell::Qpc2DDirector>,
     [](Shell& s) { app::draw_qpc_panel(s, s.ui(), *s.qp()); }},
    {"bouncer1d", "1D quantum bouncer",
     make_director<ses_shell::Bouncer1DDirector>,
     [](Shell& s) {
         app::draw_generic_panel(s, s.ui(),
                                 {{"Airy ground (2)", '2'}, {"Drop (F)", 'F'}},
                                 app::GenericView::Curve);
     }},
    {"spin", "Electron spin (Bloch)", make_director<ses_shell::SpinDirector>,
     [](Shell& s) { app::draw_spin_panel(s, s.ui(), *s.sp()); }},
    {"spins", "16 interacting spins", make_director<ses_shell::SpinsDirector>,
     [](Shell& s) { app::draw_spins_panel(s, s.ui(), *s.sn()); }},
    {"rutherford3d", "Rutherford scattering",
     make_director<ses_shell::Rutherford3DDirector>,
     [](Shell& s) {
         app::draw_rutherford_panel(s, s.ui(), *s.director().rutherford());
     }},
};
constexpr int kSceneCount = static_cast<int>(std::size(kScenes));
// Boot fallback + arc forcing assume row 0.
static_assert(std::string_view{kScenes[0].name} == "hydrogen",
              "hydrogen must be scene row 0");
// Every arc-forced scene must resolve, or the arc boots hydrogen and derefs
// a null capability.
consteval bool arc_scenes_registered() {
    for (const ses_shell::ArcSpec& as : ses_shell::kArcSpecs) {
        if (as.scene == nullptr) {
            continue;
        }
        bool found = false;
        for (const SceneEntry& sc : kScenes) {
            found = found || std::string_view{sc.name} == as.scene;
        }
        if (!found) {
            return false;
        }
    }
    return true;
}
static_assert(arc_scenes_registered(), "kArcSpecs names an unknown scene");

int scene_table_count() { return kSceneCount; }
const char* scene_table_name(int idx) { return kScenes[idx].name; }
const char* scene_table_label(int idx) { return kScenes[idx].label; }
int scene_index_of(const std::string& name) {
    for (int i = 0; i < kSceneCount; ++i) {
        if (name == kScenes[i].name) {
            return i;
        }
    }
    return -1;
}
std::unique_ptr<ses_shell::ScenarioDirector> make_scene_director(int idx) {
    if (idx < 0 || idx >= kSceneCount) {
        idx = 0;
    }
    return kScenes[idx].factory();
}
void draw_scene_panel(int idx, Shell& shell) { kScenes[idx].panel(shell); }

// A rejected command line: `why` + the option list on stderr, and a message
// box (optimized builds have no console) unless an arc was asked for.
int refuse_command_line(const std::vector<std::string>& args,
                        const std::string& why,
                        const boost::program_options::options_description& d) {
    std::ostringstream help;
    help << d;
    std::fprintf(stderr, "arguments: %s\n%s", why.c_str(),
                 help.str().c_str());
    if (!std::ranges::any_of(args, is_headless_flag)) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "arguments",
                                 why.c_str(), nullptr);
    }
    return 2;
}

}  // namespace

int main(int argc, char* argv[]) {
    // GUI-subsystem stderr through a redirect is fully buffered; a crash then
    // eats every diagnostic. Unbuffered keeps them honest.
    std::setvbuf(stderr, nullptr, _IONBF, 0);

    // CLI parsing via Boost.Program_options (infrastructure is not physics --
    // standing rule). Every arc flag is registered: --help lists them and a
    // typo is a hard error, not a silently ignored dead flag.
    namespace po = boost::program_options;
    po::options_description desc("sesolver options");
    auto add = desc.add_options();
    add("help", "print this list and exit");
    // Scene list generated from the registry (a hand-copy drifted once:
    // rutherford3d went missing).
    std::string scene_help = "boot scene (";
    for (int i = 0; i < scene_table_count(); ++i) {
        if (i > 0) {
            scene_help += ", ";
        }
        scene_help += scene_table_name(i);
    }
    scene_help += ")";
    add("scene", po::value<std::string>()->default_value("hydrogen"),
        scene_help.c_str());
    add("face-z", "boot straight into the z-facing (textbook) view");
    add("flow", "start with the probability-flow streaklines on");
    // Arc flags from the exported registry (ses.scenario.selftest_arcs): the
    // flag, its forced scene, and the has_arg lookup share one table.
    for (const ses_shell::ArcSpec& as : ses_shell::kArcSpecs) {
        add(as.flag, as.render
                         ? "render verification arc (offscreen frames)"
                         : "physics verification arc (headless)");
    }
    // The shell and the arcs keep their flag-string seam (has_arg).
    std::vector<std::string> args{argv, argv + argc};
    po::variables_map vm;
    try {
        // No abbreviation guessing: a shortened --selftest-cor would parse
        // here but never match the arcs' exact has_arg() lookups, booting a
        // normal window instead of the arc.
        // No positionals: without this empty description Boost drops a stray
        // word (a flag missing its dashes) instead of throwing.
        po::store(po::command_line_parser(argc, argv)
                      .options(desc)
                      .positional(po::positional_options_description{})
                      .style(po::command_line_style::default_style &
                             ~po::command_line_style::allow_guessing)
                      .run(),
                  vm);
        po::notify(vm);
    } catch (const po::error& e) {
        return refuse_command_line(args, e.what(), desc);
    }
    if (vm.count("help") > 0) {
        std::ostringstream help;
        help << desc;
        std::fprintf(stderr, "%s", help.str().c_str());
        return 0;
    }

    // Scene selection: --scene, overridden by any arc with its own scene;
    // every OTHER physics arc drives hydrogen. Render arcs without one
    // (--dump-frame*) keep the requested scene.
    std::string scene = vm["scene"].as<std::string>();
    bool arc_forced = false;
    for (const ses_shell::ArcSpec& as : ses_shell::kArcSpecs) {
        if (as.scene != nullptr && vm.count(as.flag) > 0) {
            scene = as.scene;
            arc_forced = true;
            break;
        }
    }
    if (!arc_forced) {
        for (const ses_shell::ArcSpec& as : ses_shell::kArcSpecs) {
            if (!as.render && vm.count(as.flag) > 0) {
                scene = "hydrogen";
                break;
            }
        }
    }
    const int scene_index = scene_index_of(scene);
    if (scene_index < 0) {
        return refuse_command_line(
            args, "unknown scene '" + scene + "': " + scene_help, desc);
    }

    Shell shell{scene_index, std::move(args)};
    shell.init();

    // Verification arcs registered from ses.scenario.selftest_arcs so main()
    // stays a shell.
    ses_shell::register_verification_arcs(&shell);

    const int code = shell.run();
    shell.shutdown();
    if (code == EXIT_SUCCESS && shell.validation_errors() > 0) {
        std::fprintf(stderr, "vk: %d validation error(s)\n",
                     shell.validation_errors());
        return EXIT_FAILURE;
    }
    return code;
}
