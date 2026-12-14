module;
#include <utility>
#include <vector>
#include <volk.h>
export module ses.scenario.overlay_director;
export import ses.scenario;
export import ses.grid;


// Base of the scenes drawn from overlay curves and marker balls alone: no
// cloud, volume or mesh, so the shell never waits for a device.
// volk.h textually first: VK_* macros never cross module boundaries.


export namespace ses_shell {

class OverlayOnlyDirector : public ScenarioDirector {
public:
    // ---- lifecycle / frame ----
    void init_compute(ses_vk::DeviceContext& /*ctx*/,
                      bool /*device_ok*/) override {
        compute_attempted_ = true;
    }
    void release_gpu() override {}
    bool compute_attempted() const override { return compute_attempted_; }
    bool gpu_ok() const override { return false; }
    // Drops catch-up ticks instead of bundling (BaseDirector pacing).
    void tick() override {
        pending_steps_ = pending_after_tick(
            pending_steps_, steps_per_tick_x1() * time_scale_);
    }
    double sim_time() const override { return sim_time_; }
    void toggle_view_mode() override {}

    // ---- shell gating ----
    bool solving() const override { return false; }
    bool scene_ready() const override { return true; }

    // ---- display accessors ----
    bool cloud() const override { return false; }
    double peak() const override { return 1.0; }
    VkImageView psi_volume_view() override { return VK_NULL_HANDLE; }
    float next_flash_intensity() override { return 0.0f; }
    bool take_volume_written() override {
        return std::exchange(display_changed_, false);
    }
    bool take_volume_dirty() override { return false; }
    bool take_mesh_dirty() override { return false; }
    void mark_display_dirty() override { display_changed_ = true; }
    bool take_title_dirty() override {
        return std::exchange(title_dirty_, false);
    }
    const std::vector<float>& psi_staging() const override {
        return no_staging_;
    }
    const ses::Mesh& mesh() const override { return no_mesh_; }
    const std::vector<ses::Rgb>& colors() const override { return no_colors_; }

protected:
    void do_set_real_time() override {}  // the NVI base resets time_scale
    void restart_clock() {
        sim_time_ = 0.0;
        pending_steps_ = 0;
    }

    double sim_time_ = 0.0;
    int pending_steps_ = 0;
    bool display_changed_ = true;
    bool title_dirty_ = true;
    bool compute_attempted_ = false;

private:
    std::vector<float> no_staging_;
    ses::Mesh no_mesh_;
    std::vector<ses::Rgb> no_colors_;
};

}  // namespace ses_shell
