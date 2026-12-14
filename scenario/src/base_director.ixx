module;
#include <array>
#include <cassert>
#include <complex>
#include <cstddef>
#include <span>
#include <utility>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>
#include <volk.h>
export module ses.scenario.base_director;
export import ses.grid;
export import ses.vk.engine_blobs;
export import ses.scenario;
export import ses.simulation;
export import ses.sampling;
export import ses.imaginary_time;
export import ses.observables;
export import ses.marching_cubes;
export import ses.field;
export import ses.potential;
export import ses.colormap;
export import ses.scenario.atom_model;
import ses.measurement;
import ses.oscillator3d;
import ses.parallel;
import ses.photon_display;


// Shared machinery of the 3D GPU scenes: pacing, CPU-truth / GPU-mirror sync,
// measurement and decay.
// volk.h textually first: VK_* macros never cross module boundaries.


export namespace ses_shell {

enum class BaseViewMode { Cloud, Surface };
// RelaxingExcited: only HydrogenDirector (deflated relax) sets it.
enum class BaseStepping { RealTime, Relaxing, RelaxingExcited };

constexpr int kBaseStepsPerTick = 1;
constexpr int kBaseTitleTickStride = 10;  // ticks per title/readout poll
constexpr int kBaseRelaxStepsPerTick = 1;
constexpr int kBaseRelaxStepsPerFrame = 16;
constexpr double kBaseRelaxDtau = 0.05;
constexpr double kBaseIsoFraction = 0.25;
// Bohr. Back-action 3/(8 sigma^2) = 0.24 Ha stays under the 1s binding, 0.5 Ha.
constexpr double kBaseMeasureSigma = 1.25;
// Full-field readback ~10 ms: probe_readback fires every Nth title tick.
constexpr int kBaseProbeStride = 3;
// ITP auto-complete plateau: energy step below eps for N title-cadence polls.
constexpr double kBaseRelaxPlateauEps = 5e-5;  // Ha
constexpr int kBaseRelaxPlateauPolls = 12;
// Least imaginary time between two GPU-path polls, in batches: eps is an energy
// step per tau, and a title tick spans fewer batches the slower the frames.
constexpr int kBaseRelaxPollBatches = 10;
// Collective decay, hydrogen + trap.
constexpr double kBaseGammaDisplay = 0.125;  // display decay rate
static_assert(kBaseRelaxDtau == ses::kFlushDtau);  // flush_collapse_error
constexpr int kBaseFlashTicks = 25;  // photon-flash duration AND fade divisor
// |norm - 1| past which fp32 drift is renormalized away.
constexpr double kNormDriftMax = 1e-4;
// Amplitude cutoff shared by superpose_into_psi's skip and callers' pre-filters.
constexpr double kAmpNormFloor = 1e-18;

// Shared photon-streak display: flight pool + per-slot overlay polylines.
// Directors spawn on a jump; run_frame advances by the display ticks and
// rebuilds (overlay pointers stay valid until the next run_frame).
struct PhotonStreakDisplay {
    ses::PhotonFlightPool pool;
    std::array<std::vector<float>, ses::kMaxPhotonFlights> xyz{};
    std::array<float, ses::kMaxPhotonFlights> alpha{};
    int count = 0;

    void spawn(const ses::PhotonRecord& rec, double delta_e) {
        pool.spawn(rec, delta_e, ses::photon_flight_frames(delta_e));
    }
    void clear() {
        pool = {};
        count = 0;
    }
    void advance_and_build(int ticks) {
        pool.advance(ticks);
        count = pool.count();
        for (int c = 0; c < count; ++c) {
            const ses::PhotonFlightPool::Flight* f = pool.active(c);
            const double progress =
                static_cast<double>(f->age_frames) / f->total_frames;
            const std::vector<ses::Vec3d> pts = ses::photon_streak_vertices(
                f->rec, f->delta_e, progress);
            std::vector<float>& buf = xyz[static_cast<std::size_t>(c)];
            buf.resize(pts.size() * 3);
            for (std::size_t i = 0; i < pts.size(); ++i) {
                buf[3 * i + 0] = static_cast<float>(pts[i].x);
                buf[3 * i + 1] = static_cast<float>(pts[i].y);
                buf[3 * i + 2] = static_cast<float>(pts[i].z);
            }
            alpha[static_cast<std::size_t>(c)] =
                static_cast<float>(ses::photon_streak_alpha(progress));
        }
    }
    // LINE_STRIP helix, twist/rotation sense = the recorded helicity; warm
    // tint matches the flash language.
    OverlayCurve curve(int i) const {
        if (i < 0 || i >= count) {
            return {};
        }
        const std::vector<float>& buf = xyz[static_cast<std::size_t>(i)];
        OverlayCurve oc;
        oc.xyz = buf.data();
        oc.count = static_cast<int>(buf.size() / 3);
        oc.r = 1.0f;
        oc.g = 0.95f;
        oc.b = 0.75f;
        oc.a = alpha[static_cast<std::size_t>(i)];
        return oc;
    }
};

// One device state buffer, re-synthesized per member (AtomModel::synth_over)
// and released with the scope.
class ScratchState {
public:
    explicit ScratchState(ses_vk::Engine& engine)
        : engine_(&engine), buf_(engine.create_scratch_state()) {}
    ScratchState(const ScratchState&) = delete;
    ScratchState& operator=(const ScratchState&) = delete;
    ~ScratchState() { engine_->release_state(buf_); }
    int get() const { return buf_; }

private:
    ses_vk::Engine* engine_;
    int buf_;  // -1 = no memory: every synth_over into it fails
};

// The engine's psi under ses::photon_loss_interval.
class LossyPsi {
public:
    LossyPsi(ses_vk::Engine& engine, double omega)
        : engine_(&engine), omega_(omega) {}

    std::optional<double> quanta() { return engine_->mean_quanta(omega_); }
    bool hold() {
        held_.emplace(*engine_);
        if (!capture(*held_)) {
            held_.reset();
        }
        return held_.has_value();
    }
    bool damp(double theta) { return engine_->damp_quanta(omega_, theta); }
    bool keep() {
        if (!kept_) {
            kept_.emplace(*engine_);
        }
        return capture(*kept_);
    }
    std::optional<double> lower(const ses::DipoleMatrixElement& c) {
        if (!engine_->lower_quantum_from(kept_->get(), omega_, c)) {
            return std::nullopt;
        }
        const ses_vk::Engine::NormPeak np = engine_->norm_and_peak();
        return np.ok ? std::optional<double>{np.sum} : std::nullopt;
    }

    // After a refusal: psi as hold() found it, normalized; nothing changed
    // before one.
    void put_back() {
        if (held_) {
            (void)engine_->copy_into_psi(held_->get());
        }
    }

private:
    // into <- psi, normalized.
    bool capture(const ScratchState& into) {
        return into.get() >= 0 && engine_->capture_psi_to_state(into.get()) >= 0;
    }

    ses_vk::Engine* engine_;
    double omega_;
    std::optional<ScratchState> held_;
    std::optional<ScratchState> kept_;
};

class BaseDirector : public ScenarioDirector {
public:
    // Stages nothing: only the CPU path reads the staged volume or mesh
    // (stage_active_view).
    explicit BaseDirector(ses::WavepacketSimulation sim)
        : sim_(std::move(sim)), peak_(cpu_peak()) {}

    const ses::Grid3D& grid() const override { return sim_.grid(); }

    // Engine / mean-force setup failure demotes to CPU; absorber failure only
    // drops the mask.
    void init_compute(ses_vk::DeviceContext& ctx, bool device_ok) override {
        compute_attempted_ = true;
        gpu_ok_ = device_ok &&
                  engine_.initialize(ctx, sim_.grid(),
                                     ses_vk::engine_blobs(sim_.grid().x.n),
                                     sim_.potential(), sim_.dt(),
                                     sim_.psi().data());
        if (!gpu_ok_) {
            engine_.destroy();  // what a half-way initialize created
            stage_active_view();
            return;
        }
        if (!engine_.enable_mean_force()) {
            std::fprintf(stderr, "engine: mean-force setup failed -- "
                                 "falling back to CPU stepping\n");
            engine_.destroy();
            gpu_ok_ = false;
            stage_active_view();
            return;
        }
        if (absorber_width() > 0.0) {
            absorber_on_ = engine_.set_absorber(absorber_mask());
            if (!absorber_on_) {
                std::fprintf(stderr, "%s: absorber upload failed -- the box "
                                     "stays periodic\n",
                             scene_name());
            }
        }
        engine_.set_flow_speed_limit(flow_speed_limit());
        on_gpu_ready();
        adopt_gpu_path();
    }

    void release_gpu() override {
        engine_.destroy();
        gpu_ok_ = false;
    }

    bool use_gpu_path() const { return gpu_ok_; }

    void run_frame() override {
        photon_streaks_.advance_and_build(display_ticks_);
        if (!use_gpu_path()) {
            return;
        }
        // Reclaim last frame's async batch FIRST (display flip + cb reuse).
        engine_.wait_async();
        if (!bridge_cpu_state()) {
            return;  // the upload failed: the scene is on the CPU now
        }
        service_requests();
        run_pending_batches();
        extract_surface_if_dirty();
    }

    void set_display_ticks(int ticks) override { display_ticks_ = ticks; }

    void tick() override {
        if (use_gpu_path()) {
            // ONE tick's supply per frame (catch-up drops); time_scale_ paces
            // real time only.
            const int per_tick = stepping_ == BaseStepping::RealTime
                                     ? kBaseStepsPerTick * time_scale_
                                     : kBaseRelaxStepsPerFrame;
            pending_gpu_steps_ =
                pending_after_tick(pending_gpu_steps_, per_tick);
            if (++ticks_ % kBaseTitleTickStride == 0) {
                gpu_title_due_ = true;
            }
            return;
        }
        ensure_cpu_current();
        // CPU fallback: not time-scaled (sync steps would stall the UI).
        if (stepping_ == BaseStepping::RealTime) {
            advance_cpu(kBaseStepsPerTick);
        } else {
            relax_cpu(kBaseRelaxStepsPerTick);
        }
        stage_active_view();
        if (++ticks_ % kBaseTitleTickStride == 0) {
            norm_display_ = ses::norm_sq(sim_.psi());
            if (stepping_ != BaseStepping::RealTime) {
                const double e = cpu_relax_energy();
                relax_energy_display_ = e;
                if (plateau_reached(e)) {
                    leave_relax();
                }
            }
            title_dirty_ = true;
        }
    }

    int steps_per_tick_x1() const override { return kBaseStepsPerTick; }

    double sim_time() const override { return sim_.time() + gpu_time_; }
    double sim_dt() const override { return sim_.dt(); }

    // ---- generic controls ----

    void reset_simulation() override {
        sim_ = remake_simulation();
        leave_relax();
        engine_.release_relax_tables();
        forget_photons();
        last_measure_.clear();
        cpu_is_truth_ = true;
        gpu_time_ = 0.0;
        pending_gpu_steps_ = 0;
        probe_phase_ = 0;
        norm_display_ = ses::norm_sq(sim_.psi());
        new_state();
        after_reset();
        stage_active_view();
    }

    void measure_now() override {
        if (!ensure_cpu_current()) {
            return;  // a stale CPU psi must not be collapsed and re-uploaded
        }
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        sim_.measure(uniform(rng_), kBaseMeasureSigma);
        norm_display_ = ses::norm_sq(sim_.psi());
        leave_relax();
        release_idle_relax_tables();
        new_state();
        stage_active_view();
    }

    void toggle_view_mode() override {
        if (mode_ == BaseViewMode::Surface) {
            force_cloud_view();
        } else if (surface_available()) {
            mode_ = BaseViewMode::Surface;
        } else {
            return;
        }
        stage_active_view();
    }

    void set_relaxing() {
        if (!relax_allowed()) {
            return;
        }
        if (use_gpu_path() && !ensure_relax_tables()) {
            return;
        }
        stepping_ = BaseStepping::Relaxing;
        relax_plateau_ = 0;
        relax_prev_energy_ = 0.0;
        if (!use_gpu_path()) {
            ensure_cpu_current();
            relax_energy_display_ = cpu_relax_energy();
        }
    }

    bool handle_key(char key) override {
        if (key == '2') {
            set_relaxing();
            return true;
        }
        return false;
    }

    bool solving() const override { return false; }
    bool scene_ready() const override { return compute_attempted_; }

    // ---- display accessors ----

    bool cloud() const override { return mode_ == BaseViewMode::Cloud; }
    // gpu_ok_ like the volume views below: once the scene is on the CPU the
    // GPU mesh is the last one extracted there, and the shell prefers it to
    // the CPU mesh as long as this hands it out.
    VkBuffer surface_vbuf() const override {
        return (gpu_ok_ && mode_ == BaseViewMode::Surface &&
                engine_.mc_ready())
                   ? engine_.mc_vertex_buffer()
                   : VK_NULL_HANDLE;
    }
    VkBuffer surface_indirect() const override {
        return (gpu_ok_ && mode_ == BaseViewMode::Surface &&
                engine_.mc_ready())
                   ? engine_.mc_indirect_buffer()
                   : VK_NULL_HANDLE;
    }
    double peak() const override { return peak_; }
    bool compute_attempted() const override { return compute_attempted_; }
    bool gpu_ok() const override { return gpu_ok_; }
    VkImageView psi_volume_view() override {
        return gpu_ok_ ? engine_.volume_view() : VK_NULL_HANDLE;
    }
    VkImageView flow_velocity_view() override {
        return gpu_ok_ ? engine_.flow_velocity_view() : VK_NULL_HANDLE;
    }
    // Photon flash: a brief warm background right after a quantum jump
    // (flash_ticks_ stays 0 in scenes without jumps).
    float next_flash_intensity() override {
        if (flash_ticks_ <= 0) {
            return 0.0f;
        }
        const float w = static_cast<float>(
            ses::flash_intensity(flash_ticks_, kBaseFlashTicks));
        flash_ticks_ -= display_ticks_;
        return w;
    }
    long long photon_count() const override { return photon_count_; }
    ProjectionAudit projection_audit() const override {
        std::mt19937 next = rng_;  // a copy: rng_ does not move
        return {.measures_cancelled = measures_cancelled_,
                .trials_skipped = trials_skipped_,
                .tried_time = decay_tried_dt_,
                .pending_time = decay_accum_dt_,
                .held_time = decay_held_dt_,
                .dropped_time = decay_dropped_dt_,
                .rng_next = next(),
                .flushes = collapse_flushes_};
    }

    // Photon streak overlays (count 0 until a scene spawns one).
    int overlay_curve_count() const override { return photon_streaks_.count; }
    OverlayCurve overlay_curve(int i) const override {
        return photon_streaks_.curve(i);
    }
    bool take_volume_written() override { return take(volume_written_); }
    bool take_volume_dirty() override { return take(volume_dirty_); }
    bool take_mesh_dirty() override { return take(mesh_dirty_); }
    bool take_title_dirty() override { return take(title_dirty_); }
    void mark_display_dirty() override {
        mesh_dirty_ = true;
        volume_dirty_ = true;
    }
    const std::vector<float>& psi_staging() const override { return psi_staging_; }
    const ses::Mesh& mesh() const override { return mesh_; }
    const std::vector<ses::Rgb>& colors() const override { return colors_; }

    std::string title_text() override {
        const double t_au = sim_.time() + gpu_time_;
        std::string s = scene_name() + std::string("   t = ") +
                        strf("{:.2f} au ({:.3f} fs)", t_au, t_au * kAuToFs) + "   ";
        if (stepping_ != BaseStepping::RealTime) {
            // The last title tick's reading: a 256^3 CPU <H> per title would
            // stall the frame. "~" = the GPU estimate.
            s += std::isfinite(relax_energy_display_)
                     ? strf("E {} {:.3f} eV   ", use_gpu_path() ? '~' : '=',
                            relax_energy_display_ * kHaToEv)
                     : std::string("E ~ n/a   ");  // none read yet
        }
        if (use_gpu_path() && absorber_width() > 0.0 && !absorber_on_) {
            s += "NO ABSORBER (periodic box)   ";
        }
        if (stepping_ == BaseStepping::RealTime && use_gpu_path()) {
            s += emitted_power_label() + "   ";
        }
        s += strf("norm = {:.6f}   [{}, {}, {} {}^3]  1=real {}R=reset tab=view "
                  "[ ]=density M=pos",
                  norm_display_,
                  mode_ == BaseViewMode::Cloud ? "cloud" : "surface",
                  stepping_ == BaseStepping::RealTime ? "real-time"
                                                      : relax_label(),
                  use_gpu_path() ? "gpu" : "cpu", grid().x.n,
                  relax_allowed() ? "2=relax " : "");
        s += title_suffix();
        return s;
    }

protected:
    void do_set_real_time() override {
        leave_relax();  // manual relax exit
        release_idle_relax_tables();
    }

    // ---- scenario hooks ----
    virtual ses::WavepacketSimulation remake_simulation() const = 0;
    virtual const char* scene_name() const = 0;
    virtual std::string title_suffix() { return std::string(); }
    virtual double absorber_width() const { return 0.0; }
    // CAP rate at the wall (Ha); 0 = the sin^2 ramp, per step whatever dt.
    virtual double absorber_peak() const { return 0.0; }
    virtual void on_gpu_ready() {}
    virtual void after_reset() {}
    virtual void on_leave_relax() {}
    // new_state(): the scene's own records of the replaced psi restart.
    virtual void on_new_state() {}
    // leave_gpu_path(): disarm what only runs on the device; while
    // device_alive, release the scene's resident states (gpu_ok_ is already
    // false: a helper gated on it releases nothing).
    virtual void after_leaving_gpu(bool /*device_alive*/) {}
    virtual void service_requests() {}   // run_frame, before stepping
    virtual void before_step_batch(int) {}  // run_frame, before a real-time batch
    virtual void after_step_batch() {}   // run_frame, after a real-time batch
    virtual bool relax_allowed() const { return true; }
    // |q| in the dipole acceleration q a (m = 1) of the emitted power.
    virtual double projectile_charge() const { return 1.0; }
    // The nuclei that make up V; none: V is something else.
    virtual std::vector<ses::Nucleus> nuclei() const { return {}; }
    // <grad V> = -r_ddot (au) of the shown psi; nullopt: not read.
    virtual std::optional<ses::Vec3d> mean_force() {
        return engine_.mean_force(nuclei());
    }
    // Top speed (au) of the flow streaks.
    virtual double flow_speed_limit() const { return ses_vk::kFlowSpeedLimit; }

    static bool take(bool& flag) { return std::exchange(flag, false); }

    std::vector<double> absorber_mask() const {
        const ses::Grid3D& g = sim_.grid();
        return absorber_peak() > 0.0
                   ? ses::box_cap_mask(g, absorber_width(), absorber_peak(),
                                       sim_.dt())
                   : ses::absorbing_mask(g, absorber_width());
    }

    // CPU fallback steps: the GPU path's absorber (after every step) and relax
    // hooks.
    void advance_cpu(int nsteps) {
        if (!(absorber_width() > 0.0)) {
            sim_.advance(nsteps);
            return;
        }
        if (cpu_mask_.empty()) {
            cpu_mask_ = absorber_mask();
        }
        for (int s = 0; s < nsteps; ++s) {
            sim_.advance(1);
            ses::Field3D psi = sim_.psi();
            for (std::size_t i = 0; i < cpu_mask_.size(); ++i) {
                psi.data()[i] *= cpu_mask_[i];
            }
            sim_.set_psi(psi);
        }
    }
    void relax_cpu(int nsteps) {
        const std::vector<double>& v = relax_potential();
        const double dtau = relax_dtau();
        if (&v == &sim_.potential()) {
            sim_.relax(nsteps, dtau);
            return;
        }
        if (!cpu_dressed_itp_) {
            cpu_dressed_itp_.emplace(sim_.grid(), v, dtau);
        }
        ses::Field3D psi = sim_.psi();
        cpu_dressed_itp_->relax(psi, nsteps);
        sim_.set_psi(psi);
    }
    double cpu_relax_energy() const {
        return ses::mean_energy(sim_.psi(), relax_potential());
    }

    // CPU truth -> device, bridged at once (an empty step queue would keep a
    // stale cloud). False = upload failed, GPU path left: the device still
    // holds the OLD state, never to be stepped or shown as the new one.
    [[nodiscard]] bool bridge_cpu_state() {
        if (!cpu_is_truth_) {
            return true;
        }
        const double pk = cpu_peak();
        if (pk > 0.0) {
            peak_ = pk;
        }
        if (!engine_.upload_state(sim_.psi().data())) {
            std::fprintf(stderr, "%s: state upload failed -- falling back to "
                                 "CPU stepping\n",
                         scene_name());
            leave_gpu_path();
            return false;
        }
        if (display_due()) {
            write_display_texture();
            if (!gpu_ok_) {
                return false;
            }
        }
        cpu_is_truth_ = false;
        volume_dirty_ = false;  // texture comes from the bridge now
        if (stepping_ == BaseStepping::RealTime) {
            read_radiated_power();
            title_dirty_ = true;
        }
        return true;
    }

    // Keys arrive before init_compute: a view or a relax they latched on the
    // CPU path gets its GPU resources here, or falls back (Cloud, real time).
    void adopt_gpu_path() {
        if (!gpu_ok_) {
            return;  // on_gpu_ready() may have left it
        }
        if (mode_ == BaseViewMode::Surface) {
            if (surface_available()) {
                mc_dirty_ = true;
            } else {
                mode_ = BaseViewMode::Cloud;
            }
        }
        if (stepping_ != BaseStepping::RealTime && !ensure_relax_tables()) {
            leave_relax();
        }
    }

    // Leave the GPU path for good (a refused upload or allocation); the CPU psi
    // is the truth from here. GPU-only VRAM goes back BEFORE the restage
    // allocates, except on a device lost in this very frame (each release would
    // wait on it; the shell stops the scene next). The engine core stays: the
    // renderer still has its volume views bound.
    void leave_gpu_path() {
        if (!gpu_ok_) {
            return;  // already on the CPU (and the engine may never have been up)
        }
        const bool device_alive = !engine_.device_lost();
        gpu_ok_ = false;
        cpu_is_truth_ = true;
        pending_gpu_steps_ = 0;
        decay_on_ = false;  // the jump trials run on the GPU path only
        after_leaving_gpu(device_alive);
        if (device_alive) {
            engine_.release_mc();
            engine_.release_relax_tables();
        }
        stage_active_view();
        title_dirty_ = true;
    }

    // Run this frame's queued steps (real-time or relax batch) + the title
    // epilogue.
    void run_pending_batches() {
        if (pending_gpu_steps_ <= 0) {
            return;
        }
        if (stepping_ == BaseStepping::RealTime) {
            run_real_time_batch();
            if (mode_ == BaseViewMode::Cloud) {
                volume_written_ = true;
            } else {
                mc_dirty_ = true;  // psi advanced: re-extract
            }
        } else {
            run_relax_batch();
            if (relax_display_due()) {
                write_display_texture();
            }
        }
        pending_gpu_steps_ = 0;
        if (gpu_ok_) {  // off the GPU path the staged picture is still owed
            volume_dirty_ = false;
        }
        if (gpu_title_due_) {
            gpu_title_due_ = false;
            title_dirty_ = true;
        }
    }

    // kBaseIsoFraction * the CURRENT peak, as marching_cubes_at_fraction
    // (CPU/GPU iso parity).
    void extract_surface_if_dirty() {
        if (mode_ == BaseViewMode::Surface && engine_.mc_ready() &&
            mc_dirty_) {
            if (!refresh_peak() ||
                engine_.mc_extract(kBaseIsoFraction * peak_) < 0) {
                return;  // still dirty: the next frame retries
            }
            mc_dirty_ = false;
            volume_written_ = true;  // display changed: accumulation resets
        }
    }

    void read_radiated_power() {
        const std::optional<ses::Vec3d> a = mean_force();
        radiated_power_ = a ? ses::larmor_power(projectile_charge() * *a)
                            : std::numeric_limits<double>::quiet_NaN();
    }
    std::string emitted_power_label() const {
        return std::isnan(radiated_power_)
                   ? std::string("emit P n/a")
                   : strf("emit P = {:.2e} au", radiated_power_);
    }

    virtual void run_real_time_batch() {
        if (gpu_title_due_) {
            const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
            norm_display_ = np.sum;
            if (np.peak > 0.0) {
                peak_ = np.peak;
            }
            // fp32 drift renormalization (split-operator is unitary exactly).
            if (np.sum > 0.0 && std::abs(np.sum - 1.0) > kNormDriftMax &&
                !absorber_on_) {
                // Refused: the next title tick finds the drift again.
                (void)engine_.scale(
                    static_cast<float>(1.0 / std::sqrt(np.sum)));
            }
            read_radiated_power();
        }
        // ASYNC: overlaps this frame's render; next run_frame waits and flips.
        // Hooks read psi through engine entry points only (they wait_async());
        // queue order is NOT a dependency.
        before_step_batch(pending_gpu_steps_);
        if (!engine_.step_async(pending_gpu_steps_,
                                {.absorb = absorber_on_,
                                 .bridge = mode_ == BaseViewMode::Cloud})) {
            return;  // psi stood still: so does its clock
        }
        gpu_time_ += pending_gpu_steps_ * sim_.dt();
        after_step_batch();
    }

    virtual void run_relax_batch() {
        const ses_vk::Engine::RelaxStats stats =
            engine_.relax_step(pending_gpu_steps_);
        relax_energy_display_ = stats.energy;
        if (stats.peak > 0.0) {
            peak_ = stats.peak;
        }
        norm_display_ = 1.0;  // pinned by per-step renormalization
        if (relax_plateau_poll(stats.energy)) {
            leave_relax();
            release_idle_relax_tables();
        }
    }

    // plateau_reached() at title cadence, kBaseRelaxPollBatches apart. Call
    // once per batch (pending_gpu_steps_ = its steps); the caller ends the relax.
    bool relax_plateau_poll(double energy) {
        relax_steps_since_poll_ += pending_gpu_steps_;
        if (!gpu_title_due_ || relax_steps_since_poll_ <
                                   kBaseRelaxPollBatches *
                                       kBaseRelaxStepsPerFrame) {
            return false;
        }
        relax_steps_since_poll_ = 0;
        return plateau_reached(energy);
    }

    // One poll: true (and the count restarts) on the kBaseRelaxPlateauPolls-th
    // energy step in a row under eps.
    bool plateau_reached(double energy) {
        if (std::abs(energy - relax_prev_energy_) < kBaseRelaxPlateauEps) {
            ++relax_plateau_;
        } else {
            relax_plateau_ = 0;
        }
        relax_prev_energy_ = energy;
        if (relax_plateau_ < kBaseRelaxPlateauPolls) {
            return false;
        }
        relax_plateau_ = 0;
        return true;
    }

    // Subtract every tracked amplitude out of psi (continuum / untracked
    // verdict): a bound population must not survive it. No-op under the fp32
    // noise floor (renormalizing that residual would fabricate a cloud).
    // False = a step failed: psi is left as it was.
    bool project_manifold_out(AtomModel& atom) {
        assert(engine_.projection_valid());  // and of the CURRENT psi
        std::vector<std::complex<double>> amp(
            static_cast<std::size_t>(atom.n_states()));
        double bound = 0.0;
        for (int s = 0; s < atom.n_states(); ++s) {
            amp[static_cast<std::size_t>(s)] =
                atom.project_state_amplitude(engine_, s);
            bound += std::norm(amp[static_cast<std::size_t>(s)]);
        }
        const ses_vk::Engine::NormPeak whole = engine_.norm_and_peak();
        if (!whole.ok) {
            return false;
        }
        if (whole.sum - bound <= kPopNoiseFloor) {
            return true;
        }
        const ScratchState buf(engine_);
        const auto add_member = [&](int s, double sign) {
            const std::complex<double> c =
                sign * amp[static_cast<std::size_t>(s)];
            if (std::norm(c) < 1e-9) {
                return true;
            }
            return atom.synth_over(engine_, buf.get(), s) &&
                   engine_.add_state_into_psi(buf.get(), c.real(), c.imag());
        };
        int removed = 0;
        while (removed < atom.n_states() && add_member(removed, -1.0)) {
            ++removed;
        }
        const ses_vk::Engine::NormPeak np = removed == atom.n_states()
                                                ? engine_.norm_and_peak()
                                                : ses_vk::Engine::NormPeak{};
        if (!np.ok ||
            (np.sum > 1e-12 && !engine_.scale(static_cast<float>(
                                   1.0 / std::sqrt(np.sum))))) {
            while (--removed >= 0) {
                (void)add_member(removed, 1.0);
            }
            return false;
        }
        cpu_is_truth_ = false;
        write_display_texture();
        return true;
    }

    // The first state with the energy of s: what names its shell.
    static int shell_of(const AtomModel& atom, int s) {
        int first = 0;
        while (std::abs(atom.state_energy(first) - atom.state_energy(s)) >
               ses::kFreqGroupTol) {
            ++first;
        }
        return first;
    }

    // Born-sample an energy and keep psi's part in that shell, its
    // superposition with it; returns shell_of() the outcome, -1 = outside the
    // tracked manifold (projected OUT), nullopt = the projection, the collapse
    // or that removal failed: no draw, psi untouched. An outcome is a new
    // state, evolved in real time; the caller labels it (and flushes n >= 0),
    // or calls cancel_measurement() on nullopt.
    std::optional<int> measure_energy_collapse(AtomModel& atom) {
        if (!engine_.project_psi()) {
            return std::nullopt;
        }
        std::vector<std::complex<double>> amp(
            static_cast<std::size_t>(atom.n_states()));
        std::vector<double> pop(amp.size());  // per shell_of()
        double pop_sum = 0.0;
        for (int s = 0; s < atom.n_states(); ++s) {
            const std::complex<double> c =
                atom.project_state_amplitude(engine_, s);
            amp[static_cast<std::size_t>(s)] = c;
            pop[static_cast<std::size_t>(shell_of(atom, s))] += std::norm(c);
            pop_sum += std::norm(c);
        }
        // A fully bound state has no continuum outcome.
        if (pop_sum > 0.0 && 1.0 - pop_sum <= kPopNoiseFloor) {
            const double inv = 1.0 / pop_sum;
            for (double& p : pop) {
                p *= inv;
            }
        }
        const std::mt19937 undrawn = rng_;
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const int n = ses::sample_energy_eigenstate(pop, uniform(rng_));
        std::vector<int> states;
        std::vector<std::complex<double>> cs;
        for (int s = 0; s < atom.n_states(); ++s) {
            if (shell_of(atom, s) == n) {
                states.push_back(s);
                cs.push_back(amp[static_cast<std::size_t>(s)]);
            }
        }
        if (!(n >= 0 ? superpose_into_psi(atom, states, cs)
                     : project_manifold_out(atom))) {
            rng_ = undrawn;
            return std::nullopt;
        }
        leave_relax();
        release_idle_relax_tables();
        new_state();
        return n;
    }

    // A measurement whose projection failed is not made: no outcome, no
    // draw, psi and the controls untouched; its label says so (the service
    // that ran it marks the title).
    void cancel_measurement() {
        ++measures_cancelled_;
        last_measure_ = "cancelled (projection failed)";
        std::fprintf(stderr, "%s: state projection failed -- measurement "
                             "cancelled\n",
                     scene_name());
    }

    // Failed projection or jump: no trial, the interval is held for the next.
    // Bias of that one long draw (span T): O((gamma T)^2) high under no-jump
    // damping on mixed rates; either way where populations move by themselves.
    // A new state or a re-arm drops the hold.
    void skip_decay_trial() {
        ++trials_skipped_;
        decay_held_dt_ = decay_accum_dt_;
        std::fprintf(stderr, "%s: state projection or jump failed -- decay "
                             "trial skipped, %.3f au pending\n",
                     scene_name(), decay_accum_dt_);
    }

    // A new psi (prepared, measured, reset, relaxed, jumped): the held
    // interval was the replaced psi's, so no trial consumes it; the scene's
    // own records restart (on_new_state).
    void new_state() {
        decay_accum_dt_ -= decay_held_dt_;
        decay_dropped_dt_ += decay_held_dt_;
        decay_held_dt_ = 0.0;
        on_new_state();
    }

    // They tell of the state that emitted them.
    void forget_photons() {
        photon_count_ = 0;
        last_jump_.clear();
        photon_streaks_.clear();
        flash_ticks_ = 0;
    }

    // Imaginary time ends: the relaxed psi is a new state. No-op in real time.
    void leave_relax() {
        if (stepping_ != BaseStepping::RealTime) {
            new_state();
            stepping_ = BaseStepping::RealTime;
            cpu_dressed_itp_.reset();
            on_leave_relax();
        }
    }

    // Decay (re)armed: nothing accrued before counts.
    void restart_decay_clock() {
        decay_dropped_dt_ += decay_accum_dt_;
        decay_accum_dt_ = 0.0;
        decay_held_dt_ = 0.0;
    }

    // ---- collective decay (hydrogen; the trap: run_photon_loss_trial) ----

    // Scene hooks around run_collective_decay_trial / flush_collapse_error.
    virtual void on_decay_jump(const ses::IntervalJump&) {}  // label/tally/log
    virtual bool collapse_flush_allowed() const { return true; }
    virtual int ground_flush_index() const { return 0; }
    virtual void after_collapse_flush(int /*target*/, double /*energy*/) {}

    // Post-collapse eigenstate-error flush (fixed budget): collapse targets
    // are SAMPLED radial eigenstates, not grid eigenstates, so a short ITP
    // burst flushes high-frequency junk before real time resumes. Tables stay
    // resident while decay is armed (rebuilding per photon costs more than
    // the burst); a one-off flush drops them again.
    void flush_collapse_error(int target) {
        if (!collapse_flush_allowed() || !ensure_relax_tables()) {
            return;
        }
        ++collapse_flushes_;
        const ses_vk::Engine::RelaxStats stats = engine_.relax_step(
            target == ground_flush_index() ? ses::kFlushStepsGround
                                           : ses::kFlushSteps);
        release_idle_relax_tables();
        after_collapse_flush(target, stats.energy);
    }

    // e^{-H tau} leaves ONE energy shell alone; across shells it moves
    // population down with no photon.
    static bool on_one_shell(const AtomModel& atom, std::span<const int> states,
                             std::span<const std::complex<double>> c) {
        double top = 0.0;
        double e_top = 0.0;
        for (std::size_t i = 0; i < states.size(); ++i) {
            if (std::norm(c[i]) > top) {
                top = std::norm(c[i]);
                e_top = atom.state_energy(states[i]);
            }
        }
        double off = 0.0;
        for (std::size_t i = 0; i < states.size(); ++i) {
            if (std::abs(atom.state_energy(states[i]) - e_top) >
                ses::kFreqGroupTol) {
                off += std::norm(c[i]);
            }
        }
        return off <= kPopNoiseFloor;
    }

    struct DecayTrialResult {
        bool jumped = false;
        double trial_dt = 0.0;  // the interval the trial consumed
    };

    // One frequency-resolved collective trial on the accumulated interval:
    // project tracked amplitudes -> ses::group_by_gap ->
    // ses::collective_decay_interval -> rebuild psi (refused: draws taken back,
    // the trial skipped) -> flush (one shell only) -> flash -> one streak +
    // on_decay_jump per arrival. After a failed project_psi(): skip_decay_trial
    // instead. The untracked rest does not radiate.
    // first_state: projection loop start (hydrogen skips the stable ground).
    // pop_out (n_states doubles, optional): |amp|^2 tap for the MCWF no-jump
    // branch. RNG CONTRACT: every draw goes through ONE uniform dist fed to
    // the sampler lambda -- same seed, same jump sequence.
    DecayTrialResult run_collective_decay_trial(AtomModel& atom,
                                                int first_state,
                                                double* pop_out = nullptr) {
        assert(engine_.projection_valid());  // and of the CURRENT psi
        const int n = atom.n_states();
        std::vector<std::complex<double>> amps(static_cast<std::size_t>(n));
        for (int s = first_state; s < n; ++s) {
            amps[static_cast<std::size_t>(s)] =
                atom.project_state_amplitude(engine_, s);
            if (pop_out != nullptr) {
                pop_out[static_cast<std::size_t>(s)] =
                    std::norm(amps[static_cast<std::size_t>(s)]);
            }
        }
        const std::vector<ses::FreqGroup> groups =
            ses::group_by_gap(atom.grouped_channels(), ses::kFreqGroupTol);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const std::mt19937 undrawn = rng_;
        const double trial_dt = decay_accum_dt_;
        const ses::IntervalResult res = ses::collective_decay_interval(
            groups, std::move(amps), trial_dt, [&] { return uniform(rng_); });
        std::vector<int> states;
        std::vector<std::complex<double>> cs;
        for (int s = 0; s < n; ++s) {
            if (std::norm(res.c[static_cast<std::size_t>(s)]) >
                kAmpNormFloor) {
                states.push_back(s);
                cs.push_back(res.c[static_cast<std::size_t>(s)]);
            }
        }
        const bool jumped = !res.jumps.empty();
        if (jumped && !superpose_into_psi(atom, states, cs)) {
            rng_ = undrawn;
            skip_decay_trial();
            return {};
        }
        decay_accum_dt_ = 0.0;
        decay_held_dt_ = 0.0;
        decay_tried_dt_ += trial_dt;
        if (!jumped) {
            return {.jumped = false, .trial_dt = trial_dt};
        }
        const int dom = res.jumps.back().dominant_to;
        new_state();
        if (on_one_shell(atom, states, cs)) {
            flush_collapse_error(dom >= 0 ? dom : ground_flush_index());
        }
        refresh_peak();
        write_display_texture();
        flash_ticks_ = kBaseFlashTicks;
        for (const ses::IntervalJump& j : res.jumps) {
            ++photon_count_;
            photon_streaks_.spawn(j.rec, j.gap_e);
            on_decay_jump(j);
        }
        title_dirty_ = true;
        return {.jumped = true, .trial_dt = trial_dt};
    }

    // ---- photon loss of the isotropic trap ----

    // One trial on the accumulated interval: ses::photon_loss_interval on psi
    // itself, at the rate gamma per quantum of w = omega. Photons: a new state,
    // flash and one streak each; no flush (nor its tables), the operators act on
    // the grid state. False = a step was refused: psi and the draws put back, the
    // trial skipped.
    bool run_photon_loss_trial(double omega, double gamma) {
        engine_.release_relax_tables();
        LossyPsi psi(engine_, omega);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const std::mt19937 undrawn = rng_;
        const double trial_dt = decay_accum_dt_;
        const std::optional<std::vector<ses::PhotonRecord>> photons =
            ses::photon_loss_interval(psi, gamma, trial_dt,
                                      [&] { return uniform(rng_); });
        // Without photons a refused norm is the next title tick's to pin.
        if (!photons || (!renormalize_psi() && !photons->empty())) {
            psi.put_back();
            rng_ = undrawn;
            skip_decay_trial();
            return false;
        }
        cpu_is_truth_ = false;
        decay_accum_dt_ = 0.0;
        decay_held_dt_ = 0.0;
        decay_tried_dt_ += trial_dt;
        if (photons->empty()) {
            return true;
        }
        new_state();
        write_display_texture();
        flash_ticks_ = kBaseFlashTicks;
        for (const ses::PhotonRecord& photon : *photons) {
            ++photon_count_;
            photon_streaks_.spawn(photon, omega);
        }
        std::fprintf(stderr, "%s: photon #%lld\n", scene_name(), photon_count_);
        title_dirty_ = true;
        return true;
    }

    // THE synth-accumulate idiom (seeds, partial-measure rebuild, jumps):
    // psi <- sum_i c_i |states_i>, renormalized; refreshes peak_ and
    // norm_display_, invalidates cpu_is_truth_. The first significant member
    // anchors with its phase rotated out (global phase unphysical; the
    // real-only engine scale stays exact). All or nothing: false = a step
    // failed or no member is significant, psi is the one from before.
    [[nodiscard]] bool superpose_into_psi(
        AtomModel& atom, std::span<const int> states,
        std::span<const std::complex<double>> c) {
        const ses_vk::Engine::NormPeak old = engine_.norm_and_peak();
        const ScratchState backup(engine_);  // psi, normalized
        const ScratchState buf(engine_);
        if (!old.ok || backup.get() < 0 ||
            engine_.capture_psi_to_state(backup.get()) < 0) {
            return false;
        }
        bool anchored = false;
        std::complex<double> phase{1.0, 0.0};
        const auto add_member = [&](int s, std::complex<double> a) {
            if (!atom.synth_over(engine_, buf.get(), s)) {
                return false;
            }
            if (anchored) {
                const std::complex<double> z = a * phase;
                return engine_.add_state_into_psi(buf.get(), z.real(),
                                                  z.imag());
            }
            anchored = true;
            phase = std::conj(a) / std::abs(a);
            return engine_.copy_into_psi(buf.get()) &&
                   engine_.scale(static_cast<float>(std::abs(a)));
        };
        bool built = true;
        for (std::size_t i = 0; i < states.size() && built; ++i) {
            built = std::norm(c[i]) < kAmpNormFloor ||
                    add_member(states[i], c[i]);
        }
        if (!anchored) {
            return false;
        }
        if (!built || !renormalize_psi()) {
            (void)(engine_.copy_into_psi(backup.get()) &&
                   engine_.scale(static_cast<float>(std::sqrt(old.sum))));
            return false;
        }
        norm_display_ = 1.0;
        cpu_is_truth_ = false;
        return true;
    }

    // psi <- |s>, all or nothing.
    [[nodiscard]] bool put_eigenstate(AtomModel& atom, int s) {
        const std::complex<double> one{1.0, 0.0};
        return superpose_into_psi(atom, std::span<const int>(&s, 1),
                                  std::span<const std::complex<double>>(&one, 1));
    }

    // psi <- psi / |psi|, peak_ with it. False = psi untouched.
    [[nodiscard]] bool renormalize_psi() {
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (!np.ok || !(np.sum > 0.0) ||
            !engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)))) {
            return false;
        }
        peak_ = np.peak / np.sum;
        return true;
    }

    // Relax/ITP tables ride THIS potential; static-field scenes override to
    // the field-dressed effective V (else imaginary time cools to the
    // field-free ground).
    virtual const std::vector<double>& relax_potential() const {
        return sim_.potential();
    }

    // Residency: a relax in progress or armed decay (a flush per photon) keeps
    // the tables; whatever invalidates them releases outright.
    void release_idle_relax_tables() {
        if (stepping_ == BaseStepping::RealTime && !decay_on_) {
            engine_.release_relax_tables();
        }
    }

    bool ensure_relax_tables() {
        if (engine_.relax_tables_ready()) {
            return true;
        }
        const double dtau = relax_dtau();
        const std::vector<double> half_w =
            ses::half_potential_relax_weight(relax_potential(), dtau);
        if (!engine_.set_relax_tables(half_w, dtau,
                                      sim_.grid().cell_volume())) {
            std::fprintf(stderr, "engine: relax table upload failed\n");
            return false;
        }
        return true;
    }

    // Deep wells override: V*dtau must stay moderate or the ITP fixed point is a
    // Trotter artifact, not the grid-H eigenstate.
    virtual double relax_dtau() const { return kBaseRelaxDtau; }

    // False = psi is a work vector this frame, not something to show. Cloud
    // only: a scene that returns false refuses Surface meanwhile (nothing is
    // extracted from a work vector).
    virtual bool relax_display_due() const { return true; }
    bool display_due() const {
        return stepping_ == BaseStepping::RealTime || relax_display_due();
    }
    virtual const char* relax_label() const { return "relaxing->ground"; }

    // false = the readback failed and sim_ still holds a STALE psi.
    bool ensure_cpu_current() {
        pending_gpu_steps_ = 0;  // uncredited steps must not fire later
        if (cpu_is_truth_ || !gpu_ok_) {
            return true;
        }
        if (!engine_.readback(readback_buf_)) {
            std::fprintf(stderr,
                         "engine: readback failed -- keeping the CPU state\n");
            return false;
        }
        sim_.set_psi(field_from_readback());
        cpu_is_truth_ = true;
        return true;
    }

    // f(psi) on the CPU truth; NaN when the readback failed, never a value
    // off the stale copy.
    template <typename F>
    double probe_psi(F f) {
        if (!ensure_cpu_current()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return f(sim_.psi());
    }

    // Push sim_'s potential to the engine (the mean force reads the same
    // buffer). On failure the GPU path is abandoned and the CPU becomes the
    // truth -- never a silently stale potential on the device.
    bool upload_potential_tables() {
        if (engine_.set_potential(sim_.potential())) {
            return true;
        }
        std::fprintf(stderr, "engine: potential upload failed -- falling "
                             "back to CPU stepping\n");
        ensure_cpu_current();
        leave_gpu_path();
        return false;
    }

    // Gated density probe over the full field (kBaseProbeStride title-tick
    // cadence + host-wait + readback-failure skip in ONE place). cell gets
    // (i, j, k, |psi|^2) per grid cell, x-fastest layout. False = skipped.
    template <typename CellFn>
    bool probe_readback(CellFn&& cell) {
        if (!gpu_title_due_ || ++probe_phase_ % kBaseProbeStride != 0) {
            return false;
        }
        if (!engine_.readback(readback_buf_)) {
            return false;  // GPU readback failed: skip (no stale/OOB read)
        }
        const float* ri = readback_buf_.data();
        ses::for_each_cell(sim_.grid(), [&](int i, int j, int k) {
            const double re = *ri++;
            const double im = *ri++;
            cell(i, j, k, re * re + im * im);
        });
        return true;
    }

    // peak_ <- the device psi's. False = not read, peak_ kept.
    bool refresh_peak() {
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (np.ok && np.peak > 0.0) {
            peak_ = np.peak;
        }
        return np.ok;
    }

    // readback_buf_ (interleaved fp32 re/im) -> Field3D on the sim grid.
    ses::Field3D field_from_readback() const {
        ses::Field3D f{sim_.grid()};
        ses::parallel_for(sim_.grid().size(), [&](int cell) {
            const std::size_t i = static_cast<std::size_t>(cell);
            f.data()[i] = std::complex<double>{readback_buf_[2 * i],
                                               readback_buf_[2 * i + 1]};
        });
        return f;
    }

    // Surface needs the GPU extraction buffers whenever psi lives on the GPU
    // (no CPU mesh is kept current there). False = they could not be had
    // (VRAM): the caller stays in Cloud instead of drawing an empty surface.
    bool surface_available() {
        if (!gpu_ok_ || engine_.mc_prepare(kMcMaxTris)) {
            return true;
        }
        std::fprintf(stderr, "surface view: GPU surface buffers unavailable "
                             "-- staying in the cloud view\n");
        return false;
    }

    // Tab back, and the GPU-only modes: call it BEFORE the mode's own
    // allocations (they get the surface buffers' VRAM). Refreshes the volume:
    // nothing writes it while the surface is up, and a paused scene would show
    // the cloud of the moment it was entered.
    void force_cloud_view() {
        if (mode_ != BaseViewMode::Cloud) {
            mode_ = BaseViewMode::Cloud;
            engine_.release_mc();
            if (gpu_ok_ && !cpu_is_truth_) {
                write_display_texture();
            }
        }
    }

    void stage_active_view() {
        if (mode_ == BaseViewMode::Cloud) {
            if (use_gpu_path()) {
                return;  // run_frame uploads and bridges
            }
            stage_volume();
            volume_dirty_ = true;
            // The picture changed: without this the CPU path never resets
            // the accumulation or rebuilds the occupancy/shadow volumes.
            volume_written_ = true;
        } else {
            if (gpu_ok_) {
                mc_dirty_ = true;
                return;
            }
            remesh();
            mesh_dirty_ = true;
            volume_written_ = true;  // display changed, as in the Cloud branch
        }
    }

    void remesh() {
        mesh_ = ses::marching_cubes_at_fraction(sim_.density(), sim_.grid(),
                                                kBaseIsoFraction);
        colors_ = ses::phase_colors(mesh_, sim_.psi());
    }

    double cpu_peak() const {
        double peak = 0.0;
        for (const std::complex<double>& z : sim_.psi().data()) {
            peak = std::max(peak, std::norm(z));
        }
        return peak;
    }

    void stage_volume() {
        const auto& field = sim_.psi().data();
        psi_staging_.resize(field.size() * 2);
        double peak = 0.0;
        for (std::size_t i = 0; i < field.size(); ++i) {
            psi_staging_[2 * i] = static_cast<float>(field[i].real());
            psi_staging_[2 * i + 1] = static_cast<float>(field[i].imag());
            peak = std::max(peak, std::norm(field[i]));
        }
        peak_ = peak;
    }

    // No display volume to be had (VRAM) ends the GPU path: every batch would
    // skip its bridge and the cloud stay empty.
    void write_display_texture() {
        if (!gpu_ok_) {
            return;
        }
        if (mode_ == BaseViewMode::Surface && engine_.mc_ready()) {
            mc_dirty_ = true;
            return;
        }
        if (engine_.write_psi_to_volume()) {
            volume_written_ = true;  // resets the temporal accumulation
        } else if (engine_.volume_view() == VK_NULL_HANDLE &&
                   !engine_.device_lost()) {
            std::fprintf(stderr, "%s: display volume unavailable -- falling "
                                 "back to CPU stepping\n",
                         scene_name());
            ensure_cpu_current();
            leave_gpu_path();
        }
    }

    ses::WavepacketSimulation sim_;
    ses_vk::Engine engine_;
    std::vector<double> cpu_mask_;  // CPU fallback absorber, built on use
    // CPU relax in a relax_potential() other than sim_'s; one relax long.
    std::optional<ses::ImaginaryTimePropagator3D> cpu_dressed_itp_;
    BaseViewMode mode_ = BaseViewMode::Cloud;
    BaseStepping stepping_ = BaseStepping::RealTime;
    bool compute_attempted_ = false;
    bool gpu_ok_ = false;
    bool cpu_is_truth_ = true;
    int pending_gpu_steps_ = 0;
    bool gpu_title_due_ = false;
    bool title_dirty_ = false;
    double gpu_time_ = 0.0;
    double norm_display_ = 1.0;
    double relax_energy_display_ = 0.0;
    double radiated_power_ = 0.0;  // au; NaN: not read
    double relax_prev_energy_ = 0.0;
    int relax_plateau_ = 0;
    int relax_steps_since_poll_ = 0;
    std::vector<float> readback_buf_;
    int probe_phase_ = 0;  // probe_readback cadence counter

    bool mc_dirty_ = false;  // Surface: re-extract mesh
    ses::Mesh mesh_;
    std::vector<ses::Rgb> colors_;
    std::vector<float> psi_staging_;
    double peak_ = 0.0;
    bool mesh_dirty_ = false;
    bool volume_dirty_ = false;
    bool volume_written_ = false;
    long long ticks_ = 0;

    bool absorber_on_ = false;
    // Fixed seed, like every other director: a headless arc replays the same
    // jump/measurement sequence run to run (the demo still looks random).
    std::mt19937 rng_{20260719u};
    PhotonStreakDisplay photon_streaks_;
    int display_ticks_ = 1;

    // Shared decay/flash/measure scene state (hydrogen + trap).
    bool decay_on_ = false;
    double decay_accum_dt_ = 0.0;  // pending: not yet tried or dropped
    double decay_held_dt_ = 0.0;   // part of pending a skipped trial left
    double decay_tried_dt_ = 0.0;  // sim time consumed by decay trials
    double decay_dropped_dt_ = 0.0;  // accrued, no trial will consume it
    long long measures_cancelled_ = 0;
    long long trials_skipped_ = 0;
    long long collapse_flushes_ = 0;  // flush_collapse_error runs past its gate
    int flash_ticks_ = 0;
    long long photon_count_ = 0;
    int excite_cycle_ = 0;  // excite-key cycle position
    std::string last_jump_;
    std::string last_measure_;
};

}  // namespace ses_shell
