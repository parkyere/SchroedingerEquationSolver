module;
#include <array>
#include <complex>
#include <cstddef>
#include <span>
#include <utility>
#include <algorithm>
#include <cmath>
#include <cstdint>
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
import ses.parallel;
import ses.photon_display;


// Shared machinery for potential-swap scenarios (trap, tunneling).
// HydrogenDirector reuses the members but overrides the whole frame flow.
// volk.h textually first: VK_* macros never cross module boundaries.


export namespace ses_shell {

enum class BaseViewMode { Cloud, Surface };
// RelaxingExcited: only HydrogenDirector (deflated relax) sets it.
enum class BaseStepping { RealTime, Relaxing, RelaxingExcited };

constexpr int kBaseStepsPerTick = 1;
constexpr int kBaseRelaxStepsPerTick = 1;
constexpr int kBaseRelaxStepsPerFrame = 16;
constexpr double kBaseRelaxDtau = 0.05;
constexpr double kBaseIsoFraction = 0.25;
constexpr double kBaseMeasureSigma = 1.25;  // Bohr
// Full-field readback ~10 ms: probe_readback fires every Nth title tick (~0.5 s).
constexpr int kBaseProbeStride = 3;
// ITP auto-complete plateau: energy step below eps for N title-cadence polls.
constexpr double kBaseRelaxPlateauEps = 5e-5;  // Ha
constexpr int kBaseRelaxPlateauPolls = 12;     // ~2 s of stable readout
// Least imaginary time between two GPU-path polls, in batches: eps is an energy
// step per tau, and a title tick spans fewer batches the slower the frames.
constexpr int kBaseRelaxPollBatches = 10;
// Collective-decay contract, ONE copy for hydrogen + trap (contract:
// tests/eigenstate_flush_test.cpp).
constexpr double kBaseGammaDisplay = 0.125;  // display decay rate
constexpr int kBaseFlushSteps = 6;
constexpr int kBaseFlushStepsGround = 24;  // the ground is the ITP fixed point
constexpr int kBaseFlashTicks = 25;  // photon-flash duration AND fade divisor
// Population a projection cannot tell from rounding (fp32).
constexpr double kPopNoiseFloor = 1e-4;
// Amplitude cutoff shared by superpose_into_psi's skip and callers' pre-filters.
constexpr double kAmpNormFloor = 1e-18;

// Shared photon-streak display: flight pool + per-slot overlay polylines.
// Directors spawn on a jump; run_frame advances and rebuilds (overlay
// pointers stay valid until the next run_frame).
struct PhotonStreakDisplay {
    ses::PhotonFlightPool pool;
    std::array<std::vector<float>, ses::kMaxPhotonFlights> xyz{};
    std::array<float, ses::kMaxPhotonFlights> alpha{};
    int count = 0;

    void spawn(const ses::PhotonRecord& rec, double delta_e) {
        pool.spawn(rec, delta_e, ses::photon_flight_frames(delta_e));
    }
    void advance_and_build() {
        pool.advance();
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

class BaseDirector : public ScenarioDirector {
public:
    // Stages nothing: only the CPU path reads the staged volume or mesh
    // (stage_active_view).
    explicit BaseDirector(ses::WavepacketSimulation sim)
        : sim_(std::move(sim)), peak_(cpu_peak()) {}

    const ses::Grid3D& grid() const override { return sim_.grid(); }

    // Engine/gradient failure demotes to CPU; absorber failure only drops the mask.
    void init_compute(ses_vk::DeviceContext& ctx, bool device_ok,
                      std::int64_t /*free_vram_bytes*/) override {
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
        // Relax tables are transient (uploaded on relax entry); only the
        // mean-force setup is fatal here.
        if (!engine_.enable_mean_force()) {
            std::fprintf(stderr, "engine: mean-force setup failed -- "
                                 "falling back to CPU stepping\n");
            engine_.destroy();
            gpu_ok_ = false;
            stage_active_view();
            return;
        }
        if (absorber_width() > 0.0) {
            absorber_on_ = engine_.set_absorber(
                ses::absorbing_mask(sim_.grid(), absorber_width()));
            if (!absorber_on_) {
                std::fprintf(stderr, "%s: absorber upload failed -- the box "
                                     "stays periodic\n",
                             scene_name());
            }
        }
        on_gpu_ready();
        adopt_gpu_path();
    }

    void release_gpu() override {
        engine_.destroy();
        gpu_ok_ = false;
    }

    bool use_gpu_path() const { return gpu_ok_; }

    void run_frame() override {
        // Photon streaks fly in wall-frame time, GPU path or not.
        photon_streaks_.advance_and_build();
        // Once the device is lost every engine call is a no-op: staying on
        // the GPU path would run the clock over a state nothing advances.
        // The CPU takes over from its last copy of psi (the device state
        // cannot be read back) and the GPU-only modes are disarmed. The
        // renderer shares the latch and stops drawing too (OneShot::begin
        // refuses), so this keeps the simulation and its readouts alive,
        // not the picture.
        if (gpu_ok_ && engine_.device_lost()) {
            std::fprintf(stderr, "%s: GPU device lost -- falling back to CPU\n",
                         scene_name());
            leave_gpu_path();
        }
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

    void tick() override {
        if (use_gpu_path()) {
            // ONE tick's supply per frame (catch-up drops). Real-time display
            // pacing follows time_scale_; imaginary-time relaxation is an
            // eigenstate solver procedure decoupled from display time_scale_.
            const int per_tick = stepping_ == BaseStepping::RealTime
                                     ? steps_per_tick() * time_scale_
                                     : relax_steps_per_frame();
            pending_gpu_steps_ =
                pending_after_tick(pending_gpu_steps_, per_tick);
            if (++ticks_ % 10 == 0) {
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
        if (++ticks_ % 10 == 0) {
            norm_display_ = ses::norm_sq(sim_.psi());
            if (stepping_ != BaseStepping::RealTime) {
                const double e = cpu_relax_energy();
                relax_energy_display_ = e;
                if (std::abs(e - relax_prev_energy_) < kBaseRelaxPlateauEps) {
                    ++relax_plateau_;
                } else {
                    relax_plateau_ = 0;
                }
                relax_prev_energy_ = e;
                if (relax_plateau_ >= kBaseRelaxPlateauPolls) {
                    relax_plateau_ = 0;
                    leave_relax();
                }
            }
            title_dirty_ = true;
        }
    }

    // steps per tick, not dt.
    void set_time_scale(int scale) override {
        time_scale_ = clamp_time_scale(scale);
    }
    int time_scale() const override { return time_scale_; }

    double sim_time() const override { return sim_.time() + gpu_time_; }
    double sim_dt() const override { return sim_.dt(); }

    // ---- generic controls ----

    void do_set_real_time() override {
        leave_relax();  // manual relax exit
        engine_.release_relax_tables();
    }

    void reset_simulation() override {
        sim_ = remake_simulation();
        leave_relax();
        engine_.release_relax_tables();
        photon_count_ = 0;
        last_jump_.clear();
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
        if (!decay_on_) {
            engine_.release_relax_tables();
        }
        new_state();
        stage_active_view();
    }

    void toggle_view_mode() override {
        if (mode_ == BaseViewMode::Cloud && !surface_available()) {
            return;
        }
        mode_ = (mode_ == BaseViewMode::Cloud) ? BaseViewMode::Surface
                                               : BaseViewMode::Cloud;
        if (mode_ == BaseViewMode::Surface) {
            if (gpu_ok_ && engine_.mc_prepare(kMcMaxTris)) {
                mc_dirty_ = true;
            } else {
                ensure_cpu_current();
            }
        } else {
            engine_.release_mc();
            if (gpu_ok_ && !cpu_is_truth_) {
                write_display_texture();
            }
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
        --flash_ticks_;
        return w;
    }
    long long photon_count() const override { return photon_count_; }
    ProjectionAudit projection_audit() const override {
        std::mt19937 next = rng_;  // a copy: rng_ does not move
        return {measures_cancelled_, trials_skipped_, decay_tried_dt_,
                decay_accum_dt_,     decay_held_dt_,  decay_dropped_dt_,
                next(),              collapse_flushes_};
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
            s += strf("E {} {:.3f} eV   ", use_gpu_path() ? '~' : '=',
                      relax_energy_display_ * kHaToEv);
        }
        if (use_gpu_path() && absorber_width() > 0.0 && !absorber_on_) {
            s += "NO ABSORBER (periodic box)   ";
        }
        if (stepping_ == BaseStepping::RealTime && use_gpu_path()) {
            s += strf("emit P = {:.2e} au   ", radiated_power_);
        }
        s += strf("norm = {:.6f}   [{}, {}, {}]  1=real {}R=reset tab=view "
                  "[ ]=density M=pos",
                  norm_display_,
                  mode_ == BaseViewMode::Cloud ? "cloud" : "surface",
                  stepping_ == BaseStepping::RealTime ? "real-time"
                                                      : relax_label(),
                  use_gpu_path() ? "gpu 256^3" : "cpu 256^3",
                  relax_allowed() ? "2=relax " : "");
        s += title_suffix();
        return s;
    }

protected:
    // ---- scenario hooks ----
    virtual ses::WavepacketSimulation remake_simulation() const = 0;
    virtual const char* scene_name() const = 0;
    virtual std::string title_suffix() { return std::string(); }
    virtual double absorber_width() const { return 0.0; }
    virtual void on_gpu_ready() {}
    virtual void after_reset() {}
    virtual void on_leave_relax() {}
    // new_state(): the scene's own records of the replaced psi restart.
    virtual void on_new_state() {}
    // leave_gpu_path(), right after the flags flipped: disarm whatever else
    // only runs on the device and, while device_alive, give back the states
    // the scene keeps resident there (gpu_ok_ is already false: a helper
    // that asks it will not release anything).
    virtual void after_leaving_gpu(bool /*device_alive*/) {}
    virtual void service_requests() {}   // run_frame, before stepping
    virtual void before_step_batch(int) {}  // run_frame, before a real-time batch
    virtual void after_step_batch() {}   // run_frame, after a real-time batch
    virtual int steps_per_tick() const { return kBaseStepsPerTick; }
    virtual int relax_steps_per_frame() const {
        return kBaseRelaxStepsPerFrame;
    }
    virtual bool relax_allowed() const { return true; }
    // |q| in the dipole acceleration q a (m = 1) of the emitted power.
    virtual double projectile_charge() const { return 1.0; }

    static bool take(bool& flag) { return std::exchange(flag, false); }

    // CPU fallback steps: the GPU path's absorber (after every step) and relax
    // hooks.
    void advance_cpu(int nsteps) {
        if (!(absorber_width() > 0.0)) {
            sim_.advance(nsteps);
            return;
        }
        if (cpu_mask_.empty()) {
            cpu_mask_ = ses::absorbing_mask(sim_.grid(), absorber_width());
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

    // CPU state authoritative: refresh the brightness normalizer, upload,
    // bridge immediately (an empty step queue would keep a stale cloud).
    // False = the upload failed and the scene left the GPU path: the device
    // still holds the OLD state, and stepping or showing that one under the
    // new state's name is the one thing this must not do.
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

    // Leave the GPU path for good -- a lost device, or an upload the scene
    // cannot run without: the CPU copy of psi is the truth from here, the
    // modes that only run on the device are disarmed (after_leaving_gpu) and
    // the view is restaged from the CPU. ONE place: the table-upload
    // failures used to flip the two flags only, with the device-only modes
    // still armed and nothing restaged.
    //
    // The upload-failure exits happen on a LIVE device, usually one short of
    // VRAM, and the restage below makes the renderer allocate a fallback
    // volume or mesh: what only the GPU path used goes back first -- the
    // surface buffers (~175 MB), the relax tables (256 MB) and, through the
    // hook, the scene's resident states. Not on a lost (latched) device:
    // nothing comes back there and every release would wait on it. The
    // engine's core (psi, V, the display volumes) stays until the scene
    // goes: the renderer still has the volume views bound.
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

    // kBaseIsoFraction * peak mirrors marching_cubes_at_fraction (CPU/GPU iso
    // parity).
    void extract_surface_if_dirty() {
        if (mode_ == BaseViewMode::Surface && engine_.mc_ready() &&
            mc_dirty_) {
            if (engine_.mc_extract(kBaseIsoFraction * peak_) < 0) {
                return;  // still dirty: the next frame retries
            }
            mc_dirty_ = false;
            volume_written_ = true;  // display changed: accumulation resets
        }
    }

    void read_radiated_power() {
        const double q = projectile_charge();
        const ses::Vec3d a = engine_.mean_force();
        radiated_power_ = ses::larmor_power({q * a.x, q * a.y, q * a.z});
    }

    // Virtual: HydrogenDirector substitutes the driven/magnetic/decay batch.
    virtual void run_real_time_batch() {
        if (gpu_title_due_) {
            const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
            norm_display_ = np.sum;
            if (np.peak > 0.0) {
                peak_ = np.peak;
            }
            // fp32 drift renormalization (split-operator is unitary exactly).
            if (np.sum > 0.0 && std::abs(np.sum - 1.0) > 1e-4 &&
                !absorber_on_) {
                engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)));
            }
            read_radiated_power();
        }
        // ASYNC: overlaps this frame's render; next run_frame waits and flips.
        // after_step_batch hooks reading psi serialize on the same queue.
        before_step_batch(pending_gpu_steps_);
        engine_.step_async(pending_gpu_steps_,
                           {.absorb = absorber_on_,
                            .bridge = mode_ == BaseViewMode::Cloud});
        gpu_time_ += pending_gpu_steps_ * sim_.dt();
        after_step_batch();
    }

    // Virtual: molecule scenes substitute their own relax batch (Krylov
    // chain, H2+ atlas flush), reusing the rest.
    virtual void run_relax_batch() {
        const ses_vk::Engine::RelaxStats stats =
            engine_.relax_step(pending_gpu_steps_);
        relax_energy_display_ = stats.energy;
        if (stats.peak > 0.0) {
            peak_ = stats.peak;
        }
        norm_display_ = 1.0;  // pinned by per-step renormalization
        // Auto-complete on the ITP energy plateau.
        if (relax_plateau_poll(stats.energy)) {
            leave_relax();
            engine_.release_relax_tables();
        }
    }

    // ITP plateau poll (title cadence, kBaseRelaxPollBatches apart; call once
    // per batch, pending_gpu_steps_ = its steps): true once the energy step
    // stayed under eps for kBaseRelaxPlateauPolls polls; the counter resets on
    // completion.
    // The caller epilogues (stepping flip, table release, scene cleanup).
    bool relax_plateau_poll(double energy) {
        relax_steps_since_poll_ += pending_gpu_steps_;
        if (!gpu_title_due_ || relax_steps_since_poll_ <
                                   kBaseRelaxPollBatches *
                                       relax_steps_per_frame()) {
            return false;
        }
        relax_steps_since_poll_ = 0;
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
    // False = a synthesis or a norm failed: psi is left as it was.
    // PRECONDITION: project_psi() succeeded on the CURRENT psi.
    bool project_manifold_out(AtomModel& atom) {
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
        if (whole.sum - bound <= 1e-4) {
            return true;  // fp32 noise floor
        }
        const ScratchState buf(engine_);
        const auto add_member = [&](int s, double sign) {
            const std::complex<double> c =
                sign * amp[static_cast<std::size_t>(s)];
            if (std::norm(c) < 1e-9) {
                return true;
            }
            if (!atom.synth_over(engine_, buf.get(), s)) {
                return false;
            }
            engine_.add_state_into_psi(buf.get(), c.real(), c.imag());
            return true;
        };
        int removed = 0;
        while (removed < atom.n_states() && add_member(removed, -1.0)) {
            ++removed;
        }
        const ses_vk::Engine::NormPeak np = removed == atom.n_states()
                                                ? engine_.norm_and_peak()
                                                : ses_vk::Engine::NormPeak{};
        if (!np.ok) {
            while (--removed >= 0) {
                (void)add_member(removed, 1.0);
            }
            return false;
        }
        if (np.sum > 1e-12) {
            engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)));
        }
        cpu_is_truth_ = false;
        write_display_texture();
        return true;
    }

    // Born-sample an energy eigenstate from the projected populations and
    // collapse onto it; -1 = outside the tracked manifold (projected OUT),
    // nullopt = the projection (or that removal) failed: no draw, psi
    // untouched. An outcome is a new state, evolved in real time; the caller
    // labels it (and flushes n >= 0), or calls cancel_measurement() on nullopt.
    std::optional<int> measure_energy_collapse(AtomModel& atom) {
        if (!engine_.project_psi()) {
            return std::nullopt;
        }
        std::vector<double> pop(static_cast<std::size_t>(atom.n_states()));
        double pop_sum = 0.0;
        for (int s = 0; s < atom.n_states(); ++s) {
            const double p = atom.project_population(engine_, s);
            pop[static_cast<std::size_t>(s)] = p;
            pop_sum += p;
        }
        // Suppress false continuum outcomes from fp32 projection rounding on a
        // fully bound, unabsorbed state (1 - sum <= 1e-4 matches noise floor).
        if (pop_sum > 0.0 && 1.0 - pop_sum <= 1e-4) {
            const double inv = 1.0 / pop_sum;
            for (double& p : pop) {
                p *= inv;
            }
        }
        const std::mt19937 undrawn = rng_;
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const int n = ses::sample_energy_eigenstate(pop, uniform(rng_));
        if (n >= 0) {
            atom.collapse_onto(engine_, n);
        } else if (!project_manifold_out(atom)) {
            rng_ = undrawn;
            return std::nullopt;
        }
        leave_relax();
        if (!decay_on_) {
            engine_.release_relax_tables();
        }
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

    // A title tick whose projection failed runs no decay trial; its interval
    // is held for the next trial. That one draw has the odds of the draws it
    // replaces unless the rate-weighted populations would have moved between
    // them: either way under e.g. a drive, a static field or the absorber;
    // O((gamma T)^2) high under no-jump damping on a state mixing decay rates
    // (T the span drawn). A new state or a re-arm drops the hold.
    void skip_decay_trial() {
        ++trials_skipped_;
        decay_held_dt_ = decay_accum_dt_;
        std::fprintf(stderr, "%s: state projection failed -- decay trial "
                             "skipped, %.3f au pending\n",
                     scene_name(), decay_accum_dt_);
    }

    // A new psi (prepared, measured, reset, relaxed, jumped): the held
    // interval was the replaced psi's, so no trial consumes it; the scene's
    // own records restart (on_new_state).
    void new_state() {
        decay_accum_dt_ -= decay_held_dt_;
        decay_dropped_dt_ += decay_held_dt_;
        decay_held_dt_ = 0.0;
        held_tracked_.reset();
        on_new_state();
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

    // ---- collective decay (hydrogen + trap share ONE trial pipeline) ----

    // Scene hooks around run_collective_decay_trial / flush_collapse_error.
    virtual void on_decay_jump(const ses::IntervalJump&) {}  // label/tally/log
    // Least tracked population a trial may rebuild psi from; below it the
    // trial is held. 0: the untracked rest does not radiate (continuum).
    virtual double decay_min_tracked() const { return 0.0; }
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
            target == ground_flush_index() ? kBaseFlushStepsGround
                                           : kBaseFlushSteps);
        if (!decay_on_) {
            engine_.release_relax_tables();
        }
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
    // project tracked amplitudes (held below decay_min_tracked(): no draw, psi
    // untouched) -> ses::group_by_gap -> ses::collective_decay_interval ->
    // rebuild psi (superpose; collapse_onto guard fallback) -> flush (one
    // shell only) -> flash -> one streak + on_decay_jump per
    // arrival. PRECONDITION: project_psi() succeeded on the CURRENT psi (a
    // failed one: skip_decay_trial instead).
    // first_state: projection loop start (hydrogen skips the stable ground).
    // pop_out (n_states doubles, optional): |amp|^2 tap for the MCWF no-jump
    // branch. RNG CONTRACT: every draw goes through ONE uniform dist fed to
    // the sampler lambda -- same seed, same jump sequence.
    DecayTrialResult run_collective_decay_trial(AtomModel& atom,
                                                int first_state,
                                                double* pop_out = nullptr) {
        const int n = atom.n_states();
        std::vector<std::complex<double>> amps(static_cast<std::size_t>(n));
        double tracked = 0.0;
        for (int s = first_state; s < n; ++s) {
            amps[static_cast<std::size_t>(s)] =
                atom.project_state_amplitude(engine_, s);
            if (pop_out != nullptr) {
                pop_out[static_cast<std::size_t>(s)] =
                    std::norm(amps[static_cast<std::size_t>(s)]);
            }
            tracked += std::norm(amps[static_cast<std::size_t>(s)]);
        }
        if (tracked < decay_min_tracked()) {
            decay_held_dt_ = decay_accum_dt_;
            held_tracked_ = tracked;
            return {};
        }
        held_tracked_.reset();
        const std::vector<ses::FreqGroup> groups =
            ses::group_by_gap(atom.grouped_channels(), ses::kFreqGroupTol);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const double trial_dt = decay_accum_dt_;
        decay_accum_dt_ = 0.0;
        decay_held_dt_ = 0.0;
        decay_tried_dt_ += trial_dt;
        const ses::IntervalResult res = ses::collective_decay_interval(
            groups, std::move(amps), trial_dt, [&] { return uniform(rng_); });
        if (res.jumps.empty()) {
            return {.jumped = false, .trial_dt = trial_dt};
        }
        std::vector<int> states;
        std::vector<std::complex<double>> cs;
        for (int s = 0; s < n; ++s) {
            if (std::norm(res.c[static_cast<std::size_t>(s)]) >
                kAmpNormFloor) {
                states.push_back(s);
                cs.push_back(res.c[static_cast<std::size_t>(s)]);
            }
        }
        const int dom = res.jumps.back().dominant_to;
        if (!superpose_into_psi(atom, states, cs) && dom >= 0) {
            atom.collapse_onto(engine_, dom);  // guard fallback
        }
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

    // THE synth-accumulate idiom (seeds, partial-measure rebuild, shell
    // collapse): overwrite psi with sum_i c_i |states_i>. First significant
    // member anchors with its phase rotated out (global phase unphysical; the
    // real-only engine scale stays exact); near-zero and failed-synth members
    // are skipped. Renormalizes, refreshes peak_/norm_display_, invalidates
    // cpu_is_truth_. False = nothing anchored (psi untouched).
    bool superpose_into_psi(AtomModel& atom, std::span<const int> states,
                            std::span<const std::complex<double>> c) {
        bool anchored = false;
        std::complex<double> phase{1.0, 0.0};
        const ScratchState buf(engine_);
        for (std::size_t i = 0; i < states.size(); ++i) {
            if (std::norm(c[i]) < kAmpNormFloor) {
                continue;
            }
            if (!atom.synth_over(engine_, buf.get(), states[i])) {
                continue;
            }
            if (!anchored) {
                phase = std::conj(c[i]) / std::abs(c[i]);
                engine_.copy_into_psi(buf.get());
                engine_.scale(static_cast<float>(std::abs(c[i])));
                anchored = true;
            } else {
                const std::complex<double> z = c[i] * phase;
                engine_.add_state_into_psi(buf.get(), z.real(), z.imag());
            }
        }
        if (!anchored) {
            return false;
        }
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (np.sum > 0.0) {
            engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)));
            peak_ = np.peak / np.sum;
        }
        norm_display_ = 1.0;
        cpu_is_truth_ = false;
        return true;
    }

    // Relax/ITP tables ride THIS potential; static-field scenes override to
    // the field-dressed effective V (else imaginary time cools to the
    // field-free ground).
    virtual const std::vector<double>& relax_potential() const {
        return sim_.potential();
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
        // An in-flight async batch reads the potential buffer and the upload
        // has no ordering against it: drain first (Rutherford's reset came
        // here without doing so; hydrogen's field tables and the molecule
        // geometry drain at their own call sites).
        engine_.wait_async();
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
        // Host-wait: readback consumes POST-step psi (same-queue order carries
        // no memory dependency).
        engine_.wait_async();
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

    // Display normalizer of the device psi just prepared or collapsed.
    void refresh_peak() {
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (np.ok && np.peak > 0.0) {
            peak_ = np.peak;
        }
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

    // GPU-only modes force the Cloud view; the surface buffers (~175 MB) go
    // with it instead of lingering until the next Tab or scene switch.
    // Called BEFORE the mode's own allocations on purpose (relax tables,
    // manifold cache, transient states): they get the freed VRAM. A caller
    // that then refuses leaves the scene in Cloud, so the display volume is
    // refreshed here as Tab does on the way back -- it is not written while
    // the surface is up, and a paused scene would show the cloud of the
    // moment the surface was entered.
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
    int time_scale_ = 1;
    bool gpu_title_due_ = false;
    bool title_dirty_ = false;
    double gpu_time_ = 0.0;
    double norm_display_ = 1.0;
    double relax_energy_display_ = 0.0;
    double radiated_power_ = 0.0;  // au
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

    // Shared decay/flash/measure scene state (hydrogen + trap).
    bool decay_on_ = false;
    double decay_accum_dt_ = 0.0;  // pending: not yet tried or dropped
    double decay_held_dt_ = 0.0;   // part of pending a skipped/held trial left
    std::optional<double> held_tracked_;  // tracked population a held trial saw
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
