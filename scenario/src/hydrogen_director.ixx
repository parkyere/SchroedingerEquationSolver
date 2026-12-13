module;
#include <cstddef>
#include <complex>
#include <span>
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>
export module ses.scenario.hydrogen_director;
export import ses.scenario.manifold_spec;
export import ses.scenario.kepler_seed;
export import ses.scenario.field_control;
export import ses.grid;
export import ses.vec;
export import ses.scenario.base_director;
export import ses.scenario.atom_model;
export import ses.vk.engine;
export import ses.scenario;
export import ses.simulation;
export import ses.magnetic;
export import ses.projection;
export import ses.imaginary_time;
import ses.rotation;
export import ses.observables;
export import ses.measurement;
export import ses.decay;
export import ses.field;
export import ses.potential;
export import ses.vram_budget;
export import ses.photon_display;


// The hydrogen ScenarioDirector: CPU-truth session + ses_vk engine + AtomModel
// + the atom demo state machine, tied by the cpu_is_truth_ sync invariant.


export namespace ses_shell {

enum class LaserPol { Off, Z, X };
enum class PartialBasis { None, NShell, LTotal, MZ };

// Flush/decay/flash contract: base kBaseFlush*/kBaseGammaDisplay/
// kBaseFlashTicks (tests/eigenstate_flush_test.cpp). Excited tau=0.3 clears
// cusp junk (~92% of the <H> offset), negligible 1s drain; longer becomes
// non-radiative decay. 1s is the ITP fixed point, so tau=1.2 reaches the
// grid ground state. kBaseMeasureSigma: back-action 3/(8 sigma^2)=0.24 Ha
// stays under the 0.5 Ha binding (tighter ionizes on nearly every click).
constexpr double kAbsorbWidth = 10.0;  // Bohr; interior +-70 untouched, real-time only
// Target Rabi frequency: E0 = kRabiTargetOmega / |<2p|z|1s>|; carrier tuned to
// the GRID resonance, not textbook 0.375 (see toggle_laser).
constexpr double kRabiTargetOmega = 0.04;

constexpr int kAtlasMontageFrames = 3;  // frames each synthesized orbital shows
constexpr double kAuToVPerM = 5.14220674e11;  // au E-field -> V/m
constexpr double kRotateKeyStep = std::numbers::pi / 12.0;  // X/Y/Z keys, 15 deg
// Below this <H> the 1s counts as genuinely cooled (grid 1s ~ -0.5 Ha).
constexpr double kCooled1sMaxE = -0.35;  // Ha
// Relax targets' binding energies 1/(2 n^2), Ha.
constexpr double kBindingN1 = 0.5;
constexpr double kBindingN2 = 0.125;
// Projection-index l cap, derived from the manifold spec (6h -> 5).
inline constexpr int manifold_l_max() {
    int m = 0;
    for (const RadialLevelSpec& lev : kLevelSpec) {
        m = lev.l > m ? lev.l : m;
    }
    return m;
}
constexpr int kProjLMax = manifold_l_max();

// Potential: bare -Z/r, only the nucleus cell regularized (analytic cell
// average) so synthesized orbitals stay eigenstates; the s-cusp gap shows in
// the h-audit.
inline ses::WavepacketSimulation make_simulation() {
    // +-80 Bohr / 256^3 (power-of-two FFT) holds the n<=6 shell; no resident
    // atlas. This Gaussian is only the pre-solve placeholder / no-GPU fallback:
    // the GPU path replaces it with a bound n<=6 superposition at the atlas
    // finale (a free packet leaks continuum past the box; a bound seed does not).
    const ses::Grid1D axis{-80.0, 80.0, 256};
    const ses::Grid3D grid{axis, axis, axis};
    return ses::WavepacketSimulation{ses::WavepacketSimulation::Config{
        grid,
        ses::regularized_coulomb_potential(grid, 1.0, ses::Vec3d{}),
        ses::Vec3d{3.0, 0.0, 0.0},  // r0: beside the nucleus
        ses::Vec3d{1.5, 1.5, 1.5},  // sigma
        ses::Vec3d{0.0, 0.4, 0.0},  // k0: tangential kick
        0.04,                       // dt
    }};
}

class HydrogenDirector final : public BaseDirector, public HydrogenApi {
public:
    HydrogenDirector() : BaseDirector(make_simulation()) {
        // Decay defaults ON (as in nature); D toggles off. Armed once the
        // atlas build finishes.
        decay_on_ = true;
    }

    // Shell reaches specialized controls through HydrogenApi, never a down-cast.
    HydrogenApi* hydrogen() override { return this; }

    // ---- lifecycle ----

    // COMPUTE setup (engine, atlas precision, atom solve, projection, absorber).
    // Any failure falls back to CPU stepping.
    void init_compute(ses_vk::DeviceContext& ctx, bool device_ok,
                      std::int64_t free_vram_bytes) override {
        compute_attempted_ = true;
        gpu_ok_ = device_ok &&
                  engine_.initialize(ctx, sim_.grid(),
                                     ses_vk::engine_blobs(sim_.grid().x.n),
                                     sim_.potential(), sim_.dt(),
                                     sim_.psi().data());
        if (gpu_ok_) {
            // Precision policy from free VRAM; orbitals are synthesized
            // transiently one buffer at a time during montage and jumps.
            constexpr std::int64_t kVramHeadroomBytes = 2LL * 1024 * 1024 * 1024;
            const std::int64_t bytes_per_state =
                static_cast<std::int64_t>(sim_.grid().size()) * 2 *
                static_cast<std::int64_t>(sizeof(float));
            const ses::PrecisionChoice atlas = ses::choose_state_precision(
                free_vram_bytes, kNumStates, bytes_per_state,
                kVramHeadroomBytes);
            atom_.set_precision(atlas.p);
            std::fprintf(stderr, "vram: state precision = %s\n",
                         atom_.precision() == ses::GpuPrecision::Fp16 ? "fp16 (half)"
                                                                     : "fp32");
            // Relax tables are TRANSIENT (uploaded on Key-2/3/4, freed on
            // completion); only the mean-force setup is fallible-fatal here.
            if (!engine_.enable_mean_force()) {
                std::fprintf(stderr, "engine: mean-force setup failed -- "
                                     "falling back to CPU stepping\n");
                engine_.destroy();
                gpu_ok_ = false;
                decay_on_ = false;
                atlas_done_ = true;
                clear_fields();
                return;
            }
            // Radial solve up front (bound manifold n <= 6, 91 states); the 3D
            // startup montage is synthesized transiently across frames.
            atom_.solve_radial_atom(sim_.grid().x.xmax);
            // Orbital-free projection index (static counting-sort geometry,
            // uploaded once): populations come from ONE project_psi deposit,
            // not per-state inner products.
            {
                const ses::RadialBinIndex bin_idx =
                    ses::build_radial_bin_index(sim_.grid(), atom_.radial_grid());
                proj_ready_ = engine_.set_projection_index(
                    bin_idx.sorted_cell, bin_idx.bin_off, atom_.radial_grid().n,
                    atom_.radial_grid().h(), kProjLMax);
                if (!proj_ready_) {
                    std::fprintf(stderr, "engine: projection index setup failed -- "
                                         "populations/decay/laser disabled\n");
                    decay_on_ = false;  // trials need projected populations
                }
            }
            synth_next_ = 0;  // atlas build restarts from state 0
            // Boundary absorber: (mask, 0) complex buffer (interior = 1); the
            // elementwise multiply damps outgoing flux each real-time step.
            absorber_on_ = engine_.set_absorber(
                ses::absorbing_mask(sim_.grid(), kAbsorbWidth));
            // A slider moved before gpu_ok_ stored its value but could not
            // upload; re-apply to match the UI.
            if (fields_.any_active()) {
                upload_field_tables();
            }
        } else {
            decay_on_ = false;  // jump trials are GPU-only
            atlas_done_ = true;
            clear_fields();
        }
    }

    // ---- the compute half of a frame ----
    // Runs once per paint, BEFORE the widget frame (engine offscreen frames are
    // illegal mid-frame).
    void run_frame() override {
        if (gpu_ok_ && engine_.device_lost()) {
            std::fprintf(stderr,
                         "run_frame: GPU device lost -- falling back to CPU\n");
            leave_gpu_path();  // disarms via after_leaving_gpu() below
        }
        // Photon streaks: shared display component (base member).
        photon_streaks_.advance_and_build();
        // Reclaim last frame's async batch FIRST: flips the display volume at a
        // host-observed completion point; all readouts below then see post-step
        // psi.
        if (gpu_ok_) {
            engine_.wait_async();
        }
        // Atlas build advances regardless of view mode: a Tab to Surface during
        // startup must not wedge solving() forever.
        if (gpu_ok_ && !atlas_done_) {
            run_atlas_chunk();
            pending_gpu_steps_ = 0;
            if (gpu_title_due_) {
                gpu_title_due_ = false;
                title_dirty_ = true;
            }
            return;
        }
        if (use_gpu_path() && bridge_cpu_state()) {
            // Projective (n, l, m) measurement (Key E): sample from
            // P = |<n,l,m|psi>|^2 and collapse; the deficit 1 - sum(P) is
            // the continuum (-1).
            if (pending_energy_measure_) {
                pending_energy_measure_ = false;
                if (const std::optional<int> got =
                        measure_nlm_collapse()) {
                    // Before the flush: it runs only with the drive off.
                    laser_pol_ = LaserPol::Off;
                    const int n = *got;
                    last_measured_index_ = n;  // >=0 eigenstate, -1 outside manifold
                    if (n >= 0 && n < kNumStates) {
                        flush_collapse_error(n);
                        const ses_vk::Engine::NormPeak np =
                            engine_.norm_and_peak();
                        if (np.ok && np.peak > 0.0) {
                            peak_ = np.peak;
                        }
                        write_display_texture();
                        last_measure_ = strf(
                            "{} (E {:.3f} eV)", signed_m_label(n),
                            atom_.state_energy(n) * kHaToEv);
                    } else {
                        const ses_vk::Engine::NormPeak np =
                            engine_.norm_and_peak();
                        if (np.ok && np.peak > 0.0) {
                            peak_ = np.peak;
                        }
                        write_display_texture();
                        last_measure_ = "outside tracked manifold";
                    }
                } else {
                    cancel_measurement();
                }
                title_dirty_ = true;
            }
            // Partial projective measurement (n-shell/l/m): deferred here like
            // the energy measurement.
            if (pending_partial_ != PartialBasis::None && manifold_ready()) {
                const PartialBasis basis = pending_partial_;
                pending_partial_ = PartialBasis::None;
                run_partial_measure(basis);
                title_dirty_ = true;
            }
            // Mask + bridge ride the step submission (batch tail).
            run_pending_batches();
            extract_surface_if_dirty();
        }
    }

    // tick() is BaseDirector's verbatim (same pacing contract + CPU fallback).

    // MCWF no-jump damping toggle (see apply_mcwf_damping).
    void set_mcwf_damping(bool on) override { mcwf_damping_ = on; }
    bool mcwf_damping() const override { return mcwf_damping_; }

    // ---- controls (the shell's key/toolbar entry points) ----

    void do_set_real_time() override {
        leave_relax();  // manual relax exit = fresh preparation
        drop_relax_tables();
        title_dirty_ = true;
    }

    void set_relaxing() override {
        // Like keys 3/4 and the measurements: the atlas finale never resets
        // a Relaxing armed mid-build, which would cool the boot state to 1s.
        if (solving()) {
            return;
        }
        if (use_gpu_path() && !prepare_relax(kBindingN1)) {
            return;  // no tables, no imaginary time
        }
        free_deflation_buffers();
        stepping_ = BaseStepping::Relaxing;
        relax_plateau_ = 0;
        relax_prev_energy_ = 0.0;
        title_dirty_ = true;
        if (!use_gpu_path()) {
            ensure_cpu_current();  // CPU relax (Surface view / no GPU)
            return;
        }
        // ITP converges to the lowest component PRESENT in the seed; a state
        // orthogonal to 1s would stall until fp32 noise leaks (plateau
        // auto-complete fires first). Mix in 1% s-symmetric Gaussian to seed
        // the descent. Only when the GPU state is authoritative.
        if (!cpu_is_truth_) {
            const ses::Field3D g = ses::gaussian_wavepacket(
                sim_.grid(), ses::Vec3d{}, ses::Vec3d{2.0, 2.0, 2.0},
                ses::Vec3d{});
            const int buf = engine_.create_state_buffer(g.data());
            if (buf >= 0) {
                engine_.add_state_into_psi(buf, 0.1, 0.0);
                engine_.release_state(buf);
                const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
                if (np.sum > 0.0) {
                    engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)));
                }
            }
        }
    }

    void reset_simulation() override {
        if (solving()) {
            return;  // the startup atlas build owns the GPU state
        }
        spectro_ev_.clear();
        // A fresh draw: the previous state's photon tally, last jump and
        // measurement outcomes describe a state that no longer exists.
        photon_count_ = 0;
        last_jump_.clear();
        last_measure_.clear();
        last_measured_index_ = -2;
        last_partial_outcome_ = kPartialOutcomeNone;
        sim_ = make_simulation();
        // GPU state discarded with the reset -- said BEFORE the upload below:
        // if that fails it pulls the device state down first, and with the
        // flag still false the pre-reset state came back over the new sim_.
        cpu_is_truth_ = true;
        stepping_ = BaseStepping::RealTime;
        free_deflation_buffers();
        drop_relax_tables();
        set_relax_binding(kBindingN1);
        laser_pol_ = LaserPol::Off;
        fields_.e0 = 0.0;
        fields_.b = 0.0;
        pending_energy_measure_ = false;
        pending_partial_ = PartialBasis::None;
        const bool on_gpu = gpu_ok_;
        upload_field_tables();    // restore the base half-potential
        new_state();
        gpu_time_ = 0.0;
        pending_gpu_steps_ = 0;
        if (on_gpu && !gpu_ok_) {
            // That upload failed: leave_gpu_path() has staged the new state
            // from the CPU already (in Surface a second pass would be a
            // second 256^3 marching-cubes run).
            return;
        }
        if (gpu_ok_ && manifold_ready()) {
            seed_bound_superposition();  // a fresh random draw each reset
        }
        title_dirty_ = true;
        stage_active_view();
    }

    // Soft position measurement: sample from |psi|^2 (RNG here, core takes the
    // uniform draw), then re-evolve.
    void measure_now() override {
        if (solving()) {
            return;
        }
        if (!ensure_cpu_current()) {
            return;  // a stale CPU psi must not be collapsed and re-uploaded
        }
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        sim_.measure(uniform(rng_), kBaseMeasureSigma);
        leave_relax();
        new_state();  // the electron was FOUND: nothing escaped
        title_dirty_ = true;
        stage_active_view();
    }

    // Projective (n, l, m) measurement (Key E): deferred to run_frame's compute
    // half. Needs the manifold. The outcome, not the request, ends the drive
    // and any relax.
    void measure_energy_now() override {
        if (solving() || !use_gpu_path() || !manifold_ready()) {
            return;
        }
        pending_energy_measure_ = true;
    }

    // Partial projective measurements: sample ONE quantum number, project onto
    // its DEGENERATE subspace -- inner coherence survives ({H,L^2,L_z} commute).
    // Key E stays the maximal (n,l,m) collapse.
    void measure_n_shell_now() override { queue_partial_measure(PartialBasis::NShell); }
    void measure_l_now() override { queue_partial_measure(PartialBasis::LTotal); }
    void measure_m_now() override { queue_partial_measure(PartialBasis::MZ); }
    // Last partial outcome: sampled n, l, or signed m
    // (kPartialOutcomeNone = none yet, kPartialOutcomeContinuum = continuum).
    int last_partial_outcome() const override { return last_partial_outcome_; }

    void toggle_view_mode() override {
        if (solving()) {
            return;
        }
        if (mode_ == BaseViewMode::Cloud && !surface_available()) {
            return;
        }
        mode_ = (mode_ == BaseViewMode::Cloud) ? BaseViewMode::Surface : BaseViewMode::Cloud;
        // Re-stage the newly selected mode: its data may be stale (tick stages
        // only the active mode).
        if (mode_ == BaseViewMode::Surface) {
            if (gpu_ok_ && engine_.mc_prepare(kMcMaxTris)) {
                mc_dirty_ = true;  // GPU meshing: stepping/laser/decay stay live
            } else {
                ensure_cpu_current();  // CPU meshing (no-GPU fallback)
                if (stepping_ == BaseStepping::RelaxingExcited) {
                    free_deflation_buffers();
                    stepping_ = BaseStepping::Relaxing;  // deflation is GPU-only
                }
                laser_pol_ = LaserPol::Off;  // the drive is GPU-only too
                decay_on_ = false;  // so are the jump trials
            }
        } else {
            engine_.release_mc();
            if (gpu_ok_ && !cpu_is_truth_) {
                write_display_texture();  // refresh the volume for Cloud
            }
        }
        title_dirty_ = true;
        stage_active_view();
    }

    // Relax into z-aligned 2p: the z-odd seed keeps the flow in the odd-parity
    // sector, so it converges deterministically.
    void relax_to_excited() override {
        start_excited_relax([this] { return make_axis_odd_seed(2); }, "2p",
                            false);
    }

    // Relax into 2s. The 2p triplet is deflated too (2s sits ABOVE it) --
    // see start_excited_relax.
    void relax_to_2s() override {
        start_excited_relax(
            [this] {
                return ses::gaussian_wavepacket(sim_.grid(), ses::Vec3d{},
                                                ses::Vec3d{4.0, 4.0, 4.0},
                                                ses::Vec3d{});
            },
            "2s", true);
    }

    // Toggle spontaneous decay (quantum jumps). All channels share one display
    // acceleration; relative lifetimes stay physical.
    void toggle_decay() override {
        if (!gpu_ok_ || solving()) {
            return;
        }
        if (!decay_on_) {
            // Trials read the project_psi deposit, which needs the projection
            // index: without it, arming would show "decay ON" that can never
            // fire (init-time policy).
            if (!proj_ready_) {
                std::fprintf(stderr,
                             "toggle_decay: projection tables missing -- "
                             "decay stays off\n");
                return;
            }
            force_cloud_view();  // jump trials run on the GPU path only
            if (!atom_.prepare_manifold_cache(engine_, kBaseGammaDisplay)) {
                return;
            }
            restart_decay_clock();
        }
        decay_on_ = !decay_on_;
        // Flush residency ends with decay (never mid-relax: tables in use).
        if (!decay_on_ && stepping_ == BaseStepping::RealTime) {
            drop_relax_tables();
        }
        title_dirty_ = true;
    }

    // Instantly excite an n = 3/4 state (cycles) for the decay-cascade demo.
    void excite_n3() override {
        if (!gpu_ok_ || solving()) {
            return;
        }
        force_cloud_view();
        if (!atom_.prepare_manifold_cache(engine_, kBaseGammaDisplay)) {
            return;
        }
        static constexpr int kCycle[] = {k3DZ0, k4F0, k3S, k4S};
        const int idx = kCycle[static_cast<std::size_t>(excite_cycle_) %
                               std::size(kCycle)];
        ++excite_cycle_;
        leave_relax();
        atom_.collapse_onto(engine_, idx);
        new_state();
        flush_collapse_error(idx);
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (np.ok && np.peak > 0.0) {
            peak_ = np.peak;
        }
        cpu_is_truth_ = false;  // the GPU state is ahead now
        write_display_texture();
        title_dirty_ = true;
    }

    // Rydberg Kepler packet (key K): Gaussian-in-n circular-state superposition
    // (ses.scenario.kepler_seed); the lobe orbits CCW at ~1/n_bar^3, disperses,
    // partially revives. CONTRACT: --selftest-kepler.
    void seed_kepler() override {
        if (!gpu_ok_ || solving() || !atom_.radial_ready()) {
            return;
        }
        force_cloud_view();
        if (!superpose_manifold(
                kepler_coefficients(kKeplerNBar, kKeplerSigmaN))) {
            return;
        }
        leave_relax();
        new_state();
        write_display_texture();
        volume_dirty_ = false;
        title_dirty_ = true;
    }

    // Cycle laser off->Z->X->off. Carrier and E0 come from our own spectrum /
    // dipole; X pumps 2p_x, so monitored P(2pz) stays flat (selection rule).
    void toggle_laser() override {
        if (!gpu_ok_ || solving()) {
            return;  // the drive runs on the GPU path only
        }
        if (laser_pol_ == LaserPol::Off) {
            if (!manifold_ready()) {
                return;  // refused: the view stays as it is
            }
            force_cloud_view();
            // Drive the GRID resonance: the coarse-grid 1s has a cusp gap and a
            // relaxed 1s sits ~0.03 Ha below a synthesized one, so prefer the
            // cooled <H>, else the h-audit grid energy. "Cooled" means at
            // least as cold as the synthesized 1s: cooled_1s_e_ follows every
            // 1s ITP estimate, and an aborted relax (~-0.42) would detune the
            // carrier by ~0.08 Ha against Omega_R = 0.04.
            const double e_synth = grid_energy_1s_ != 0.0
                                       ? grid_energy_1s_
                                       : atom_.state_energy(kS1);
            const double e_1s = std::min(cooled_1s_e_, e_synth);
            laser_omega_ = atom_.state_energy(kP2Z) - e_1s;
            laser_e0_ = atom_.dipole_z() > 0.0 ? kRabiTargetOmega / atom_.dipole_z() : 0.0;
            rabi_peak_ = 0.0;
            // Laser and B are mutually exclusive: driven_step folds diamagnetic
            // but NOT the paramagnetic Larmor rotation, so both together is an
            // inconsistent Hamiltonian. Drop B (E stays -- static potential term).
            if (fields_.b_active()) {
                fields_.b = 0.0;
                upload_field_tables();
                if (!gpu_ok_) {
                    return;  // that upload failed and the scene left the
                             // GPU path: no drive to arm (it would stick on)
                }
            }
            laser_pol_ = LaserPol::Z;
            leave_relax();  // the drive lives in real time
        } else if (laser_pol_ == LaserPol::Z) {
            laser_pol_ = LaserPol::X;
        } else {
            laser_pol_ = LaserPol::Off;
        }
        title_dirty_ = true;
    }

    // Absolute wrappers over the toggles: arcs must not encode the boot
    // default or the cycle order. A refused toggle leaves state unchanged.
    void set_decay(bool on) override {
        if (on != decay_on_) {
            toggle_decay();
        }
    }
    void set_laser_axis(LaserAxis a) override {
        const LaserPol want = a == LaserAxis::Off  ? LaserPol::Off
                              : a == LaserAxis::Z ? LaserPol::Z
                                                  : LaserPol::X;
        // <= 2 hops around the Off->Z->X cycle.
        for (int i = 0; i < 2 && laser_pol_ != want; ++i) {
            toggle_laser();
        }
    }

    // Static uniform E-field along the E axis (au), SIGNED; 0 = off. Adds to
    // the laser's field when both are on.
    void set_efield_e0(double e0) override {
        if (!fields_act() || !std::isfinite(e0)) {
            return;
        }
        fields_.e0 = e0;
        if (fields_.e_active() && !solving()) {
            leave_relax();  // let the field actually act
        }
        upload_field_tables();  // fold E*x_axis into the half-potential (with diamag if B on)
        title_dirty_ = true;
    }
    double efield_e0() const override { return fields_.e0; }

    // Magnetic field strength (au) along the B axis, SIGNED (sign = Larmor
    // sense); 0 = off. Minimal coupling: diamagnetic folded into the
    // half-potential here; per-frame magnetic_step adds only the paramagnetic
    // rotation.
    double bfield_b() const override { return fields_.b; }
    void set_bfield_b(double b) override {
        if (!fields_act() || !std::isfinite(b)) {
            return;
        }
        fields_.b = b;
        if (fields_.b_active()) {
            laser_pol_ = LaserPol::Off;  // mutually exclusive (see toggle_laser)
            if (!solving()) {
                leave_relax();
            }
        }
        upload_field_tables();
        title_dirty_ = true;
    }

    // Cycle a field's axis z->x->y. Both the E tilt and the diamagnetic term
    // are axis-dependent, so the half-potential is rebuilt while the toggled
    // field is on; at zero field upload_field_tables' memo skips it (V does
    // not depend on that axis).
    void toggle_efield_axis() override {
        fields_.cycle_e_axis();
        upload_field_tables();
        title_dirty_ = true;
    }
    int efield_axis() const override { return fields_.e_axis; }
    void toggle_bfield_axis() override {
        fields_.cycle_b_axis();
        upload_field_tables();
        title_dirty_ = true;
    }
    int bfield_axis() const override { return fields_.b_axis; }

    // ---- selftest / verification hooks ----

    // The computed Einstein A for a channel (0 if absent).
    double channel_a(int from, int to) const override {
        for (const ShellChannel& c : atom_.channels()) {
            if (c.from == from && c.to == to) {
                return c.a_true;
            }
        }
        return 0.0;
    }
    // Scenario keys beyond the generic set (1/R/M/Tab live in the shell).
    bool handle_key(char key) override {
        switch (key) {
            case '2': set_relaxing(); return true;
            case '3': relax_to_excited(); return true;
            case '4': relax_to_2s(); return true;
            case '5': excite_n3(); return true;
            case 'K': seed_kepler(); return true;
            case 'D': toggle_decay(); return true;
            case 'E': measure_energy_now(); return true;
            case 'L': toggle_laser(); return true;
            case 'X': rotate_state(0, kRotateKeyStep); return true;
            case 'Y': rotate_state(1, kRotateKeyStep); return true;
            case 'Z': rotate_state(2, kRotateKeyStep); return true;
            default: return false;
        }
    }
    bool scene_ready() const override { return manifold_ready(); }

    bool solving() const override { return gpu_ok_ && !atlas_done_; }
    // Ready = atlas finale done AND channel table built (empty table = build
    // failed/skipped).
    bool manifold_ready() const { return atlas_done_ && !atom_.channels().empty(); }
    double state_energy(int idx) const override { return atom_.state_energy(idx); }
    int spectro_count() const override {
        return static_cast<int>(spectro_ev_.size());
    }
    double spectro_ev(int i) const override {
        return i >= 0 && i < static_cast<int>(spectro_ev_.size())
                   ? spectro_ev_[static_cast<std::size_t>(i)]
                   : 0.0;
    }
    // Full scale = the ionization limit 0.5 Ha = 13.6 eV; every bound-bound
    // photon sits below it.
    double spectro_max_ev() const override { return 0.5 * kHaToEv; }
    long long photon_count() const override { return photon_count_; }
    // Cumulative absorbed (ionized) fraction since the last collapse/prep.
    double ionized_fraction() const override {
        return std::max(0.0, 1.0 - bound_survival_);
    }
    // Most recent Key E outcome: |n, l, m = kStateSpec[i].m> as i, -1 outside
    // manifold, -2 none yet.
    int last_measured_index() const override { return last_measured_index_; }
    // <z> of the current cloud (bridges GPU->CPU first); the Stark polarization
    // hook.
    double mean_z() override {
        return probe_psi([](const ses::Field3D& psi) {
            return ses::mean_position(psi).z;
        });
    }
    // Kepler-orbit readout: <x>,<y> off the same bridged field (the
    // ensure_cpu_current dirty flag coalesces back-to-back polls into one bridge).
    double mean_x() override {
        return probe_psi([](const ses::Field3D& psi) {
            return ses::mean_position(psi).x;
        });
    }
    double mean_y() override {
        return probe_psi([](const ses::Field3D& psi) {
            return ses::mean_position(psi).y;
        });
    }
    double peak_excited_population() const override { return rabi_peak_; }
    double laser_ground_population() const override { return pop_ground_; }
    double laser_excited_population() const override { return pop_excited_; }

    // Magnetic Larmor hooks: prepare an eigenstate, probe another's population
    // -- proves the field evolves psi, not just the display.
    void debug_prepare_state(int idx) override {
        if (!manifold_ready() || idx < 0 || idx >= kNumStates) {
            return;
        }
        leave_relax();
        atom_.collapse_onto(engine_, idx);
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (np.ok && np.peak > 0.0) {
            peak_ = np.peak;
        }
        new_state();
        cpu_is_truth_ = false;
        write_display_texture();
        title_dirty_ = true;
    }
    double probe_population(int idx) override {
        if (!manifold_ready() || idx < 0 || idx >= kNumStates) {
            return 0.0;
        }
        if (!engine_.project_psi()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return atom_.project_population(engine_, idx);
    }
    // Selftest hook: psi = (|a>+|b>)/sqrt(2) -- the intra-shell coherence the
    // partial-measurement arc collapses.
    void debug_prepare_superposition(int a, int b) override {
        if (!manifold_ready() || a < 0 || a >= kNumStates || b < 0 ||
            b >= kNumStates || a == b) {
            return;
        }
        const std::array<int, 2> states{a, b};
        const std::array<std::complex<double>, 2> c{
            std::complex<double>{1.0, 0.0}, std::complex<double>{1.0, 0.0}};
        if (!superpose_into_psi(atom_, states, c)) {
            return;
        }
        leave_relax();
        new_state();
        write_display_texture();
        title_dirty_ = true;
    }

    // One-shot physical rotation (keys X/Y/Z; CONTRACT: selftest-rotate).
    // Norm-exact three-shear on the live state; refused while relaxing/ITP
    // (rotation would fight the cooling target).
    void rotate_state(int axis, double theta) override {
        if (solving() || axis < 0 || axis > 2 ||
            !(std::abs(theta) < std::numbers::pi) ||
            stepping_ != BaseStepping::RealTime) {
            return;
        }
        if (use_gpu_path() && bridge_cpu_state()) {
            engine_.wait_async();
            engine_.rotate_axis_shear(axis, theta);
            write_display_texture();
        } else {
            ses::Field3D rotated = sim_.psi();
            ses::rotate_axis(rotated, axis, theta);
            sim_.set_psi(rotated);
            stage_active_view();
        }
        title_dirty_ = true;
    }

    // ---- display-facing accessors (the shell's FrameInput assembly) ----

    // next_flash_intensity: BaseDirector's (jump flash).
    // The full window-title readout (ImGui status block).
    std::string title_text() override {
        // While relaxing: exact <H> on CPU, or the free ITP estimator on GPU.
        const double t_au = sim_.time() + gpu_time_;
        std::string s = scene_name() + std::string("   t = ") +
                        strf("{:.2f} au ({:.3f} fs)", t_au, t_au * kAuToFs) + "   ";
        if (stepping_ != BaseStepping::RealTime) {
            s += !use_gpu_path()
                     ? strf("E = {:.3f} eV   ",
                            ses::mean_energy(sim_.psi(), sim_.potential()) * kHaToEv)
                     : strf("E ~ {:.3f} eV   ", relax_energy_display_ * kHaToEv);
        }
        std::string stepping_label;
        if (stepping_ == BaseStepping::RealTime) {
            stepping_label = "real-time";
        } else if (stepping_ == BaseStepping::Relaxing) {
            stepping_label = "relaxing->1s";
        } else {
            stepping_label = strf("relaxing->{}", relax_label_);
        }
        s += strf("norm = {:.6f}   [{}, {}, {}]  1=real 2=relax R=reset tab=view "
                  "[ ]=density M=pos E=energy X/Y/Z=rot",
                  norm_display_,
                  mode_ == BaseViewMode::Cloud ? "cloud" : "surface",
                  stepping_label,
                  use_gpu_path() ? "gpu 256^3" : "cpu 256^3");
        if (stepping_ == BaseStepping::RealTime && use_gpu_path() &&
            !solving()) {
            // r_ddot = -<grad V> - <v> x B: no <v> readback, no number.
            if (fields_.b_active()) {
                s += "  emit P n/a (B on)";
            } else if (std::isnan(radiated_power_)) {
                s += "  emit P n/a";
            } else {
                s += strf("  emit P = {:.2e} au", radiated_power_);
            }
        }
        if (solving() && synth_next_ < kNumStates) {
            s += strf("  solving atom: {} ({}/{})",
                      kStateSpec[synth_next_].name, synth_next_ + 1,
                      kNumStates);
        }
        if (decay_on_ && !atom_.channels().empty()) {
            const auto tau = [this](int state) {
                const std::optional<double> t = atom_.lifetime_of(state);
                return t ? strf("{:.2e} au", *t)
                         : std::string("metastable (E1)");
            };
            s += strf("  decay ON: tau(2p) {}, tau(2s) {}, x{:.1e}, photons {}",
                      tau(kP2Z), tau(kS2), atom_.accel_display(),
                      photon_count_);
            if (!last_jump_.empty()) {
                s += strf(", last {}", last_jump_.c_str());
            }
        }
        if (laser_pol_ != LaserPol::Off) {
            s += strf("  laser {}: w {:.4f}, E0 {:.4f}, P(1s) {:.3f}, P(2pz) {:.3f}",
                      laser_pol_ == LaserPol::Z ? "Z" : "X", laser_omega_,
                      laser_e0_, pop_ground_, pop_excited_);
        }
        if (fields_.e_active()) {
            s += strf("  E-field {}: {:+.4f} au ({:.2e} V/m)",
                      FieldControl::axis_name(fields_.e_axis), fields_.e0,
                      fields_.e0 * kAuToVPerM);
        }
        if (fields_.b_active()) {
            s += strf("  B-field {}: {:+.4f} au, omega_L {:.4f} au (psi evolved)",
                      FieldControl::axis_name(fields_.b_axis), fields_.b,
                      0.5 * fields_.b);
        }
        if (absorber_on_ && 1.0 - bound_survival_ > 5e-4) {
            s += strf("  ionized {:.1f}%", (1.0 - bound_survival_) * 100.0);
        }
        if (!last_measure_.empty()) {
            s += strf("  measured {}", last_measure_.c_str());
        }
        return s;
    }

private:
    ses::Vec3d laser_axis() const {
        return laser_pol_ == LaserPol::X ? ses::Vec3d{1.0, 0.0, 0.0}
                                         : ses::Vec3d{0.0, 0.0, 1.0};
    }

    // A new psi resolves the absorbed-flux record: the tally restarts from
    // norm 1.
    void on_new_state() override {
        bound_survival_ = 1.0;
        norm_baseline_ = 1.0;
    }

    void on_leave_relax() override {
        free_deflation_buffers();
        set_relax_binding(kBindingN1);  // what the collapse flushes run in
        if (!decay_on_) {
            drop_relax_tables();
        }
    }

    void queue_partial_measure(PartialBasis b) {
        if (solving() || !use_gpu_path() || !manifold_ready()) {
            return;
        }
        pending_partial_ = b;
    }

    // Key E: Born-sample |n, l, signed m> -- {H, L^2, L_z} commute, so an L_z
    // eigenstate survives -- and collapse onto it; -1 = outside the manifold
    // (projected OUT), nullopt = no projection or no rebuild: psi untouched.
    std::optional<int> measure_nlm_collapse() {
        if (!engine_.project_psi()) {
            return std::nullopt;
        }
        ManifoldAmplitudes amp{};
        for (int s = 0; s < kNumStates; ++s) {
            amp[static_cast<std::size_t>(s)] =
                atom_.project_state_amplitude(engine_, s);
        }
        amp = to_signed_m(amp);
        std::vector<double> prob(amp.size());
        std::transform(amp.begin(), amp.end(), prob.begin(),
                       [](std::complex<double> a) { return std::norm(a); });
        clear_projection_deficit(prob);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        const int got = ses::sample_energy_eigenstate(prob, uniform(rng_));
        if (got < 0) {
            project_manifold_out(atom_);
        } else if (kStateSpec[got].m == 0) {
            if (!atom_.collapse_onto(engine_, got)) {
                return std::nullopt;
            }
        } else {
            ManifoldAmplitudes keep{};
            keep[static_cast<std::size_t>(got)] = 1.0;
            if (!superpose_manifold(from_signed_m(keep))) {
                return std::nullopt;
            }
        }
        leave_relax();
        if (!decay_on_) {
            drop_relax_tables();
        }
        new_state();
        return got;
    }

    // "2p m=+1"; the orbital's own name at m = 0.
    static std::string signed_m_label(int idx) {
        const StateSpec& sp = kStateSpec[idx];
        return sp.m == 0 ? std::string(sp.name)
                         : strf("{}{} m={:+}", state_n(idx), "spdfgh"[sp.l],
                                sp.m);
    }

    // fp32 projection rounding on a fully bound state is not a continuum:
    // a deficit under 1e-4 is renormalized away.
    static void clear_projection_deficit(std::vector<double>& prob) {
        double sum = 0.0;
        for (const double p : prob) {
            sum += p;
        }
        if (sum > 0.0 && 1.0 - sum <= 1e-4) {
            const double inv = 1.0 / sum;
            for (double& p : prob) {
                p *= inv;
            }
        }
    }

    // Partial projective measurement: Born-sample ONE quantum number (n, l, or
    // signed m via the real-pair L_z recombination) and rebuild psi from the
    // kept amplitudes. The 1-sum deficit samples the continuum verdict
    // (project_manifold_out). A failed projection or rebuild cancels it; a
    // made one ends the drive and any relax.
    void run_partial_measure(PartialBasis basis) {
        if (!engine_.project_psi()) {
            cancel_measurement();
            return;
        }
        std::array<std::complex<double>, kNumStates> amp{};
        for (int s = 0; s < kNumStates; ++s) {
            amp[static_cast<std::size_t>(s)] =
                atom_.project_state_amplitude(engine_, s);
        }
        const auto observed = [this] {  // then let H evolve it
            leave_relax();
            laser_pol_ = LaserPol::Off;
        };
        // Outcome keys: n -> 0..5 (n-1), l -> 0..5, signed m -> 0..10 (m+5).
        constexpr int kPartialKeys = 11;
        std::vector<double> prob(kPartialKeys, 0.0);
        for (int s = 0; s < kNumStates; ++s) {
            const StateSpec& sp = kStateSpec[static_cast<std::size_t>(s)];
            const double p = std::norm(amp[static_cast<std::size_t>(s)]);
            switch (basis) {
                case PartialBasis::NShell:
                    prob[static_cast<std::size_t>(state_n(s) - 1)] += p;
                    break;
                case PartialBasis::LTotal:
                    prob[static_cast<std::size_t>(sp.l)] += p;
                    break;
                case PartialBasis::MZ:
                    if (sp.m == 0) {
                        prob[5] += p;  // M = 0
                    } else if (sp.m > 0) {
                        const int partner = m_partner(s);
                        const ses::SignedM a = ses::signed_m_amplitudes(
                            amp[static_cast<std::size_t>(s)],
                            amp[static_cast<std::size_t>(partner)]);
                        prob[static_cast<std::size_t>(sp.m + 5)] +=
                            std::norm(a.plus);
                        prob[static_cast<std::size_t>(-sp.m + 5)] +=
                            std::norm(a.minus);
                    }
                    break;
                case PartialBasis::None:
                    break;  // unreachable (queue gate)
            }
        }
        clear_projection_deficit(prob);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        // Born-sample the key; the 1 - sum deficit -> -1 (same sampler as
        // the Key-E energy measurement).
        const int key = ses::sample_energy_eigenstate(prob, uniform(rng_));
        if (key < 0) {
            // Fell into the deficit: continuum / untracked.
            observed();
            project_manifold_out(atom_);
            new_state();
            const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
            if (np.ok && np.peak > 0.0) {
                peak_ = np.peak;
            }
            write_display_texture();
            last_partial_outcome_ = kPartialOutcomeContinuum;
            last_measure_ = "outside tracked manifold";
            return;
        }
        // Kept coefficients on the real basis for the sampled subspace.
        std::array<std::complex<double>, kNumStates> keep{};
        for (int s = 0; s < kNumStates; ++s) {
            const StateSpec& sp = kStateSpec[static_cast<std::size_t>(s)];
            switch (basis) {
                case PartialBasis::NShell:
                    if (state_n(s) - 1 == key) {
                        keep[static_cast<std::size_t>(s)] =
                            amp[static_cast<std::size_t>(s)];
                    }
                    break;
                case PartialBasis::LTotal:
                    if (sp.l == key) {
                        keep[static_cast<std::size_t>(s)] =
                            amp[static_cast<std::size_t>(s)];
                    }
                    break;
                case PartialBasis::MZ: {
                    const int m_kept = key - 5;
                    if (sp.m == 0 && m_kept == 0) {
                        keep[static_cast<std::size_t>(s)] =
                            amp[static_cast<std::size_t>(s)];
                    } else if (sp.m > 0 && sp.m == std::abs(m_kept)) {
                        const int partner = m_partner(s);
                        const ses::SignedM a = ses::signed_m_amplitudes(
                            amp[static_cast<std::size_t>(s)],
                            amp[static_cast<std::size_t>(partner)]);
                        const ses::RealPair rp = ses::pair_from_signed_m(
                            m_kept > 0 ? a.plus : a.minus,
                            m_kept > 0 ? 1 : -1);
                        keep[static_cast<std::size_t>(s)] = rp.c_cos;
                        keep[static_cast<std::size_t>(partner)] = rp.c_sin;
                    }
                    break;
                }
                case PartialBasis::None:
                    break;
            }
        }
        if (!rebuild_psi_from(keep)) {
            cancel_measurement();
            return;
        }
        observed();
        const double p_key = prob[static_cast<std::size_t>(key)];
        switch (basis) {
            case PartialBasis::NShell:
                last_partial_outcome_ = key + 1;
                last_measure_ = strf("n={} shell (P {:.2f})", key + 1, p_key);
                break;
            case PartialBasis::LTotal:
                last_partial_outcome_ = key;
                last_measure_ = strf("l={} (P {:.2f})", key, p_key);
                break;
            case PartialBasis::MZ:
                last_partial_outcome_ = key - 5;
                last_measure_ = strf("m={:+} (P {:.2f})", key - 5, p_key);
                break;
            case PartialBasis::None:
                break;
        }
    }

    // psi <- sum keep[s] |s>, renormalized. Rotate the global phase so the
    // anchor coefficient is real (engine scale() is real), overwrite psi with
    // the anchor, then add the rest. False = nothing synthesized, psi kept.
    [[nodiscard]] bool rebuild_psi_from(
        const std::array<std::complex<double>, kNumStates>& keep) {
        if (!superpose_manifold(keep)) {
            return false;
        }
        new_state();
        write_display_texture();
        return true;
    }

    // MCWF no-jump damping: psi += (e^{-gamma_n dt/2}-1) c_n |n> per occupied
    // excited state, then renormalize -- the non-Hermitian H_eff conditioned on
    // "no photon". Realizes ses::nojump_damped_amplitudes (ses.decay,
    // unit-tested) on the grid state (renorm spans the full field, not just the
    // tracked amplitudes). Cost control: only pop >= 1e-3, the strongest
    // kMcwfMaxStates per tick -- exact once concentrated, approximate-but-
    // convergent for the 91-state seed.
    void apply_mcwf_damping(const std::array<double, kNumStates>& pop,
                            double dt) {
        constexpr int kMcwfMaxStates = 8;
        constexpr double kMcwfMinPop = 1e-3;
        std::array<double, kNumStates> gamma_out{};
        for (const ShellChannel& ch : atom_.channels()) {
            gamma_out[static_cast<std::size_t>(ch.from)] += ch.gamma_display;
        }
        std::array<int, kNumStates> order{};
        int n_cand = 0;
        for (int s = 1; s < kNumStates; ++s) {
            if (gamma_out[static_cast<std::size_t>(s)] > 0.0 &&
                pop[static_cast<std::size_t>(s)] >= kMcwfMinPop) {
                order[static_cast<std::size_t>(n_cand++)] = s;
            }
        }
        if (n_cand == 0) {
            return;
        }
        std::partial_sort(order.begin(),
                          order.begin() + std::min(n_cand, kMcwfMaxStates),
                          order.begin() + n_cand, [&pop](int a, int b) {
                              return pop[static_cast<std::size_t>(a)] >
                                     pop[static_cast<std::size_t>(b)];
                          });
        const int n_apply = std::min(n_cand, kMcwfMaxStates);
        std::vector<std::complex<double>> dvals(
            static_cast<std::size_t>(n_apply));
        std::vector<double> loss(static_cast<std::size_t>(n_apply));
        std::vector<ses_vk::Engine::McwfTerm> terms;
        terms.reserve(static_cast<std::size_t>(n_apply));
        bool fused_ok = true;
        for (int i = 0; i < n_apply; ++i) {
            const int s = order[static_cast<std::size_t>(i)];
            const double f =
                std::exp(-0.5 * gamma_out[static_cast<std::size_t>(s)] * dt);
            const std::complex<double> c =
                atom_.project_state_amplitude(engine_, s);
            dvals[static_cast<std::size_t>(i)] = (f - 1.0) * c;
            loss[static_cast<std::size_t>(i)] =
                pop[static_cast<std::size_t>(s)] * (1.0 - f * f);
            ses_vk::Engine::McwfTerm t{};
            if (fused_ok &&
                atom_.mcwf_term(s, dvals[static_cast<std::size_t>(i)], &t)) {
                terms.push_back(t);
            } else {
                fused_ok = false;
            }
        }
        bool damped = false;
        double damp_loss = 0.0;  // norm removed by H_eff (NOT the absorber)
        if (n_apply > 0 && fused_ok &&
            engine_.mcwf_axpy(terms, atom_.radial_grid().h(),
                              atom_.radial_grid().rmax,
                              atom_.radial_grid().n)) {
            // Fused fast path: one dispatch for the whole damp set.
            damped = true;
            for (int i = 0; i < n_apply; ++i) {
                damp_loss += loss[static_cast<std::size_t>(i)];
            }
        } else {
            // Fallback: the per-state synth -> axpy chain (scratch reuse).
            if (mcwf_scratch_ < 0) {
                mcwf_scratch_ = engine_.create_scratch_state();
            }
            for (int i = 0; i < n_apply; ++i) {
                const int s = order[static_cast<std::size_t>(i)];
                const std::complex<double> d =
                    dvals[static_cast<std::size_t>(i)];
                if (mcwf_scratch_ >= 0 &&
                    atom_.synth_over(engine_, mcwf_scratch_, s)) {
                    engine_.add_state_into_psi(mcwf_scratch_, d.real(),
                                               d.imag());
                    damp_loss += loss[static_cast<std::size_t>(i)];
                    damped = true;
                }
            }
        }
        if (damped) {
            const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
            if (!(np.sum > 0.0)) {
                norm_baseline_ -= damp_loss;  // the next tally must not count it
                return;
            }
            // Ionization tally: back out the known H_eff loss so this renorm
            // launders only the damping, not absorbed flux.
            if (absorber_on_ && norm_baseline_ > 0.0) {
                bound_survival_ *= ses::bound_survival_ratio(
                    np.sum, damp_loss, norm_baseline_);
            }
            engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)));
            norm_baseline_ = 1.0;
        }
    }

    // One real-time step batch: propagate (driven/magnetic/plain), absorb, then
    // title-cadence readouts and trials. Overrides the base batch wholesale
    // (run_pending_batches dispatches here).
    void run_real_time_batch() override {
        if (gpu_title_due_) {
            // GPU-reduced norm+peak (2 KB readback), taken BEFORE enqueueing
            // new steps so the implicit sync waits on long-finished work.
            const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
            norm_display_ = np.sum;
            if (np.peak > 0.0) {
                peak_ = np.peak;  // brightness tracks the cloud
            }
            // Absorbed-flux tally BEFORE the renorm below, which would otherwise
            // pump the lost norm back into the cloud. Signed ratio: fp32 drift
            // cancels as a zero-mean walk.
            if (absorber_on_ && np.sum > 0.0 && norm_baseline_ > 0.0) {
                bound_survival_ *=
                    ses::bound_survival_ratio(np.sum, 0.0, norm_baseline_);
            }
            // fp32 drift renorm: the split-operator is unitary in exact
            // arithmetic; pinning norm=1 removes numerical decay.
            if (np.sum > 0.0 && std::abs(np.sum - 1.0) > 1e-4) {
                engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)));
                norm_baseline_ = 1.0;
            } else if (np.sum > 0.0) {
                norm_baseline_ = np.sum;
            }
            // Semiclassical radiated power, d_ddot = <grad V> + E0 cos(w t) e
            // (GPU mean-force reduction, 4 KB readback; the drive is a kick,
            // not in its V); ~0 for a stationary eigenstate.
            const double e_t =
                laser_pol_ == LaserPol::Off
                    ? 0.0
                    : laser_e0_ * std::cos(laser_omega_ * sim_time());
            radiated_power_ =
                fields_.b_active()
                    ? std::numeric_limits<double>::quiet_NaN()
                    : ses::larmor_power(engine_.mean_force() +
                                        e_t * laser_axis());
        }
        // Only Cloud draws the display volume; the way back to it rewrites it.
        const ses_vk::StepFlags flags{
            .absorb = absorber_on_, .bridge = mode_ == BaseViewMode::Cloud};
        if (laser_pol_ != LaserPol::Off) {
            // Same clock that credits gpu_time_, so the carrier phase cos(w t)
            // stays continuous across batches/pauses.
            const ses::DipoleDrive d{laser_axis(), laser_e0_, laser_omega_};
            engine_.driven_step(d, sim_time(), sim_.dt(),
                                pending_gpu_steps_, flags);
        } else if (fields_.b_active()) {
            // Minimal-coupling magnetic step: static E + diamagnetic already
            // folded into the half-potential; the paramagnetic L_axis is the
            // exact three-shear rotation. The half-angle carries B's sign, so
            // -B precesses the other way.
            engine_.magnetic_step(fields_.b_axis,
                                  0.5 * fields_.b * (0.5 * sim_.dt()),
                                  pending_gpu_steps_, flags);
        } else {
            // Static E-field (if any) is folded into the half-potential, so a
            // plain step polarizes / field-ionizes correctly. ASYNC: the batch
            // overlaps this frame's render (which samples the PREVIOUS volume);
            // next frame's run_frame waits and flips.
            engine_.step_async(pending_gpu_steps_, flags);
        }
        // Time credited where steps EXECUTE, so a stalled paint cannot desync
        // the clock from the state.
        gpu_time_ += pending_gpu_steps_ * sim_.dt();

        // The readouts below consume POST-step psi on the batch's own queue:
        // host-wait first -- same-queue submission order carries no memory
        // dependency.
        if (gpu_title_due_) {
            engine_.wait_async();
        }
        // Orbital-free populations: ONE deposit on the post-step psi, shared by
        // the decay and laser readouts this tick; a failed one feeds neither.
        const bool projected =
            gpu_title_due_ && proj_ready_ &&
            ((decay_on_ && !atom_.channels().empty()) ||
             laser_pol_ != LaserPol::Off) &&
            engine_.project_psi();

        // Frequency-resolved collective trials on the TITLE cadence (base
        // run_collective_decay_trial): each photon's frequency GROUP is the
        // environment's energy measurement; within a group the collapse is
        // the coherent (n, lambda)-conditioned superposition, and chains
        // re-condition analytically inside the interval. Skips the stable 1s
        // in the projection (first_state = 1).
        if (decay_on_ && !atom_.channels().empty()) {
            decay_accum_dt_ += pending_gpu_steps_ * sim_.dt();
            if (gpu_title_due_) {
                assert(proj_ready_);  // trials read the project_psi deposit
                if (!projected) {
                    skip_decay_trial();
                } else {
                    std::array<double, kNumStates> pop{};
                    const DecayTrialResult r =
                        run_collective_decay_trial(atom_, 1, pop.data());
                    if (!r.jumped && mcwf_damping_ &&
                        laser_pol_ == LaserPol::Off) {
                        // No photon this interval: MCWF no-jump evolution
                        // (H_eff). Skipped after a jump (projected amplitudes
                        // stale post-collapse) and while the laser drives
                        // (display-accelerated gammas would swamp the
                        // coherent flop).
                        apply_mcwf_damping(pop, r.trial_dt);
                    }
                }
            }
        }

        // Title-cadence populations (and the Rabi peak the selftest asserts
        // on), read off that deposit. A tick without a deposit reads NaN
        // (unknown); the peak keeps its value.
        if (laser_pol_ != LaserPol::Off && gpu_title_due_ &&
            manifold_ready()) {
            if (projected) {
                pop_excited_ = atom_.project_population(engine_, kP2Z);
                pop_ground_ = atom_.project_population(engine_, kS1);
                rabi_peak_ = std::max(rabi_peak_, pop_excited_);
            } else {
                pop_excited_ = std::numeric_limits<double>::quiet_NaN();
                pop_ground_ = pop_excited_;
            }
        }
    }

    // Off the GPU path (lost device, failed table upload): disarm the modes
    // that only run there, as the CPU-meshing fallback in toggle_view_mode
    // does -- their toggles return early once !gpu_ok_, so they could never
    // be cleared and their labels would stick. The base clears decay_on_.
    // On a live device the resident states go back too: the deflation set of
    // an excited relax (up to four fields) and the jump synthesis scratch.
    void after_leaving_gpu(bool device_alive) override {
        if (stepping_ == BaseStepping::RelaxingExcited) {
            stepping_ = BaseStepping::Relaxing;  // deflation is GPU-only
        }
        laser_pol_ = LaserPol::Off;
        clear_fields();
        if (device_alive) {
            free_deflation_buffers();
            if (mcwf_scratch_ >= 0) {
                engine_.release_state(mcwf_scratch_);
            }
        }
        // Lost device: forgotten, not released (a release would wait on it).
        relax_deflate_.clear();
        mcwf_scratch_ = -1;
    }

    // One imaginary-time batch: renormalized every step; the ITP estimator gives
    // the convergence readout free. The excited flavor deflates states below the
    // target.
    void run_relax_batch() override {
        const ses_vk::Engine::RelaxStats stats =
            (stepping_ == BaseStepping::RelaxingExcited &&
             !relax_deflate_.empty())
                ? engine_.relax_deflated_step(relax_deflate_,
                                              pending_gpu_steps_)
                : engine_.relax_step(pending_gpu_steps_);
        relax_energy_display_ = stats.energy;
        if (stepping_ == BaseStepping::Relaxing) {
            record_cooled_1s(stats.energy);
        }
        if (stats.peak > 0.0) {
            peak_ = stats.peak;
        }
        norm_display_ = 1.0;  // pinned by per-step renormalization

        // Auto-complete: when the ITP energy plateaus (base poll), return to
        // real time so the lifetimes act.
        if (relax_plateau_poll(stats.energy)) {
            std::fprintf(stderr,
                         "relax: auto-complete -> real time (E=%.6f Ha, "
                         "t=%.1f au)\n",
                         stats.energy, sim_.time() + gpu_time_);
            leave_relax();  // fresh preparation
            free_deflation_buffers();
            drop_relax_tables();
        }
    }

    // Launcher for the excited relaxation demos (keys 3/4). FOOTGUN: deflate
    // EVERY state below the target -- with only 1s removed, fp32 parity
    // leakage grows exponentially until the on-screen "2s" morphs into 2p.
    // make_seed() is called only once the relax is certain to start: the
    // seed is a 268 MB field, and a refused key 3/4 (no GPU, atlas still
    // building, no manifold) used to build it first and stall for nothing.
    template <class MakeSeed>
    void start_excited_relax(MakeSeed&& make_seed, const char* label,
                             bool deflate_p_triplet) {
        if (!gpu_ok_ || solving() || !manifold_ready()) {
            return;  // deflation runs on the GPU path only; view untouched
        }
        force_cloud_view();  // ahead of the tables: they get the freed VRAM
        if (!prepare_relax(kBindingN2)) {
            return;
        }
        // Deflation set: OWNED transient fp32 buffers, freed at auto-complete /
        // reset / next relaxation.
        free_deflation_buffers();
        // EVERY lower state must make it into the set (see FOOTGUN above): a
        // failed synth (-1, e.g. a 134 MB VRAM miss) would silently deflate
        // nothing and keys 3/4 would cool toward 1s under a 2s/2p label.
        const auto deflate = [this](int state) {
            const int h = atom_.synth_transient(engine_, state);
            relax_deflate_.push_back(h);
            return h >= 0;
        };
        const bool complete =
            deflate(kS1) && (!deflate_p_triplet ||
                             (deflate(kP2X) && deflate(kP2Y) && deflate(kP2Z)));
        if (!complete) {
            std::fprintf(stderr, "relax: deflation state synth failed -- %s "
                                 "relax not started\n",
                         label);
            free_deflation_buffers();
            refuse_relax();  // the one it replaces lost its set and tables
            if (!decay_on_) {
                drop_relax_tables();
            }
            return;
        }
        sim_.set_psi(make_seed());
        cpu_is_truth_ = true;
        relax_label_ = label;
        relax_plateau_ = 0;
        relax_prev_energy_ = 0.0;
        stepping_ = BaseStepping::RelaxingExcited;
        title_dirty_ = true;
    }

    ses::Field3D make_axis_odd_seed(int axis) const {  // 0 = x, 1 = y, 2 = z
        const ses::Grid3D& g = sim_.grid();
        ses::Field3D seed{g};
        ses::parallel_for_each_cell(g, [&](int i, int j, int k) {
            const double c[3] = {g.x.coord(i), g.y.coord(j), g.z.coord(k)};
            const double env = std::exp(
                -(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) / (4.0 * 2.0 * 2.0));
            seed(i, j, k) = std::complex<double>{c[axis] * env, 0.0};
        });
        ses::normalize(seed);
        return seed;
    }

    // Rebuild the GPU half-potential: V + E z (Stark) + (B^2/8) rho_perp^2
    // (diamagnetic) -- both diagonal, so folding in is exact; magnetic_step adds
    // only the paramagnetic rotation.
    void upload_field_tables() {
        if (!gpu_ok_) {
            return;
        }
        // An in-flight async batch reads v_buf_; upload_raw's copy has no
        // transfer-vs-compute ordering against it -- drain first.
        engine_.wait_async();
        // Memo: sliders re-fire every drag frame and reset calls with 0/0 --
        // skip the 67 MB upload when nothing changed. A field's axis only
        // matters while that field is on (an axis click at zero field would
        // otherwise re-upload the same V and drop the relax tables).
        const bool e_same =
            fields_.e0 == uploaded_e0_ &&
            (!fields_.e_active() || fields_.e_axis == uploaded_e_axis_);
        const bool b_same =
            fields_.b == uploaded_b_ &&
            (!fields_.b_active() || fields_.b_axis == uploaded_b_axis_);
        if (e_same && b_same) {
            return;
        }
        std::vector<double> v = sim_.potential();
        if (fields_.e_active()) {
            // Uniform E along the chosen axis (ses::tilted_potential: odd in
            // E, contract-tested).
            v = ses::tilted_potential(std::move(v), sim_.grid(), fields_.e0,
                                      fields_.e_axis);
        }
        if (fields_.b_active()) {
            // The core diamagnetic term (perpendicular to the field axis).
            v = ses::diamagnetic_potential(std::move(v), sim_.grid(), fields_.b,
                                           fields_.b_axis);
        }
        // The Ehrenfest mean force reads this same buffer, so a stationary
        // state keeps <grad V> = 0 with fields on (no fake Larmor power). On
        // upload failure fall back to CPU; commit the memo only on success so
        // a retry is not blocked.
        if (!engine_.set_potential(v)) {
            std::fprintf(stderr, "engine: field-table upload failed -- "
                                 "falling back to CPU stepping\n");
            ensure_cpu_current();  // pull the GPU psi down first
            leave_gpu_path();  // sim_ is now the only stepped state
            return;
        }
        uploaded_e0_ = fields_.e0;
        uploaded_b_ = fields_.b;
        uploaded_e_axis_ = fields_.e_axis;
        uploaded_b_axis_ = fields_.b_axis;
        // Resident relax/flush tables are the old V's; a relax that goes on
        // (field back to 0, axis click) gets the new ones.
        std::vector<double>().swap(v_relax_);
        drop_relax_tables();
        if (stepping_ != BaseStepping::RealTime && !ensure_relax_tables()) {
            leave_relax();
        }
    }

    // Field-dressed relax target: imaginary time with E/B on must cool to the
    // POLARIZED / diamagnetically-squeezed ground, not the bare one. The E
    // tilt saturates (relax_tilted_potential). Built on demand.
    const std::vector<double>& relax_potential() const override {
        if (!fields_.any_active()) {
            return sim_.potential();
        }
        if (v_relax_.empty()) {
            v_relax_ = ses::diamagnetic_potential(
                relax_tilted_potential(sim_.potential(), sim_.grid(),
                                       fields_.e0, fields_.e_axis,
                                       relax_binding_),
                sim_.grid(), fields_.b, fields_.b_axis);
        }
        return v_relax_;
    }

    // The relax target's binding energy sets where the E tilt saturates.
    void set_relax_binding(double binding) {
        if (binding == relax_binding_) {
            return;
        }
        relax_binding_ = binding;
        if (fields_.e_active()) {
            std::vector<double>().swap(v_relax_);
            drop_relax_tables();
        }
    }

    // Relax tables for a target of this binding energy. False = none, and a
    // relax in progress has ended.
    bool prepare_relax(double binding) {
        set_relax_binding(binding);
        if (ensure_relax_tables()) {
            return true;
        }
        refuse_relax();
        return false;
    }
    void refuse_relax() {
        leave_relax();
        set_relax_binding(kBindingN1);
    }

    // E and B act on the GPU path only; before init_compute a value waits for
    // its upload.
    bool fields_act() const { return gpu_ok_ || !compute_attempted_; }
    void clear_fields() {
        fields_.e0 = 0.0;
        fields_.b = 0.0;
        std::vector<double>().swap(v_relax_);
    }

    // Free the transient deflation buffers (synthesized at relax-start; a
    // failed synth's -1 is a no-op for release_state).
    void free_deflation_buffers() {
        for (int b : relax_deflate_) {
            engine_.release_state(b);
        }
        relax_deflate_.clear();
    }

    // Advance the atlas build one chunk per paint: synthesize + show one orbital
    // (montage); after the last, build the channel table and resume the
    // wavepacket.
    void run_atlas_chunk() {
        if (montage_hold_ > 0) {
            --montage_hold_;
            return;
        }
        if (synth_next_ < kNumStates) {
            const int idx = synth_next_;
            ++synth_next_;
            if (!atom_.radial_ready()) {
                atlas_done_ = true;  // no radial solve: fall back to CPU
                leave_gpu_path();
                return;
            }
            // Synthesize into a TRANSIENT fp32 buffer: capture norm, SHOW
            // (montage), audit, then FREE -- one orbital resident at a time.
            double pk = 0.0;
            const TransientState buf(atom_, engine_, idx, &pk);
            if (!buf) {
                atlas_done_ = true;  // GPU buffer alloc failed: fall back to CPU
                leave_gpu_path();
                return;
            }
            engine_.copy_into_psi(buf.get());  // show (fp32)
            // h-audit: cross-check 1D radial energy vs 3D spectral <H> for the
            // resolution-critical 1s and box-critical 4s/5s/6s -- the only CPU
            // readbacks.
            if (idx == kS1 || idx == k4S || idx == k5S || idx == k6S) {
                if (!engine_.readback(readback_buf_)) {
                    std::fprintf(stderr, "atlas: GPU readback FAILED (device-lost "
                                 "/ submit error) -- giving up on the GPU atlas\n");
                    atlas_done_ = true;
                    leave_gpu_path();
                    return;
                }
                const double e_grid =
                    ses::mean_energy(field_from_readback(), sim_.potential());
                if (idx == kS1) {
                    grid_energy_1s_ = e_grid;  // the laser's true (grid) resonance
                }
                std::fprintf(stderr,
                             "atlas: %-8s E_radial = %.6f Ha   <H>_grid = %.6f Ha\n",
                             kStateSpec[idx].name, atom_.state_energy(idx), e_grid);
            } else {
                std::fprintf(stderr, "atlas: %-8s E_radial = %.6f Ha\n",
                             kStateSpec[idx].name, atom_.state_energy(idx));
            }
            if (pk > 0.0) {
                peak_ = pk;
            }
            write_display_texture();
            volume_dirty_ = false;
            montage_hold_ = kAtlasMontageFrames;
            if (synth_next_ >= kNumStates) {
                // Channel table: factorized radial x constexpr angular --
                // instant, so the finale follows the last montage frame with no
                // dipole pause.
                atom_.build_channel_table();
                atom_.finalize_channel_table(kBaseGammaDisplay);
                atlas_done_ = true;
                seed_bound_superposition();  // the demo starts bound
                title_dirty_ = true;
            }
            return;
        }
    }

    // Seed psi with a random complex superposition of the WHOLE tracked n<=6
    // manifold (91 bound states). The diffuse n=6 (<r>~54 a0) reaches the +-70
    // absorber, so a few percent slowly ionizes with no laser -- deliberate,
    // not a bug. Cross-shell beats evolve the density (fastest 1s-2p, T~17 au).
    void seed_bound_superposition() {
        if (!gpu_ok_ || !atom_.radial_ready()) {
            cpu_is_truth_ = true;  // fallback: resume the CPU packet
            return;
        }
        // Complex-Gaussian coefficients = uniform on the state sphere after
        // renorm (superpose_into_psi folds the anchor phase out).
        std::normal_distribution<double> gauss(0.0, 1.0);
        std::array<std::complex<double>, kNumStates> c{};
        for (auto& z : c) {
            z = std::complex<double>{gauss(rng_), gauss(rng_)};
        }
        if (!superpose_manifold(c)) {
            cpu_is_truth_ = true;  // fallback: resume the CPU packet
            return;
        }
        new_state();  // fresh preparation
        write_display_texture();
        volume_dirty_ = false;
    }

    // Whole-manifold convenience: states = 0..kNumStates-1.
    bool superpose_manifold(
        const std::array<std::complex<double>, kNumStates>& c) {
        std::array<int, kNumStates> idx{};
        std::iota(idx.begin(), idx.end(), 0);
        return superpose_into_psi(atom_, idx, c);
    }

    // ---- collective-decay scene hooks (base flush_collapse_error /
    // run_collective_decay_trial; parity pinned by vkcheck's collapse-flush
    // check) ----

    // Flush skipped while the laser drives.
    bool collapse_flush_allowed() const override {
        return laser_pol_ == LaserPol::Off;
    }
    int ground_flush_index() const override { return kS1; }
    void after_collapse_flush(int target, double energy) override {
        if (target == kS1) {
            record_cooled_1s(energy);
        }
    }
    // The laser's preferred resonance reference: the field-free grid 1s.
    void record_cooled_1s(double energy) {
        if (!fields_.any_active() && energy < kCooled1sMaxE) {
            cooled_1s_e_ = energy;
        }
    }
    void on_decay_jump(const ses::IntervalJump& j) override {
        // Spectrometer record: the photon carried exactly the group's line
        // energy.
        spectro_ev_.push_back(j.gap_e * kHaToEv);
        const char* name =
            (j.dominant_to >= 0 && j.dominant_to < kNumStates)
                ? kStateSpec[static_cast<std::size_t>(j.dominant_to)].name
                : "?";
        last_jump_ = strf("{:.2f} eV -> {}", j.gap_e * kHaToEv, name);
        std::fprintf(stderr, "decay: jump %s (photon #%lld, t=%.1f au)\n",
                     last_jump_.c_str(), photon_count_,
                     sim_.time() + gpu_time_);
    }

    // ensure_relax_tables: BaseDirector's (relax_dtau() hook == kBaseRelaxDtau).
    void drop_relax_tables() { engine_.release_relax_tables(); }

    // BaseDirector hooks: remake_simulation() is never reached here (the
    // base callers are overridden); scene_name() feeds the title.
    ses::WavepacketSimulation remake_simulation() const override {
        return make_simulation();
    }
    const char* scene_name() const override {
        return "Electron near a hydrogen nucleus";
    }

    // ---- hydrogen-only state (base holds the shared members) ----
    bool mcwf_damping_ = true;  // no-jump H_eff damping between jumps
    int mcwf_scratch_ = -1;     // reused synthesis buffer (see synth_over)
    bool pending_energy_measure_ = false;  // Key E: serviced in run_frame

    // Tracked atom: radial solve, synthesis, E1 channel table; engine-backed
    // calls pass engine_ explicitly.
    ses_shell::AtomModel atom_;
    bool proj_ready_ = false;  // static projection index uploaded

    // Absorbed-flux bookkeeping: 1 - bound_survival_ is the cumulative escaped
    // fraction; any collapse/prep resolves it.
    double bound_survival_ = 1.0;
    double norm_baseline_ = 1.0;  // norm at the last tally/renorm point

    // Last field values whose tables reached the GPU (upload memo); engine
    // starts at 0/0.
    double uploaded_e0_ = 0.0;
    double uploaded_b_ = 0.0;
    int uploaded_e_axis_ = 2;
    int uploaded_b_axis_ = 2;

    // Partial-measurement bookkeeping (n-shell / l / m buttons).
    PartialBasis pending_partial_ = PartialBasis::None;
    int last_partial_outcome_ = kPartialOutcomeNone;  // sampled n, l, or m

    // relax_potential()'s cache while a field is on (empty = to be built).
    mutable std::vector<double> v_relax_;
    double relax_binding_ = kBindingN1;  // of the relax in progress, else 1s

    // Quantum-jump bookkeeping (decay/flash/measure state lives in base).
    int last_measured_index_ = -2;  // last energy-measurement outcome
    std::string relax_label_ = "2p";
    std::vector<int> relax_deflate_;  // RelaxingExcited deflation set (owned)

    // Startup atlas build (radial solve + synthesis, chunked in paint).
    int synth_next_ = 0;  // cursor into kStateSpec (kNumStates = done)
    int montage_hold_ = 0;
    bool atlas_done_ = false;
    std::vector<double> spectro_ev_;  // emitted photon energies (eV)

    // Laser (resonant dipole drive) bookkeeping.
    LaserPol laser_pol_ = LaserPol::Off;
    double laser_omega_ = 0.0;
    double laser_e0_ = 0.0;
    // Static uniform E / B: SIGNED magnitude + axis each (either direction is
    // a real field; FieldControl, tests/field_control_test.cpp).
    FieldControl fields_;
    double grid_energy_1s_ = 0.0;  // <H>_grid of 1s from the h-audit; the
                                   // laser drives THIS resonance (cusp gap)
    double cooled_1s_e_ = 0.0;  // field-free ITP <H> of 1s; 0 = none yet
    double pop_ground_ = 0.0;
    double pop_excited_ = 0.0;
    double rabi_peak_ = 0.0;  // max P(2pz) since the laser came on

};

}  // namespace ses_shell
