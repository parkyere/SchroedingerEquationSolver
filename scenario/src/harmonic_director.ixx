module;
#include <numbers>
#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <optional>
#include <string>
#include <vector>
export module ses.scenario.harmonic_director;
export import ses.scenario.base_director;
import ses.scenario.atom_model;
import ses.photon_display;
import ses.projection;
import ses.measurement;


// 3D isotropic harmonic trap. Central potential -> tracked-manifold applies
// (license: tests/trap_ladder_test.cpp).


export namespace ses_shell {

constexpr double kTrapOmega = 0.25;      // au
constexpr double kTrapBox = 20.0;        // Bohr half-extent
constexpr double kCoherentOffset = 8.0;  // Bohr

// Ladder N = 2k+l <= 3, E = (N + 3/2) w; state order = AtomModel index convention.
inline constexpr RadialLevelSpec kTrapLevels[] = {
    {0, 0}, {1, 0}, {0, 1}, {2, 0}, {1, 1}, {3, 0},
};
inline constexpr int kNumTrapLevels = static_cast<int>(std::size(kTrapLevels));
inline constexpr StateSpec kTrapStates[] = {
    {0, 0, 0, "0s"},
    {1, 1, 1, "1p_x"}, {1, 1, -1, "1p_y"}, {1, 1, 0, "1p_z"},
    {2, 0, 0, "2s"},
    {3, 2, -2, "2d_xy"}, {3, 2, -1, "2d_yz"}, {3, 2, 0, "2d_z2"},
    {3, 2, 1, "2d_zx"}, {3, 2, 2, "2d_x2y2"},
    {4, 1, 1, "3p_x"}, {4, 1, -1, "3p_y"}, {4, 1, 0, "3p_z"},
    {5, 3, -3, "3f_-3"}, {5, 3, -2, "3f_-2"}, {5, 3, -1, "3f_-1"},
    {5, 3, 0, "3f_0"}, {5, 3, 1, "3f_+1"}, {5, 3, 2, "3f_+2"},
    {5, 3, 3, "3f_+3"},
};
inline constexpr int kNumTrapStates = static_cast<int>(std::size(kTrapStates));

// Every level's 2l+1 m values, each once.
inline constexpr bool trap_states_complete() {
    int expected = 0;
    for (const RadialLevelSpec& lev : kTrapLevels) {
        expected += 2 * lev.l + 1;
    }
    for (int i = 0; i < kNumTrapStates; ++i) {
        const StateSpec& s = kTrapStates[i];
        if (s.level < 0 || s.level >= kNumTrapLevels ||
            s.l != kTrapLevels[s.level].l || s.m < -s.l || s.m > s.l) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (kTrapStates[j].level == s.level && kTrapStates[j].m == s.m) {
                return false;
            }
        }
    }
    return kNumTrapStates == expected;
}
static_assert(trap_states_complete());

// Key-5 excite cycle targets.
constexpr int kTrap1PZ = 3;
constexpr int kTrap2S = 4;
constexpr int kTrap2DZ2 = 7;
constexpr int kTrap3PZ = 12;
inline constexpr bool is_trap_state(int idx, int l, int k, int m) {
    const StateSpec& s = kTrapStates[idx];
    return kTrapLevels[s.level].l == l && kTrapLevels[s.level].k == k &&
           s.m == m;
}
static_assert(is_trap_state(kTrap1PZ, 1, 0, 0) &&
              is_trap_state(kTrap2S, 0, 1, 0) &&
              is_trap_state(kTrap2DZ2, 2, 0, 0) &&
              is_trap_state(kTrap3PZ, 1, 1, 0));

// The quanta a ladder state holds.
inline constexpr int trap_quanta(int idx) {
    const RadialLevelSpec& level = kTrapLevels[kTrapStates[idx].level];
    return 2 * level.k + level.l;
}

constexpr int kTrapRadialSamples = 3999;
// Projection-index l cap, derived from the ladder spec (N <= 3 -> f).
inline constexpr int trap_l_max() {
    int m = 0;
    for (const RadialLevelSpec& lev : kTrapLevels) {
        m = lev.l > m ? lev.l : m;
    }
    return m;
}
constexpr int kTrapLMax = trap_l_max();
// Display rate (au^-1) at which one quantum leaves: the ladder's strongest line,
// 3f_0 -> 2d_z2 = 1.8 quanta's worth, goes at kBaseGammaDisplay.
constexpr double kTrapLossRate = kBaseGammaDisplay / 1.8;

class HarmonicDirector final : public BaseDirector {
public:
    HarmonicDirector() : BaseDirector(make()) {}

    bool handle_key(char key) override {
        if (BaseDirector::handle_key(key)) {
            return true;
        }
        switch (key) {
            case '5':
                excite_next();
                return true;
            case 'D':
                toggle_decay();
                return true;
            case 'E':
                measure_energy_now();
                return true;
            default:
                return false;
        }
    }

protected:
    ses::WavepacketSimulation remake_simulation() const override { return make(); }
    const char* scene_name() const override { return "Harmonic trap"; }
    double default_camera_distance() const override { return 45.0; }

    void after_reset() override { pending_measure_ = false; }
    void on_new_state() override { mean_quanta_.reset(); }

    std::string title_suffix() override {
        std::string s = strf("  w = {:.2f} au (T = {:.1f} au, E0 = {:.2f} eV)",
                             kTrapOmega, (2.0 * std::numbers::pi) / kTrapOmega,
                             1.5 * kTrapOmega * kHaToEv);
        if (decay_on_) {
            s += strf("  decay ON: photons {}", photon_count_);
            // Unread while imaginary time cools psi.
            if (mean_quanta_ && stepping_ == BaseStepping::RealTime) {
                s += strf(", <N> = {:.2f}", *mean_quanta_);
            }
        }
        if (!last_measure_.empty()) {
            s += strf("  measured {}", last_measure_.c_str());
        }
        s += "  5=excite D=decay E=measure";
        return s;
    }

    // Key E deferred to run_frame: psi must be quiescent before stepping.
    void service_requests() override {
        if (!pending_measure_) {
            return;
        }
        pending_measure_ = false;
        if (const std::optional<int> got = measure_energy_collapse(atom_)) {
            if (*got >= 0) {
                flush_collapse_error(*got);
                last_measure_ = strf("N = {} (E = {:.2f} eV)", trap_quanta(*got),
                                     atom_.state_energy(*got) * kHaToEv);
            } else {
                // Deficit = untracked bound ladder (N > 3), not continuum.
                last_measure_ = "outside tracked ladder (N > 3)";
            }
            refresh_peak();
            write_display_texture();
        } else {
            cancel_measurement();
        }
        title_dirty_ = true;
    }

    // Photon loss at title cadence. Every gap is w, so one collective operator
    // per photon, conj(e) . a, acts on any state: rung coherences survive and no
    // ladder is asked for.
    void after_step_batch() override {
        if (!decay_on_) {
            return;
        }
        decay_accum_dt_ += pending_gpu_steps_ * sim_.dt();
        if (gpu_title_due_) {
            run_photon_loss_trial(kTrapOmega, kTrapLossRate);
            mean_quanta_ = engine_.mean_quanta(kTrapOmega);
        }
    }

private:
    // Coherent state at ground width (no breathing); harmonic_dynamics_test pins kSigmaGs.
    static ses::WavepacketSimulation make() {
        const ses::Grid1D axis{-kTrapBox, kTrapBox, 256};
        const ses::Grid3D grid{axis, axis, axis};
        const double sigma = 1.0 / std::sqrt(2.0 * kTrapOmega);
        return ses::WavepacketSimulation{ses::WavepacketSimulation::Config{
            .grid = grid,
            .potential = ses::harmonic_potential(grid, kTrapOmega, ses::Vec3d{}),
            .r0 = ses::Vec3d{kCoherentOffset, 0.0, 0.0},
            .sigma = ses::Vec3d{sigma, sigma, sigma},
            .k0 = ses::Vec3d{},
            .dt = 0.04,
        }};
    }

    // Lazy: built on the first 5 / E.
    bool ensure_manifold() {
        if (!use_gpu_path()) {
            return false;
        }
        if (!atom_.radial_ready()) {
            const ses::RadialGrid rg{kTrapBox, kTrapRadialSamples};
            std::vector<double> vr(static_cast<std::size_t>(rg.n));
            for (int i = 0; i < rg.n; ++i) {
                const double r = rg.r(i);
                vr[static_cast<std::size_t>(i)] =
                    0.5 * kTrapOmega * kTrapOmega * r * r;
            }
            atom_.solve_radial_manifold(rg, vr, kTrapStates, kNumTrapStates,
                                        kTrapLevels, kNumTrapLevels);
        }
        if (!proj_ready_) {
            const ses::RadialBinIndex bin_idx =
                ses::build_radial_bin_index(sim_.grid(), atom_.radial_grid());
            proj_ready_ = engine_.set_projection_index(
                bin_idx.sorted_cell, bin_idx.bin_off, atom_.radial_grid().n,
                atom_.radial_grid().h(), kTrapLMax);
            if (!proj_ready_) {
                std::fprintf(stderr, "trap: projection index setup failed -- "
                                     "measurement disabled\n");
                return false;
            }
        }
        return atom_.prepare_manifold_cache(engine_, kBaseGammaDisplay);
    }

    void toggle_decay() {
        if (!decay_on_) {
            if (!use_gpu_path()) {
                return;
            }
            restart_decay_clock();
        }
        decay_on_ = !decay_on_;
        release_idle_relax_tables();
    }

    // The outcome, not the request, ends any relax.
    void measure_energy_now() {
        if (!ensure_manifold()) {
            return;
        }
        pending_measure_ = true;
    }

    void excite_next() {
        if (!ensure_manifold()) {
            return;
        }
        static constexpr int kCycle[] = {kTrap1PZ, kTrap2DZ2, kTrap2S,
                                         kTrap3PZ};
        const int idx = kCycle[static_cast<std::size_t>(excite_cycle_) %
                               std::size(kCycle)];
        if (!put_eigenstate(atom_, idx)) {
            return;
        }
        ++excite_cycle_;
        leave_relax();
        release_idle_relax_tables();
        new_state();
        flush_collapse_error(idx);
        refresh_peak();
        cpu_is_truth_ = false;
        write_display_texture();
        last_measure_.clear();
        title_dirty_ = true;
    }

    ses_shell::AtomModel atom_;
    bool proj_ready_ = false;
    bool pending_measure_ = false;
    std::optional<double> mean_quanta_;  // <N> after the last decay trial
};

}  // namespace ses_shell
