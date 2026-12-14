module;
#include <cstddef>
#include <complex>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string_view>
#include <vector>
export module ses.scenario.atom_model;
export import ses.scenario.manifold_spec;
export import ses.vk.engine;
export import ses.radial;
export import ses.decay;
import ses.emission;
import ses.harmonics;


// Tracked-manifold model for a central potential: radial solve, on-demand
// eigenstate synthesis (no resident atlas), and the E1 decay channel table.
// Any central scene passes its own spec + radial potential.


export namespace ses_shell {

// Radial solve resolutions: box-grid samples for the hydrogen manifold, plus
// the free-atom reference grid (r to 600 a0 holds n = kFreeAtomNMax).
constexpr int kAtomRadialSamples = 5119;
constexpr double kFreeAtomRMax = 600.0;  // a0
constexpr int kFreeAtomRadialSamples = 14999;
constexpr int kFreeAtomNMax = 10;
static_assert(kOrbitalLetters.size() >= std::size_t{kFreeAtomNMax});

// Free hydrogen levels to n = kFreeAtomNMax, solved once per process (~0.4 s).
// FOOTGUN: not inline -- MSVC duplicates an inline module function's static.
const std::vector<ses::LevelInfo>& free_hydrogen_levels() {
    static const std::vector<ses::LevelInfo> levels = [] {
        const ses::RadialGrid rg{kFreeAtomRMax, kFreeAtomRadialSamples};
        std::vector<double> v(static_cast<std::size_t>(rg.n));
        for (int i = 0; i < rg.n; ++i) {
            v[static_cast<std::size_t>(i)] = -1.0 / rg.r(i);
        }
        return ses::bound_level_table(rg, v, kFreeAtomNMax);
    }();
    return levels;
}

class AtomModel {
public:
    // SPEC CONVENTION: index 0 is the ground state; the p_z-like state sits at
    // kP2Z (source of the laser drive strength).
    void solve_radial_manifold(const ses::RadialGrid& rg,
                               const std::vector<double>& vr,
                               const StateSpec* states, int n_states,
                               const RadialLevelSpec* levels, int n_levels) {
        assert(n_states <= kNumStates && n_levels <= kNumLevels);
        spec_ = states;
        n_states_ = n_states;
        radial_grid_ = rg;
        for (int lev = 0; lev < n_levels; ++lev) {
            const ses::RadialState st = ses::radial_eigenstate(
                radial_grid_,
                ses::radial_hamiltonian(radial_grid_, vr, levels[lev].l),
                levels[lev].k);
            radial_u_[static_cast<std::size_t>(lev)] = st.u;
            radial_energy_[static_cast<std::size_t>(lev)] = st.energy;
        }
        radial_ready_ = true;
    }

    int n_states() const { return n_states_; }
    const StateSpec& spec(int i) const {
        return spec_[static_cast<std::size_t>(i)];
    }

    // Hydrogen: bare -1/r manifold + a free-atom E1 lifetime table (to stderr).
    void solve_radial_atom(double r_box) {
        const ses::RadialGrid rg{r_box, kAtomRadialSamples};
        std::vector<double> v(static_cast<std::size_t>(rg.n));
        for (int i = 0; i < rg.n; ++i) {
            v[static_cast<std::size_t>(i)] = -1.0 / rg.r(i);  // r=(i+1)h>0
        }
        solve_radial_manifold(rg, v, kStateSpec, kNumStates, kLevelSpec,
                              kNumLevels);

        const std::vector<ses::LevelInfo>& table = free_hydrogen_levels();
        std::fprintf(stderr,
                     "spectrum: free hydrogen atom (true -1/r), ALL %d bound levels to "
                     "n = %d (E1 lifetimes from our radial engine)\n",
                     static_cast<int>(table.size()), kFreeAtomNMax);
        for (const ses::LevelInfo& e : table) {
            std::fprintf(stderr,
                         "spectrum: %2d%c  E = %11.6f Ha   tau = %.3e au (%.3e ns)%s\n",
                         e.n, kOrbitalLetters[static_cast<std::size_t>(e.l)],
                         e.energy, e.lifetime,
                         e.lifetime * ses::kAuToSec * 1e9,
                         e.lifetime == 0.0 ? "  [E1-stable]" : "");
        }
    }

    bool radial_ready() const { return radial_ready_; }
    const ses::RadialGrid& radial_grid() const { return radial_grid_; }

    double state_energy(int idx) const {
        return radial_energy_[static_cast<std::size_t>(
            spec_[static_cast<std::size_t>(idx)].level)];
    }

    // Normalized <n|psi> from the last project_psi() pass (MCWF no-jump damping
    // consumes it); cold norm: assert, 0 under NDEBUG (norm_warm); else NaN
    // after a failed pass.
    std::complex<double> project_state_amplitude(const ses_vk::Engine& engine,
                                                 int idx) const {
        const StateSpec& sp = spec_[static_cast<std::size_t>(idx)];
        const double n2 = state_norm2_[static_cast<std::size_t>(idx)];
        if (!norm_warm(idx, n2)) {
            return {};
        }
        return engine.project_amplitude(
                   radial_u_[static_cast<std::size_t>(sp.level)], sp.l, sp.m) /
               std::sqrt(n2);
    }

    // |<n|psi>|^2 from the last project_psi() pass (cold norm: assert, 0 under
    // NDEBUG; else NaN after a failed pass); the 1-D radial dot
    // grid-normalized to equal the full 3D inner product.
    double project_population(const ses_vk::Engine& engine, int idx) const {
        const StateSpec& sp = spec_[static_cast<std::size_t>(idx)];
        const double n2 = state_norm2_[static_cast<std::size_t>(idx)];
        if (!norm_warm(idx, n2)) {
            return 0.0;
        }
        return std::norm(engine.project_amplitude(
                   radial_u_[static_cast<std::size_t>(sp.level)], sp.l, sp.m)) /
               n2;
    }

    // (TransientState below scopes synth_transient/release_state pairs.)

    // Synthesize idx into a FRESH fp32 buffer (caller frees); captures its grid
    // norm (state_norm2_).
    int synth_transient(ses_vk::Engine& engine, int idx,
                        double* out_peak = nullptr) {
        const std::size_t s = static_cast<std::size_t>(idx);
        const StateSpec& sp = spec_[s];
        const ses_vk::Engine::SynthResult res = engine.synthesize_state(
            radial_u_[static_cast<std::size_t>(sp.level)], sp.l, sp.m,
            radial_grid_.h(), radial_grid_.rmax, radial_grid_.n);
        if (res.handle >= 0) {
            state_norm2_[s] = res.norm2;
            if (out_peak != nullptr) {
                *out_peak = res.peak;
            }
        }
        return res.handle;
    }

    // Fused-MCWF term for state idx, coeff d. False if the norm cache is cold
    // (caller falls back to synth_over).
    bool mcwf_term(int idx, std::complex<double> d,
                   ses_vk::Engine::McwfTerm* out) const {
        const std::size_t s = static_cast<std::size_t>(idx);
        const StateSpec& sp = spec_[s];
        const double n2 = state_norm2_[s];
        if (n2 <= 0.0) {
            return false;
        }
        *out = {&radial_u_[static_cast<std::size_t>(sp.level)], sp.l, sp.m,
                d.real(), d.imag(), 1.0 / std::sqrt(n2)};
        return true;
    }

    // Re-synthesize idx into an existing scratch buffer (MCWF fallback): no
    // device-idle + realloc per state.
    bool synth_over(ses_vk::Engine& engine, int handle, int idx) {
        const std::size_t s = static_cast<std::size_t>(idx);
        const StateSpec& sp = spec_[s];
        const ses_vk::Engine::SynthResult res = engine.synthesize_state_over(
            handle, radial_u_[static_cast<std::size_t>(sp.level)], sp.l, sp.m,
            radial_grid_.h(), radial_grid_.rmax, radial_grid_.n);
        if (res.handle < 0) {
            return false;
        }
        state_norm2_[s] = res.norm2;
        return true;
    }

    // Factorized E1: dipole = (1D radial integral, cached per level pair) x
    // (constexpr tesseral strength, ses.harmonics); no GPU pass. gap > 1e-3
    // skips degenerate intra-shell channels; |dl|=1 and the tesseral m rules
    // are hard zeros of tesseral_e1_sq.
    void build_channel_table() {
        channels_.clear();
        std::array<std::array<double, kNumLevels>, kNumLevels> rint{};
        std::array<std::array<bool, kNumLevels>, kNumLevels> have{};
        for (int from = 0; from < n_states_; ++from) {
            const StateSpec& sf = spec_[from];
            for (int to = 0; to < n_states_; ++to) {
                const StateSpec& st = spec_[to];
                const double gap = state_energy(from) - state_energy(to);
                if (gap <= 1e-3) {
                    continue;
                }
                const double angular =
                    ses::tesseral_e1_sq(st.l, st.m, sf.l, sf.m);
                if (angular == 0.0) {
                    continue;
                }
                const std::size_t lf = static_cast<std::size_t>(sf.level);
                const std::size_t lt = static_cast<std::size_t>(st.level);
                if (!have[lf][lt]) {
                    rint[lf][lt] = ses::radial_dipole_integral(
                        radial_grid_, radial_u_[lt], radial_u_[lf]);
                    have[lf][lt] = true;
                }
                const double r = rint[lf][lt];
                channels_.push_back(ShellChannel{
                    from, to, ses::einstein_a(gap, r * r * angular), 0.0, r});
                if (from == kP2Z && to == kS1) {
                    // Laser E0 drive strength |<1s|z|2p_z>| = |R| sqrt(1/3).
                    dipole_z_ = std::abs(r) *
                                std::sqrt(ses::tesseral_e1_axis_sq(2, 0, 0, 1, 0));
                }
            }
        }
    }

    // Frequency-grouped collective view: signed per-axis amplitudes
    // m = rint x tesseral_e1_axis, gap from the level energies, display-rate
    // scale k = gamma_display / |m|^2 (ses::group_by_gap consumes this).
    std::vector<ses::GroupedChannel> grouped_channels() const {
        std::vector<ses::GroupedChannel> out;
        out.reserve(channels_.size());
        for (const ShellChannel& ch : channels_) {
            const StateSpec& sf = spec_[static_cast<std::size_t>(ch.from)];
            const StateSpec& st = spec_[static_cast<std::size_t>(ch.to)];
            const double mx =
                ch.rint * ses::tesseral_e1_axis(0, st.l, st.m, sf.l, sf.m);
            const double my =
                ch.rint * ses::tesseral_e1_axis(1, st.l, st.m, sf.l, sf.m);
            const double mz =
                ch.rint * ses::tesseral_e1_axis(2, st.l, st.m, sf.l, sf.m);
            const double m2 = mx * mx + my * my + mz * mz;
            if (m2 <= 0.0) {
                continue;  // forbidden: no rate scale derivable
            }
            out.push_back(ses::GroupedChannel{
                ses::DipoleChannel{ch.from, ch.to, mx, my, mz},
                state_energy(ch.from) - state_energy(ch.to),
                ch.gamma_display / m2});
        }
        return out;
    }

    bool finalize_channel_table(double gamma_display_target) {
        double a_max = 0.0;
        for (const ShellChannel& c : channels_) {
            a_max = std::max(a_max, c.a_true);
        }
        if (a_max <= 0.0) {
            channels_.clear();
            return false;
        }
        accel_display_ = gamma_display_target / a_max;
        for (ShellChannel& c : channels_) {
            c.gamma_display = c.a_true * accel_display_;
        }
        std::fprintf(stderr, "manifold: display acceleration x%.3e\n", accel_display_);
        for (int s = 0; s < n_states_; ++s) {
            std::fprintf(stderr, "manifold: E(%s) = %.6f Ha\n", spec_[s].name,
                         state_energy(s));
        }
        for (const ShellChannel& c : channels_) {
            std::fprintf(stderr, "manifold: %s -> %s  A = %.3e /au  tau = %.3e au%s\n",
                         spec_[c.from].name, spec_[c.to].name, c.a_true,
                         c.a_true > 0.0 ? 1.0 / c.a_true : 0.0,
                         // angular-forbidden (dl != +-1) channels are never
                         // built; a rate this small is a weak allowed line
                         // (hydrogen 4p-3d) or a radially forbidden one (the
                         // trap's |dN| != 1, e.g. 3p -> 0s)
                         c.a_true < 1e-3 * a_max ? "  [weak/radially forbidden]"
                                                 : "");
        }
        return true;
    }

    const std::vector<ShellChannel>& channels() const { return channels_; }
    double accel_display() const { return accel_display_; }
    double dipole_z() const { return dipole_z_; }

    // Total decay lifetime of a state (sum over channels), TRUE atomic units;
    // nullopt = no open E1 channel (stable/metastable).
    std::optional<double> lifetime_of(int state) const {
        double a_sum = 0.0;
        for (const ShellChannel& c : channels_) {
            if (c.from == state) {
                a_sum += c.a_true;
            }
        }
        return a_sum > 0.0 ? std::optional<double>{1.0 / a_sum} : std::nullopt;
    }

    bool prepare_manifold_cache(ses_vk::Engine& engine,
                                double gamma_display_target) {
        if (!channels_.empty()) {
            return true;
        }
        // Transient: only each state's grid norm (state_norm2_) is kept.
        bool ok = true;
        for (int idx = 0; idx < n_states_ && ok; ++idx) {
            const int h = synth_transient(engine, idx);
            ok = h >= 0;
            if (ok) {
                engine.release_state(h);
            }
        }
        if (!ok) {
            return false;
        }
        build_channel_table();
        return finalize_channel_table(gamma_display_target);
    }

private:
    // Cold state_norm2_ = silently dead projections/rates (a past incident).
    // Debug: assert. Release: one stderr warning, then the zero fallback.
    bool norm_warm(int idx, double n2) const {
        assert(n2 > 0.0 && "state_norm2_ cold: prepare_*/synth must run first");
        if (n2 > 0.0) {
            return true;
        }
        if (!warned_cold_norm_) {
            warned_cold_norm_ = true;
            std::fprintf(stderr,
                         "atom: state_norm2_ cold for state %d -- projections "
                         "read 0 (run prepare_*/synth first)\n",
                         idx);
        }
        return false;
    }

    ses::RadialGrid radial_grid_{};
    // Adopted spec (default hydrogen); arrays are hydrogen-capacity, the first
    // n_states_/n_levels entries are live.
    const StateSpec* spec_ = kStateSpec;
    int n_states_ = kNumStates;

    std::array<std::vector<double>, kNumLevels> radial_u_;
    std::array<double, kNumLevels> radial_energy_{};
    bool radial_ready_ = false;

    // Pre-normalization grid norms (the projection/population normalizer).
    std::array<double, kNumStates> state_norm2_{};

    std::vector<ShellChannel> channels_;
    double accel_display_ = 0.0;
    double dipole_z_ = 0.0;  // |<2p_z| z |1s>|, the laser drive strength
    mutable bool warned_cold_norm_ = false;
};

// Scoped transient state: synthesized on construction, released on scope
// exit -- an early return between use and release cannot leak the VRAM slot.
class TransientState {
public:
    TransientState(AtomModel& atom, ses_vk::Engine& engine, int idx,
                   double* out_peak = nullptr)
        : engine_(&engine),
          buf_(atom.synth_transient(engine, idx, out_peak)) {}
    TransientState(const TransientState&) = delete;
    TransientState& operator=(const TransientState&) = delete;
    ~TransientState() {
        if (buf_ >= 0) {
            engine_->release_state(buf_);
        }
    }
    explicit operator bool() const { return buf_ >= 0; }
    int get() const { return buf_; }

private:
    ses_vk::Engine* engine_;
    int buf_;
};

}  // namespace ses_shell
