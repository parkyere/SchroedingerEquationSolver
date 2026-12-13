module;
#include <numbers>
#include <utility>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>
#include <atomic>
#include <thread>
#include <optional>
#include <span>
export module ses.scenario.molecule_director;
export import ses.scenario.base_director;
import ses.wavepacket;
import ses.scenario.molecular_seed;
import ses.scenario.state_ladder;
import ses.krylov;
import ses.lcao;
import ses.view_state;
import ses.spheroidal;
import ses.h2plus_atlas_loader;
import ses.rotor;
import ses.observables;
import ses.vec;


// One-electron molecules, fixed Born-Oppenheimer nuclei in a multi-center
// Coulomb landscape. Project rule: bare regularized Coulomb, no soft cores.
// State prep = deflation chain: each state is the dominant Ritz vector of
// e^{-H tau} in the complement of the captured lower ones (restarted Lanczos
// at the Trotter-safe dtau, ses.krylov; spread over frames).
// Physics: tests/molecule_test.cpp, tests/krylov_test.cpp.


namespace ses_shell::mol_detail {

// Non-inline module-linkage helper: compiled once in this module TU (single
// cached atomic), using a small local worker team instead of ses::parallel_for
// so background rotor-cap scanning never holds Pool::region_mutex_ across
// main-thread init_compute() potential and orbital synthesis.
int compute_h2p_j_max(std::stop_token st, double r_min, double r_step,
                      int samples, double mu) {
    static std::atomic<int> cached{0};
    if (const int c = cached.load(std::memory_order_acquire); c > 0) {
        return c;
    }
    std::vector<double> r_slot(static_cast<std::size_t>(samples), 0.0);
    std::vector<double> v_slot(static_cast<std::size_t>(samples), 0.0);
    std::vector<unsigned char> ok_slot(static_cast<std::size_t>(samples), 0);
    std::atomic<int> next{0};
    const auto worker = [&] {
        while (!st.stop_requested()) {
            const int i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= samples) {
                break;
            }
            const double R = r_min + r_step * i;
            const ses::H2plusOrbital o = ses::h2plus_orbital(R, 0, 0, 0);
            if (o.valid) {
                const std::size_t idx = static_cast<std::size_t>(i);
                r_slot[idx] = R;
                v_slot[idx] = o.energy + 1.0 / R;
                ok_slot[idx] = 1;
            }
        }
    };
    const unsigned hc = std::thread::hardware_concurrency();
    const unsigned n_helpers = std::min(3u, hc > 2u ? (hc / 2u - 1u) : 0u);
    {
        std::vector<std::jthread> helpers;
        helpers.reserve(n_helpers);
        for (unsigned t = 0; t < n_helpers; ++t) {
            helpers.emplace_back([&] { worker(); });
        }
        worker();
    }
    if (st.stop_requested()) {
        return 0;
    }
    std::vector<double> r;
    std::vector<double> v;
    for (int i = 0; i < samples; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        if (ok_slot[idx] != 0) {
            r.push_back(r_slot[idx]);
            v.push_back(v_slot[idx]);
        }
    }
    const int jm = ses::rotor_j_max(r, v, mu);
    if (jm > 0) {
        cached.store(jm, std::memory_order_release);
    }
    return jm;
}

}  // namespace ses_shell::mol_detail

export namespace ses_shell {

class MoleculeDirectorBase : public BaseDirector, public MoleculeApi {
public:
    explicit MoleculeDirectorBase(ses::WavepacketSimulation sim)
        : BaseDirector(std::move(sim)) {
        buf_.fill(-1);  // 0 is a VALID gpu state-buffer handle
    }

    MoleculeApi* molecule() override { return this; }

    // ---- MoleculeApi ----
    bool prepared(int k) const override {
        return k >= 0 && k < kStates && prepared_[k];
    }
    double energy(int k) const override {
        return (k >= 0 && k < kStates) ? e_[k] : 0.0;
    }
    void prepare(int k) override {
        if (!gpu_ok_ || k < 0 || k >= kStates) {
            return;
        }
        showing_random_ = false;
        cursor_.request(k);
        if (prepared_[k]) {
            show_cached(k);  // computed before: show it, no re-relax
            return;
        }
        advance_chain();
    }
    // P(|r| < radius) on the CPU truth.
    double containment(double radius) override {
        return probe_psi([radius](const ses::Field3D& psi) {
            const ses::Grid3D& g = psi.grid();
            const double r2 = radius * radius;
            double inside = 0.0;
            double total = 0.0;
            for (int k = 0; k < g.z.n; ++k) {
                const double z = g.z.coord(k);
                for (int j = 0; j < g.y.n; ++j) {
                    const double y = g.y.coord(j);
                    for (int i = 0; i < g.x.n; ++i) {
                        const double x = g.x.coord(i);
                        const double w = std::norm(psi(i, j, k));
                        total += w;
                        if (x * x + y * y + z * z < r2) {
                            inside += w;
                        }
                    }
                }
            }
            return total > 0.0 ? inside / total : 0.0;
        });
    }
    int state_count() const override { return exposed_states(); }
    const char* orbital_label(int k) const override { return orbital_name(k); }
    // P(distance to the nearest heaviest nucleus < radius), CPU truth.
    double core_proximity(double radius) override {
        const std::vector<ses::Vec3d> c = centers();
        const std::vector<double> q = charges();
        double qmax = 0.0;
        for (const double v : q) {
            qmax = std::max(qmax, v);
        }
        std::vector<ses::Vec3d> heavy;
        for (std::size_t n = 0; n < c.size(); ++n) {
            if (q[n] == qmax) {
                heavy.push_back(c[n]);
            }
        }
        return probe_psi([&heavy, radius](const ses::Field3D& psi) {
            return ses::probability_near(psi, heavy, radius);
        });
    }
    // <P_axis> of psi, CPU truth.
    double mirror_parity(int axis) override {
        return probe_psi([axis](const ses::Field3D& psi) {
            return ses::mirror_parity(psi, axis);
        });
    }
    // min over the axes of |<P_axis>|, CPU truth.
    double mirror_purity() override {
        return probe_psi([](const ses::Field3D& psi) {
            double purity = 1.0;
            for (int axis = 0; axis < 3; ++axis) {
                purity = std::min(purity,
                                  std::abs(ses::mirror_parity(psi, axis)));
            }
            return purity;
        });
    }
    // <L_z> (hbar) of psi, CPU truth.
    double mean_lz() override {
        return probe_psi([](const ses::Field3D& psi) {
            return ses::mean_lz(psi);
        });
    }
    // A relax in flight keeps the Cloud view: psi is a work vector for most
    // of it, and the surface buffers went to the relax (start_relax_for).
    void toggle_view_mode() override {
        if (krylov_) {
            return;
        }
        BaseDirector::toggle_view_mode();
    }
    // Key 1 / M mid-relax: no work vector goes into real time.
    void do_set_real_time() override {
        cancel_relax();
        BaseDirector::do_set_real_time();
    }
    void measure_now() override {
        cancel_relax();
        if (!ensure_cpu_current()) {
            return;  // nothing will collapse (the base refuses a stale psi)
        }
        BaseDirector::measure_now();
        cursor_.psi_replaced();  // collapsed packet
        title_dirty_ = true;
    }
    void seed_random() override {
        if (!gpu_ok_) {
            return;
        }
        on_relax_cancelled();
        release_krylov();
        engine_.release_relax_tables();
        cursor_.psi_replaced();
        sim_.set_psi(ses_shell::random_molecular_seed(sim_.grid(),
                                                      rand_seed_++));
        cpu_is_truth_ = true;  // run_frame uploads the seed to the engine
        stepping_ = BaseStepping::RealTime;
        showing_random_ = true;
        title_dirty_ = true;
        stage_active_view();
    }

    double nuclear_repulsion() const override {
        const std::vector<ses::Vec3d> c = centers();
        const std::vector<double> q = charges();
        double acc = 0.0;
        for (std::size_t i = 0; i < c.size(); ++i) {
            for (std::size_t j = i + 1; j < c.size(); ++j) {
                const double dx = c[i].x - c[j].x;
                const double dy = c[i].y - c[j].y;
                const double dz = c[i].z - c[j].z;
                acc += q[i] * q[j] / std::sqrt(dx * dx + dy * dy + dz * dz);
            }
        }
        return acc;
    }
    int geometry() const override { return geom_; }
    double parameter() const override { return param_; }
    void set_geometry(int variant) override {
        geom_ = variant;
        param_ = geometry_parameter(variant);
        apply_geometry();
    }
    void set_parameter(double p) override {
        // ImGui fires every drag frame; an unchanged snapped geometry must not
        // rebuild the 256^3 sim and drop the relax chain.
        const double snapped = clamp_parameter(p);
        if (geom_ == -1 && snapped == param_) {
            return;
        }
        geom_ = -1;  // custom knob value
        param_ = snapped;
        apply_geometry();
    }

    bool handle_key(char key) override {
        if (key == 'S' || key == 's') {
            seed_random();
            return true;
        }
        // Digits 2..9 pick states 0..7; later: panel or benzene E/D. ('2' + k
        // ran on past '9' into ':'..'I' with H2+'s 24 orbitals, swallowing
        // global hotkeys such as F = flow -- the scene sees keys first.)
        if (key >= '2' && key <= '9' && key - '2' < state_count()) {
            prepare(key - '2');
            return true;
        }
        return false;
    }

    int marker_count() const override {
        return static_cast<int>(balls_.size());
    }
    SceneMarker marker(int i) const override {
        return balls_[static_cast<std::size_t>(i)];
    }

    bool awaits_relax(int k) const override {
        const int pend = cursor_.pending();
        if (pend < 0 || k < 0 || k >= kStates) {
            return false;
        }
        const LadderTrack track = rung_track(pend);
        if (rung_sector(pend).has_value()) {
            const std::array<int, kStates> secs = sector_table();
            return sector_awaits_relax(prepared_, secs, track, pend, k);
        }
        return ses_shell::awaits_relax(k, pend, track) &&
               !prepared_[static_cast<std::size_t>(k)];
    }

    // NVI inspection hooks for the initial relaxation wavefunction and D2h
    // mirror sector of rung k.
    ses::Field3D orbital_seed(int k) const { return state_seed(k); }
    std::optional<ses::MirrorSector> orbital_sector(int k) const {
        return rung_sector(k);
    }

protected:
    static constexpr int kStates = 18;  // chain capacity; H2+ lists its atlas
    // V*dtau ~ 0.26 at the Z=6 nucleus cell: Strang fixed points = grid
    // eigenstates (V*dtau >~ 1 is a Trotter artifact, not a state).
    static constexpr double kMolFineDtau = 0.002;

    // ---- scene hooks ----
    virtual int exposed_states() const = 0;
    virtual const char* orbital_name(int /*k*/) const { return ""; }
    virtual std::vector<ses::Vec3d> centers() const = 0;
    // parallel to centers()
    virtual std::vector<double> charges() const {
        return std::vector<double>(centers().size(), 1.0);
    }
    // Deflation-chain seed for state k (H2+ overrides prepare() instead).
    virtual ses::Field3D excited_seed(int /*k*/) const { return ground_seed(); }
    virtual ses::Field3D state_seed(int k) const {
        return k == 0 ? ground_seed() : excited_seed(k);
    }
    virtual double geometry_parameter(int variant) const = 0;
    virtual double clamp_parameter(double p) const = 0;
    virtual void geometry_changed() {}
    virtual ses::KrylovPlan krylov_plan() const {
        ses::KrylovPlan plan;
        plan.step = relax_dtau();
        return plan;
    }
    // Track of rung k: walk, chain order and deflation stay on it.
    virtual LadderTrack rung_track(int /*k*/) const { return {0, kStates}; }
    // z parity rung k's relax keeps (-1 odd, +1 even); 0 = none.
    virtual int rung_z_parity(int /*k*/) const { return 0; }
    // Known D2h mirror sector of rung k (nullopt = full-track deflation).
    virtual std::optional<ses::MirrorSector> rung_sector(int /*k*/) const {
        return std::nullopt;
    }
    virtual void after_state_captured(int k, const ses::Field3D& /*f*/) {
        if (k < cursor_.want) {
            advance_chain();  // keep climbing the requested chain
        } else {
            engine_.release_relax_tables();
        }
    }
    virtual void on_relax_cancelled() {}

    // Effective mirror sector of slot i: once captured (and possibly swapped
    // within an energy-ordered degenerate pair), follows the buffer stored at i.
    std::optional<ses::MirrorSector> effective_sector(int i) const {
        if (i >= 0 && i < kStates &&
            prepared_[static_cast<std::size_t>(i)] &&
            slot_sector_[static_cast<std::size_t>(i)].has_value()) {
            return slot_sector_[static_cast<std::size_t>(i)];
        }
        return rung_sector(i);
    }

    std::array<int, kStates> sector_table() const {
        std::array<int, kStates> out{};
        for (int i = 0; i < kStates; ++i) {
            if (const std::optional<ses::MirrorSector> s = effective_sector(i);
                s.has_value()) {
                out[static_cast<std::size_t>(i)] =
                    mirror_sector_id(s->sx, s->sy, s->sz);
            }
        }
        return out;
    }

    // New geometry, fresh electron: rebuild potential, drop state caches,
    // restart the ground relax.
    void apply_geometry() {
        if (gpu_ok_) {
            engine_.wait_async();
        }
        sim_ = remake_simulation();
        free_state_buffers();
        cpu_is_truth_ = true;
        gpu_time_ = 0.0;
        pending_gpu_steps_ = 0;
        stepping_ = BaseStepping::RealTime;
        if (gpu_ok_) {
            engine_.release_relax_tables();  // tables bake the OLD potential
            upload_potential_tables();
        }
        geometry_changed();
        title_dirty_ = true;
        if (gpu_ok_) {
            prepare(0);
        } else {
            stage_active_view();
        }
    }

    // Gaussian seed is not an eigenstate; relax into the ground state on boot.
    void on_gpu_ready() override { prepare(0); }

    // A cached eigenstate goes straight back into psi (advance_chain alone
    // returned at once, so a computed state could not be shown again without
    // Reset); a relax still running for a later state is cancelled, as in
    // seed_random -- psi is no longer its seed.
    void show_cached(int k) {
        release_krylov();
        engine_.release_relax_tables();
        stepping_ = BaseStepping::RealTime;
        engine_.copy_into_psi(buf_[k]);
        cursor_.cached_shown(k);
        show_device_psi();
        title_dirty_ = true;
    }

    // A state buffer went into psi on the device: peak and picture follow it
    // at once (a paused scene runs no batch that would redraw).
    void show_device_psi() {
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (np.sum > 0.0) {
            peak_ = np.peak / np.sum;
        }
        norm_display_ = 1.0;
        cpu_is_truth_ = false;
        write_display_texture();
    }

    void advance_chain() {
        const LadderTrack track = rung_track(cursor_.want);
        const int next = rung_sector(cursor_.want).has_value()
                             ? cursor_.next_relax(prepared_, track,
                                                  sector_table())
                             : cursor_.next_relax(prepared_, track);
        if (next >= 0) {
            start_relax_for(next);
        }
    }

    void start_relax_for(int k) {
        release_krylov();
        cursor_.relax_stopped();
        force_cloud_view();  // ahead of the tables: they get the freed VRAM
        if (!ensure_relax_tables()) {
            abandon_relax();
            return;
        }
        deflate_.clear();
        const std::optional<ses::MirrorSector> sec = rung_sector(k);
        const int target_sec =
            sec.has_value() ? mirror_sector_id(sec->sx, sec->sy, sec->sz) : 0;
        for (int i = rung_track(k).base; i < k; ++i) {
            if (sec.has_value()) {
                const std::optional<ses::MirrorSector> si = effective_sector(i);
                if (!si.has_value() ||
                    mirror_sector_id(si->sx, si->sy, si->sz) != target_sec) {
                    continue;
                }
            }
            const int h = buf_[static_cast<std::size_t>(i)];
            if (h >= 0) {
                deflate_.push_back(h);
            }
        }
        sim_.set_psi(state_seed(k));
        cpu_is_truth_ = true;  // run_frame uploads the seed to the engine
        cursor_.relax_started(k);
        const ses::KrylovPlan plan = krylov_plan();
        krylov_.emplace(plan);
        basis_.assign(static_cast<std::size_t>(plan.basis), -1);
        stepping_ = BaseStepping::Relaxing;
        relax_energy_display_ = std::numeric_limits<double>::quiet_NaN();
        title_dirty_ = true;
    }

    // The relax asked for did not start, or its state could not be kept.
    void abandon_relax() {
        on_relax_cancelled();
        cursor_.relax_stopped();
        if (!engine_.device_lost()) {
            engine_.release_relax_tables();
        }
        title_dirty_ = true;
    }

    // One frame's share of the restarted-Lanczos relax: the sequencer says
    // what to do, the engine does it. Only Steps spend the step budget.
    // Steps, norm reductions, captures and uploads that did not run are
    // reported (NaN / fail()): the run ends failed. NOT covered: the engine's
    // axpy / scale / copy / inner product report nothing unless the device
    // latches lost (REVIEW_BACKLOG).
    void run_relax_batch() override {
        int budget = pending_gpu_steps_;
        while (krylov_ && !krylov_->done() && budget > 0) {
            const ses::KrylovCommand cmd = krylov_->next(budget);
            switch (cmd.action) {
                case ses::KrylovAction::Steps:
                    krylov_->steps_done(cmd.count, run_steps(cmd.count));
                    budget -= cmd.count;
                    break;
                case ses::KrylovAction::Deflate:
                    krylov_->deflated(deflate_work());
                    break;
                case ses::KrylovAction::Reduce: {
                    const std::span<const int> q{
                        basis_.data(), static_cast<std::size_t>(cmd.column + 1)};
                    std::vector<double> c(q.size());
                    const double rest = project_out(q, c.data());
                    krylov_->reduced(c, rest);
                    break;
                }
                case ses::KrylovAction::Store: {
                    int& slot = basis_[static_cast<std::size_t>(cmd.column)];
                    slot = engine_.capture_psi_to_state(slot);
                    if (slot >= 0) {
                        krylov_->stored();
                    } else {
                        krylov_->fail();
                    }
                    break;
                }
                case ses::KrylovAction::Combine:
                    if (combine_basis(krylov_->ritz().y)) {
                        krylov_->combined();
                    } else {
                        krylov_->fail();
                    }
                    break;
                case ses::KrylovAction::Purify:
                    krylov_->purified(purify_psi());
                    break;
                case ses::KrylovAction::Done:
                    break;
            }
            if (engine_.device_lost()) {
                return;  // run_frame leaves the GPU path next frame
            }
        }
        norm_display_ = 1.0;
        if (krylov_ && krylov_->done()) {
            if (krylov_->failed()) {
                stop_chain();
            } else {
                complete_relax();
            }
        }
    }

    // `count` propagator steps: ln of the amplitude growth, NaN when a step
    // did not run (the engine reports that as an all-zero stat).
    double run_steps(int count) {
        double gain = 0.0;
        const ses_vk::Engine::RelaxStats stats =
            engine_.relax_step(count, &gain);
        if (!(stats.peak > 0.0) || !std::isfinite(gain)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        if (relax_display_due()) {  // restart vector under e^{-H tau}
            relax_energy_display_ = stats.energy;
            peak_ = stats.peak;
        }
        return gain;
    }

    // Frozen while psi is an orthogonalized Krylov vector.
    bool relax_display_due() const override {
        return !krylov_ || !krylov_->orthogonalized();
    }

    double relax_dtau() const override { return kMolFineDtau; }

    // psi -= sum <q|psi> q over `states` (coefficients' real parts to c when
    // given), then renormalize. Returns the norm left before that; NaN when
    // the reduction did not run.
    double project_out(std::span<const int> states, double* c) {
        for (std::size_t i = 0; i < states.size(); ++i) {
            const std::complex<double> ov = engine_.inner_with_psi(states[i]);
            engine_.add_state_into_psi(states[i], -ov.real(), -ov.imag());
            if (c != nullptr) {
                c[i] = ov.real();
            }
        }
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (!np.ok) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double norm = std::sqrt(std::max(np.sum, 0.0));
        if (norm > kKrylovTinyNorm) {
            engine_.scale(static_cast<float>(1.0 / norm));
        }
        return norm;
    }

    // Deflate command. When a rung's full D2h mirror sector is known, project
    // onto that sector first so fp32 noise in deeper states of the other seven
    // sectors cannot regrow inside a block; otherwise project fixed z parity if
    // requested. Then deflate lower cached states in the active subspace.
    double deflate_work() {
        if (const std::optional<ses::MirrorSector> sec =
                rung_sector(cursor_.target);
            sec.has_value()) {
            if (!keep_mirror_sector(*sec)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
        } else {
            const int parity = rung_z_parity(cursor_.target);
            if (parity != 0 && !keep_z_parity(parity)) {
                return std::numeric_limits<double>::quiet_NaN();
            }
        }
        return project_out(deflate_, nullptr);
    }

    bool keep_mirror_sector(const ses::MirrorSector& sec) {
        if (engine_.mirror_project_ready()) {
            return engine_.project_mirror(sec.sx, sec.sy, sec.sz);
        }
        if (!engine_.readback(readback_buf_)) {
            return false;
        }
        ses::Field3D f = field_from_readback();
        ses::project_mirror_sector(f, sec);
        return engine_.upload_state(f.data());
    }

    // psi <- its even (+1) or odd (-1) part under z -> -z, not renormalized.
    // false = the projection or fallback readback/upload did not run.
    bool keep_z_parity(int sign) {
        if (engine_.mirror_project_ready()) {
            return engine_.project_mirror(0, 0, sign);
        }
        if (!engine_.readback(readback_buf_)) {
            return false;
        }
        ses::Field3D f = field_from_readback();
        ses::project_mirror_parity(f, 2, sign);
        return engine_.upload_state(f.data());
    }

    // psi -> a new resident state (CPU round trip; no psi->state GPU copy).
    // `out` receives the normalized CPU field when given. -1 = failure.
    int capture_psi(ses::Field3D* out) {
        if (!engine_.readback(readback_buf_)) {
            return -1;
        }
        ses::Field3D f = field_from_readback();
        ses::normalize(f);
        const int handle = engine_.create_state_buffer(f.data());
        if (out != nullptr) {
            *out = std::move(f);
        }
        return handle;
    }

    // psi <- one mirror-parity sector of it, renormalized (CPU round trip:
    // the lattice Hamiltonian commutes with the three mirrors): the sector
    // whose component has the lowest <H> among those above kSectorFloor.
    // Returns the share of the norm that sector held; NaN when the
    // projection did not run.
    double purify_psi() {
        if (!engine_.readback(readback_buf_)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        ses::Field3D f = field_from_readback();
        ses::MirrorSector pick;
        if (const std::optional<ses::MirrorSector> known =
                rung_sector(cursor_.target);
            known.has_value()) {
            const std::array<ses::MirrorSector, 8> all = ses::mirror_sectors(f);
            pick = *known;
            pick.weight = 0.0;
            for (const ses::MirrorSector& s : all) {
                if (s.sx == known->sx && s.sy == known->sy &&
                    s.sz == known->sz) {
                    pick.weight = s.weight;
                    break;
                }
            }
        } else {
            pick = ses::lowest_mirror_sector(f, sim_.potential(), kSectorFloor);
        }
        ses::project_mirror_sector(f, pick);
        ses::normalize(f);
        if (!engine_.upload_state(f.data())) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return pick.weight;
    }

    // psi <- sum y_j q_j, renormalized; basis buffers stay allocated for
    // in-place reuse by the next cycle (release_krylov frees them when done).
    bool combine_basis(const std::vector<double>& y) {
        engine_.copy_into_psi(basis_[0]);
        engine_.scale(static_cast<float>(y[0]));
        for (std::size_t j = 1; j < y.size(); ++j) {
            engine_.add_state_into_psi(basis_[j], y[j], 0.0);
        }
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (!np.ok || !(np.sum > 0.0)) {
            return false;
        }
        engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)));
        peak_ = np.peak / np.sum;
        return true;
    }

    void complete_relax() {
        const bool converged = krylov_->converged();
        const double residual = krylov_->ritz().residual;
        const int cycles = krylov_->cycle();
        const int k = cursor_.target;
        const std::size_t at = static_cast<std::size_t>(k);
        release_krylov();
        stepping_ = BaseStepping::RealTime;
        ses::Field3D f{sim_.grid()};
        release_handle(buf_[at]);
        buf_[at] = capture_psi(&f);
        title_dirty_ = true;
        if (buf_[at] < 0) {
            std::fprintf(stderr, "molecule: capture of relaxed state %d "
                                 "failed -- relax chain stopped\n",
                         k + 1);
            abandon_relax();
            return;
        }
        // <H> of the captured state: the Ritz value carries the dtau^2
        // Trotter bias of the propagator (25 mHa in a carbon core).
        e_[at] = ses::mean_energy(f, sim_.potential());
        parity_[at] = z_parity_class(ses::mirror_parity(f, 2));
        slot_sector_[at] = rung_sector(k);
        converged_[at] = converged;
        prepared_[at] = true;
        cursor_.relax_landed();
        relax_energy_display_ = e_[at];
        if (!converged) {
            std::fprintf(stderr, "molecule: state %d left the relax at "
                                 "residual %.2e after %d cycles\n",
                         k + 1, residual, cycles);
        }
        after_state_captured(k, f);
    }

    // A command could not be executed: real time, nothing shown as a state.
    void stop_chain() {
        std::fprintf(stderr, "molecule: relax of state %d failed -- relax "
                             "chain stopped\n",
                     cursor_.target + 1);
        on_relax_cancelled();
        cancel_relax();
        title_dirty_ = true;
    }

    void release_handle(int& handle) {
        if (handle >= 0 && gpu_ok_) {
            engine_.release_state(handle);
        }
        handle = -1;
    }
    void release_basis() {
        for (int& h : basis_) {
            release_handle(h);
        }
    }
    // The sequencer and its basis go back; tables, cursor and stepping are
    // the caller's.
    void release_krylov() {
        krylov_.reset();
        release_basis();
    }
    // Cut a relax short for real time. An orthogonalized work vector is not
    // a state: psi goes back to the cycle's restart vector q_0 (the frozen
    // picture was q_0 up to one block of e^{-H tau} later).
    void cancel_relax() {
        on_relax_cancelled();
        if (!krylov_) {
            return;
        }
        const bool restore = krylov_->orthogonalized() && basis_[0] >= 0;
        if (restore) {
            engine_.copy_into_psi(basis_[0]);
        }
        release_krylov();
        cursor_.relax_stopped();
        engine_.release_relax_tables();
        stepping_ = BaseStepping::RealTime;
        if (restore) {
            show_device_psi();
        }
    }

    void free_state_buffers() {
        release_krylov();
        for (int k = 0; k < kStates; ++k) {
            release_handle(buf_[k]);
            prepared_[k] = false;
            converged_[k] = false;
            e_[k] = 0.0;
            parity_[k] = 0;
            slot_sector_[static_cast<std::size_t>(k)] = std::nullopt;
        }
        deflate_.clear();
        cursor_ = LadderCursor{};
    }

    void after_reset() override {
        free_state_buffers();
        if (gpu_ok_) {
            engine_.release_relax_tables();  // a relax cut by Reset left them
        }
    }

    // The deflated relax chain and its cached eigenstates live on the device:
    // nothing of them is usable from the CPU path, and a CPU relax would cool
    // toward the ground under an excited state's label. On a live device the
    // cached states and a relax's Krylov basis are released here, by hand:
    // free_state_buffers() asks gpu_ok_, which is already false, and would
    // only forget the handles.
    void after_leaving_gpu(bool device_alive) override {
        stepping_ = BaseStepping::RealTime;
        if (device_alive) {
            for (int k = 0; k < kStates; ++k) {
                if (buf_[k] >= 0) {
                    engine_.release_state(buf_[k]);
                }
            }
            for (const int h : basis_) {
                if (h >= 0) {
                    engine_.release_state(h);
                }
            }
        }
        free_state_buffers();  // the flags (and the handles, released or lost)
    }

    ses::Field3D ground_seed() const {
        return ses::gaussian_wavepacket(sim_.grid(), ses::Vec3d{},
                                        ses::Vec3d{1.8, 1.8, 1.8},
                                        ses::Vec3d{});
    }

    static SceneMarker ball(const ses::Vec3d& c, double radius, float r,
                            float g, float b) {
        return {static_cast<float>(c.x),
                static_cast<float>(c.y),
                static_cast<float>(c.z),
                static_cast<float>(radius),
                r,
                g,
                b};
    }

    std::vector<SceneMarker> balls_;
    int geom_ = 0;
    double param_ = 0.0;
    static constexpr double kKrylovTinyNorm = 1e-12;  // nothing left to scale
    // Share of the norm a mirror sector needs to count as a level (purify).
    static constexpr double kSectorFloor = 0.05;
    std::array<int, kStates> buf_{};  // fill(-1) in the ctor
    std::array<double, kStates> e_{};
    std::array<bool, kStates> prepared_{};
    std::array<int, kStates> parity_{};  // z parity class of a captured state
    std::array<bool, kStates> converged_{};  // its relax met the tolerance
    std::array<std::optional<ses::MirrorSector>, kStates> slot_sector_{};
    LadderCursor cursor_;  // shown / in flight / requested
    std::optional<ses::KrylovSequencer> krylov_;  // engaged while relaxing
    std::vector<int> basis_;                      // its resident vectors
    bool showing_random_ = false;
    std::uint64_t rand_seed_ = 0;  // deterministic seed counter
    std::vector<int> deflate_;
};

// ---- H2+ ------------------------------------------------------------------

// Half-extent 40 bohr (256^3, h ~ 0.31): atlas count is box-limited (diffuse
// high orbitals must fit), not resolution-limited; a wide box buys more of the
// representable spectrum cheaply (orbitals synthesized one at a time).
constexpr double kH2pBox = 40.0;
constexpr int kH2pPoints = 256;
constexpr double kH2pDt = 0.04;
constexpr double kH2pRDefault = 2.0;  // snaps to 1.875, the baked atlas R
constexpr double kH2pREquilibrium = 1.997;  // bohr, for the title only
constexpr double kH2pRMin = 1.0;
constexpr double kH2pRMax = 8.0;
// Ehrenfest rigid rotor (the ion rotates IN this scene): real proton mass,
// kicks in hbar, capped at the bound-well limit from the exact E(R).
constexpr double kH2pProtonMassAu = 1836.15267343;  // CODATA m_p / m_e
constexpr double kH2pMu = 0.5 * kH2pProtonMassAu;   // two protons
// E_1s(n) of the lattice varies by this with the bond direction (max - min
// about x; 64^3, h = 0.3125, R = 1.875): a rotor with J^2/2I below it librates.
constexpr double kH2pEggBoxHa = 2.5e-4;
constexpr double kH2pScheduleMinTurn = 1e-9;  // rad: below, V is static
constexpr double kH2pScanRMin = 1.0;         // E(R) scan for the cap
constexpr double kH2pScanRStep = 0.15;
constexpr int kH2pScanSamples = 61;          // 1.0 .. 10.0 bohr

// Rotating-frame coupling -omega . L (L even under inversion): an orbital
// mixes only with Lambda +- 1 of its OWN g/u parity (1s sigma_g -> 3d pi_g,
// not 2p pi_u). Gap (Ha) to the nearest of them in `orbs`; NaN = none there.
double h2p_coriolis_gap(std::span<const ses::H2plusOrbital> orbs,
                        const ses::H2plusOrbital& o) {
    double gap = std::numeric_limits<double>::infinity();
    for (const ses::H2plusOrbital& q : orbs) {
        if (q.parity == o.parity && std::abs(q.m - o.m) == 1) {
            gap = std::min(gap, std::abs(q.energy - o.energy));
        }
    }
    return std::isfinite(gap) ? gap : std::numeric_limits<double>::quiet_NaN();
}

// Below this |L| (hbar) the rotor is at rest: fp32 torque noise, no rotation.
constexpr double kH2pRestL = 1e-3;

double h2p_rotor_period(const ses::RigidRotor& r) {
    return ses::length(r.L) < kH2pRestL
               ? std::numeric_limits<double>::infinity()
               : ses::rotor_period(r);
}

class H2PlusDirector final : public MoleculeDirectorBase, public RotorApi {
public:
    H2PlusDirector() : MoleculeDirectorBase(make(kH2pRDefault)) {
        param_ = snap_r(kH2pRDefault);
        reset_rotor();
        rebuild_markers();
        // ~10 s of spheroidal solves off the main thread; stop-aware so a
        // scene switch never waits on it.
        jmax_thread_ = std::jthread([this](std::stop_token st) {
            jmax_.store(mol_detail::compute_h2p_j_max(
                st, kH2pScanRMin, kH2pScanRStep, kH2pScanSamples, kH2pMu));
        });
    }

    RotorApi* rotor() override { return this; }

    // ---- RotorApi: the ion rotates in place (CONTRACT: --selftest-rotor) ----
    bool kick(int axis, double dJ) override {
        if (!use_gpu_path() || stepping_ != BaseStepping::RealTime) {
            return false;
        }
        // The bound-well cap is still computing off-thread (~10 s after entry,
        // the panel says so): refuse instead of join()ing the scan on the UI
        // thread, which froze the whole app until it finished.
        const int jm = jmax_.load();
        if (jm <= 0) {
            return false;
        }
        settle_rotor();
        if (!use_gpu_path()) {
            return false;
        }
        ses::Vec3d a{};
        switch (axis) {
            case 0: a.x = 1.0; break;
            case 1: a.y = 1.0; break;
            case 2: a.z = 1.0; break;
            default: return false;
        }
        const bool ok =
            ses::rotor_kick(rotor_, a, dJ, static_cast<double>(jm));
        title_dirty_ = true;
        return ok;
    }
    ses::Vec3d axis() const override { return rotor_.n; }
    double j() const override { return ses::length(rotor_.L); }
    double omega() const override { return ses::length(ses::rotor_omega(rotor_)); }
    double period() const override { return h2p_rotor_period(rotor_); }
    // h2p_coriolis_gap of the orbital on show; NaN = no single orbital is.
    double coriolis_gap() const {
        const int k = shown();
        return k >= 0 ? atlas_[static_cast<std::size_t>(k)].coriolis_gap
                      : std::numeric_limits<double>::quiet_NaN();
    }
    int j_max() const override { return jmax_.load(); }  // 0 = still computing
    // <H_el> in the CURRENT-axis potential, CPU truth (readback + FFT kinetic).
    // Read back first: a refused read-back leaves the batch to settle later.
    double electronic_energy() override {
        return probe_psi([this](const ses::Field3D& psi) {
            settle_rotor();
            return ses::mean_energy(psi, current_potential());
        });
    }

    bool handle_key(char key) override {
        switch (key) {
            case 'X': kick(0, 1.0); return true;
            case 'Y': kick(1, 1.0); return true;
            default: return MoleculeDirectorBase::handle_key(key);
        }
    }

    // Key 1 and M leave the Relaxing mode the atlas flush runs in: end the
    // flush properly, or "(flushing...)" and prepared() == false stay for
    // good and the deflation buffers + the 134 MB table V are held until the
    // next selection.
    void do_set_real_time() override {
        abort_flush();
        MoleculeDirectorBase::do_set_real_time();
    }
    void measure_now() override {
        abort_flush();
        if (!ensure_cpu_current()) {
            return;  // nothing will collapse (the base refuses a stale psi)
        }
        settle_rotor();
        MoleculeDirectorBase::measure_now();
        // A collapsed packet is no atlas orbital: the title must stop naming
        // one, and a later fallback to the CPU must not put it back.
        showing_random_ = false;
        cur_ = -1;
        title_dirty_ = true;
    }

    double default_camera_azimuth() const override { return 0.35; }
    double default_camera_elevation() const override { return 0.28; }
    double default_camera_distance() const override { return 95.0; }

    // R is fixed (rigid BO): no knob -- a slider would imply R is free.
    void set_geometry(int /*variant*/) override {}
    void set_parameter(double /*p*/) override {}

    int shown() const override {
        ensure_atlas();
        return (!showing_random_ && cur_ >= 0 &&
                cur_ < static_cast<int>(atlas_.size()))
                   ? cur_
                   : -1;
    }
    int pending() const override {
        return flush_ == Flush::Running ? cur_ : -1;
    }
    bool awaits_relax(int k) const override {
        return flush_ == Flush::Running && k == cur_;
    }

protected:
    const char* scene_name() const override { return "H2+ molecular ion"; }

    ses::WavepacketSimulation remake_simulation() const override {
        return make(param_ > 0.0 ? param_ : kH2pRDefault);
    }

    std::vector<ses::Vec3d> centers() const override {
        const double d = 0.5 * snap_r(param_);
        return {(-d) * rotor_.n, d * rotor_.n};
    }

    // ---- analytic (prolate-spheroidal) orbital atlas ----
    // Orbitals synthesized directly from ses.spheroidal (no relaxation), up to
    // the representability ceiling (radial extent must fit the box).

    int exposed_states() const override {
        ensure_atlas();
        return static_cast<int>(atlas_.size());
    }
    const char* orbital_name(int k) const override {
        ensure_atlas();
        return (k >= 0 && k < static_cast<int>(atlas_.size()))
                   ? atlas_[static_cast<std::size_t>(k)].label.c_str()
                   : "";
    }
    // Ready = a valid member and no flush in flight (the shown member sits on
    // the grid's bound manifold; the atlas itself is immediate).
    bool prepared(int k) const override {
        ensure_atlas();
        return k >= 0 && k < static_cast<int>(atlas_.size()) &&
               !(flush_ == Flush::Running && k == cur_);
    }
    ses::Field3D state_seed(int k) const override {
        ensure_atlas();
        if (k >= 0 && k < static_cast<int>(atlas_.size())) {
            return synth_member(k);
        }
        return ground_seed();
    }
    double energy(int k) const override {
        ensure_atlas();
        return (k >= 0 && k < static_cast<int>(atlas_.size()))
                   ? atlas_[static_cast<std::size_t>(k)].orb.energy
                   : 0.0;
    }
    void prepare(int k) override {
        ensure_atlas();
        if (k < 0 || k >= static_cast<int>(atlas_.size())) {
            return;
        }
        settle_rotor();
        showing_random_ = false;
        cur_ = k;
        set_state_field(synth_member(k));
        start_flush(k);
    }
    // Random = normalized superposition of atlas orbitals: a legitimate bound
    // state, not a raw random blob.
    void seed_random() override {
        ensure_atlas();
        if (atlas_.empty()) {
            return;
        }
        settle_rotor();
        std::mt19937_64 rng{rand_seed_++};
        std::normal_distribution<double> gauss(0.0, 1.0);
        std::vector<ses::H2plusTerm> terms;
        terms.reserve(atlas_.size());
        for (const Mo& mo : atlas_) {
            const std::complex<double> c{gauss(rng), gauss(rng)};
            terms.push_back({&mo.orb, mo.partner, c});
        }
        const ses::Field3D acc = ses::synthesize_h2plus_superposition(
            sim_.grid(), terms, rotor_.n, e1_);
        showing_random_ = true;
        cur_ = -1;
        set_state_field(acc);  // sampled members, unflushed (see title)
    }

    void on_gpu_ready() override {
        ensure_atlas();
        prepare(0);
    }

    double geometry_parameter(int variant) const override {
        return variant == 1 ? 6.0 : kH2pRDefault;  // 1 = stretched
    }
    double clamp_parameter(double p) const override {
        return snap_r(std::clamp(p, kH2pRMin, kH2pRMax));
    }
    void geometry_changed() override {
        atlas_.clear();
        atlas_R_ = -1.0;
        rebuild_markers();
    }

    // Ehrenfest: after every real-time GPU batch, torque from the electron
    // -> rotor advance over the batch's dt -> potential rebuilt for the new
    // axis (half_mul reads it live on the next batch); e1 rides along by
    // parallel transport so the pi partner lobes keep their body-frame sense.
    // Inside the batch the nuclei keep turning: the engine rebuilds V at every
    // kick from the free-rotation axes (exact for L fixed), the torque
    // impulse lands once per batch below. A frozen V biases J by ~+0.2 hbar
    // per quarter turn (RotorEhrenfest contract).
    void before_step_batch(int nsteps) override {
        scheduled_ = false;
        // A resting ion (egg-box torque leaves |L| ~ 1e-10) needs no rebuilds.
        const double turn = ses::length(ses::rotor_omega(rotor_)) * nsteps * sim_.dt();
        if (!use_gpu_path() || stepping_ != BaseStepping::RealTime ||
            nsteps <= 0 || turn < kH2pScheduleMinTurn) {
            return;
        }
        ses::RigidRotor pred = rotor_;
        std::vector<ses::Vec3d> axes;
        axes.reserve(static_cast<std::size_t>(nsteps));
        for (int s = 0; s < nsteps; ++s) {
            ses::rotor_step(pred, ses::Vec3d{}, sim_.dt());
            axes.push_back(pred.n);
        }
        scheduled_ = engine_.set_two_center_schedule(snap_r(param_), axes);
        pred_n_ = pred.n;
    }

    // Only note the batch: reading its forces here would wait for it and lose
    // the overlap with this frame's render.
    void after_step_batch() override {
        if (!use_gpu_path() || stepping_ != BaseStepping::RealTime ||
            pending_gpu_steps_ <= 0) {
            return;
        }
        batch_ = RotorBatch{pending_gpu_steps_ * sim_.dt(),
                            scheduled_ ? pred_n_ : v_axis_};
    }
    // run_frame, after its wait_async and before the next batch.
    void service_requests() override { settle_rotor(); }

    // The last batch's torque impulse, then V on the new axis. Whoever kicks
    // the rotor or replaces psi calls this first; a replaced psi must not
    // supply the old batch's forces.
    void settle_rotor() {
        if (!batch_ || !use_gpu_path()) {
            return;
        }
        const RotorBatch b = *std::exchange(batch_, std::nullopt);
        const double R = snap_r(param_);
        v_axis_ = b.n_end;
        // psi evolved up to V(n_end): forces AND lever arm live on that axis.
        // Mixing axes (lever n_0, forces at n_N) turns the bond force 2a n_N
        // into a spurious torque 2a (R/2) sin(omega dt_batch) ~3e-3 au that
        // bled 1.3% of J per quarter turn (--selftest-rotor).
        const ses_vk::Engine::NuclearForces f =
            engine_.two_center_forces(R, b.n_end);
        if (!f.ok) {
            lose_rotor("nuclear force read");
            return;
        }
        ses::rotor_step(rotor_,
                        ses::rotor_torque_from_forces(R, b.n_end, f.f1, f.f2),
                        b.dt);
        const ses::Vec3d e = e1_ - ses::dot(e1_, rotor_.n) * rotor_.n;
        e1_ = (1.0 / ses::length(e)) * e;
        if (ses::length(rotor_.n - v_axis_) >= kH2pScheduleMinTurn &&
            !place_potential()) {
            return;
        }
        rebuild_markers();
    }

    // Device V <- the current axis; false = refused, the scene is on the CPU.
    bool place_potential() {
        if (!engine_.set_two_center_potential(snap_r(param_), rotor_.n)) {
            lose_rotor("potential rebuild");
            return false;
        }
        v_axis_ = rotor_.n;
        return true;
    }

    // The nuclei cannot be followed on the device any more.
    void lose_rotor(const char* what) {
        std::fprintf(stderr, "h2+: %s failed -- falling back to CPU stepping\n",
                     what);
        ensure_cpu_current();
        leave_gpu_path();
    }

    void after_leaving_gpu(bool device_alive) override {
        // The atlas flush is GPU-only as well. Its deflation set and tables
        // are released on a live device only (see leave_gpu_path).
        abort_flush(device_alive);
        MoleculeDirectorBase::after_leaving_gpu(device_alive);
        // The CPU steps in make()'s boot-axis potential and never turns the
        // rotor (the rotated V lived on the device only): put the nuclei
        // back on that axis, as a Reset does, or the markers, the rotor line
        // and E_elec would describe a potential nobody steps in. An orbital
        // on show was sampled along the old axis -- sample it again along
        // this one (the caller restages; cur_ is -1 after a measurement, so
        // a collapsed packet is never replaced). A random superposition
        // cannot be redrawn, so its label goes.
        batch_.reset();
        reset_rotor();
        rebuild_markers();
        const bool orbital = !showing_random_ && cur_ >= 0 &&
                             cur_ < static_cast<int>(atlas_.size());
        showing_random_ = false;
        if (orbital) {
            sim_.set_psi(synth_member(cur_));
            flush_ = Flush::Sampled;  // CPU path: shown as sampled
        } else {
            cur_ = -1;
        }
    }

    void after_reset() override {
        abort_flush();
        batch_.reset();
        reset_rotor();
        rebuild_markers();
        // Reset rebuilt only the CPU potential: the device V still holds the
        // last rotated axis, so the first batch would run on it. Rebuild it
        // for the boot axis now (the mean force reads the same buffer).
        // Then show what boot shows (on_gpu_ready -> prepare(0)): the title
        // claimed "showing <orbital>" over make()'s Gaussian seed.
        cur_ = -1;  // the seed is showing, not an atlas orbital
        if (use_gpu_path() && place_potential()) {
            prepare(0);
        }
    }

    std::string title_suffix() override {
        const double rep = nuclear_repulsion();
        std::string s = strf("  R = {:.3f} Bohr (rigid; R_e = {:.3f})",
                             snap_r(param_), kH2pREquilibrium);
        if (!atlas_.empty()) {
            s += strf("  E_total({}) = {:.2f} eV", atlas_[0].label.c_str(),
                      (atlas_[0].orb.energy + rep) * kHaToEv);
        }
        if (showing_random_) {
            s += "  showing: random atlas superposition (sampled, unflushed)";
        } else if (cur_ >= 0 && cur_ < static_cast<int>(atlas_.size())) {
            s += strf("  showing {}: E_elec = {:.2f} eV{}",
                      atlas_[static_cast<std::size_t>(cur_)].label.c_str(),
                      atlas_[static_cast<std::size_t>(cur_)].orb.energy *
                          kHaToEv,
                      flush_ == Flush::Running
                          ? "  (flushing onto the grid...)"
                          : flush_ == Flush::Sampled ? "  (sampled, unflushed)"
                                                     : "");
        }
        s += strf("  ({} known orbitals)  keys: 2.. orbitals / S random",
                  static_cast<int>(atlas_.size()));
        const int jm = jmax_.load();
        const double T = period();
        const double gap = coriolis_gap();
        s += strf("  rotor: J = {:.1f}/{} (1s sigma_g cap)  w = {:.4f} au  {}  "
                  "Coriolis w/dE = {}",
                  j(), jm > 0 ? std::to_string(jm) : std::string{"..."}, omega(),
                  std::isfinite(T) ? strf("T = {:.0f} au", T)
                                   : std::string{"at rest"},
                  std::isfinite(gap)
                      ? strf("{:.3f} (dE = {:.3f} Ha)", omega() / gap, gap)
                      : std::string{"n/a"});
        s += strf("  [rigid R; J conserved to 0.2%/quarter turn for J >= 20, "
                  "J < {:.1f} only librates (grid egg-box)]  X/Y = +1 hbar",
                  std::sqrt(2.0 * rotor_.inertia * kH2pEggBoxHa));
        return s;
    }

private:
    static ses::WavepacketSimulation make(double r) {
        const ses::Grid1D axis{-kH2pBox, kH2pBox, kH2pPoints};
        const ses::Grid3D grid{axis, axis, axis};
        const double d = 0.5 * snap_r(r);
        return ses::WavepacketSimulation{ses::WavepacketSimulation::Config{
            grid,
            ses::regularized_coulomb_potential(
                grid, 1.0, {{0.0, 0.0, -d}, {0.0, 0.0, d}}),
            ses::Vec3d{},
            ses::Vec3d{1.8, 1.8, 1.8},
            ses::Vec3d{},
            kH2pDt,
        }};
    }

    // R in multiples of 2h. The band-limited Coulomb does not need it; the
    // baked atlas does (kH2pRDefault -> 1.875, gen_h2plus_atlas kFixedR).
    static double snap_r(double r) {
        const double h = 2.0 * kH2pBox / kH2pPoints;
        const double m =
            std::max(1.0, std::round(std::clamp(r, kH2pRMin, kH2pRMax) /
                                     (2.0 * h)));
        return 2.0 * h * m;
    }

    void rebuild_markers() {
        const std::vector<ses::Vec3d> c = centers();
        balls_ = {ball(c[0], 0.4, 0.95f, 0.95f, 0.95f),
                  ball(c[1], 0.4, 0.95f, 0.95f, 0.95f)};
    }

    // An exposed orbital: analytic MO + real-partner index (m>0 has cos-phi and
    // sin-phi lobes) + term-symbol label.
    struct Mo {
        ses::H2plusOrbital orb;
        int partner;
        std::string label;
        double coriolis_gap;  // Ha
    };

    void set_state_field(const ses::Field3D& psi) {
        abort_flush();
        sim_.set_psi(psi);
        cpu_is_truth_ = true;  // run_frame uploads it to the engine
        stepping_ = BaseStepping::RealTime;
        title_dirty_ = true;
        stage_active_view();
    }

    ses::Field3D synth_member(int k) const {
        const Mo& mo = atlas_[static_cast<std::size_t>(k)];
        ses::Field3D f =
            ses::synthesize_h2plus(sim_.grid(), mo.orb, mo.partner, rotor_.n, e1_);
        ses::normalize(f);
        return f;
    }

    // ---- atlas flush (ses::kH2plusAtlasFlush*; CONTRACT: --selftest-h2p) ----
    // ITP on the freshly uploaded member, deflated against the lower members
    // synthesized along the SAME axis (GPU handles, released when it lands).
    // Tables bake current_potential() (relax_potential), so a rotated axis
    // flushes in its own V.
    void start_flush(int k) {
        if (!use_gpu_path()) {
            flush_ = Flush::Sampled;  // CPU path: shown as sampled
            return;
        }
        flush_v_ = current_potential();  // the live axis (relax_potential)
        if (!ensure_relax_tables()) {
            std::vector<double>().swap(flush_v_);  // 134 MB: clear() keeps it
            flush_ = Flush::Sampled;
            return;
        }
        for (int i = 0; i < k; ++i) {
            const int h = engine_.create_state_buffer(synth_member(i).data());
            if (h < 0) {
                // EVERY lower member must be in the set (hydrogen's deflation
                // footgun): with one missing (a 134 MB VRAM miss) the flush
                // would slide toward it under this member's label. Show the
                // member as sampled instead.
                std::fprintf(stderr,
                             "h2+: deflation buffer %d of %d could not be "
                             "created -- showing the sampled orbital unflushed\n",
                             i + 1, k);
                finish_flush(false);
                flush_ = Flush::Sampled;
                return;
            }
            flush_deflate_.push_back(h);
        }
        flush_left_ = ses::kH2plusAtlasFlushSteps;
        flush_ = Flush::Running;
        stepping_ = BaseStepping::Relaxing;
        relax_energy_display_ = std::numeric_limits<double>::quiet_NaN();
    }

    // Clamp the final solver batch so every flush runs exactly
    // kH2plusAtlasFlushSteps imaginary-time steps (e.g. 16 + 16 + 8 = 40).
    void run_relax_batch() override {
        if (flush_left_ <= 0) {
            // Relaxing with no flush in flight: nothing here relaxes on its
            // own, so go back to real time rather than "land" a member.
            stepping_ = BaseStepping::RealTime;
            return;
        }
        const int n = std::min(pending_gpu_steps_, flush_left_);
        const ses_vk::Engine::RelaxStats stats =
            flush_deflate_.empty()
                ? engine_.relax_step(n)
                : engine_.relax_deflated_step(flush_deflate_, n);
        if (!(stats.peak > 0.0)) {  // the batch did not run: not a landing
            std::fprintf(stderr, "h2+: flush batch failed -- showing the "
                                 "sampled orbital unflushed\n");
            abort_flush(!engine_.device_lost());
            return;
        }
        relax_energy_display_ = stats.energy;
        peak_ = stats.peak;
        norm_display_ = 1.0;
        flush_left_ -= n;
        if (flush_left_ <= 0) {
            finish_flush(true);
        }
    }

    // on_device = false only when the device is lost: the handles are then
    // forgotten, not released (every release would wait on the dead device).
    void finish_flush(bool landed, bool on_device = true) {
        if (on_device) {
            for (const int h : flush_deflate_) {
                engine_.release_state(h);
            }
            engine_.release_relax_tables();
        }
        flush_deflate_.clear();
        flush_left_ = 0;
        std::vector<double>().swap(flush_v_);  // 134 MB at 256^3: drop it
        if (landed) {
            flush_ = Flush::Landed;
            stepping_ = BaseStepping::RealTime;
        }
        title_dirty_ = true;
    }

    // A flush cut short leaves the member where the relaxation got to: not
    // flushing any more, and not on the grid either. A landed member stays
    // landed.
    void abort_flush(bool on_device = true) {
        if (flush_left_ > 0 || !flush_deflate_.empty()) {
            finish_flush(false, on_device);
        }
        if (flush_ == Flush::Running) {
            flush_ = Flush::Sampled;
            // The flush WAS the relax: a caller that returns without setting
            // the mode (a refused measurement) must not leave the scene
            // relaxing on released tables.
            stepping_ = BaseStepping::RealTime;
        }
    }

    const std::vector<double>& relax_potential() const override {
        return flush_v_;
    }
    double relax_dtau() const override { return ses::kH2plusAtlasFlushDtau; }

    // Representable if Lambda(xi) has decayed well inside the box
    // (physical r ~ (R/2) xi).
    bool representable(const ses::H2plusOrbital& o, double R) const {
        double peak = 0.0;
        for (double v : o.lambda) {
            peak = std::max(peak, v * v);
        }
        if (peak <= 0.0) {
            return false;
        }
        double xi_dec = o.xi.empty() ? 1.0 : o.xi.back();
        for (std::size_t i = o.lambda.size(); i-- > 0;) {
            if (o.lambda[i] * o.lambda[i] > 1e-4 * peak) {
                xi_dec = o.xi[i];
                break;
            }
        }
        return 0.5 * R * xi_dec < 0.85 * kH2pBox;
    }

    // United-atom name "3d sigma_g": n = n_xi + n_eta + m + 1, l = n_eta + m.
    // '*' = odd n_eta, a nodal plane between the nuclei.
    static std::string mo_label(const ses::H2plusOrbital& o, int partner) {
        const char* g = o.parity > 0 ? "g" : "u";
        static constexpr std::string_view kL = "spdfghik";
        const std::size_t l = static_cast<std::size_t>(o.n_eta + o.m);
        // Lambda = |m| term symbol; the exposed atlas reaches m = 3 (phi).
        static constexpr std::array<const char*, 5> kLambda = {
            "sigma", "pi", "delta", "phi", "gamma"};
        const char* sym =
            (o.m >= 0 && o.m < static_cast<int>(kLambda.size()))
                ? kLambda[static_cast<std::size_t>(o.m)]
                : "?";
        std::string s = strf("{}{} {}_{}{}", o.n_xi + o.n_eta + o.m + 1,
                             l < kL.size() ? kL[l] : '?', sym, g,
                             o.n_eta % 2 != 0 ? "*" : "");
        if (o.m > 0) {
            s += partner == 0 ? " (x)" : " (y)";
        }
        return s;
    }

    void ensure_atlas() const {
        const double R = snap_r(param_);
        if (atlas_R_ == R && !atlas_.empty()) {
            return;
        }
        atlas_.clear();
        atlas_R_ = R;
        // Baked offline by sesolver_genatlas (ses.h2plus_atlas_data): exact
        // prolate-spheroidal orbitals, zero runtime solve. Only the default
        // R is baked; any other R yields an empty atlas (no MOs listed).
        const std::vector<ses::H2plusOrbital> orbs = ses::h2plus_atlas_baked(R);
        constexpr int kMaxExposed = 25;  // UI list scrolls; the box admits more
        for (const ses::H2plusOrbital& o : orbs) {
            if (!representable(o, R)) {
                continue;
            }
            const int partners = o.m > 0 ? 2 : 1;
            if (static_cast<int>(atlas_.size()) + partners > kMaxExposed) {
                break;  // a degenerate pair is listed whole or not at all
            }
            const double gap = h2p_coriolis_gap(orbs, o);
            for (int pp = 0; pp < partners; ++pp) {
                atlas_.push_back({o, pp, mo_label(o, pp), gap});
            }
        }
    }

    // lazy const-built atlas cache (rebuilt on R change)
    // Boot frame: axis z, azimuth reference x (e2 = y).
    void reset_rotor() {
        rotor_.n = ses::Vec3d{0.0, 0.0, 1.0};
        rotor_.L = ses::Vec3d{};
        rotor_.inertia = kH2pMu * snap_r(param_) * snap_r(param_);
        e1_ = ses::Vec3d{1.0, 0.0, 0.0};
    }

    std::vector<double> current_potential() const {
        return ses::regularized_coulomb_potential(sim_.grid(), 1.0, centers());
    }

    mutable std::vector<Mo> atlas_;
    mutable double atlas_R_ = -1.0;
    // Currently-shown atlas index (-1: none). None at boot: the GPU path
    // prepares 1sigma_g in on_gpu_ready, the CPU path shows make()'s seed.
    int cur_ = -1;
    ses::RigidRotor rotor_;
    ses::Vec3d e1_{1.0, 0.0, 0.0};  // azimuth reference, parallel-transported
    std::vector<int> flush_deflate_;  // lower members' GPU handles, in flight
    std::vector<double> flush_v_;     // V along the live axis, tables only
    int flush_left_ = 0;
    // The member on show: still relaxing onto the grid, landed there, or only
    // sampled from the atlas (CPU path, or a flush that could not start or
    // was cut short). prepared(k) means "not Running"; the title says which.
    enum class Flush { Running, Landed, Sampled };
    Flush flush_ = Flush::Sampled;
    ses::Vec3d pred_n_{};           // scheduled batch's end axis
    bool scheduled_ = false;
    struct RotorBatch {
        double dt;
        ses::Vec3d n_end;  // the axis V had at its last kick
    };
    std::optional<RotorBatch> batch_;  // submitted, torque not applied yet
    ses::Vec3d v_axis_{0.0, 0.0, 1.0};  // the axis the device V was built for
    std::atomic<int> jmax_{0};
    std::jthread jmax_thread_;  // declared last: joins before jmax_ dies
};

// ---- Benzene one-electron toy --------------------------------------------

constexpr int kBzCoreStates = 6;     // one 1s core per carbon
constexpr int kBzStates = 12;        // + the six lowest valence states
constexpr int kBzPiStates = 6;       // z-odd chain: the six lowest odd states
// Balls stay inside the 1s core's median radius 1.34/Z = 0.22 bohr.
constexpr double kBzBallC = 0.20;
constexpr double kBzBallH = 0.13;
constexpr double kBzBallOpacity = 0.6;
constexpr double kBzBox = 12.0;   // Bohr half-extent, 256^3 (h ~ 0.094)
constexpr int kBzPoints = 256;
// dt scaled to the Z=6 well: deepest cell V = -2Z/h ~ -128 Ha, so the
// half-step phase V*dt/2 must stay under ~1 rad or the Trotter product heats
// the state. 0.004 -> 0.26 rad; core-band |E|*dt ~ 0.11 rad rides along.
constexpr double kBzDt = 0.004;
constexpr double kBzRingR = 2.63;   // C-C 1.39 A in bohr
constexpr double kBzCH = 2.06;      // C-H 1.09 A in bohr
// bare charges, nothing to calibrate
constexpr double kBzZC = 6.0;
constexpr double kBzZH = 1.0;

// "(a + i b)": the sign is the phase that gives <L_z> the sign of `chirality`,
// so it flips with the pair's coupling ell.
std::string chiral_combination(double ell, int chirality, const char* a,
                               const char* b) {
    const ses::ChiralCoupling coup{ell, std::abs(ell)};
    return strf("({} {} i {})", a, coup.phase_sign_for(chirality) > 0.0 ? "+" : "-",
                b);
}

class BenzeneDirector final : public MoleculeDirectorBase {
public:
    BenzeneDirector() : MoleculeDirectorBase(make()) {
        rebuild_markers();
    }

    // Real X-ray geometry only: no counterfactual knobs.
    void set_geometry(int /*variant*/) override {}
    void set_parameter(double /*p*/) override {}

    // Boot shows the diffuse seed in real time: the ground state is a
    // sub-Bohr carbon core (E ~ -27 Ha), a speck next to the seed. States
    // relax on request (E / D walk the ladder, digits pick 0..7).
    void on_gpu_ready() override {
        cpu_is_truth_ = true;  // run_frame uploads + displays the seed
        stepping_ = BaseStepping::RealTime;
        stage_active_view();
    }

    // Six carbon cores, then the ring orbitals of the valence band; the
    // z-odd chain after them.
    static_assert(kBzStates + kBzPiStates <= kStates);
    int exposed_states() const override { return kBzStates; }
    int pi_count() const override { return kBzPiStates; }

    // Each orbital relaxes directly from its 1st-order symmetry-adapted LCAO
    // seed inside its exact D2h mirror sector: deflate_work enforces the sector
    // at every block (and FinalDeflate), so no extra FFT purify scan is needed.
    // Shorter tau_block = 0.2 au (100 steps) with proportional tol = 4e-4 keeps
    // tol/tau = 2e-3 Ha while tightening the eigenstate contamination bound.
    ses::KrylovPlan krylov_plan() const override {
        ses::KrylovPlan plan = MoleculeDirectorBase::krylov_plan();
        plan.purify = false;
        plan.block_steps = 100;
        plan.deflate_every = plan.block_steps;
        plan.tolerance = 4e-4;
        plan.max_cycles = 10;
        return plan;
    }

    int shown() const override { return cursor_.shown; }
    int pending() const override { return cursor_.pending(); }
    bool converged(int k) const override {
        return prepared(k) && converged_[static_cast<std::size_t>(k)];
    }
    double live_lz() const override { return lz_display_; }
    int chiral_pair_base() const override {
        if (active_chiral_pair_ >= 0) {
            return active_chiral_pair_;
        }
        if (pending_chiral_pair_ >= 0) {
            return pending_chiral_pair_;
        }
        const int at =
            cursor_.pending() >= 0 ? cursor_.pending() : cursor_.shown;
        const DegeneratePair p = benzene_degenerate_pair(at);
        return p.valid() ? p.first : -1;
    }
    int chiral_sign() const override { return active_chiral_sign_; }
    int pending_chiral_sign() const override { return pending_chiral_sign_; }

    void prepare(int k) override {
        if (!gpu_ok_ || k < 0 || k >= kStates) {
            return;
        }
        MoleculeDirectorBase::prepare(k);
        if (prepared(k) || cursor_.pending() >= 0) {
            clear_chiral(true);  // psi was replaced; a refusal leaves it alone
        }
    }

    bool prepare_chiral(int k, int chirality) override {
        const DegeneratePair pair = benzene_degenerate_pair(k);
        if (!gpu_ok_ || chirality == 0 || !pair.valid()) {
            return false;
        }
        showing_random_ = false;
        const int sign = chirality > 0 ? 1 : -1;
        const bool p1 = prepared_[static_cast<std::size_t>(pair.first)];
        const bool p2 = prepared_[static_cast<std::size_t>(pair.second)];
        if (p1 && p2) {
            cancel_relax();
            engine_.release_relax_tables();
            clear_chiral(false);
            title_dirty_ = true;
            return activate_chiral(pair, sign);
        }
        pending_chiral_pair_ = pair.first;
        pending_chiral_sign_ = sign;
        const int want = !p1 ? pair.first : pair.second;
        cursor_.request(want);
        advance_chain();
        title_dirty_ = true;
        if (cursor_.pending() < 0) {
            return false;  // did not start: psi and its label stand
        }
        active_chiral_pair_ = -1;
        active_chiral_sign_ = 0;
        lz_display_ = 0.0;
        return true;
    }

    bool awaits_relax(int k) const override {
        if (pending_chiral_pair_ >= 0 && k >= 0 && k < kStates) {
            const DegeneratePair pair =
                benzene_degenerate_pair(pending_chiral_pair_);
            if (pair.valid()) {
                const LadderTrack track = rung_track(pair.first);
                const std::array<int, kStates> secs = sector_table();
                return sector_awaits_relax(prepared_, secs, track, pair.first,
                                           k) ||
                       sector_awaits_relax(prepared_, secs, track, pair.second,
                                           k);
            }
        }
        return MoleculeDirectorBase::awaits_relax(k);
    }

    void tick() override {
        const bool cpu_real_time =
            !use_gpu_path() && stepping_ == BaseStepping::RealTime;
        MoleculeDirectorBase::tick();
        if (cpu_real_time && active_chiral_pair_ < 0) {
            lz_display_ = std::numeric_limits<double>::quiet_NaN();
        }
    }

    void measure_now() override {
        cancel_relax();
        if (!ensure_cpu_current()) {
            return;  // nothing will collapse (keep active chiral state intact)
        }
        clear_chiral(true);
        MoleculeDirectorBase::measure_now();
        if (cpu_is_truth_) {
            lz_display_ = ses::mean_lz(sim_.psi());
        }
    }

    void seed_random() override {
        if (!gpu_ok_) {
            return;
        }
        clear_chiral(true);
        MoleculeDirectorBase::seed_random();
        if (cpu_is_truth_) {
            lz_display_ = ses::mean_lz(sim_.psi());
        }
    }

    // |<state on screen|psi>|^2: 1 while an eigenstate only turns its phase.
    double shown_fidelity() override {
        const int k = cursor_.shown;
        if (!gpu_ok_ || k < 0 || buf_[static_cast<std::size_t>(k)] < 0) {
            return 0.0;
        }
        const std::complex<double> c =
            engine_.inner_with_psi(buf_[static_cast<std::size_t>(k)]);
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        return np.sum > 0.0 ? std::norm(c) / np.sum : 0.0;
    }

    // E / D walk the track of the pending top, else of the state on screen
    // (sigma when neither). From an active or pending chiral pair, Up steps
    // above pair.second and Down steps below pair.first on the same track.
    bool excite(Rung dir) override {
        const int ch_base = active_chiral_pair_ >= 0 ? active_chiral_pair_
                                                     : pending_chiral_pair_;
        if (ch_base >= 0) {
            const DegeneratePair pair = benzene_degenerate_pair(ch_base);
            const LadderTrack t = rung_track(pair.first);
            const int target =
                dir == Rung::Up ? pair.second + 1 : pair.first - 1;
            if (!t.holds(target) || !gpu_ok_) {
                return false;
            }
            prepare(target);
            return true;
        }
        const int at = cursor_.pending() >= 0 ? cursor_.pending() : cursor_.shown;
        const LadderTrack t = rung_track(std::max(at, 0));
        const LadderStep s = dir == Rung::Up ? cursor_.up(t) : cursor_.down(t);
        if (!s.accepted || !gpu_ok_) {
            return false;
        }
        prepare(s.target);
        return true;
    }

    bool handle_key(char key) override {
        switch (key) {
            case 'E': excite(Rung::Up); return true;
            case 'D': excite(Rung::Down); return true;
            case 'C': set_chiral(+1); return true;
            case 'V': set_chiral(-1); return true;
            default: return MoleculeDirectorBase::handle_key(key);
        }
    }

    double marker_opacity() const override { return ball_opacity_; }
    void set_marker_opacity(double a) override {
        const double v = ses::clamp_marker_opacity(a);
        if (v != ball_opacity_) {
            ball_opacity_ = v;
            rebuild_markers();
        }
    }

    double default_camera_azimuth() const override { return 0.3; }
    double default_camera_elevation() const override { return 0.7; }
    double default_camera_distance() const override { return 40.0; }

    // Ball-and-stick: bonds as an overlay curve, atoms as CPK marker balls.
    int overlay_curve_count() const override { return 1; }
    OverlayCurve overlay_curve(int /*i*/) const override {
        return {ring_marker_.data(),
                static_cast<int>(ring_marker_.size() / 3),
                0.55f, 0.55f, 0.60f, 0.9f};
    }

protected:
    const char* scene_name() const override {
        return "Stripped benzene (first electron over bare nuclei)";
    }
    const char* relax_label() const override { return "relaxing"; }

    ses::WavepacketSimulation remake_simulation() const override {
        return make();
    }

    // Carbons first, then hydrogens (charges() depends on this order); exact
    // D6h regular hexagon (no lattice snapping) so degenerate ring pairs keep
    // quasi-exact degeneracy for chiral ring-current superpositions.
    std::vector<ses::Vec3d> centers() const override {
        std::vector<ses::Vec3d> c = hexagon_ring(kBzRingR);
        const std::vector<ses::Vec3d> h = hexagon_ring(kBzRingR + kBzCH);
        c.insert(c.end(), h.begin(), h.end());
        return c;
    }
    std::vector<double> charges() const override {
        std::vector<double> q(12, kBzZC);
        for (int i = 6; i < 12; ++i) {
            q[static_cast<std::size_t>(i)] = kBzZH;
        }
        return q;
    }
    const char* orbital_name(int k) const override {
        if (k < 0 || k >= kBzStates + kBzPiStates) {
            return "";
        }
        const std::size_t at = static_cast<std::size_t>(k);
        const bool certified =
            !prepared_[at] ||
            sector_certified(converged_, sector_table(), rung_track(k), k);
        label_[at] = k < kBzStates
                         ? ladder_label(k, kBzCoreStates,
                                        prepared_[at] ? parity_[at] : 0,
                                        certified)
                         : pi_label(k - kBzStates, certified);
        return label_[at].c_str();
    }

    LadderTrack rung_track(int k) const override {
        return ladder_track(k, kBzStates, kBzPiStates);
    }
    // The pi chain stays z-odd: no sigma rung is deflated under it.
    int rung_z_parity(int k) const override { return k >= kBzStates ? -1 : 0; }
    std::optional<ses::MirrorSector> rung_sector(int k) const override {
        if (k < 0 || k >= ses::kBenzeneOrbitals) {
            return std::nullopt;
        }
        return ses::benzene_orbital_spec(k).sector;
    }

    // 1st-order Ritz-Galerkin SALC LCAO seed for every rung 0..17 (core 1s,
    // valence C-C sigma hybrids, and valence C 2p_z/3p_z pi orbitals).
    ses::Field3D state_seed(int k) const override {
        if (k < 0 || k >= ses::kBenzeneOrbitals) {
            return ground_seed();
        }
        return ses::synthesize_benzene_lcao(
            sim_.grid(), hexagon_ring(kBzRingR), kBzZC, k);
    }
    double geometry_parameter(int /*variant*/) const override { return 0.0; }
    double clamp_parameter(double /*p*/) const override { return 0.0; }
    void geometry_changed() override { rebuild_markers(); }

    void on_relax_cancelled() override { clear_chiral(false); }

    void after_reset() override {
        clear_chiral(true);
        pair_lz_.fill(0.0);
        pair_lz_ready_.fill(false);
        MoleculeDirectorBase::after_reset();
    }

    void after_leaving_gpu(bool device_alive) override {
        clear_chiral(true);
        pair_lz_.fill(0.0);
        pair_lz_ready_.fill(false);
        MoleculeDirectorBase::after_leaving_gpu(device_alive);
        lz_display_ = ses::mean_lz(sim_.psi());  // the CPU copy shows now
    }

    void run_real_time_batch() override {
        if (active_chiral_pair_ < 0) {
            if (!std::isnan(lz_display_)) {
                lz_display_ = std::numeric_limits<double>::quiet_NaN();
                title_dirty_ = true;
            }
        } else if (gpu_title_due_) {
            const DegeneratePair pair =
                benzene_degenerate_pair(active_chiral_pair_);
            if (pair.valid()) {
                const int h1 = buf_[static_cast<std::size_t>(pair.first)];
                const int h2 = buf_[static_cast<std::size_t>(pair.second)];
                const double ell =
                    pair_lz_[static_cast<std::size_t>(pair.index)];
                const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
                if (h1 >= 0 && h2 >= 0 && np.ok && np.sum > 0.0) {
                    const std::complex<double> c1 = engine_.inner_with_psi(h1);
                    const std::complex<double> c2 = engine_.inner_with_psi(h2);
                    lz_display_ = ses::two_state_mean_lz(ell, c1, c2, np.sum);
                } else {
                    lz_display_ = std::numeric_limits<double>::quiet_NaN();
                }
            }
        }
        MoleculeDirectorBase::run_real_time_batch();
    }

    void after_state_captured(int k, const ses::Field3D& f) override {
        lz_display_ = 0.0;
        const DegeneratePair pair = benzene_degenerate_pair(k);
        if (pair.valid() &&
            prepared_[static_cast<std::size_t>(pair.first)] &&
            prepared_[static_cast<std::size_t>(pair.second)]) {
            finalize_degenerate_pair(pair, k, f);
        }
        if (pending_chiral_pair_ >= 0) {
            const DegeneratePair want_pair =
                benzene_degenerate_pair(pending_chiral_pair_);
            if (want_pair.valid()) {
                const bool p1 =
                    prepared_[static_cast<std::size_t>(want_pair.first)];
                const bool p2 =
                    prepared_[static_cast<std::size_t>(want_pair.second)];
                if (!p1 || !p2) {
                    const int next_member =
                        !p1 ? want_pair.first : want_pair.second;
                    cursor_.request(next_member);
                    advance_chain();
                    return;
                }
                const int sign = pending_chiral_sign_;
                clear_chiral(false);
                engine_.release_relax_tables();
                activate_chiral(want_pair, sign);
                return;
            }
            clear_chiral(false);
        }
        MoleculeDirectorBase::after_state_captured(k, f);
    }

    std::string title_suffix() override {
        std::string s{"  uniform ring (the X-ray geometry)"};
        const std::string lz_tag =
            std::isfinite(lz_display_)
                ? strf("<Lz> = {:+.3f} hbar", lz_display_)
                : std::string{"<Lz> = n/a"};
        if (active_chiral_pair_ >= 0) {
            const DegeneratePair pair =
                benzene_degenerate_pair(active_chiral_pair_);
            if (pair.valid()) {
                const double e_pair =
                    0.5 * (e_[static_cast<std::size_t>(pair.first)] +
                           e_[static_cast<std::size_t>(pair.second)]);
                s += strf("  chiral {} {}: {}, E = {:.2f} eV, {}", pair.irrep,
                          active_chiral_sign_ > 0 ? "+" : "-",
                          chiral_combination(
                              pair_lz_[static_cast<std::size_t>(pair.index)],
                              active_chiral_sign_, orbital_name(pair.first),
                              orbital_name(pair.second)),
                          e_pair * kHaToEv, lz_tag);
            }
        } else if (cursor_.shown >= 0) {
            const LadderTrack t = rung_track(cursor_.shown);
            s += strf("  {} {}/{}: {}, E = {:.2f} eV, {}",
                      t.base == 0 ? "state" : "pi chain",
                      cursor_.shown - t.base + 1, t.count,
                      orbital_name(cursor_.shown),
                      e_[static_cast<std::size_t>(cursor_.shown)] * kHaToEv,
                      lz_tag);
        }
        if (cursor_.pending() >= 0) {
            if (pending_chiral_pair_ >= 0) {
                const DegeneratePair pair =
                    benzene_degenerate_pair(pending_chiral_pair_);
                const LadderTrack t = rung_track(cursor_.target);
                s += strf("  (relaxing {} {} toward chiral {} {})",
                          t.base == 0 ? "state" : "pi",
                          cursor_.target - t.base + 1, pair.irrep,
                          pending_chiral_sign_ > 0 ? "+" : "-");
            } else {
                const LadderTrack t = rung_track(cursor_.want);
                s += strf("  (relaxing {} {} of {} requested)",
                          t.base == 0 ? "state" : "pi",
                          cursor_.target - t.base + 1,
                          cursor_.want - t.base + 1);
            }
        }
        s += "  BARE nuclei: 6 C (Z=6) + 6 H (Z=1), band-limited Coulomb, "
             "exact D6h hexagon; C6H6^41+ first electron.  keys: E/D excite/"
             "de-excite, C/V chiral +-, 2..9 states 1..8";
        return s;
    }

private:
    // Bitwise mirror-symmetric D6h regular hexagon (avoids sin(pi) != 0).
    static std::vector<ses::Vec3d> hexagon_ring(double radius) {
        const double half = 0.5 * radius;
        const double s3 = 0.5 * std::sqrt(3.0) * radius;
        return {
            {radius, 0.0, 0.0},
            {half, s3, 0.0},
            {-half, s3, 0.0},
            {-radius, 0.0, 0.0},
            {-half, -s3, 0.0},
            {half, -s3, 0.0},
        };
    }

    static ses::WavepacketSimulation make() {
        const ses::Grid1D axis{-kBzBox, kBzBox, kBzPoints};
        const ses::Grid3D grid{axis, axis, axis};
        std::vector<double> v = ses::regularized_coulomb_potential(
            grid, kBzZC, hexagon_ring(kBzRingR));
        const std::vector<double> vh = ses::regularized_coulomb_potential(
            grid, kBzZH, hexagon_ring(kBzRingR + kBzCH));
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] += vh[i];
        }
        return ses::WavepacketSimulation{ses::WavepacketSimulation::Config{
            grid,
            std::move(v),
            ses::Vec3d{},
            ses::Vec3d{1.8, 1.8, 1.2},
            ses::Vec3d{},
            kBzDt,
        }};
    }

    void clear_chiral(bool clear_active) {
        pending_chiral_pair_ = -1;
        pending_chiral_sign_ = 0;
        if (clear_active) {
            active_chiral_pair_ = -1;
            active_chiral_sign_ = 0;
            lz_display_ = 0.0;
        }
    }

    // Measure off-diagonal <psi_1 | L_z | psi_2> once when both members of a
    // degenerate pair are cached, enforce ascending energy order (e_[first] <=
    // e_[second]), and leave psi matching the just-landed slot.
    void finalize_degenerate_pair(const DegeneratePair& pair, int landed_k,
                                  const ses::Field3D& f_landed) {
        const int other = pair.partner(landed_k);
        const std::size_t i1 = static_cast<std::size_t>(pair.first);
        const std::size_t i2 = static_cast<std::size_t>(pair.second);
        const std::size_t io = static_cast<std::size_t>(other);
        const std::size_t ik = static_cast<std::size_t>(landed_k);

        double ell = 0.0;
        bool read_ok = false;
        if (buf_[io] >= 0) {
            engine_.copy_into_psi(buf_[io]);
            if (engine_.readback(readback_buf_)) {
                const ses::Field3D f_other = field_from_readback();
                const ses::Field3D& f_first =
                    (landed_k == pair.first) ? f_landed : f_other;
                const ses::Field3D& f_second =
                    (landed_k == pair.second) ? f_landed : f_other;
                ell = ses::chiral_coupling(f_first, f_second).ell;
                read_ok = true;
            }
        }

        if (e_[i1] > e_[i2]) {
            std::swap(buf_[i1], buf_[i2]);
            std::swap(e_[i1], e_[i2]);
            std::swap(parity_[i1], parity_[i2]);
            std::swap(converged_[i1], converged_[i2]);
            std::swap(slot_sector_[i1], slot_sector_[i2]);
            ell = -ell;
        }
        if (read_ok) {
            pair_lz_[static_cast<std::size_t>(pair.index)] = ell;
            pair_lz_ready_[static_cast<std::size_t>(pair.index)] = true;
        }

        if (buf_[ik] >= 0) {
            engine_.copy_into_psi(buf_[ik]);
            show_device_psi();
            relax_energy_display_ = e_[ik];
        }
    }

    bool activate_chiral(const DegeneratePair& pair, int sign) {
        const std::size_t i1 = static_cast<std::size_t>(pair.first);
        const std::size_t i2 = static_cast<std::size_t>(pair.second);
        const std::size_t ip = static_cast<std::size_t>(pair.index);
        if (buf_[i1] < 0 || buf_[i2] < 0) {
            return false;
        }
        const auto restore_prev_psi = [this]() {
            if (cursor_.shown >= 0 &&
                cursor_.shown < kStates &&
                buf_[static_cast<std::size_t>(cursor_.shown)] >= 0) {
                engine_.copy_into_psi(
                    buf_[static_cast<std::size_t>(cursor_.shown)]);
            } else {
                cpu_is_truth_ = true;
            }
        };
        if (!pair_lz_ready_[ip]) {
            engine_.copy_into_psi(buf_[i1]);
            if (!engine_.readback(readback_buf_)) {
                restore_prev_psi();
                return false;
            }
            const ses::Field3D f1 = field_from_readback();
            engine_.copy_into_psi(buf_[i2]);
            if (!engine_.readback(readback_buf_)) {
                restore_prev_psi();
                return false;
            }
            const ses::Field3D f2 = field_from_readback();
            pair_lz_[ip] = ses::chiral_coupling(f1, f2).ell;
            pair_lz_ready_[ip] = true;
        }
        const ses::ChiralCoupling coup{pair_lz_[ip], std::abs(pair_lz_[ip])};
        const double s = coup.phase_sign_for(sign);
        const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
        engine_.copy_into_psi(buf_[i1]);
        engine_.scale(static_cast<float>(inv_sqrt2));
        engine_.add_state_into_psi(buf_[i2], 0.0, s * inv_sqrt2);
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (!np.ok || !(np.sum > 0.0)) {
            restore_prev_psi();
            return false;
        }
        engine_.scale(static_cast<float>(1.0 / std::sqrt(np.sum)));
        stepping_ = BaseStepping::RealTime;
        cursor_.psi_replaced();
        active_chiral_pair_ = pair.first;
        active_chiral_sign_ = sign;
        lz_display_ = static_cast<double>(sign) * coup.magnitude;
        show_device_psi();
        title_dirty_ = true;
        return true;
    }

    // Full skeleton in one overlay curve: hexagon with a C->H spoke drawn and
    // retraced at each vertex.
    void rebuild_markers() {
        const std::vector<ses::Vec3d> c = hexagon_ring(kBzRingR);
        const std::vector<ses::Vec3d> h = hexagon_ring(kBzRingR + kBzCH);
        ring_marker_.clear();
        auto put = [&](const ses::Vec3d& p) {
            ring_marker_.push_back(static_cast<float>(p.x));
            ring_marker_.push_back(static_cast<float>(p.y));
            ring_marker_.push_back(static_cast<float>(p.z));
        };
        for (int i = 0; i < 6; ++i) {
            put(c[static_cast<std::size_t>(i)]);
            put(h[static_cast<std::size_t>(i)]);
            put(c[static_cast<std::size_t>(i)]);
        }
        put(c[0]);  // close the hexagon
        // CPK greys (the cloud owns the hues): carbon dark, hydrogen white.
        balls_.clear();
        for (int i = 0; i < 6; ++i) {
            balls_.push_back(
                ball(c[static_cast<std::size_t>(i)], kBzBallC, 0.36f, 0.36f,
                     0.40f));
        }
        for (int i = 0; i < 6; ++i) {
            balls_.push_back(
                ball(h[static_cast<std::size_t>(i)], kBzBallH, 1.0f, 1.0f,
                     1.0f));
        }
        for (SceneMarker& b : balls_) {
            b.opacity = static_cast<float>(ball_opacity_);
        }
    }

    std::vector<float> ring_marker_;
    double ball_opacity_ = kBzBallOpacity;
    mutable std::array<std::string, kBzStates + kBzPiStates> label_;
    std::array<double, 4> pair_lz_{};
    std::array<bool, 4> pair_lz_ready_{};
    int active_chiral_pair_ = -1;
    int active_chiral_sign_ = 0;
    int pending_chiral_pair_ = -1;
    int pending_chiral_sign_ = 0;
    double lz_display_ = 0.0;
};

}  // namespace ses_shell
