module;
#include <numbers>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <complex>
#include <memory>
#include <string>
#include <utility>
#include <vector>
export module ses.scenario.corral2d_director;
export import ses.scenario.lattice2d_director;
import ses.potential;
import ses.imaginary_time;
import ses.observables;
import ses.propagator;
import ses.parallel;
import ses.vk.engine_blobs;
import ses.wavepacket;


// Quantum corral (Crommie, Lutz & Eigler, IBM 1993): 48 Fe adatoms on
// Cu(111). B = 0 -> spectral split-operator (physics-first; not Peierls).
// Contracts: tests/corral2d_test.cpp.


export namespace ses_shell {

constexpr double kCr2dBox = 16.0;
constexpr int kCr2dN = 512;
constexpr int kCr2dNz = 4;
constexpr double kCr2dZHalf = 2.0;
constexpr double kCr2dSurfH = 6.0;
constexpr int kCr2dMeshStride = 1;
constexpr double kCr2dDt = 0.02;
// Anneal coarse -> fine: fine dtau polishes the Strang [T,V] bias before capture.
constexpr double kCr2dCoarseDtau = 0.05;
constexpr double kCr2dFineDtau = 0.005;
constexpr int kCr2dAtoms = 48;
constexpr double kCr2dR = 10.0;
constexpr double kCr2dRMin = 6.0;
constexpr double kCr2dRMax = 12.0;
constexpr double kCr2dBumpA = 1.5;
constexpr double kCr2dBumpSigma = 0.6;
// Gaussian envelopes exp(-r^2 / (4 sigma^2)).
constexpr double kCr2dPacketSigma = 1.5;  // fired probe packet
constexpr double kCr2dSeedSigma = 4.0;    // relax seed
// Cu(111) surface-state effective mass (Crommie et al.), atomic units.
constexpr double kCr2dMass = 0.38;
// open-boundary quadratic CAP peak (Ha), same as qpc / doubleslit
constexpr double kCr2dCapW0 = 4.0;
// leaky-fence absorber peak (partial absorption)
constexpr double kCr2dFenceW0 = 0.8;
constexpr int kCr2dMaxStates = 6;
constexpr double kCr2dConvTol = 1e-7;
constexpr double kCr2dCoarseTol = 1e-5;

class Corral2DDirector final : public Lattice2DDirectorBase,
                               public CorralApi {
public:
    Corral2DDirector()
        : Lattice2DDirectorBase(kCr2dBox, kCr2dN, kCr2dNz, kCr2dZHalf) {
        rebuild_potential();
        start_relax(0);
    }

    void release_gpu() override { gpu_.leave(); }
    bool steps_on_gpu() const override { return gpu_.active; }

    CorralApi* corral() override { return this; }

    // ---- CorralApi ----
    void set_radius(double r) override {
        radius_ = std::clamp(r, kCr2dRMin, kCr2dRMax);
        rebuild_potential();
        start_relax(0);
    }
    double radius() const override { return radius_; }
    double mass() const override { return kCr2dMass; }
    void relax_next() override {
        if (!relaxing_ &&
            static_cast<int>(captured_.size()) < kCr2dMaxStates) {
            start_relax(static_cast<int>(captured_.size()));
        }
    }
    int captured() const override {
        return static_cast<int>(captured_.size());
    }
    double energy(int k) const override {
        return k >= 0 && k < static_cast<int>(energies_.size())
                   ? energies_[static_cast<std::size_t>(k)]
                   : 0.0;
    }
    double confinement() const override {
        double inside = 0.0;
        double total = 0.0;
        for (int j = 0; j < kCr2dN; ++j) {
            for (int i = 0; i < kCr2dN; ++i) {
                const double w = std::norm(psi_(i, j, 0));
                total += w;
                if (std::hypot(phys_grid_.x.coord(i),
                               phys_grid_.y.coord(j)) <= radius_) {
                    inside += w;
                }
            }
        }
        return total > 0.0 ? inside / total : 0.0;
    }
    bool relaxing() const override { return relaxing_; }
    void fire_packet() override {
        disp_peak_ = 0.0;  // re-snap surface normalizer
        relaxing_ = false;
        relax_poll_steps_ = 0;
        drop_gpu_relax_tables();
        psi_ = ses::gaussian_wavepacket(
            phys_grid_, ses::Vec3d{},
            ses::Vec3d{kCr2dPacketSigma, kCr2dPacketSigma, 1.0}, ses::Vec3d{});
        gpu_.dirty = true;
        mark_fired();
    }

    // CONTRACT: tests/corral2d_director_test.cpp FermiWaveIsQuasiStationary.
    void fermi_wave() override {
        // Node count fence-limited: highest J0 zero the fence still quasi-confines.
        const double j0_n = 8.653727912911013;  // 3rd zero of J0
        const double kf = j0_n / radius_;
        disp_peak_ = 0.0;  // re-snap surface normalizer
        relaxing_ = false;
        relax_poll_steps_ = 0;
        drop_gpu_relax_tables();
        ses::parallel_for(kCr2dN, [&](int j) {
            const double y = phys_grid_.y.coord(j);
            for (int i = 0; i < kCr2dN; ++i) {
                const double x = phys_grid_.x.coord(i);
                const double r = std::sqrt(x * x + y * y);
                double w = 1.0;
                if (r > radius_) {
                    const double t = (r - radius_) / (2.0 * kCr2dBumpSigma);
                    w = t >= 1.0 ? 0.0 : std::cos(0.5 * std::numbers::pi * t);
                    w *= w;
                }
                psi_(i, j, 0) = w * std::cyl_bessel_j(0.0, kf * r);
            }
        });
        ses::normalize(psi_);
        gpu_.dirty = true;
        mark_fired();
    }

    void reset_simulation() override {
        captured_.clear();
        energies_.clear();
        release_gpu_deflation();
        drop_gpu_relax_tables();
        start_relax(0);
    }

    void do_set_real_time() override {
        if (relaxing_) {
            relaxing_ = false;
            relax_poll_steps_ = 0;
            drop_gpu_relax_tables();
            dirt_.title_dirty = true;
        }
    }

    bool handle_key(char key) override {
        switch (key) {
        case '5':
            fermi_wave();
            return true;
        case '2':
            reset_simulation();
            return true;
        case '3':
            relax_next();
            return true;
        case 'F':
            fire_packet();
            return true;
        default:
            return false;
        }
    }

    double sim_dt() const override { return kCr2dDt; }

    // ---- STM-style surface display ----
    double default_camera_distance() const override { return 60.0; }

    int marker_count() const override { return kCr2dAtoms; }
    SceneMarker marker(int i) const override {
        const auto [ax, ay] = atom_xy(i);
        return {.x = static_cast<float>(ax),
                .y = static_cast<float>(ay),
                .radius = 0.45f,
                .r = 0.88f, .g = 0.42f, .b = 0.15f};
    }

    std::string title_text() override {
        std::string s = strf(
            "Quantum corral (48 adatoms, IBM 1993)  |  t = {:.1f} au  "
            "R = {:.1f}  states {}",
            sim_time_, radius_, captured());
        for (std::size_t k = 0; k < energies_.size(); ++k) {
            s += strf("  E{} = {:.3f} eV", k, energies_[k] * kHaToEv);
        }
        if (relaxing_) {
            s += "  [relaxing...]";
        }
        s += "  keys: 2 ground / 3 next state / 5 Fermi wave / F packet";
        return s;
    }

protected:
    // B = 0 spectral scene with the Cu(111) effective mass m* = 0.38: GPU is
    // the mass-aware split-operator Engine (real time, damp absorber) + its
    // deflated ITP (relax). Not the Peierls engine. The relax tables come
    // from the CPU ITP (mass baked); the disc-cut projection runs on the CPU
    // between chunks (re-upload). vkcheck: check_engine_planar_mass (512^2 x 1
    // real time); relax/deflation only via the cubic 8^3, m = 1
    // check_engine_relax/_deflation -- no planar relax oracle yet.
    void do_init_compute(ses_vk::DeviceContext& ctx, bool device_ok) override {
        defl_.clear();  // handles of an engine left behind
        relax_tables_stage_ = -1;
        // The absorber IS the fence leak + open boundary: without it the GPU
        // would step a different H.
        gpu_.adopt(device_ok &&
                   gpu_.engine.initialize(ctx, phys_grid_,
                                          ses_vk::engine_blobs(kCr2dN), v_,
                                          kCr2dDt, psi_.data(), kCr2dMass) &&
                   gpu_.engine.set_absorber(damp_));
        gpu_.dirty = false;  // initialize() uploaded the current psi_
    }

    bool is_relaxing() const override { return relaxing_; }

    void rebuild_display() override {
        rebuild_surface(psi_, kCr2dSurfH, kCr2dMeshStride);
    }

    void do_steps(int n) override {
        if (relaxing_) {
            // Disc projection between chunks makes prep the closed-corral
            // Dirichlet problem; without it the leaky fence drains relax into
            // the outside continuum and no plateau forms. Cut BEFORE each
            // chunk: the step it leaves at r = R adds ~30% to <T>, so the
            // polled and captured psi_ must not carry it. Real time (F) is
            // the leaky H, unprojected.
            constexpr int kCr2dRelaxPollSteps = 4 * 8;
            constexpr int kCr2dCoarseCutSteps = 20;  // tau 1.0
            int total_left = 4 * n;
            while (total_left > 0 && relaxing_) {
                const int chunk =
                    fine_ ? kCr2dRelaxPollSteps : kCr2dCoarseCutSteps;
                const int need = kCr2dRelaxPollSteps - relax_poll_steps_;
                int left = std::min(total_left, need);
                const int ran = left;
                bool gpu = gpu_.active && ensure_gpu_relax_tables() &&
                           sync_gpu_deflation();
                while (gpu && left > 0) {
                    const int c = std::min(left, chunk);
                    project_disc();  // CPU Dirichlet cut + renorm
                    gpu_.dirty = true;
                    // No peak = the batch did not complete: the readback would
                    // pass the projected seed off as relaxed.
                    gpu = gpu_.run(psi_, [&] {
                        const ses_vk::Engine::RelaxStats stats =
                            defl_.empty()
                                ? gpu_.engine.relax_step(c)
                                : gpu_.engine.relax_deflated_step(defl_, c);
                        return stats.peak > 0.0;
                    });
                    if (gpu) {
                        left -= c;
                    }
                }
                if (gpu_.lost) {
                    return;
                }
                if (!gpu) {
                    std::vector<const ses::Field3D*> lower;
                    lower.reserve(captured_.size());
                    for (const ses::Field3D& s : captured_) {
                        lower.push_back(&s);
                    }
                    while (left > 0) {
                        const int c = std::min(left, chunk);
                        project_disc();
                        (fine_ ? itp_fine_ : itp_coarse_)
                            ->relax_deflated(psi_, lower, c);
                        left -= c;
                    }
                }
                total_left -= ran;
                relax_poll_steps_ += ran;
                if (relax_poll_steps_ >= kCr2dRelaxPollSteps) {
                    relax_poll_steps_ = 0;
                    const double e = ses::mean_energy(psi_, v_, kCr2dMass);
                    const double tol = fine_ ? kCr2dConvTol : kCr2dCoarseTol;
                    if (std::abs(e - last_e_) < tol * std::max(1.0, e)) {
                        if (!fine_) {
                            fine_ = true;  // coarse settled: polish at small dtau
                            conv_streak_ = 0;
                        } else if (++conv_streak_ >= 3) {
                            capture(e);
                        }
                    } else {
                        conv_streak_ = 0;
                    }
                    last_e_ = e;
                }
            }
            return;
        }
        // Damp (fence + open boundary); keep GPU state within a safe fp32 band
        // around unit norm so long runs never underflow or drift from CPU.
        // One batch: the engine applies damp_ after every step.
        if (gpu_.run(psi_, [&] {
                return gpu_.engine.step(n, {.absorb = true});
            })) {
            const double raw_n2 = ses::norm_sq(psi_);
            ses::normalize(psi_);
            if (raw_n2 > 0.0 && std::isfinite(raw_n2) &&
                (raw_n2 < 0.25 || raw_n2 > 4.0)) {
                // Refused: send the normalized psi_ instead.
                gpu_.dirty = !gpu_.engine.scale(
                    static_cast<float>(1.0 / std::sqrt(raw_n2)));
            }
        } else if (gpu_.lost) {
            return;
        } else {
            for (int s2 = 0; s2 < n; ++s2) {
                prop_->step(psi_, 1);
                ses::parallel_for(static_cast<int>(damp_.size()), [&](int i) {
                    psi_.data()[static_cast<std::size_t>(i)] *=
                        damp_[static_cast<std::size_t>(i)];
                });
            }
            ses::normalize(psi_);
        }
        sim_time_ += n * kCr2dDt;
    }

private:
    // Load the coarse or fine ITP weights (m* baked in) into the engine.
    // A failed upload drops the GPU path: relax_step would silently no-op and
    // the plateau test capture the unrelaxed seed.
    bool ensure_gpu_relax_tables() {
        const int want = fine_ ? 1 : 0;
        if (relax_tables_stage_ == want) {
            return true;
        }
        const ses::ImaginaryTimePropagator3D& itp =
            fine_ ? *itp_fine_ : *itp_coarse_;
        if (!gpu_.engine.set_relax_tables(itp.half_potential_weight(),
                                          itp.kinetic_weight(),
                                          fine_ ? kCr2dFineDtau
                                                : kCr2dCoarseDtau,
                                          phys_grid_.cell_volume())) {
            gpu_.leave();
            return false;
        }
        relax_tables_stage_ = want;
        return true;
    }
    // GPU deflation buffers track captured_ (the Gram-Schmidt lower states).
    // A failed buffer drops the GPU path (a -1 handle deflates nothing, so
    // state k would re-converge onto a lower one).
    bool sync_gpu_deflation() {
        while (defl_.size() < captured_.size()) {
            const int h = gpu_.engine.create_state_buffer(
                captured_[defl_.size()].data());
            if (h < 0) {
                gpu_.leave();
                return false;
            }
            defl_.push_back(h);
        }
        return true;
    }
    void release_gpu_deflation() {
        if (gpu_.active) {
            for (int h : defl_) {
                gpu_.engine.release_state(h);
            }
        }
        defl_.clear();
    }
    void drop_gpu_relax_tables() {
        if (gpu_.active && relax_tables_stage_ >= 0) {
            gpu_.engine.release_relax_tables();
        }
        relax_tables_stage_ = -1;
    }

    std::pair<double, double> atom_xy(int a) const {
        const double th = 2.0 * std::numbers::pi * a / kCr2dAtoms;
        return {radius_ * std::cos(th), radius_ * std::sin(th)};
    }

    void rebuild_potential() {
        std::vector<double> v(
            static_cast<std::size_t>(phys_grid_.size()), 0.0);
        for (int a = 0; a < kCr2dAtoms; ++a) {
            const auto [ax, ay] = atom_xy(a);
            for (int j = 0; j < kCr2dN; ++j) {
                const double dy = phys_grid_.y.coord(j) - ay;
                if (std::abs(dy) > 4.0 * kCr2dBumpSigma) {
                    continue;
                }
                for (int i = 0; i < kCr2dN; ++i) {
                    const double dx = phys_grid_.x.coord(i) - ax;
                    if (std::abs(dx) > 4.0 * kCr2dBumpSigma) {
                        continue;
                    }
                    v[static_cast<std::size_t>(
                        phys_grid_.flat(i, j, 0))] +=
                        kCr2dBumpA *
                        std::exp(-(dx * dx + dy * dy) /
                                 (2.0 * kCr2dBumpSigma * kCr2dBumpSigma));
                }
            }
        }
        // damp = absorbing fence x open-boundary CAP. The CAP starts where the
        // box clears the ring (4-10 bohr): k_F = 8.65 / R at m* needs the
        // width, a 3-bohr sin^2 frame returned ~30%.
        const std::vector<double> edge = ses::quadratic_cap_mask(
            phys_grid_, kCr2dBox - radius_, kCr2dCapW0, kCr2dDt);
        damp_ = ses::fence_absorber_mask(v, kCr2dBumpA, kCr2dFenceW0, kCr2dDt);
        for (std::size_t i = 0; i < damp_.size(); ++i) {
            damp_[i] *= edge[i];
        }
        v_ = std::move(v);
        prop_ = std::make_unique<ses::SplitOperator3D>(phys_grid_, v_,
                                                      kCr2dDt, kCr2dMass);
        itp_coarse_ = std::make_unique<ses::ImaginaryTimePropagator3D>(
            phys_grid_, v_, kCr2dCoarseDtau, kCr2dMass);
        itp_fine_ = std::make_unique<ses::ImaginaryTimePropagator3D>(
            phys_grid_, v_, kCr2dFineDtau, kCr2dMass);
        captured_.clear();
        energies_.clear();
        release_gpu_deflation();  // captured basis dropped
        drop_gpu_relax_tables();  // itp weights changed with v_
        gpu_.update([&] {
            return gpu_.engine.set_potential(v_) &&
                   gpu_.engine.set_absorber(damp_);
        });
    }

    void start_relax(int k) {
        // Off-centre to overlap the next mode (deflation cleans the rest), by
        // the golden angle: off every mirror of the ring and the grid, and off
        // the previous seed, so both members of a degenerate pair are reached.
        const double off = k == 0 ? 0.0 : 0.35 * radius_;
        const double th = k * std::numbers::pi * (3.0 - std::sqrt(5.0));
        const double x0 = off * std::cos(th);
        const double y0 = off * std::sin(th);
        psi_ = ses::gaussian_wavepacket(
            phys_grid_, ses::Vec3d{x0, y0, 0.0},
            ses::Vec3d{kCr2dSeedSigma, kCr2dSeedSigma, 1.0}, ses::Vec3d{});
        deflate();
        relaxing_ = true;
        fine_ = false;
        disp_peak_ = 0.0;  // re-snap surface normalizer
        conv_streak_ = 0;
        relax_poll_steps_ = 0;
        last_e_ = 1e30;
        gpu_.dirty = true;
        mark_fired();
    }

    // prep-only Dirichlet cut (zero psi outside R); never in real time.
    void project_disc() {
        ses::parallel_for(kCr2dN, [&](int j) {
            const double y = phys_grid_.y.coord(j);
            for (int i = 0; i < kCr2dN; ++i) {
                if (std::hypot(phys_grid_.x.coord(i), y) > radius_) {
                    psi_(i, j, 0) = 0.0;
                }
            }
        });
        ses::normalize(psi_);
    }

    // Gram-Schmidt against captured states.
    void deflate() {
        for (const ses::Field3D& s : captured_) {
            const std::complex<double> ov = ses::inner_product(s, psi_);
            for (int i = 0; i < phys_grid_.size(); ++i) {
                psi_.data()[static_cast<std::size_t>(i)] -=
                    ov * s.data()[static_cast<std::size_t>(i)];
            }
        }
        ses::normalize(psi_);
    }

    void capture(double e) {
        captured_.push_back(psi_);
        energies_.push_back(e);
        relaxing_ = false;
        relax_poll_steps_ = 0;
        drop_gpu_relax_tables();
        dirt_.title_dirty = true;
    }

    std::vector<double> v_;  // fence potential
    std::vector<double> damp_;
    std::unique_ptr<ses::SplitOperator3D> prop_;
    std::unique_ptr<ses::ImaginaryTimePropagator3D> itp_coarse_;
    std::unique_ptr<ses::ImaginaryTimePropagator3D> itp_fine_;
    std::vector<ses::Field3D> captured_;
    std::vector<double> energies_;
    double radius_ = kCr2dR;
    double last_e_ = 1e30;
    int conv_streak_ = 0;
    int relax_poll_steps_ = 0;
    bool relaxing_ = false;
    bool fine_ = false;  // anneal stage: coarse -> fine

    PlanarEngine<ses_vk::Engine> gpu_;  // mass-aware split-operator + deflated ITP
    std::vector<int> defl_;        // GPU deflation handles (parallel to captured_)
    int relax_tables_stage_ = -1;  // -1 none, 0 coarse, 1 fine
};

}  // namespace ses_shell
