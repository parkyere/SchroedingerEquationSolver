module;
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>
export module ses.scenario.rutherford3d_director;
export import ses.scenario.base_director;
import ses.potential;


// Rutherford scattering: Gaussian packet fired head-on at a repulsive Coulomb
// center.
//
// Unit-mass analog: a real alpha (m~7300, ~5 MeV) is classical and unresolvable
// on a grid. Scattering depends on eta = Z_eff/v (Z_eff = 2Z), not on m and E
// separately, so keep Z_eff physical and scale ENERGY to the alpha velocity:
// E=25 Ha at m=1 -> v=7.07 a.u. -> eta=22.3, matching the gold-alpha experiment.
// E, v and eta are the beam's at infinity: the launch has E - 2Z/|x0| left.
// Scaling Z instead breaks eta. Packet turns at r_min >> a cell, so it never
// samples the regularized core spike.


export namespace ses_shell {

constexpr double kRu3dBox = 40.0;
constexpr int kRu3dPoints = 256;
constexpr double kRu3dZDefault = 79.0;  // gold
constexpr double kRu3dZProj = 2.0;      // alpha (helium)
constexpr double kRu3dAlphaMass = 7294.2995;  // electron masses (CODATA)
constexpr double kRu3dEDefault = 25.0;  // incident KE (Ha)
constexpr double kRu3dEMin = 5.0;
constexpr double kRu3dZMin = 5.0;
constexpr double kRu3dZMax = 100.0;
constexpr double kRu3dAbsorberWidth = 6.0;
constexpr double kRu3dLaunchX = -22.0;
constexpr double kRu3dSigma = 4.0;
static_assert(-kRu3dLaunchX + 3.0 * kRu3dSigma <=
              kRu3dBox - kRu3dAbsorberWidth);
// Fastest beam inside the band |k| < pi/h: room for 4 sigma_k (1/2sigma each)
// and for the absorber ramp, which mixes k over ~pi/width (nearer the edge it
// reflects through the aliased 2k).
constexpr double kRu3dKMax =
    std::numbers::pi * (kRu3dPoints / (2.0 * kRu3dBox) -
                        1.0 / kRu3dAbsorberWidth) -
    4.0 / (2.0 * kRu3dSigma);
constexpr double kRu3dEMax = 0.5 * kRu3dKMax * kRu3dKMax;  // ~41 Ha
static_assert(kRu3dEDefault < kRu3dEMax);
// Slowest beam that turns (r_min = 2Z/E) past the launched packet's front.
constexpr double ru3d_energy_min(double z) {
    return std::max(kRu3dEMin, kRu3dZProj * z /
                                   (-kRu3dLaunchX - 2.0 * kRu3dSigma));
}
static_assert(ru3d_energy_min(kRu3dZMax) < kRu3dEMax);
constexpr double kRu3dBackscatterX = -30.0;  // "returned upstream" beyond this
constexpr double kRu3dDt = 0.01;        // small: V*dt/2 moderate at the turn
// Kick-phase budget for the core cells: |V| <= 2*1.5/dt = 300 Ha, i.e. only
// r < Z_eff/300 is capped while the turning point is r_min = Z_eff/E >=
// Z_eff/41 -- never reachable at any slider setting. Uncapped, the +2Z/h
// core aliased (5 rad) into a -245 Ha trap that collected the absorbed
// packet's residue (--selftest-rutherford closest <r> 4.5 < r_min).
constexpr double kRu3dMaxKickPhase = 1.5;  // rad
constexpr double kRu3dTallyMinNorm = 0.5;   // tallies need the packet present
constexpr double kRu3dRadiusInterval = 0.3;  // au of sim time per <r> sample

class Rutherford3DDirector final : public BaseDirector, public RutherfordApi {
public:
    Rutherford3DDirector() : BaseDirector(make(kRu3dEDefault, kRu3dZDefault)) {}

    RutherfordApi* rutherford() override { return this; }

    // ---- RutherfordApi ----
    void set_energy(double e) override {
        const double v = std::clamp(e, ru3d_energy_min(z_), kRu3dEMax);
        if (v != energy_) {
            energy_ = v;
            reset_simulation();
        }
    }
    double energy() const override { return energy_; }
    void set_z(double z) override {
        const double v = std::clamp(z, kRu3dZMin, kRu3dZMax);
        if (v != z_) {
            z_ = v;
            energy_ = std::max(energy_, ru3d_energy_min(z_));
            reset_simulation();
        }
    }
    double z() const override { return z_; }
    void refire() override { reset_simulation(); }
    // The panel's "Fire alpha (2)": the base key 2 is Relax, which this scene
    // refuses (no bound target), so the advertised hotkey did nothing.
    bool handle_key(char key) override {
        if (key == '2') {
            refire();
            return true;
        }
        return BaseDirector::handle_key(key);
    }
    double turning_point() const override {
        return kRu3dZProj * z_ / energy_;
    }
    double closest_approach() const override {
        return tally_ ? tally_->closest.value_or(0.0) : 0.0;
    }
    double backscattered_fraction() const override {
        return tally_ ? tally_->back : 0.0;
    }

    // Base reset re-uploads psi only; also push the new potential to the engine.
    void reset_simulation() override {
        BaseDirector::reset_simulation();
        if (gpu_ok_) {
            upload_potential_tables();
        }
    }

protected:
    ses::WavepacketSimulation remake_simulation() const override {
        return make(energy_, z_);
    }
    const char* scene_name() const override {
        return "Rutherford scattering (repulsive Coulomb)";
    }
    double absorber_width() const override { return kRu3dAbsorberWidth; }
    bool relax_allowed() const override { return false; }  // no bound target

    // gold nucleus (CPK color)
    int marker_count() const override { return 1; }
    SceneMarker marker(int /*i*/) const override {
        return {0.0f, 0.0f, 0.0f, 0.6f, 0.95f, 0.78f, 0.20f};
    }

    double default_camera_azimuth() const override { return 0.22; }
    double default_camera_elevation() const override { return 0.22; }
    double default_camera_distance() const override { return 110.0; }

    std::string title_suffix() override {
        const double v = std::sqrt(2.0 * energy_);
        const double eta = kRu3dZProj * z_ / v;
        const double alpha_mev = kRu3dAlphaMass * energy_ * kHaToEv * 1e-6;
        std::string s = strf(
            "  {}(Z={:.0f}) <- He++ (alpha; v={:.2f} a.u., eta={:.1f} ~ real "
            "{:.1f} MeV)  E = {:.1f} eV  r_min = {:.1f} bohr  ",
            std::lround(z_) == std::lround(kRu3dZDefault) ? "Au" : "target",
            z_, v, eta, alpha_mev, energy_ * kHaToEv, turning_point());
        if (!tally_) {
            return s + "measured: no tallies until the next fire";
        }
        s += tally_->closest
                 ? strf("closest <r> = {:.1f} ", *tally_->closest)
                 : std::string("closest <r> = -- ");
        return s + strf(" backscatter {:.2f}", tally_->back);
    }

    // <r> weights; m^2 makes the sum, taken before the absorber, the one of
    // the damped psi that norm_and_peak() then normalizes.
    void on_gpu_ready() override {
        const ses::Grid3D& g = sim_.grid();
        const std::vector<double> m =
            ses::absorbing_mask(g.x, absorber_on_ ? absorber_width() : 0.0);
        std::vector<double> w(static_cast<std::size_t>(g.size()));
        ses::for_each_cell(g, [&](int i, int j, int k, int flat) {
            const double x = g.x.coord(i);
            const double y = g.y.coord(j);
            const double z = g.z.coord(k);
            const double mask = m[static_cast<std::size_t>(i)] *
                                m[static_cast<std::size_t>(j)] *
                                m[static_cast<std::size_t>(k)];
            w[static_cast<std::size_t>(flat)] =
                std::sqrt(x * x + y * y + z * z) * mask * mask *
                g.cell_volume();
        });
        if (!engine_.set_tally_weights(w)) {
            std::fprintf(stderr, "rutherford: no <r> tally on this device\n");
        }
    }

    // The batch's first step, tallied: the cadence is sim time, so the
    // minimum does not depend on time_scale.
    void before_step_batch(int /*nsteps*/) override {
        if (!tally_ || sim_time() < tally_->next_radius_t) {
            return;
        }
        double r_sum = 0.0;
        if (!engine_.step_and_tally(1, {.absorb = absorber_on_}, &r_sum)) {
            return;
        }
        --pending_gpu_steps_;
        gpu_time_ += sim_.dt();
        tally_->next_radius_t = sim_time() + kRu3dRadiusInterval;
        // The closest approach is the PACKET's: once the absorber has eaten
        // most of the norm, <r> would report the residue instead.
        const ses_vk::Engine::NormPeak np = engine_.norm_and_peak();
        if (np.ok && np.sum > kRu3dTallyMinNorm) {
            const double mean_r = r_sum / np.sum;
            tally_->closest =
                std::min(tally_->closest.value_or(mean_r), mean_r);
        }
    }

    // Backscatter tally via the base probe (gate/cadence/skip there): the
    // upstream share of what remains, peaked while the reflected packet is
    // being absorbed.
    void after_step_batch() override {
        if (!tally_) {
            return;
        }
        const ses::Grid3D& g = sim_.grid();
        double den = 0.0;
        double back = 0.0;
        if (!probe_readback([&](int i, int /*j*/, int /*k*/, double d) {
                if (d <= 0.0) {
                    return;
                }
                den += d;
                if (g.x.coord(i) < kRu3dBackscatterX) {
                    back += d;
                }
            })) {
            return;
        }
        if (den <= 0.0) {
            return;
        }
        tally_->back = std::max(tally_->back, back / den);
        title_dirty_ = true;
    }

    // A measured packet is not the fired one.
    void on_new_state() override { tally_.reset(); }
    void after_reset() override { tally_.emplace(); }

private:
    static ses::WavepacketSimulation make(double e, double z) {
        const ses::Grid1D axis{-kRu3dBox, kRu3dBox, kRu3dPoints};
        const ses::Grid3D grid{axis, axis, axis};
        // Repulsive: attractive generator + negative charge -2Z -> V = +2Z/r.
        const double p0 =
            std::sqrt(2.0 * (e - kRu3dZProj * z / -kRu3dLaunchX));
        return ses::WavepacketSimulation{ses::WavepacketSimulation::Config{
            grid,
            ses::clamp_trotter_phase(
                ses::regularized_coulomb_potential(grid, -kRu3dZProj * z,
                                                   ses::Vec3d{}),
                kRu3dDt, kRu3dMaxKickPhase),
            ses::Vec3d{kRu3dLaunchX, 0.0, 0.0},
            ses::Vec3d{kRu3dSigma, kRu3dSigma, kRu3dSigma},
            ses::Vec3d{p0, 0.0, 0.0},
            kRu3dDt,
        }};
    }

    double energy_ = kRu3dEDefault;
    double z_ = kRu3dZDefault;

    struct Tally {
        std::optional<double> closest;  // none = not sampled yet
        double back = 0.0;
        double next_radius_t = 0.0;
    };
    std::optional<Tally> tally_{std::in_place};  // none = not the fired packet
};

}  // namespace ses_shell
