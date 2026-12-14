module;
#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>
export module ses.scenario.tunneling_director;
export import ses.scenario.base_director;

export namespace ses_shell {

constexpr double kTunnelBox = 80.0;      // Bohr; h = 0.625 (256^3)
constexpr int kTunnelPoints = 256;
constexpr double kTunnelDt = 0.04;
constexpr double kTunnelV0 = 0.25;       // Ha
// Plane wave: T = [1 + V0^2 sinh^2(kappa w) / (4E(V0-E))]^-1,
// kappa = sqrt(2(V0-E)); the packet's average is higher (its fast half).
constexpr double kTunnelXLo = 0.0;
constexpr double kTunnelXHi = 5.0;
constexpr double kTunnelK0 = 0.5;        // mean E = k^2/2 = 0.125 < V0
constexpr double kTunnelLaunchX = -30.0;
constexpr double kTunnelSigma = 5.0;

class TunnelingDirector final : public BaseDirector, public TunnelApi {
public:
    TunnelingDirector() : BaseDirector(make()) {}

    TunnelApi* tunnel() override { return this; }

    // Selftest hook.
    double transmitted_max() const override { return t_max_.value_or(0.0); }

protected:
    ses::WavepacketSimulation remake_simulation() const override { return make(); }
    const char* scene_name() const override { return "Quantum tunneling"; }
    double absorber_width() const override { return 20.0; }
    double absorber_peak() const override { return 0.3; }  // Ha
    bool relax_allowed() const override { return false; }  // no bound target

    // No marker: an origin ball would misread as a nucleus; renderer draws the slab.
    int marker_count() const override { return 0; }
    std::optional<Slab> barrier_slab() const override {
        return Slab{kTunnelXLo, kTunnelXHi};
    }
    // Slight angle keeps the 3D depth cue on the wall.
    double default_camera_azimuth() const override { return 0.18; }
    double default_camera_elevation() const override { return 0.22; }

    std::string title_suffix() override {
        return strf("  V0 = {:.2f} eV, E = {:.2f} eV (forbidden)  P(x<{:.0f}) {} | "
                    "P(x>{:.0f}) {} ({})",
                    kTunnelV0 * kHaToEv,
                    0.5 * kTunnelK0 * kTunnelK0 * kHaToEv, kTunnelXLo,
                    probability_text(p_left_), kTunnelXHi,
                    probability_text(p_right_),
                    t_max_ ? strf("max T {:.3f}", *t_max_)
                           : std::string("measured: no max T until reset"));
    }

    // Slab transmission tallies via the base probe (gate/cadence/skip there).
    void after_step_batch() override {
        const ses::Grid3D& g = sim_.grid();
        const double dv = g.cell_volume();
        std::vector<double> xs;
        for (int i = 0; i < g.x.n; ++i) {
            xs.push_back(g.x.coord(i));
        }
        double left = 0.0;
        double right = 0.0;
        if (!probe_readback([&](int i, int /*j*/, int /*k*/, double d2) {
                const double d = d2 * dv;
                const double x = xs[static_cast<std::size_t>(i)];
                if (x < kTunnelXLo) {
                    left += d;
                } else if (x >= kTunnelXHi) {
                    right += d;
                }
            })) {
            return;
        }
        p_left_ = left;
        p_right_ = right;
        if (t_max_) {
            t_max_ = std::max(*t_max_, right);
        }
        title_dirty_ = true;
    }

    // A measured packet is not the fired one: its P(x>hi) is no transmission.
    void on_new_state() override {
        p_left_.reset();
        p_right_.reset();
        t_max_.reset();
    }
    void after_reset() override { t_max_ = 0.0; }

private:
    static std::string probability_text(std::optional<double> p) {
        return p ? strf("{:.3f}", *p) : std::string("--");
    }

    static ses::WavepacketSimulation make() {
        const ses::Grid1D axis{-kTunnelBox, kTunnelBox, kTunnelPoints};
        const ses::Grid3D grid{axis, axis, axis};
        return ses::WavepacketSimulation{ses::WavepacketSimulation::Config{
            .grid = grid,
            .potential =
                ses::barrier_potential(grid, kTunnelV0, kTunnelXLo, kTunnelXHi),
            .r0 = ses::Vec3d{kTunnelLaunchX, 0.0, 0.0},
            .sigma = ses::Vec3d{kTunnelSigma, kTunnelSigma, kTunnelSigma},
            .k0 = ses::Vec3d{kTunnelK0, 0.0, 0.0},
            .dt = kTunnelDt,
        }};
    }

    std::optional<double> p_left_;  // none = not probed yet
    std::optional<double> p_right_;
    std::optional<double> t_max_ = 0.0;  // none = not the fired packet
};

}  // namespace ses_shell
