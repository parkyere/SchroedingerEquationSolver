module;
#include <numbers>
#include <cstddef>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <volk.h>
export module ses.scenario.spins_director;
export import ses.scenario;
export import ses.spinlattice;
export import ses.spinexact;
import ses.vec;
import ses.vk.spin_engine;


// Heisenberg spin lattice: mean-field product (no entanglement) vs exact 2^16.
// CONTRACT: tests/spin_director_test.cpp, tests/spinlattice_test.cpp +
// tests/spinexact_test.cpp (core) + --selftest-spins.
// volk.h textually first: VK_* macros never cross module boundaries.


export namespace ses_shell {

constexpr int kSlN = 4;
static_assert(kSlN == ses::kExactSide);
constexpr int kSlSites = kSlN * kSlN;
static_assert(kSlSites == ses_vk::SpinMeanFieldEngine::kSites);
constexpr double kSlDt = 0.002;
constexpr int kSlStepsPerTick = 20;
constexpr int kSlExactSteps = 8;     // ~1.7 ms per exact step
constexpr double kSlR = 3.2;
constexpr double kSlPitch = 8.0;
constexpr double kSlJ = 0.5;
constexpr double kSlAlpha = 0.05;

class SpinsDirector final : public ScenarioDirector, public SpinsApi {
public:
    SpinsDirector() {
        lat_.nx = kSlN;
        lat_.ny = kSlN;
        lat_.s.resize(kSlSites);
        rebuild_rings();
        seed_random();
    }

    SpinsApi* spins() override { return this; }

    // ---- SpinsApi ----
    void set_j(double j) override {
        j_ = std::clamp(j, -1.0, 1.0);
        sync_gpu_params();
        title_dirty_ = true;
    }
    double j() const override { return j_; }
    void set_alpha(double a) override {
        alpha_ = std::clamp(a, 0.0, 0.3);
        sync_gpu_params();  // mean-field GPU engine uses alpha (Gilbert)
        title_dirty_ = true;
    }
    double alpha() const override { return alpha_; }
    void set_b(int axis, double v) override {
        if (!api_axis_ok(axis)) {
            return;
        }
        b_[axis] = std::clamp(v, -1.0, 1.0);
        sync_gpu_params();
        title_dirty_ = true;
    }
    double b(int axis) const override {
        return api_axis_ok(axis) ? b_[axis] : 0.0;
    }
    void seed_random() override {
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        std::uniform_real_distribution<double> ph(0.0, 2.0 * kPi);
        for (auto& s : lat_.s) {
            const double z = u(rng_);
            const double t = ph(rng_);
            const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
            s = ses::spinor_from_bloch(r * std::cos(t), r * std::sin(t),
                                       z);
        }
        after_seed("random");
    }
    void seed_ferro() override {
        for (auto& s : lat_.s) {
            s = ses::spinor_from_bloch(1.0, 0.0, 0.0);
        }
        after_seed("ferro +x");
    }
    void seed_neel() override {
        for (int y = 0; y < kSlN; ++y) {
            for (int x = 0; x < kSlN; ++x) {
                const double sgn = ((x + y) & 1) != 0 ? -1.0 : 1.0;
                lat_.s[static_cast<std::size_t>(y * kSlN + x)] =
                    ses::spinor_from_bloch(0.0, 0.0, sgn);
            }
        }
        after_seed("Neel");
    }
    double magnetization() override {
        return signed_mean_norm([](int) { return 1.0; });
    }
    double staggered() override {
        return signed_mean_norm([](int i) {
            return ((i % kSlN + i / kSlN) & 1) != 0 ? -1.0 : 1.0;
        });
    }

    // ---- the exact/mean-field switch ----
    // exact->product: keep site direction, drop entanglement; product->exact: lossless.
    void set_exact(bool on) override {
        if (on == exact_mode_) {
            return;
        }
        note_ = on ? "EXACT 2^16 Hamiltonian" : "mean-field (product)";
        if (on) {
            // The GPU mean-field state lives on the device (gpu_mf_ never
            // writes lat_ back): pull it into lat_ before building the
            // product, or the exact run restarts from the last seed.
            if (gpu_ready_) {
                lat_from_bloch();
            }
            exact_ = ses::exact_from_product(lat_);
            push_exact_to_gpu();
        } else {
            lat_from_bloch();
            upload_mf_to_gpu();  // product state -> mean-field GPU engine
        }
        exact_mode_ = on;
        title_dirty_ = true;
    }
    bool exact_mode() const override { return exact_mode_; }
    double arrow_mean() override {
        double m = 0.0;
        for (int i = 0; i < kSlSites; ++i) {
            m += ses::length(site_bloch(i));
        }
        return m / kSlSites;
    }

    // ---- lifecycle / frame ----
    const ses::Grid3D& grid() const override { return grid_; }
    // GPU exact accelerator; on any failure gpu_ready_ stays false and CPU carries it.
    void init_compute(ses_vk::DeviceContext& ctx, bool device_ok,
                      std::int64_t) override {
        compute_attempted_ = true;
        if (device_ok && gpu_.initialize(ctx)) {
            if (gpu_mf_.initialize(ctx)) {
                gpu_ready_ = true;
                sync_gpu_params();
                if (exact_mode_) {
                    push_exact_to_gpu();
                } else {
                    upload_mf_to_gpu();
                }
            } else {
                gpu_.destroy();  // both engines or neither
            }
        }
    }
    void release_gpu() override {
        gpu_.destroy();
        gpu_mf_.destroy();
        gpu_ready_ = false;
    }
    bool compute_attempted() const override { return compute_attempted_; }
    // Both modes run on their GPU engine; the CPU fallback still carries the
    // scene when there is no device, so this stays false (GPU not required).
    bool gpu_ok() const override { return false; }
    bool steps_on_gpu() const override { return gpu_ready_; }

    void run_frame() override {
        if (gpu_ready_ && (gpu_.device_lost() || gpu_mf_.device_lost())) {
            leave_gpu_with_its_last_state();
        }
        if (pending_steps_ > 0) {
            const int n = pending_steps_;
            pending_steps_ = 0;
            if (gpu_ready_ && !step_on_gpu(n)) {
                leave_gpu_with_its_last_state();  // this frame's n still to do
            }
            if (!gpu_ready_) {
                for (int k = 0; k < n; ++k) {
                    if (exact_mode_) {
                        // exact = closed system: alpha unused.
                        ses::exact_step(exact_, b_[0], b_[1], b_[2], j_,
                                        kSlDt);
                    } else {
                        ses::spinlattice_step(lat_, b_[0], b_[1], b_[2], j_,
                                              alpha_, kSlDt);
                    }
                }
            }
            sim_time_ += n * kSlDt;
            display_changed_ = true;
        }
        refresh_bloch();
        rebuild_arrows();
        if (++frames_ % 10 == 0) {
            title_dirty_ = true;
        }
    }
    void tick() override {
        const int per_tick = steps_per_tick_x1() * time_scale_;
        pending_steps_ = pending_after_tick(pending_steps_, per_tick);
    }

    void do_set_real_time() override {}
    void reset_simulation() override { seed_random(); }
    // [M]: Born-project every site onto +-B_hat (or +-z at B = 0).
    void measure_now() override {
        const ses::Vec3d nv = ses::unit_or_z({b_[0], b_[1], b_[2]});
        const double nx = nv.x;
        const double ny = nv.y;
        const double nz = nv.z;
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        bool measured = true;
        if (exact_mode_ && gpu_ready_) {
            // Engine self-restores its field site UBOs; outcome bitstring unused
            // here (HUD tally reads bloch()).
            measured = gpu_.measure_exact(nx, ny, nz, uni(rng_)).has_value();
        } else if (exact_mode_) {
            const auto [axis, th] = ses::z_to_axis(nv);
            for (int i = 0; i < kSlSites; ++i) {
                ses::exact_site_rotate(exact_, i, axis.x, axis.y, 0.0, -th);
            }
            for (int i = 0; i < kSlSites; ++i) {
                ses::exact_measure_z(exact_, i, uni(rng_));
            }
            for (int i = 0; i < kSlSites; ++i) {
                ses::exact_site_rotate(exact_, i, axis.x, axis.y, 0.0, th);
            }
        } else if (gpu_ready_) {
            float u[kSlSites];
            for (int i = 0; i < kSlSites; ++i) {
                u[i] = static_cast<float>(uni(rng_));
            }
            measured = gpu_mf_.measure(nx, ny, nz, u);
        } else {
            for (auto& s : lat_.s) {
                ses::spin_measure(s, nx, ny, nz, uni(rng_));
            }
        }
        if (!measured) {
            note_ = "measurement failed: nothing collapsed";
            title_dirty_ = true;
            return;
        }
        refresh_bloch();
        // HUD tally: how many collapsed arrows point along +n.
        int plus = 0;
        for (int i = 0; i < kSlSites; ++i) {
            const std::size_t o = static_cast<std::size_t>(3 * i);
            if (nx * bloch_[o] + ny * bloch_[o + 1] + nz * bloch_[o + 2] > 0.0) {
                ++plus;
            }
        }
        note_ = strf("measured: {}/{} aligned", plus, kSlSites);
        display_changed_ = true;
        title_dirty_ = true;
    }
    void toggle_view_mode() override {}
    bool handle_key(char key) override {
        switch (key) {
            case '2': seed_random(); return true;
            case '3': seed_ferro(); return true;
            case '4': seed_neel(); return true;
            case 'X': set_exact(!exact_mode_); return true;
            default: return false;
        }
    }

    bool solving() const override { return false; }
    bool scene_ready() const override { return true; }
    double sim_time() const override { return sim_time_; }
    double sim_dt() const override { return kSlDt; }
    // Exact mode supplies fewer steps per tick (CPU fallback cost); the
    // baseline must say so or the perf readout lies by 2.5x.
    int steps_per_tick_x1() const override {
        return exact_mode_ ? kSlExactSteps : kSlStepsPerTick;
    }

    // ---- display (overlay-only) ----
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
    const std::vector<ses::Rgb>& colors() const override {
        return no_colors_;
    }

    std::string title_text() override {
        std::string s = strf(
            "16 interacting spins [{}]  |  t = {:.1f} au  J = {:+.2f}  "
            "alpha = {:.2f}{}  |M| = {:.2f}  Neel = {:.2f}  mean |<s>| = {:.2f}",
            exact_mode_ ? (gpu_ready_ ? "EXACT 2^16 Heisenberg (GPU)"
                                      : "EXACT 2^16 Heisenberg (CPU)")
                        : "mean-field, no entanglement",
            sim_time_, j_, alpha_,
            exact_mode_ ? " (unused: closed system)" : "",
            magnetization(), staggered(), arrow_mean());
        if (!note_.empty()) {
            s += "  [" + note_ + "]";
        }
        s += "  keys: 2 random / 3 ferro / 4 Neel / X exact / M measure";
        return s;
    }

    // one Bloch sphere per site (fresnel marker pass).
    int marker_count() const override { return kSlSites; }
    SceneMarker marker(int i) const override {
        const SiteXY c = site_center(i);
        return {static_cast<float>(c.x), static_cast<float>(c.y), 0.0f,
                static_cast<float>(kSlR), 0.55f, 0.75f, 0.95f};
    }

    // per site: 2 static rings + 1 live arrow.
    int overlay_curve_count() const override {
        return 3 * kSlSites;
    }
    OverlayCurve overlay_curve(int i) const override {
        const int site = i / 3;
        const int part = i % 3;
        if (part < 2) {
            const std::vector<float>& ring =
                rings_[static_cast<std::size_t>(2 * site + part)];
            return {.xyz = ring.data(),
                    .count = static_cast<int>(ring.size() / 3),
                    .r = 0.75f, .g = 0.80f, .b = 0.95f, .a = 0.22f};
        }
        const std::vector<float>& arrow =
            arrows_[static_cast<std::size_t>(site)];
        return {.xyz = arrow.data(),
                .count = static_cast<int>(arrow.size() / 3),
                .r = 1.0f, .g = 0.75f, .b = 0.20f};
    }

    double default_camera_azimuth() const override { return 0.35; }
    double default_camera_elevation() const override { return 0.75; }
    double default_camera_distance() const override { return 80.0; }

private:
    static constexpr double kPi = std::numbers::pi;

    struct SiteXY {
        double x;
        double y;
    };
    static SiteXY site_center(int site) {
        const int x = site % kSlN;
        const int y = site / kSlN;
        return {(x - (kSlN - 1) / 2.0) * kSlPitch,
                (y - (kSlN - 1) / 2.0) * kSlPitch};
    }

    ses::Vec3d site_bloch(int i) const {
        const std::size_t o = static_cast<std::size_t>(3 * i);
        return {bloch_[o], bloch_[o + 1], bloch_[o + 2]};
    }
    // |sum_i sign(i) <s_i>| / N^2
    template <typename Sign>
    double signed_mean_norm(Sign sign) const {
        ses::Vec3d acc{};
        for (int i = 0; i < kSlSites; ++i) {
            acc = acc + sign(i) * site_bloch(i);
        }
        return ses::length(acc) / kSlSites;
    }

    void after_seed(const char* what) {
        note_ = what;
        if (exact_mode_) {
            exact_ = ses::exact_from_product(lat_);
            push_exact_to_gpu();
        } else {
            upload_mf_to_gpu();
        }
        refresh_bloch();
        rebuild_arrows();
        sim_time_ = 0.0;
        pending_steps_ = 0;
        display_changed_ = true;
        title_dirty_ = true;
    }

    // Current per-site Bloch vectors (either mode, CPU or GPU) -> product
    // spinors in lat_: exact up to a per-site global phase.
    void lat_from_bloch() {
        refresh_bloch();
        for (int i = 0; i < kSlSites; ++i) {
            const ses::Vec3d d = ses::unit_or_z(site_bloch(i));
            lat_.s[static_cast<std::size_t>(i)] =
                ses::spinor_from_bloch(d.x, d.y, d.z);
        }
    }

    // Evolve + Bloch-reduce on device; only 48 floats read back. Exact mode:
    // the whole frame's dt in one Chebyshev expansion; mean-field: Strang.
    // False = the batch never ran.
    [[nodiscard]] bool step_on_gpu(int n) {
        return exact_mode_ ? gpu_.chebyshev_step(n * kSlDt) : gpu_mf_.step(n);
    }

    // Carry on from the last arrows on the CPU. Exact mode takes the 2^16
    // amplitudes while the device still answers; after a loss it restarts as
    // the arrows' product state, the conversion set_exact() does.
    void leave_gpu_with_its_last_state() {
        lat_from_bloch();
        gpu_ready_ = false;
        if (exact_mode_) {
            exact_ = ses::exact_from_product(lat_);
            if (gpu_.download_state()) {
                exact_from_staging();
            }
        }
        note_ = "GPU step refused: continuing on the CPU from its last state";
        title_dirty_ = true;
    }
    // Normalized: the fp32 register drifts off |psi| = 1, the CPU step keeps it.
    void exact_from_staging() {
        const float* a = gpu_.state();
        double norm = 0.0;
        for (std::size_t m = 0; m < exact_.c.size(); ++m) {
            exact_.c[m] = {a[2 * m], a[2 * m + 1]};
            norm += std::norm(exact_.c[m]);
        }
        for (std::complex<double>& z : exact_.c) {
            z /= std::sqrt(norm);
        }
    }

    // bloch() never saw a refused upload: lat_/exact_ stay the truth.
    void leave_gpu_after_refused_upload() {
        gpu_ready_ = false;
        note_ = "GPU upload refused: continuing on the CPU";
    }

    void push_exact_to_gpu() {
        if (gpu_ready_ && !gpu_.upload(exact_.c)) {
            leave_gpu_after_refused_upload();
        }
    }
    void upload_mf_to_gpu() {
        if (!gpu_ready_) {
            return;
        }
        std::vector<std::complex<double>> up(kSlSites), dn(kSlSites);
        for (int i = 0; i < kSlSites; ++i) {
            up[static_cast<std::size_t>(i)] = lat_.s[static_cast<std::size_t>(i)].up;
            dn[static_cast<std::size_t>(i)] = lat_.s[static_cast<std::size_t>(i)].dn;
        }
        if (!gpu_mf_.upload(up, dn)) {
            leave_gpu_after_refused_upload();
        }
    }
    void sync_gpu_params() {
        if (!gpu_ready_) {
            return;
        }
        gpu_.set_params(b_[0], b_[1], b_[2], j_, kSlDt);
        gpu_mf_.set_params(b_[0], b_[1], b_[2], j_, alpha_, kSlDt);
    }

    void refresh_bloch() {
        if (gpu_ready_) {
            // GPU-resident: <sigma> reduced on device, only 48 floats read back.
            const float* g = exact_mode_ ? gpu_.bloch() : gpu_mf_.bloch();
            for (int i = 0; i < 3 * kSlSites; ++i) {
                bloch_[static_cast<std::size_t>(i)] = static_cast<double>(g[i]);
            }
            return;
        }
        for (int i = 0; i < kSlSites; ++i) {
            const ses::Vec3d p =
                exact_mode_
                    ? ses::exact_site_bloch(exact_, i)
                    : ses::bloch_vector(lat_.s[static_cast<std::size_t>(i)]);
            bloch_[static_cast<std::size_t>(3 * i)] = p.x;
            bloch_[static_cast<std::size_t>(3 * i + 1)] = p.y;
            bloch_[static_cast<std::size_t>(3 * i + 2)] = p.z;
        }
    }

    void rebuild_rings() {
        rings_.assign(2 * kSlSites, {});
        for (int site = 0; site < kSlSites; ++site) {
            const SiteXY c = site_center(site);
            for (int part = 0; part < 2; ++part) {
                std::vector<float>& r =
                    rings_[static_cast<std::size_t>(2 * site + part)];
                for (int t = 0; t <= 32; ++t) {
                    const double th = 2.0 * kPi * t / 32.0;
                    const double a = kSlR * std::cos(th);
                    const double b = kSlR * std::sin(th);
                    if (part == 0) {  // ring about z
                        r.push_back(static_cast<float>(c.x + a));
                        r.push_back(static_cast<float>(c.y + b));
                        r.push_back(0.0f);
                    } else {  // ring about x
                        r.push_back(static_cast<float>(c.x));
                        r.push_back(static_cast<float>(c.y + a));
                        r.push_back(static_cast<float>(b));
                    }
                }
            }
        }
    }

    void rebuild_arrows() {
        arrows_.assign(static_cast<std::size_t>(kSlSites), {});
        for (int site = 0; site < kSlSites; ++site) {
            const SiteXY c = site_center(site);
            // Exact mode: |<sigma>| < 1 when entangled -> arrow shrinks.
            const ses::Vec3d s = site_bloch(site);
            std::vector<float>& a =
                arrows_[static_cast<std::size_t>(site)];
            a.push_back(static_cast<float>(c.x));
            a.push_back(static_cast<float>(c.y));
            a.push_back(0.0f);
            a.push_back(static_cast<float>(c.x + kSlR * s.x));
            a.push_back(static_cast<float>(c.y + kSlR * s.y));
            a.push_back(static_cast<float>(kSlR * s.z));
        }
    }


    ses::Grid3D grid_{ses::Grid1D{-25.0, 25.0, 2},
                      ses::Grid1D{-25.0, 25.0, 2},
                      ses::Grid1D{-25.0, 25.0, 2}};
    ses::SpinLattice lat_;
    ses::SpinState16 exact_;
    bool exact_mode_ = false;
    ses_vk::SpinEngine gpu_;
    ses_vk::SpinMeanFieldEngine gpu_mf_;
    bool gpu_ready_ = false;
    // per-site Bloch vectors [3/site], refreshed each frame from the live engine.
    std::vector<double> bloch_ =
        std::vector<double>(3 * kSlSites, 0.0);
    double b_[3] = {0.0, 0.0, 0.2};
    double j_ = kSlJ;
    double alpha_ = kSlAlpha;
    double sim_time_ = 0.0;
    int pending_steps_ = 0;
    std::uint64_t frames_ = 0;
    bool display_changed_ = true;
    bool title_dirty_ = true;
    bool compute_attempted_ = false;
    std::string note_;
    std::mt19937 rng_{20260722u};
    std::vector<std::vector<float>> rings_;
    std::vector<std::vector<float>> arrows_;
    ses::Mesh no_mesh_;
    std::vector<ses::Rgb> no_colors_;
    std::vector<float> no_staging_;
};

}  // namespace ses_shell
