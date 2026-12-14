// BaseDirector contracts on a small test scene: the CPU fallback path (no
// engine is initialized) and, at 64^3, the GPU path.

#include <gtest/gtest.h>
#include <volk.h>
#include "../solver/src/ses_vma.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

import ses.emission;
import ses.field;
import ses.grid;
import ses.imaginary_time;
import ses.observables;
import ses.potential;
import ses.projection;
import ses.propagator;
import ses.radial;
import ses.scenario.atom_model;
import ses.scenario.base_director;
import ses.scenario.harmonic_director;
import ses.simulation;
import ses.vec;
import ses.vk.device;
import ses.wavepacket;

namespace {

constexpr double kOmega = 0.25;
constexpr double kBox = 20.0;
constexpr double kGamma = 0.07;  // photon loss of one quantum, au^-1

ses::WavepacketSimulation::Config trap_config(int n, ses::Vec3d r0,
                                              ses::Vec3d k0) {
    const ses::Grid1D axis{-kBox, kBox, n};
    const ses::Grid3D grid{axis, axis, axis};
    return {grid, ses::harmonic_potential(grid, kOmega, ses::Vec3d{}), r0,
            ses::Vec3d{2.0, 2.0, 2.0}, k0, 0.04};
}

// The coherent packet released at x: <N> = w x^2 / 2.
ses::WavepacketSimulation::Config coherent_config(double x) {
    ses::WavepacketSimulation::Config cfg =
        trap_config(64, ses::Vec3d{x, 0.0, 0.0}, ses::Vec3d{});
    const double ground = 1.0 / std::sqrt(2.0 * kOmega);
    cfg.sigma = ses::Vec3d{ground, ground, ground};
    return cfg;
}

// IEEE binary16, normal numbers only.
double half_to_double(std::uint16_t h) {
    const double sign = (h & 0x8000u) != 0 ? -1.0 : 1.0;
    const int exponent = (h >> 10) & 0x1f;
    return exponent == 0 ? 0.0
                         : sign * std::ldexp(1024.0 + (h & 0x3ffu),
                                             exponent - 25);
}

class TrapProbe final : public ses_shell::BaseDirector {
public:
    struct Hooks {
        double absorber = 0.0;
        double dtau = ses_shell::kBaseRelaxDtau;
        std::vector<double> relax_v;  // empty = the scene's own V
        double charge = 1.0;
        bool relax_ok = true;
        std::optional<double> flow_limit;  // empty = the default
        std::vector<ses::Nucleus> nuclei;  // empty = V is no sum of nuclei
    };
    explicit TrapProbe(ses::WavepacketSimulation::Config cfg, Hooks hooks = {})
        : BaseDirector(ses::WavepacketSimulation{cfg}),
          cfg_(std::move(cfg)),
          hooks_(std::move(hooks)) {}

    const ses::Field3D& psi() const { return sim_.psi(); }
    void set_psi(const ses::Field3D& f) {
        sim_.set_psi(f);
        cpu_is_truth_ = true;
    }
    bool relaxing() const {
        return stepping_ != ses_shell::BaseStepping::RealTime;
    }
    double relax_energy() const { return relax_energy_display_; }
    double radiated() const { return radiated_power_; }
    double displayed_norm() const { return norm_display_; }

    ses::Field3D unpack(std::vector<float> interleaved) {
        readback_buf_ = std::move(interleaved);
        return field_from_readback();
    }

    bool build_ladder() {
        const ses::RadialGrid rg{kBox, ses_shell::kTrapRadialSamples};
        std::vector<double> v(static_cast<std::size_t>(rg.n));
        for (int i = 0; i < rg.n; ++i) {
            v[static_cast<std::size_t>(i)] =
                0.5 * kOmega * kOmega * rg.r(i) * rg.r(i);
        }
        atom_.solve_radial_manifold(
            rg, v, ses_shell::kTrapStates, ses_shell::kNumTrapStates,
            ses_shell::kTrapLevels, ses_shell::kNumTrapLevels);
        const ses::RadialBinIndex bins =
            ses::build_radial_bin_index(sim_.grid(), atom_.radial_grid());
        return engine_.set_projection_index(bins.sorted_cell, bins.bin_off,
                                            rg.n, rg.h(),
                                            ses_shell::kTrapLMax) &&
               atom_.prepare_manifold_cache(engine_,
                                            ses_shell::kBaseGammaDisplay);
    }
    bool superpose(const std::vector<int>& states,
                   const std::vector<std::complex<double>>& c) {
        return superpose_into_psi(atom_, states, c);
    }
    void project_out() {
        ASSERT_TRUE(engine_.project_psi());
        project_manifold_out(atom_);
    }
    std::optional<int> measure_energy() {
        return measure_energy_collapse(atom_);
    }
    // One collective trial over dt (au) on the current psi.
    bool decay_trial(double dt) {
        decay_accum_dt_ = dt;
        EXPECT_TRUE(engine_.project_psi());
        return run_collective_decay_trial(atom_, 0).jumped;
    }
    // One photon-loss trial over dt (au); false = skipped.
    bool photon_loss_trial(double dt) {
        decay_accum_dt_ = dt;
        return run_photon_loss_trial(kOmega, kGamma);
    }
    double quanta() {
        return engine_.mean_quanta(kOmega).value_or(
            std::numeric_limits<double>::quiet_NaN());
    }
    bool relax_tables() {
        return ensure_relax_tables() && engine_.relax_tables_ready();
    }
    bool relax_tables_resident() const { return engine_.relax_tables_ready(); }
    // |<f|psi>|^2 of the device psi, f normalized.
    double overlap(const ses::Field3D& f) {
        return probe_psi([&f](const ses::Field3D& psi) {
            return std::norm(ses::inner_product(f, psi)) / ses::norm_sq(psi);
        });
    }
    double device_peak() { return engine_.norm_and_peak().peak; }
    // v_x (au) the streaks read at the box origin.
    double flow_at_origin() {
        std::vector<std::uint16_t> v;
        if (!engine_.readback_flow_velocity(v)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const auto m = static_cast<std::size_t>(
            std::lround(std::cbrt(static_cast<double>(v.size() / 4))));
        return half_to_double(v[4 * (m / 2) * (1 + m * (1 + m))]);
    }
    void relax_before_its_first_reading() {
        stepping_ = ses_shell::BaseStepping::Relaxing;
        relax_energy_display_ = std::numeric_limits<double>::quiet_NaN();
    }
    bool synth_member(int s) {
        const ses_shell::ScratchState buf(engine_);
        return atom_.synth_over(engine_, buf.get(), s);
    }
    std::vector<std::complex<double>> amplitudes() {
        std::vector<std::complex<double>> a;
        if (engine_.project_psi()) {
            for (int s = 0; s < atom_.n_states(); ++s) {
                a.push_back(atom_.project_state_amplitude(engine_, s));
            }
        }
        return a;
    }

protected:
    ses::WavepacketSimulation remake_simulation() const override {
        return ses::WavepacketSimulation{cfg_};
    }
    const char* scene_name() const override { return "probe"; }
    double absorber_width() const override { return hooks_.absorber; }
    double relax_dtau() const override { return hooks_.dtau; }
    const std::vector<double>& relax_potential() const override {
        return hooks_.relax_v.empty() ? sim_.potential() : hooks_.relax_v;
    }
    double projectile_charge() const override { return hooks_.charge; }
    bool relax_allowed() const override { return hooks_.relax_ok; }
    double flow_speed_limit() const override {
        return hooks_.flow_limit.value_or(BaseDirector::flow_speed_limit());
    }
    std::vector<ses::Nucleus> nuclei() const override { return hooks_.nuclei; }

private:
    ses::WavepacketSimulation::Config cfg_;
    Hooks hooks_;
    ses_shell::AtomModel atom_;
};

bool title_has(TrapProbe& d, const char* what) {
    return d.title_text().find(what) != std::string::npos;
}

void expect_same_field(const ses::Field3D& got, const ses::Field3D& want) {
    ASSERT_EQ(got.data().size(), want.data().size());
    double worst = 0.0;
    for (std::size_t i = 0; i < got.data().size(); ++i) {
        worst = std::max(worst, std::abs(got.data()[i] - want.data()[i]));
    }
    EXPECT_LT(worst, 1e-13);
}

// ---- CPU fallback path ----

// Only the CPU path reads the 2 n^3 float staging: the constructor gives the
// display peak, a refused device stages the picture.
TEST(BaseDirectorCpu, StagingIsBuiltOnceTheCpuPathOwnsTheScene) {
    TrapProbe d(trap_config(16, ses::Vec3d{}, ses::Vec3d{}));
    EXPECT_GT(d.peak(), 0.0);
    EXPECT_TRUE(d.psi_staging().empty());
    (void)d.take_volume_dirty();
    ses_vk::DeviceContext ctx;
    d.init_compute(ctx, false);
    EXPECT_FALSE(d.gpu_ok());
    EXPECT_EQ(d.psi_staging().size(), 2u * 16u * 16u * 16u);
    EXPECT_TRUE(d.take_volume_dirty());
}

// The scene's absorber damps every CPU step as it damps every GPU step.
TEST(BaseDirectorCpu, StepsCarryTheAbsorber) {
    const ses::WavepacketSimulation::Config cfg = trap_config(
        32, ses::Vec3d{-12.0, 0.0, 0.0}, ses::Vec3d{-1.0, 0.0, 0.0});
    TrapProbe d(cfg, {.absorber = 8.0});
    ses::Field3D want = d.psi();
    const ses::SplitOperator3D prop(cfg.grid, cfg.potential, cfg.dt);
    const std::vector<double> mask = ses::absorbing_mask(cfg.grid, 8.0);
    for (int s = 0; s < 5; ++s) {
        prop.step(want);
        for (std::size_t i = 0; i < mask.size(); ++i) {
            want.data()[i] *= mask[i];
        }
        d.tick();
    }
    EXPECT_LT(ses::norm_sq(d.psi()), 0.99);
    expect_same_field(d.psi(), want);
}

// Imaginary time on the CPU rides relax_potential() and relax_dtau().
TEST(BaseDirectorCpu, RelaxFollowsTheSceneHooks) {
    const ses::WavepacketSimulation::Config cfg =
        trap_config(16, ses::Vec3d{3.0, 0.0, 0.0}, ses::Vec3d{});
    const std::vector<double> dressed =
        ses::harmonic_potential(cfg.grid, 2.0 * kOmega, ses::Vec3d{});
    TrapProbe d(cfg, {.dtau = 0.01, .relax_v = dressed});
    ses::Field3D want = d.psi();
    const ses::ImaginaryTimePropagator3D itp(cfg.grid, dressed, 0.01);
    ASSERT_TRUE(d.handle_key('2'));
    for (int s = 0; s < 10; ++s) {
        itp.relax(want, 1);
        d.tick();
    }
    expect_same_field(d.psi(), want);
    EXPECT_NEAR(d.relax_energy(), ses::mean_energy(want, dressed), 1e-12);
}

// The relax title shows the energy read at the title cadence (a 256^3 <H>
// costs ~0.7 s and a held slider refreshes the title every frame).
TEST(BaseDirectorCpu, RelaxTitleShowsTheCadencedEnergy) {
    TrapProbe d(trap_config(16, ses::Vec3d{6.0, 0.0, 0.0}, ses::Vec3d{}));
    ASSERT_TRUE(d.handle_key('2'));
    const double e0 = ses::mean_energy(
        d.psi(), ses::harmonic_potential(d.grid(), kOmega, ses::Vec3d{}));
    EXPECT_NEAR(d.relax_energy(), e0, 1e-12);
    const std::string at_entry = d.title_text();
    for (int s = 0; s < 9; ++s) {
        d.tick();
    }
    EXPECT_EQ(d.title_text(), at_entry);
    d.tick();  // the title tick
    EXPECT_NE(d.title_text(), at_entry);
}

// Reset and measure make a new normalized psi: a paused title shows its norm,
// not the absorbed one it replaced.
TEST(BaseDirectorCpu, ResetAndMeasureRefreshTheDisplayedNorm) {
    TrapProbe d(trap_config(32, ses::Vec3d{-12.0, 0.0, 0.0},
                            ses::Vec3d{-1.0, 0.0, 0.0}),
                {.absorber = 8.0});
    const auto absorb = [&d] {
        for (int t = 0; t < 10; ++t) {
            d.tick();
        }
        return !title_has(d, "norm = 1.000000");
    };
    ASSERT_TRUE(absorb());
    d.reset_simulation();
    EXPECT_TRUE(title_has(d, "norm = 1.000000")) << d.title_text();
    ASSERT_TRUE(absorb());
    d.measure_now();
    EXPECT_TRUE(title_has(d, "norm = 1.000000")) << d.title_text();
}

// Key 2 is offered only where it relaxes.
TEST(BaseDirectorCpu, TitleOffersRelaxOnlyWhereAllowed) {
    const ses::WavepacketSimulation::Config cfg =
        trap_config(16, ses::Vec3d{}, ses::Vec3d{});
    TrapProbe with(cfg);
    EXPECT_TRUE(title_has(with, "2=relax"));
    TrapProbe without(cfg, {.relax_ok = false});
    EXPECT_FALSE(title_has(without, "2=relax"));
    EXPECT_TRUE(title_has(without, "1=real R=reset"));
}

// A relax that has read no energy yet says so.
TEST(BaseDirectorCpu, RelaxTitleSaysWhenNoEnergyWasRead) {
    TrapProbe d(trap_config(16, ses::Vec3d{}, ses::Vec3d{}));
    d.relax_before_its_first_reading();
    EXPECT_TRUE(title_has(d, "E ~ n/a")) << d.title_text();
    EXPECT_FALSE(title_has(d, "nan")) << d.title_text();
}

// Every restaged picture is announced, the mesh like the volume: the shell
// takes a frame without the flag for a static one.
TEST(BaseDirectorCpu, ASurfaceTickReportsAChangedPicture) {
    TrapProbe d(trap_config(16, ses::Vec3d{3.0, 0.0, 0.0}, ses::Vec3d{}));
    d.toggle_view_mode();
    ASSERT_FALSE(d.cloud());
    (void)d.take_volume_written();
    d.tick();
    EXPECT_TRUE(d.take_volume_written());
}

// The device's interleaved fp32 pairs land cell for cell.
TEST(BaseDirectorCpu, ReadbackUnpacksCellForCell) {
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));
    const std::size_t cells = d.psi().data().size();
    std::vector<float> ri(2 * cells);
    for (std::size_t i = 0; i < ri.size(); ++i) {
        ri[i] = static_cast<float>(i);
    }
    const ses::Field3D f = d.unpack(ri);
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < cells; ++i) {
        const std::complex<double> want{static_cast<double>(ri[2 * i]),
                                        static_cast<double>(ri[2 * i + 1])};
        wrong += f.data()[i] != want;
    }
    EXPECT_EQ(wrong, 0u);
}

// ---- GPU path, 64^3 ----

// One device for the suite: a driver thread (nvoglv64) crashed at random once
// a process had created and destroyed a few.
class BaseDirectorGpu : public testing::Test {
protected:
    static void SetUpTestSuite() {
        device_ = std::make_unique<ses_vk::DeviceContext>();
        boot_ = device_->create(false);
    }
    static void TearDownTestSuite() { device_.reset(); }
    void SetUp() override {
        if (boot_ == ses_vk::Boot::no_driver) {
            GTEST_SKIP() << "no Vulkan driver";
        }
        ASSERT_EQ(boot_, ses_vk::Boot::ok);
        ASSERT_FALSE(ctx.device_lost);
    }
    void TearDown() override { ctx.fault = {}; }

    ses_vk::DeviceContext& ctx = *device_;

private:
    static inline std::unique_ptr<ses_vk::DeviceContext> device_;
    static inline ses_vk::Boot boot_ = ses_vk::Boot::no_driver;
};

// Keys reach the scene before the deferred init_compute: the view and the
// relax they latched get their GPU resources at init.
TEST_F(BaseDirectorGpu, KeysBeforeInitComputeGetTheirGpuResources) {
    TrapProbe d(trap_config(64, ses::Vec3d{4.0, 0.0, 0.0}, ses::Vec3d{}));
    d.toggle_view_mode();
    ASSERT_TRUE(d.handle_key('2'));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    d.tick();
    d.run_frame();
    EXPECT_FALSE(d.cloud());
    EXPECT_NE(d.surface_vbuf(), VK_NULL_HANDLE);
    EXPECT_NE(d.surface_indirect(), VK_NULL_HANDLE);
    EXPECT_TRUE(d.relaxing());
    EXPECT_GT(d.relax_energy(), 1.5 * kOmega);
    d.release_gpu();
}

// An init that fails half way keeps nothing on the device.
TEST_F(BaseDirectorGpu, FailedInitReturnsItsMemory) {
    const auto allocations = [this] {
        VmaTotalStatistics s{};
        vmaCalculateStatistics(ctx.allocator, &s);
        return s.total.statistics.allocationCount;
    };
    const auto before = allocations();
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));
    ctx.fault.begin = true;  // the initial upload's one-shot
    d.init_compute(ctx, true);
    ASSERT_FALSE(ctx.fault.begin);
    ASSERT_FALSE(d.gpu_ok());
    EXPECT_EQ(allocations(), before);
    d.release_gpu();
}

// One-shot begins f() takes.
template <typename F>
int begins_in(ses_vk::DeviceContext& ctx, F f) {
    constexpr int kFar = std::numeric_limits<int>::max();
    ctx.fault.begin_fail_after = kFar;
    f();
    return kFar - std::exchange(ctx.fault.begin_fail_after, -1);
}

// A refused absorber mask leaves a periodic box: the title says so and the
// fp32 drift renormalization, off under an absorber, runs.
TEST_F(BaseDirectorGpu, AFailedAbsorberIsReportedAndTheNormIsPinned) {
    const ses::WavepacketSimulation::Config cfg =
        trap_config(64, ses::Vec3d{4.0, 0.0, 0.0}, ses::Vec3d{});
    TrapProbe good(cfg, {.absorber = 8.0});
    const int begins =
        begins_in(ctx, [&] { good.init_compute(ctx, true); });
    ASSERT_TRUE(good.gpu_ok());
    EXPECT_FALSE(title_has(good, "NO ABSORBER"));
    good.release_gpu();

    TrapProbe d(cfg, {.absorber = 8.0});
    ctx.fault.begin_fail_after = begins - 1;  // the mask upload comes last
    d.init_compute(ctx, true);
    ASSERT_EQ(ctx.fault.begin_fail_after, -1);
    ASSERT_TRUE(d.gpu_ok());
    EXPECT_TRUE(title_has(d, "NO ABSORBER")) << d.title_text();

    ses::Field3D drifted = d.psi();
    for (std::complex<double>& z : drifted.data()) {
        z *= 1.01;
    }
    d.set_psi(drifted);
    const auto title_batch = [&d] {
        for (int t = 0; t < 10; ++t) {
            d.tick();
        }
        d.run_frame();
        return d.displayed_norm();
    };
    EXPECT_NEAR(title_batch(), 1.01 * 1.01, 1e-4);  // read, then renormalized
    EXPECT_NEAR(title_batch(), 1.0, 1e-4);
    d.release_gpu();
}

// Emit P is the shown psi's: a reset needs no title batch to replace it.
TEST_F(BaseDirectorGpu, ResetRefreshesTheRadiatedPower) {
    TrapProbe d(trap_config(64, ses::Vec3d{6.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    const auto title_batch = [&d] {
        for (int t = 0; t < 10; ++t) {
            d.tick();
        }
        d.run_frame();
        return d.radiated();
    };
    d.set_time_scale(16);
    const double launch = title_batch();  // read before the batch steps
    ASSERT_GT(launch, 0.0);
    for (int f = 0; f < 4; ++f) {
        (void)title_batch();
    }
    ASSERT_GT(std::abs(d.radiated() - launch), 0.1 * launch);
    (void)d.take_title_dirty();
    d.reset_simulation();
    d.run_frame();  // paused: no tick
    EXPECT_NEAR(d.radiated(), launch, 1e-9 * launch);
    EXPECT_TRUE(d.take_title_dirty());
    d.release_gpu();
}

// No display volume to be had: the scene goes to the CPU path with psi
// intact instead of stepping behind an empty cloud.
TEST_F(BaseDirectorGpu, AFailedDisplayVolumeFallsBackToTheCpu) {
    TrapProbe d(trap_config(64, ses::Vec3d{4.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    const ses::Field3D want = d.psi();
    (void)d.take_volume_dirty();
    ctx.fault.begin_fail_after = 1;  // psi upload, then the volume's layout
    d.run_frame();
    ASSERT_EQ(ctx.fault.begin_fail_after, -1);
    EXPECT_EQ(d.psi_volume_view(), VK_NULL_HANDLE);
    EXPECT_FALSE(d.gpu_ok());
    EXPECT_TRUE(d.take_volume_dirty());
    EXPECT_EQ(d.psi_staging().size(), 2u * want.data().size());
    expect_same_field(d.psi(), want);
    d.release_gpu();
}

// A failed extraction leaves the surface dirty: the next frame extracts it.
TEST_F(BaseDirectorGpu, AFailedSurfaceExtractionIsRetried) {
    TrapProbe d(trap_config(64, ses::Vec3d{4.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    d.run_frame();
    d.toggle_view_mode();
    ASSERT_FALSE(d.cloud());
    (void)d.take_volume_written();
    ctx.fault.begin = true;
    d.run_frame();
    ASSERT_FALSE(ctx.fault.begin);
    EXPECT_FALSE(d.take_volume_written());
    d.run_frame();
    EXPECT_TRUE(d.take_volume_written());
    d.run_frame();
    EXPECT_FALSE(d.take_volume_written());

    d.toggle_view_mode();
    d.toggle_view_mode();
    ASSERT_FALSE(d.cloud());
    (void)d.take_volume_written();
    ctx.fault.begin_fail_after = 1;  // the peak, then the extraction
    d.run_frame();
    ASSERT_EQ(ctx.fault.begin_fail_after, -1);
    EXPECT_FALSE(d.take_volume_written());
    d.run_frame();
    EXPECT_TRUE(d.take_volume_written());
    d.release_gpu();
}

// The surface is cut at a fraction of the peak of the psi it is cut from, not
// of the last title tick's: sigma 2 breathes to 1 in this well within half a
// period (12.6 au), where the peak density is ~7x higher.
TEST_F(BaseDirectorGpu, TheSurfaceIsCutAtTheCurrentPeak) {
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    d.run_frame();
    const double launch = d.peak();
    d.toggle_view_mode();
    ASSERT_FALSE(d.cloud());
    d.set_time_scale(16);
    for (int f = 0; f < 9; ++f) {  // 5.76 au, no title tick
        d.tick();
        d.run_frame();
    }
    const double now = d.device_peak();
    ASSERT_GT(now, 5.0 * launch);
    EXPECT_NEAR(d.peak(), now, 1e-6 * now);
    d.release_gpu();
}

// The clock runs with psi: a batch the device refused adds no time.
TEST_F(BaseDirectorGpu, ARefusedBatchDoesNotAdvanceTheClock) {
    TrapProbe d(trap_config(64, ses::Vec3d{4.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    d.run_frame();
    d.tick();
    ctx.fault.async_begin = true;  // the async batch, then its blocking stand-in
    ctx.fault.begin = true;
    d.run_frame();
    ASSERT_FALSE(ctx.fault.async_begin);
    ASSERT_FALSE(ctx.fault.begin);
    EXPECT_EQ(d.sim_time(), 0.0);
    d.tick();
    d.run_frame();
    EXPECT_DOUBLE_EQ(d.sim_time(), d.sim_dt());
    d.release_gpu();
}

// The display volume is the Cloud's: batches write it there only, and the way
// back to the Cloud refreshes it.
TEST_F(BaseDirectorGpu, SurfaceBatchesLeaveTheDisplayVolumeAlone) {
    TrapProbe d(trap_config(64, ses::Vec3d{4.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    d.run_frame();
    const auto one_batch = [&d] {  // and the frame that reclaims it
        d.tick();
        d.run_frame();
        d.run_frame();
        return d.psi_volume_view();
    };
    const VkImageView booted = d.psi_volume_view();
    const VkImageView cloud = one_batch();
    EXPECT_NE(cloud, booted);  // a write flips the double buffer
    d.toggle_view_mode();
    ASSERT_FALSE(d.cloud());
    EXPECT_EQ(one_batch(), cloud);
    d.toggle_view_mode();
    ASSERT_TRUE(d.cloud());
    EXPECT_NE(d.psi_volume_view(), cloud);
    d.release_gpu();
}

// "Outside the ladder" is an outcome only when the ladder went out of psi. A
// member that cannot be synthesized, or a norm that cannot be read, calls the
// measurement off: no draw spent, and what was already taken out put back.
TEST_F(BaseDirectorGpu, AFailedLadderRemovalCancelsTheMeasurement) {
    TrapProbe d(trap_config(64, ses::Vec3d{7.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    const ses::Field3D psi0 = d.psi();
    d.run_frame();
    const std::vector<std::complex<double>> before = d.amplitudes();
    ASSERT_FALSE(before.empty());

    const int synth = begins_in(ctx, [&d] { ASSERT_TRUE(d.synth_member(0)); });
    const int member = synth + 1;  // and its axpy
    const int members = static_cast<int>(std::count_if(
        before.begin(), before.end(),
        [](std::complex<double> a) { return std::norm(a) >= 1e-9; }));
    ASSERT_GT(members, 3);
    // Begins before the failing one: the deposit, then the norm, then the
    // synthesis of member 0 and 3, then the norm of what is left.
    for (const int begins :
         {1, 2, 2 + 3 * member, 2 + members * member}) {
        SCOPED_TRACE(begins);
        const std::uint64_t draw = d.projection_audit().rng_next;
        ctx.fault.begin_fail_after = begins;
        const std::optional<int> got = d.measure_energy();
        ASSERT_EQ(ctx.fault.begin_fail_after, -1);
        EXPECT_FALSE(got.has_value());
        EXPECT_EQ(d.projection_audit().rng_next, draw);
        const std::vector<std::complex<double>> after = d.amplitudes();
        ASSERT_EQ(after.size(), before.size());
        for (std::size_t s = 0; s < before.size(); ++s) {
            EXPECT_LT(std::abs(after[s] - before[s]), 1e-4) << s;
        }
        d.set_psi(psi0);
        d.run_frame();
    }
    const std::optional<int> made = d.measure_energy();
    ASSERT_TRUE(made.has_value());
    EXPECT_EQ(*made, -1);
    d.release_gpu();
}

// Same for an outcome on the ladder: whichever step of writing its orbital into
// psi fails, psi is the one from before.
TEST_F(BaseDirectorGpu, AFailedCollapseCancelsTheMeasurement) {
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));  // P(0s) = 0.84
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    const ses::Field3D psi0 = d.psi();
    d.run_frame();
    const std::vector<std::complex<double>> before = d.amplitudes();
    ASSERT_FALSE(before.empty());
    std::optional<int> made;
    const int begins = begins_in(ctx, [&] { made = d.measure_energy(); });
    ASSERT_TRUE(made.has_value());
    ASSERT_EQ(*made, 0);
    d.set_psi(psi0);
    d.run_frame();

    const std::uint64_t draw = d.projection_audit().rng_next;
    for (int nth = 1; nth < begins; ++nth) {  // begin 0 is the deposit
        SCOPED_TRACE(nth);
        ctx.fault.begin_fail_after = nth;
        EXPECT_FALSE(d.measure_energy().has_value());
        ASSERT_EQ(ctx.fault.begin_fail_after, -1);
        EXPECT_EQ(d.projection_audit().rng_next, draw);
        const std::vector<std::complex<double>> after = d.amplitudes();
        ASSERT_EQ(after.size(), before.size());
        for (std::size_t s = 0; s < before.size(); ++s) {
            EXPECT_LT(std::abs(after[s] - before[s]), 1e-4) << s;
        }
    }
    made = d.measure_energy();
    ASSERT_TRUE(made.has_value());
    EXPECT_EQ(*made, 0);
    d.release_gpu();
}

// Key E asks which energy, not which orbital: the outcome is a whole shell N,
// and psi's part in it stays the superposition it was. A coherent state along x
// is n_x = N quanta in every shell: at N = 2, 2s : d_x2y2 : d_z2 = 2 : 3 : 1.
TEST_F(BaseDirectorGpu, AnEnergyOutcomeKeepsTheSuperpositionOfItsShell) {
    TrapProbe d(coherent_config(4.0));  // <N> = 2
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    const ses::Field3D psi0 = d.psi();
    d.run_frame();
    const std::vector<std::complex<double>> before = d.amplitudes();
    ASSERT_FALSE(before.empty());
    const auto quanta = [](std::size_t s) {
        const ses_shell::RadialLevelSpec& level =
            ses_shell::kTrapLevels[ses_shell::kTrapStates[s].level];
        return static_cast<std::size_t>(2 * level.k + level.l);
    };
    std::array<double, 4> weight{};
    for (std::size_t s = 0; s < before.size(); ++s) {
        weight[quanta(s)] += std::norm(before[s]);
    }
    EXPECT_NEAR(weight[2], 2.0 * std::exp(-2.0), 1e-3);

    constexpr int kDraws = 48;
    std::array<int, 4> seen{};
    for (int draw = 0; draw < kDraws; ++draw) {
        const std::optional<int> got = d.measure_energy();
        ASSERT_TRUE(got.has_value());
        if (*got >= 0) {
            const std::size_t shell = quanta(static_cast<std::size_t>(*got));
            SCOPED_TRACE(shell);
            ++seen[shell];
            const std::vector<std::complex<double>> after = d.amplitudes();
            ASSERT_EQ(after.size(), before.size());
            std::complex<double> kept{};
            for (std::size_t s = 0; s < after.size(); ++s) {
                if (quanta(s) == shell) {
                    kept += std::conj(before[s]) * after[s];
                }
            }
            EXPECT_NEAR(std::norm(kept) / weight[shell], 1.0, 5e-3);
            if (shell == 2) {
                EXPECT_NEAR(std::norm(after[ses_shell::kTrap2S]), 1.0 / 3.0,
                            5e-3);
                EXPECT_NEAR(std::norm(after[ses_shell::kTrap2DZ2]), 1.0 / 6.0,
                            5e-3);
            }
        }
        d.set_psi(psi0);
        d.run_frame();
    }
    // Born, 3 sigma of 48 draws.
    for (std::size_t n = 0; n < seen.size(); ++n) {
        const double p = weight[n];
        EXPECT_NEAR(seen[n], kDraws * p, 3.0 * std::sqrt(kDraws * p * (1.0 - p)))
            << "N = " << n;
    }
    d.release_gpu();
}

// Half of the (cos, sin) pair of an m = +1 state is a real orbital: whichever
// step of the build fails, psi is the one from before.
TEST_F(BaseDirectorGpu, ASuperpositionIsBuiltWholeOrNotAtAll) {
    TrapProbe d(trap_config(64, ses::Vec3d{4.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    const ses::Field3D psi0 = d.psi();
    const std::vector<int> pair{1, 2};  // 1p_x + i 1p_y
    const std::vector<std::complex<double>> c{{1.0, 0.0}, {0.0, 1.0}};
    d.run_frame();
    const int begins =
        begins_in(ctx, [&] { ASSERT_TRUE(d.superpose(pair, c)); });
    d.set_psi(psi0);
    d.run_frame();
    const std::vector<std::complex<double>> before = d.amplitudes();
    ASSERT_FALSE(before.empty());
    ASSERT_GT(std::abs(before[0]), 0.1);
    for (int nth = 0; nth < begins; ++nth) {
        SCOPED_TRACE(nth);
        ctx.fault.begin_fail_after = nth;
        EXPECT_FALSE(d.superpose(pair, c));
        ASSERT_EQ(ctx.fault.begin_fail_after, -1);
        const std::vector<std::complex<double>> after = d.amplitudes();
        ASSERT_EQ(after.size(), before.size());
        for (std::size_t s = 0; s < before.size(); ++s) {
            EXPECT_LT(std::abs(after[s] - before[s]), 1e-4) << s;
        }
    }
    d.release_gpu();
}

// A jump whose end state cannot be written did not happen: no photon, the draw
// and psi put back, the interval held for the next trial.
TEST_F(BaseDirectorGpu, AJumpThatCannotLandIsNotCounted) {
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    d.run_frame();
    ASSERT_TRUE(d.superpose({ses_shell::kTrap1PZ}, {1.0}));
    constexpr double kInterval = 1000.0;  // au; gamma t ~ 70: a jump is certain
    const std::uint64_t draw = d.projection_audit().rng_next;
    for (const int begins : {1, 3, 5}) {  // begin 0 is the deposit
        SCOPED_TRACE(begins);
        ctx.fault.begin_fail_after = begins;
        EXPECT_FALSE(d.decay_trial(kInterval));
        ASSERT_EQ(ctx.fault.begin_fail_after, -1);
        EXPECT_EQ(d.photon_count(), 0);
        const ses_shell::ProjectionAudit a = d.projection_audit();
        EXPECT_EQ(a.rng_next, draw);
        EXPECT_EQ(a.tried_time, 0.0);
        EXPECT_EQ(a.held_time, kInterval);
        EXPECT_EQ(a.pending_time, kInterval);
        const std::vector<std::complex<double>> amp = d.amplitudes();
        ASSERT_FALSE(amp.empty());
        EXPECT_NEAR(std::abs(amp[ses_shell::kTrap1PZ]), 1.0, 2e-3);
    }
    EXPECT_TRUE(d.decay_trial(kInterval));
    EXPECT_EQ(d.photon_count(), 1);
    d.release_gpu();
}

// Photon loss asks for no ladder: 96% of this packet (<N> = 8) is above N = 3.
// Whatever photons come, tau of loss leaves the coherent state of amplitude
// e^{-gamma tau / 2}, and they come 8 (1 - e^{-gamma tau}) on average.
TEST_F(BaseDirectorGpu, PhotonLossActsOnAnyState) {
    const ses::WavepacketSimulation::Config cfg = coherent_config(8.0);
    TrapProbe d(cfg);
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    constexpr int kRuns = 12;
    constexpr int kTrials = 3;
    constexpr double kT = 8.0;
    long long photons = 0;
    for (int run = 0; run < kRuns; ++run) {
        d.run_frame();
        for (int i = 1; i <= kTrials; ++i) {
            SCOPED_TRACE(i);
            ASSERT_TRUE(d.photon_loss_trial(kT));
            EXPECT_NEAR(d.quanta(), 8.0 * std::exp(-kGamma * kT * i), 1e-3);
            const double x = 8.0 * std::exp(-0.5 * kGamma * kT * i);
            EXPECT_NEAR(d.overlap(ses::gaussian_wavepacket(
                            cfg.grid, ses::Vec3d{x, 0.0, 0.0}, cfg.sigma,
                            ses::Vec3d{})),
                        1.0, 1e-5);
            d.run_frame();
        }
        const ses_shell::ProjectionAudit a = d.projection_audit();
        EXPECT_EQ(a.pending_time, 0.0);
        EXPECT_EQ(a.tried_time, kT * kTrials * (run + 1));
        photons += d.photon_count();
        d.reset_simulation();
    }
    const double mean = -kRuns * 8.0 * std::expm1(-kGamma * kT * kTrials);
    EXPECT_NEAR(static_cast<double>(photons), mean, 3.0 * std::sqrt(mean));
    d.release_gpu();
}

// 3p_z holds three quanta: they leave one photon each, the last into 0s, and
// then nothing is left to emit or to draw for.
TEST_F(BaseDirectorGpu, AStateGivesUpItsQuantaAndStops) {
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    d.run_frame();
    ASSERT_TRUE(d.superpose({ses_shell::kTrap3PZ}, {1.0}));
    const long long flushes = d.projection_audit().flushes;
    ASSERT_TRUE(d.relax_tables());
    ASSERT_TRUE(d.photon_loss_trial(1000.0));  // gamma t = 70
    EXPECT_EQ(d.photon_count(), 3);
    const std::vector<std::complex<double>> left = d.amplitudes();
    ASSERT_FALSE(left.empty());
    EXPECT_NEAR(std::norm(left[0]), 1.0, 1e-4);
    // The operator acts on the grid state: no sampled orbital to flush, and
    // no tables kept for it.
    EXPECT_EQ(d.projection_audit().flushes, flushes);
    EXPECT_FALSE(d.relax_tables_resident());
    d.run_frame();
    EXPECT_GT(d.overlay_curve_count(), 0);

    const std::uint64_t draw = d.projection_audit().rng_next;
    ASSERT_TRUE(d.photon_loss_trial(1000.0));
    EXPECT_NEAR(d.quanta(), 0.0, 1e-4);
    EXPECT_EQ(d.photon_count(), 3);
    EXPECT_EQ(d.projection_audit().rng_next, draw);
    d.release_gpu();
}

// Whichever step of a trial is refused: no photon, the draws and psi put back,
// the interval held for the next one.
TEST_F(BaseDirectorGpu, ARefusedPhotonLossTrialLeavesNothingBehind) {
    constexpr double kInterval = 60.0;  // au
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    d.run_frame();
    ASSERT_TRUE(d.superpose({1, ses_shell::kTrap2DZ2}, {0.6, 0.8}));
    const std::vector<std::complex<double>> before = d.amplitudes();
    ASSERT_FALSE(before.empty());
    const std::uint64_t draw = d.projection_audit().rng_next;
    int refused = 0;
    while (true) {
        SCOPED_TRACE(refused);
        ctx.fault.begin_fail_after = refused;
        const bool made = d.photon_loss_trial(kInterval);
        ASSERT_EQ(ctx.fault.begin_fail_after, -1);
        if (made) {
            break;  // past the trial: its norm and picture
        }
        ++refused;
        EXPECT_EQ(d.photon_count(), 0);
        const ses_shell::ProjectionAudit a = d.projection_audit();
        EXPECT_EQ(a.rng_next, draw);
        EXPECT_EQ(a.tried_time, 0.0);
        EXPECT_EQ(a.held_time, kInterval);
        EXPECT_EQ(a.pending_time, kInterval);
        EXPECT_EQ(a.trials_skipped, refused);
        const std::vector<std::complex<double>> after = d.amplitudes();
        ASSERT_EQ(after.size(), before.size());
        std::complex<double> same{};
        for (std::size_t s = 0; s < before.size(); ++s) {
            same += std::conj(before[s]) * after[s];
        }
        EXPECT_NEAR(std::norm(same), 1.0, 1e-4);
    }
    EXPECT_GT(refused, 6);
    EXPECT_GT(d.photon_count(), 0);
    EXPECT_EQ(d.projection_audit().tried_time, kInterval);
    d.release_gpu();
}

// A photon in flight and its flash belong to the state that emitted it.
TEST_F(BaseDirectorGpu, ResetClearsThePhotonInFlight) {
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    d.run_frame();
    ASSERT_TRUE(d.superpose({ses_shell::kTrap1PZ}, {1.0}));
    ASSERT_TRUE(d.decay_trial(1000.0));  // gamma t ~ 70
    d.run_frame();
    ASSERT_GT(d.overlay_curve_count(), 0);
    ASSERT_GT(d.next_flash_intensity(), 0.0f);

    d.reset_simulation();
    EXPECT_EQ(d.overlay_curve_count(), 0);
    EXPECT_EQ(d.next_flash_intensity(), 0.0f);
    d.run_frame();
    EXPECT_EQ(d.overlay_curve_count(), 0);
    d.release_gpu();
}

// superpose_into_psi builds the normalized coherent sum (first member's phase
// rotated out); project_manifold_out leaves none of the ladder behind.
TEST_F(BaseDirectorGpu, LadderSuperpositionAndItsRemovalRoundTrip) {
    TrapProbe d(trap_config(64, ses::Vec3d{6.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.build_ladder());
    d.run_frame();

    d.project_out();
    double left = 0.0;
    const std::vector<std::complex<double>> rest = d.amplitudes();
    ASSERT_FALSE(rest.empty());
    for (const std::complex<double>& a : rest) {
        left += std::norm(a);
    }
    EXPECT_LT(left, 1e-5);

    const std::complex<double> i{0.0, 1.0};
    ASSERT_TRUE(d.superpose({0, 3, 7, 12}, {0.5 * i, 0.5, -0.5, 0.5 * i}));
    const std::vector<std::complex<double>> a = d.amplitudes();
    ASSERT_FALSE(a.empty());
    const std::array<std::complex<double>, 4> want{0.5, -0.5 * i, 0.5 * i, 0.5};
    const std::array<std::size_t, 4> at{0, 3, 7, 12};
    for (std::size_t k = 0; k < at.size(); ++k) {
        EXPECT_LT(std::abs(a[at[k]] - want[k]), 2e-3) << at[k];
    }
    d.release_gpu();
}

// Larmor: P ~ |q a|^2, so a charge-2 projectile on the same path radiates 4x.
TEST_F(BaseDirectorGpu, RadiatedPowerScalesWithTheChargeSquared) {
    const auto power = [this](double q) {
        TrapProbe d(trap_config(64, ses::Vec3d{6.0, 0.0, 0.0}, ses::Vec3d{}),
                    {.charge = q});
        d.init_compute(ctx, true);
        EXPECT_TRUE(d.gpu_ok());
        for (int t = 0; t < 10; ++t) {
            d.tick();
        }
        d.run_frame();
        const double p = d.radiated();
        d.release_gpu();
        return p;
    };
    const double p1 = power(1.0);
    ASSERT_GT(p1, 0.0);
    EXPECT_NEAR(power(2.0), 4.0 * p1, 1e-12 * p1);
}

// Unequal charges, one repulsive, none on a cell; the packet sits off the
// deepest one, as narrow as the grid carries.
struct Nuclei {
    std::vector<ses::Nucleus> list{{{1.3, 0.2, -0.4}, 1.0},
                                   {{-2.1, 0.1, 0.9}, 2.0},
                                   {{4.7, -3.2, 0.5}, -1.5}};
    ses::WavepacketSimulation::Config config = [this] {
        const ses::Grid1D axis{-kBox, kBox, 64};  // h = 0.625, hydrogen's
        const ses::Grid3D grid{axis, axis, axis};
        std::vector<double> v(static_cast<std::size_t>(grid.size()), 0.0);
        for (const ses::Nucleus& a : list) {
            const std::vector<double> one =
                ses::regularized_coulomb_potential(grid, a.z, a.at);
            for (std::size_t i = 0; i < v.size(); ++i) {
                v[i] += one[i];
            }
        }
        return ses::WavepacketSimulation::Config{
            grid, v, ses::Vec3d{-1.6, 0.4, 0.5}, ses::Vec3d{0.7, 0.7, 0.7},
            ses::Vec3d{}, 0.02};
    }();
};

// Emit P takes the nuclei's own force on psi. Central differences of the
// sampled V are another number: they lose what V holds near pi/h.
TEST_F(BaseDirectorGpu, TheRadiatedPowerOfNucleiIsTheirOwnPull) {
    const Nuclei at;
    const auto power = [&](std::vector<ses::Nucleus> nuclei) {
        TrapProbe d(at.config, {.nuclei = std::move(nuclei)});
        d.init_compute(ctx, true);
        EXPECT_TRUE(d.gpu_ok());
        d.run_frame();  // the upload reads it
        const double p = d.radiated();
        d.release_gpu();
        return p;
    };
    const TrapProbe cpu(at.config);
    const double want =
        ses::larmor_power(ses::coulomb_mean_force(cpu.psi(), at.list));
    const double differences = ses::larmor_power(ses::mean_potential_gradient(
        cpu.psi(), at.config.potential, at.config.grid));
    ASSERT_GT(std::abs(differences - want), 0.2 * want);
    EXPECT_NEAR(power(at.list), want, 1e-4 * want);
    EXPECT_NEAR(power({}), differences, 1e-4 * want);
}

// Whichever submission of a title batch is refused, P is a reading of this
// batch or no number at all, never the 0 of a force that was not read.
TEST_F(BaseDirectorGpu, AForceThatWasNotReadShowsNoPower) {
    const Nuclei at;
    for (const std::vector<ses::Nucleus>& nuclei :
         {at.list, std::vector<ses::Nucleus>{}}) {
        TrapProbe d(at.config, {.nuclei = nuclei});
        d.init_compute(ctx, true);
        ASSERT_TRUE(d.gpu_ok());
        d.run_frame();
        int unread = 0;
        for (int k = 0; k < 4; ++k) {
            for (int t = 0; t < 10; ++t) {
                d.tick();
            }
            ctx.fault.begin_fail_after = k;
            d.run_frame();
            ctx.fault = {};
            ASSERT_TRUE(d.gpu_ok());
            if (std::isnan(d.radiated())) {
                ++unread;
                EXPECT_TRUE(title_has(d, "emit P n/a")) << d.title_text();
            } else {
                EXPECT_GT(d.radiated(), 0.0) << "refused submission " << k;
                EXPECT_TRUE(title_has(d, "emit P = ")) << d.title_text();
            }
        }
        EXPECT_EQ(unread, 1);
        d.release_gpu();
    }
}

// The streaks run at the packet's own speed up to the scene's limit, 3 au
// unless the scene says otherwise.
TEST_F(BaseDirectorGpu, TheFlowSpeedLimitIsTheScenes) {
    const auto speed = [this](std::optional<double> limit) {
        TrapProbe d(trap_config(128, ses::Vec3d{}, ses::Vec3d{4.0, 0.0, 0.0}),
                    {.flow_limit = limit});
        d.init_compute(ctx, true);
        EXPECT_TRUE(d.gpu_ok());
        d.run_frame();
        const double v = d.flow_at_origin();
        d.release_gpu();
        return v;
    };
    EXPECT_NEAR(speed({}), 3.0, 0.01);
    EXPECT_NEAR(speed(4.5), 4.0, 0.03);
}

// The plateau is judged per imaginary time, not per wall-clock tick: at 8
// ticks a frame the polls came 0.8 au apart and a relax from the odd 1p_z
// (its 0s part is rounding noise) was called done at E = 2.5 w.
TEST_F(BaseDirectorGpu, RelaxFromAnOddStateReachesTheGroundAtAnyFrameRate) {
    TrapProbe d(trap_config(64, ses::Vec3d{}, ses::Vec3d{}));
    ses::Field3D odd = d.psi();
    ses::for_each_cell(d.grid(), [&](int, int, int k, int flat) {
        odd.data()[static_cast<std::size_t>(flat)] *= d.grid().z.coord(k);
    });
    ses::normalize(odd);
    d.set_psi(odd);
    d.init_compute(ctx, true);
    ASSERT_TRUE(d.gpu_ok());
    ASSERT_TRUE(d.handle_key('2'));
    int frames = 0;
    while (d.relaxing() && frames < 4000) {
        for (int t = 0; t < 8; ++t) {
            d.tick();
        }
        d.run_frame();
        ++frames;
    }
    EXPECT_FALSE(d.relaxing());
    EXPECT_NEAR(d.relax_energy(), 1.5 * kOmega, 1e-3);
    d.release_gpu();
}

}  // namespace
