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

namespace {

constexpr double kOmega = 0.25;
constexpr double kBox = 20.0;

ses::WavepacketSimulation::Config trap_config(int n, ses::Vec3d r0,
                                              ses::Vec3d k0) {
    const ses::Grid1D axis{-kBox, kBox, n};
    const ses::Grid3D grid{axis, axis, axis};
    return {grid, ses::harmonic_potential(grid, kOmega, ses::Vec3d{}), r0,
            ses::Vec3d{2.0, 2.0, 2.0}, k0, 0.04};
}

class TrapProbe final : public ses_shell::BaseDirector {
public:
    struct Hooks {
        double absorber = 0.0;
        double dtau = ses_shell::kBaseRelaxDtau;
        std::vector<double> relax_v;  // empty = the scene's own V
        double charge = 1.0;
        bool relax_ok = true;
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
    d.init_compute(ctx, false, 0);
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
    d.init_compute(ctx, true, 0);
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
    d.init_compute(ctx, true, 0);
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
        begins_in(ctx, [&] { good.init_compute(ctx, true, 0); });
    ASSERT_TRUE(good.gpu_ok());
    EXPECT_FALSE(title_has(good, "NO ABSORBER"));
    good.release_gpu();

    TrapProbe d(cfg, {.absorber = 8.0});
    ctx.fault.begin_fail_after = begins - 1;  // the mask upload comes last
    d.init_compute(ctx, true, 0);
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
    d.init_compute(ctx, true, 0);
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
    d.init_compute(ctx, true, 0);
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
    d.init_compute(ctx, true, 0);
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
    d.release_gpu();
}

// The display volume is the Cloud's: batches write it there only, and the way
// back to the Cloud refreshes it.
TEST_F(BaseDirectorGpu, SurfaceBatchesLeaveTheDisplayVolumeAlone) {
    TrapProbe d(trap_config(64, ses::Vec3d{4.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true, 0);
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
    d.init_compute(ctx, true, 0);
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

// superpose_into_psi builds the normalized coherent sum (first member's phase
// rotated out); project_manifold_out leaves none of the ladder behind.
TEST_F(BaseDirectorGpu, LadderSuperpositionAndItsRemovalRoundTrip) {
    TrapProbe d(trap_config(64, ses::Vec3d{6.0, 0.0, 0.0}, ses::Vec3d{}));
    d.init_compute(ctx, true, 0);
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
        d.init_compute(ctx, true, 0);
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
    d.init_compute(ctx, true, 0);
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
