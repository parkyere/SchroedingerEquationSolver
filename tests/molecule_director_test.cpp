// H2PlusDirector and MoleculeDirectorBase contracts. Suite H2PlusDirector runs
// on the CPU path; MoleculeDirectorGpu opens the device (skipped without one).

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

import ses.grid;
import ses.potential;
import ses.scenario.molecule_director;
import ses.simulation;
import ses.vec;
import ses.vk.device;

namespace {

// One director for the label contracts and the panel's shown() / prepared()
// queries behind them: a 256^3 scene costs seconds.
//  - At boot the CPU path shows make()'s Gaussian seed: the title must not
//    claim an atlas orbital (the GPU path prepares 1sigma_g in on_gpu_ready).
//    The atlas is loaded first, as the panel does every frame through
//    state_count(): with it still empty the title has no name to print and
//    the check would pass for the wrong reason.
//  - A prepared orbital is named.
//  - A position measurement collapses it into a packet: the name goes. (It
//    also decides what leaving the GPU path restores -- a kept index would
//    put the orbital back over the measured packet.)
TEST(H2PlusDirector, TheTitleNamesAnOrbitalOnlyWhileOneIsShown) {
    ses_shell::H2PlusDirector d;
    const auto names_an_orbital = [&d] {
        return d.title_text().find("showing") != std::string::npos;
    };
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);
    constexpr int kOrbital = 2;
    ASSERT_GT(ml->state_count(), kOrbital);  // loads the atlas
    EXPECT_FALSE(names_an_orbital()) << d.title_text();
    EXPECT_EQ(ml->shown(), -1);

    ml->prepare(kOrbital);
    EXPECT_TRUE(names_an_orbital()) << d.title_text();
    EXPECT_EQ(ml->shown(), kOrbital);
    EXPECT_TRUE(ml->prepared(kOrbital));

    d.measure_now();
    EXPECT_FALSE(names_an_orbital()) << d.title_text();
    EXPECT_EQ(ml->shown(), -1);

    // Reset shows make()'s Gaussian here: the superposition's name goes too.
    ml->seed_random();
    EXPECT_TRUE(names_an_orbital()) << d.title_text();
    d.reset_simulation();
    EXPECT_FALSE(names_an_orbital()) << d.title_text();
}

// Every exposed row names ONE orbital: united-atom n AND l (3d and 3s sigma_g
// share n, m and parity), '*' on every odd n_eta (a node between the nuclei,
// not only sigma_u), and a degenerate pair is listed whole.
TEST(H2PlusDirector, EveryListedOrbitalHasItsOwnNameAndItsPartner) {
    ses_shell::H2PlusDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);
    const int n = ml->state_count();
    ASSERT_GT(n, 10);
    const auto label = [ml](int k) { return std::string{ml->orbital_label(k)}; };
    const auto has = [](const std::string& s, const char* what) {
        return s.find(what) != std::string::npos;
    };
    std::set<std::string> names;
    for (int k = 0; k < n; ++k) {
        EXPECT_TRUE(names.insert(label(k)).second) << k << ": " << label(k);
        if (has(label(k), "(x)")) {
            ASSERT_LT(k + 1, n) << label(k) << " lost its sin partner";
            EXPECT_TRUE(has(label(k + 1), "(y)")) << label(k + 1);
            EXPECT_EQ(ml->energy(k), ml->energy(k + 1));
        }
        if (has(label(k), "pi_g") || has(label(k), "delta_u")) {
            EXPECT_TRUE(has(label(k), "*")) << label(k);
        }
        if (has(label(k), "pi_u") || has(label(k), "sigma_g")) {
            EXPECT_FALSE(has(label(k), "*")) << label(k);
        }
    }
}

// The title states what the numbers are: R is the atlas R, not R_e; the cap
// belongs to the 1s sigma_g curve; J is conserved to 0.2% only well above the
// grid's orientation barrier (0.25 mHa against J^2/2I).
TEST(H2PlusDirector, TheTitleQualifiesBondLengthCapAndJConservation) {
    ses_shell::H2PlusDirector d;
    ASSERT_GT(d.molecule()->state_count(), 0);
    const std::string t = d.title_text();
    EXPECT_NE(t.find("R = 1.875 Bohr (rigid; R_e = 1.997)"), std::string::npos)
        << t;
    EXPECT_NE(t.find("(1s sigma_g cap)"), std::string::npos) << t;
    EXPECT_NE(t.find("0.2%/quarter turn for J >= 20"), std::string::npos) << t;
    EXPECT_NE(t.find("J < 1.3 only librates"), std::string::npos) << t;
}

// The rotating-frame coupling -omega . L keeps g/u: 1s sigma_g mixes first
// with 3d pi_g (0.909 Ha), not with 2p pi_u (0.701); 3d sigma_g sits 8 mHa
// from 3d pi_g, so one number for every orbital would be a false comfort.
TEST(H2PlusDirector, TheCoriolisGapBelongsToTheOrbitalOnShow) {
    ses_shell::H2PlusDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_GT(ml->state_count(), 6);
    EXPECT_TRUE(std::isnan(d.coriolis_gap()));  // the boot seed is no orbital
    EXPECT_NE(d.title_text().find("Coriolis w/dE = n/a"), std::string::npos);

    ml->prepare(0);
    EXPECT_NEAR(d.coriolis_gap(), 0.90873, 1e-5);
    EXPECT_NE(d.title_text().find("(dE = 0.909 Ha)"), std::string::npos)
        << d.title_text();
    int k3d = 0;
    while (k3d < ml->state_count() &&
           std::string{ml->orbital_label(k3d)} != "3d sigma_g") {
        ++k3d;
    }
    ASSERT_LT(k3d, ml->state_count());
    ml->prepare(k3d);
    EXPECT_NEAR(d.coriolis_gap(), 0.007628, 1e-6);
}

// Keys X / Y and the panel buttons share one kick, 10 hbar at boot: a single
// quantum turns the ion in 20000 au, below the grid's orientation barrier.
TEST(H2PlusDirector, TheKickQuantumIsTheScenesAndAKeyThatCannotKickSaysSo) {
    ses_shell::H2PlusDirector d;
    ses_shell::RotorApi* ro = d.rotor();
    EXPECT_EQ(ro->kick_quantum(), 10.0);
    EXPECT_NE(d.title_text().find("X/Y = +10 hbar"), std::string::npos)
        << d.title_text();
    ro->set_kick_quantum(1.0);
    EXPECT_EQ(ro->kick_quantum(), 1.0);
    EXPECT_NE(d.title_text().find("X/Y = +1 hbar"), std::string::npos)
        << d.title_text();
    ro->set_kick_quantum(std::numeric_limits<double>::quiet_NaN());
    EXPECT_EQ(ro->kick_quantum(), 1.0);
    ro->set_kick_quantum(0.0);
    EXPECT_EQ(ro->kick_quantum(), 1.0);

    EXPECT_FALSE(ro->kick_refused());
    EXPECT_TRUE(d.handle_key('X'));  // no GPU path: nothing can turn
    EXPECT_EQ(ro->j(), 0.0);
    EXPECT_TRUE(ro->kick_refused());
    d.reset_simulation();
    EXPECT_FALSE(ro->kick_refused());
}

// ---- GPU path -------------------------------------------------------------

template <typename DirectorT>
bool boot(ses_vk::DeviceContext& ctx, DirectorT& d) {
    d.init_compute(ctx, true);
    if (!d.gpu_ok()) {
        d.release_gpu();
        return false;
    }
    return true;
}

void frame(ses_shell::ScenarioDirector& d) {
    d.tick();
    d.run_frame();
}

void finish_relax(ses_shell::ScenarioDirector& d) {
    for (int f = 0; f < 400 && d.molecule()->pending() >= 0; ++f) {
        frame(d);
    }
}

bool title_has(ses_shell::ScenarioDirector& d, const char* what) {
    return d.title_text().find(what) != std::string::npos;
}

// The J cap is scanned on a background thread.
bool wait_for_cap(const ses_shell::RotorApi& ro) {
    for (int i = 0; i < 1200 && ro.j_max() <= 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return ro.j_max() > 0;
}

// Blocking submissions made by fn(), counted on the begin fault's fuse.
template <typename F>
int begins(ses_vk::DeviceContext& ctx, F&& fn) {
    constexpr int kFuse = 1 << 30;
    ctx.fault.begin_fail_after = kFuse;
    fn();
    const int used = kFuse - ctx.fault.begin_fail_after;
    ctx.fault.begin_fail_after = -1;
    return used;
}

#define SES_REQUIRE_DEVICE(ctx)                         \
    do {                                                \
        const ses_vk::Boot booted = (ctx).create(false); \
        if (booted == ses_vk::Boot::no_driver) {        \
            GTEST_SKIP() << "no Vulkan driver";         \
        }                                               \
        ASSERT_EQ(booted, ses_vk::Boot::ok);            \
    } while (false)

// A flush batch that never ran is not a landing: the member stays labelled as
// sampled. Then: an ion at rest has no period (fp32 torque noise is not a
// rotation) and its unchanged potential is not rebuilt; a spinning ion's
// torque impulse is applied after the NEXT frame's wait, so the frame that
// submits a batch does not block on it, and the rotation is still J/I.
TEST(MoleculeDirectorGpu, H2plusFlushFailureRestAndFreeRotation) {
    ses_vk::DeviceContext ctx;
    SES_REQUIRE_DEVICE(ctx);
    ses_shell::H2PlusDirector d;
    if (!boot(ctx, d)) {
        GTEST_SKIP() << "256^3 GPU engine unavailable";
    }
    ses_shell::RotorApi* ro = d.rotor();
    ses_shell::MoleculeApi* ml = d.molecule();

    ASSERT_EQ(ml->pending(), 0);
    // Any member is flushed, not only the ground, and its energy is known.
    EXPECT_TRUE(title_has(d, ", flushing, ")) << d.title_text();
    EXPECT_FALSE(title_has(d, "nan")) << d.title_text();
    frame(d);  // seed upload + first flush batch
    ASSERT_EQ(ml->pending(), 0);
    ctx.fault.begin = true;
    frame(d);
    EXPECT_FALSE(ctx.fault.begin) << "the flush batch must reach the device";
    ctx.fault.begin = false;
    finish_relax(d);
    EXPECT_TRUE(title_has(d, "(sampled, unflushed)")) << d.title_text();

    ml->prepare(0);
    finish_relax(d);
    ASSERT_FALSE(title_has(d, "unflushed")) << d.title_text();
    for (int f = 0; f < 25; ++f) {
        frame(d);
    }
    std::printf("  resting |L| = %.3e hbar\n", ro->j());
    EXPECT_TRUE(std::isinf(ro->period())) << ro->period();
    EXPECT_TRUE(title_has(d, "at rest")) << d.title_text();
    int rest = std::numeric_limits<int>::max();
    for (int f = 0; f < 3; ++f) {  // one of them may be a title frame
        rest = std::min(rest, begins(ctx, [&d] { frame(d); }));
    }
    EXPECT_LE(rest, 1) << "forces only: V of a resting ion does not change";

    ASSERT_TRUE(wait_for_cap(*ro));
    d.set_time_scale(ses_shell::kTimeScaleMax);
    const double J = 10.0;
    const double e0 = ro->electronic_energy();
    frame(d);  // uploads the probed psi back
    int submit = std::numeric_limits<int>::max();
    for (int f = 0; f < 2; ++f) {
        // The kick settles what is in flight: nothing is left to wait for.
        ASSERT_TRUE(ro->kick(0, f == 0 ? J : 0.0));
        submit = std::min(submit, begins(ctx, [&d] { frame(d); }));
    }
    EXPECT_EQ(submit, 0) << "a batch must overlap the render";

    // A probe whose read-back is refused with a batch in flight says so and
    // changes nothing (--selftest-probe-fault).
    frame(d);
    ctx.fault.begin = true;
    EXPECT_TRUE(std::isnan(ro->electronic_energy()));
    EXPECT_FALSE(ctx.fault.begin);
    ctx.fault.begin = false;
    ASSERT_TRUE(d.gpu_ok());
    EXPECT_NEAR(ro->electronic_energy(), e0, 2.0e-3);

    const ses::Vec3d n0 = ro->axis();
    const double t0 = d.sim_time();
    for (int f = 0; f < 40; ++f) {
        frame(d);
    }
    const double e1 = ro->electronic_energy();  // settles the last batch
    const double turn = std::acos(ses::dot(n0, ro->axis()));
    const double expect = J / ses_shell::kH2pMu / (1.875 * 1.875) *
                          (d.sim_time() - t0);
    std::printf("  turn %.5f rad vs J t / I %.5f, J = %.4f, dE = %.2e Ha\n",
                turn, expect, ro->j(), e1 - e0);
    EXPECT_NEAR(turn, expect, 0.01 * expect);
    EXPECT_NEAR(ro->j(), J, 0.01 * J);
    EXPECT_LT(ro->axis().y, 0.0);  // R_x(+): z -> -y
    EXPECT_LT(std::abs(e1 - e0), 2.0e-3);
    const ses_shell::SceneMarker ball = d.marker(1);
    EXPECT_NEAR(ball.y, 0.5 * 1.875 * ro->axis().y, 1e-5);
    EXPECT_NEAR(ball.z, 0.5 * 1.875 * ro->axis().z, 1e-5);
    d.release_gpu();
}

// X adds the quantum about x, Y about y; a kick past the cap leaves |L| alone.
TEST(MoleculeDirectorGpu, H2plusKeysKickByTheQuantumUpToTheCap) {
    ses_vk::DeviceContext ctx;
    SES_REQUIRE_DEVICE(ctx);
    ses_shell::H2PlusDirector d;
    if (!boot(ctx, d)) {
        GTEST_SKIP() << "256^3 GPU engine unavailable";
    }
    ses_shell::RotorApi* ro = d.rotor();
    d.set_real_time();  // cancels the boot flush
    ASSERT_TRUE(wait_for_cap(*ro));
    ASSERT_GE(ro->j_max(), 30);
    EXPECT_TRUE(d.handle_key('X'));
    EXPECT_NEAR(ro->j(), 10.0, 1e-3);
    ro->set_kick_quantum(24.0);
    EXPECT_TRUE(d.handle_key('Y'));
    EXPECT_NEAR(ro->j(), 26.0, 1e-3);
    EXPECT_FALSE(ro->kick_refused());
    EXPECT_TRUE(d.handle_key('Y'));  // |(10, 48)| = 49 is past the cap
    EXPECT_NEAR(ro->j(), 26.0, 1e-3);
    EXPECT_TRUE(ro->kick_refused());
    ro->set_kick_quantum(1e6);
    EXPECT_EQ(ro->kick_quantum(), static_cast<double>(ro->j_max()));
    d.release_gpu();
}

// The device V must follow the nuclei or the scene leaves the GPU path: a
// refused rebuild (or force read) would leave the ion turning over a potential
// that stayed behind.
TEST(MoleculeDirectorGpu, H2plusLeavesTheGpuWhenItsPotentialCannotFollow) {
    ses_vk::DeviceContext ctx;
    SES_REQUIRE_DEVICE(ctx);
    // 0: force read; 1: V rebuild if one is due, else the next force read;
    // -1: V on Reset.
    for (const int nth : {0, 1, -1}) {
        ses_shell::H2PlusDirector d;
        if (!boot(ctx, d)) {
            GTEST_SKIP() << "256^3 GPU engine unavailable";
        }
        finish_relax(d);
        if (nth < 0) {
            ctx.fault.begin = true;
            d.reset_simulation();
            EXPECT_FALSE(ctx.fault.begin);
        } else {
            ASSERT_TRUE(wait_for_cap(*d.rotor()));
            ASSERT_TRUE(d.rotor()->kick(0, 5.0));
            frame(d);
            ctx.fault.begin_fail_after = nth;
            frame(d);
            frame(d);
            EXPECT_LT(ctx.fault.begin_fail_after, 0);
        }
        ctx.fault.begin = false;
        ctx.fault.begin_fail_after = -1;
        EXPECT_FALSE(d.gpu_ok()) << "nth = " << nth;
        EXPECT_FALSE(ctx.device_lost);
        EXPECT_NEAR(d.rotor()->axis().z, 1.0, 1e-12);  // the CPU V's axis
        d.release_gpu();
    }
}

// One proton on 64^3: the deflation chain without a 256^3 scene.
class ChainProbe final : public ses_shell::MoleculeDirectorBase {
public:
    ChainProbe() : MoleculeDirectorBase(make()) {}
    int cancelled = 0;
    int shown() const override { return cursor_.shown; }
    int pending() const override { return cursor_.pending(); }

protected:
    void on_gpu_ready() override {}
    const char* scene_name() const override { return "chain probe"; }
    int exposed_states() const override { return 1; }
    std::vector<ses::Vec3d> centers() const override { return {ses::Vec3d{}}; }
    ses::WavepacketSimulation remake_simulation() const override {
        return make();
    }
    void on_relax_cancelled() override { ++cancelled; }

private:
    static ses::WavepacketSimulation make() {
        const ses::Grid1D axis{-10.0, 10.0, 64};
        const ses::Grid3D grid{axis, axis, axis};
        return ses::WavepacketSimulation{ses::WavepacketSimulation::Config{
            grid,
            ses::regularized_coulomb_potential(grid, 1.0, {ses::Vec3d{}}),
            ses::Vec3d{},
            ses::Vec3d{1.8, 1.8, 1.8},
            ses::Vec3d{},
            0.04,
        }};
    }
};

// However a relax dies -- in the propagator, in a scale or axpy, in the
// capture readback, in the state upload -- on_relax_cancelled() is told, so a
// request a scene parked on it (benzene's chiral pair) is dropped with it.
// Of the last ten submissions only the picture may fail unseen.
TEST(MoleculeDirectorGpu, EveryRelaxThatDoesNotLandIsReportedCancelled) {
    ses_vk::DeviceContext ctx;
    SES_REQUIRE_DEVICE(ctx);
    ChainProbe d;
    if (!boot(ctx, d)) {
        GTEST_SKIP() << "GPU engine unavailable";
    }
    const auto relax = [&d] {
        d.reset_simulation();
        d.cancelled = 0;
        d.prepare(0);
        finish_relax(d);
    };
    relax();
    ASSERT_TRUE(d.prepared(0));
    const int total = begins(ctx, relax);
    ASSERT_TRUE(d.prepared(0));
    int not_landed = 0;
    for (int back = 1; back <= 10; ++back) {
        ctx.fault.begin_fail_after = total - back;
        relax();
        ctx.fault.begin_fail_after = -1;
        ASSERT_EQ(d.pending(), -1);
        if (!d.prepared(0)) {
            ++not_landed;
            EXPECT_GT(d.cancelled, 0) << "begin " << back << " from the end";
        }
    }
    EXPECT_GE(not_landed, 9);
    d.release_gpu();
}

// A cached state is on show once it IS in psi.
TEST(MoleculeDirectorGpu, ACachedStateThatCannotBeShownIsNotOnShow) {
    ses_vk::DeviceContext ctx;
    SES_REQUIRE_DEVICE(ctx);
    ChainProbe d;
    if (!boot(ctx, d)) {
        GTEST_SKIP() << "GPU engine unavailable";
    }
    d.prepare(0);
    finish_relax(d);
    ASSERT_EQ(d.shown(), 0);
    d.measure_now();  // psi <- a found packet
    d.run_frame();
    ASSERT_EQ(d.shown(), -1);
    ctx.fault.begin = true;
    d.prepare(0);
    ASSERT_FALSE(ctx.fault.begin);
    EXPECT_EQ(d.shown(), -1);
    d.prepare(0);
    EXPECT_EQ(d.shown(), 0);
    d.release_gpu();
}

}  // namespace
