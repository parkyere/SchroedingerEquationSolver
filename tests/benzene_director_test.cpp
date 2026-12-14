// BenzeneDirector contracts: ladder, names, keys, balls and geometry on the CPU
// path; relaxation, chiral pairs and failure handling on the device (skipped
// without one).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

import ses.field;
import ses.grid;
import ses.krylov;
import ses.lcao;
import ses.observables;
import ses.potential;
import ses.scenario.molecule_director;
import ses.vec;
import ses.view_state;
import ses.vk.device;

namespace {

float luma(const ses_shell::SceneMarker& m) {
    return 0.2126f * m.r + 0.7152f * m.g + 0.0722f * m.b;
}

// BenzeneDirector on its 256^3 engine; gives the device side back on any exit.
struct GpuBenzene {
    ses_vk::DeviceContext ctx;
    std::optional<ses_shell::BenzeneDirector> d;

    ~GpuBenzene() {
        if (d) {
            d->release_gpu();
        }
    }
    // nullptr = up, else why the test cannot run here.
    const char* boot() {
        const ses_vk::Boot up = ctx.create(false);
        if (up == ses_vk::Boot::no_driver) {
            return "no Vulkan driver";
        }
        EXPECT_EQ(up, ses_vk::Boot::ok);
        if (up != ses_vk::Boot::ok) {
            return "device creation failed";
        }
        d.emplace();
        d->init_compute(ctx, true, 0);
        return d->gpu_ok() ? nullptr : "256^3 GPU engine unavailable";
    }
};

// One director for every contract: a 256^3 scene costs seconds.
//  - The ladder is the six carbon 1s cores and the six valence states above
//    them (the ring orbitals); a state has a name before it is relaxed, its
//    sigma / pi tag only afterwards.
//  - At boot the seed is on screen: nothing shown, nothing pending. The
//    chain is GPU-only, so on the CPU path a step is refused -- but E and D
//    are still the scene's keys (the panel buttons read "(E)" and "(D)").
//  - A carbon ball stays inside the 1s core's median radius 1.337 / Z bohr
//    (a ball larger than the orbital hides the state it marks), hydrogen is
//    the smaller and brighter one, and both are translucent by default.
//  - The opacity dial clamps and reaches the marker list.
TEST(BenzeneDirector, LadderNamesKeysAndBallsOnTheCpuPath) {
    ses_shell::BenzeneDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    ASSERT_EQ(ml->state_count(), 12);
    EXPECT_STREQ(ml->orbital_label(0), "C 1s core 1/6");
    EXPECT_STREQ(ml->orbital_label(5), "C 1s core 6/6");
    EXPECT_STREQ(ml->orbital_label(6), "valence 1");
    EXPECT_STREQ(ml->orbital_label(11), "valence 6");

    EXPECT_EQ(ml->shown(), -1);
    EXPECT_EQ(ml->pending(), -1);
    EXPECT_FALSE(ml->excite(ses_shell::Rung::Up));
    EXPECT_FALSE(ml->excite(ses_shell::Rung::Down));
    EXPECT_TRUE(d.handle_key('E'));
    EXPECT_TRUE(d.handle_key('D'));
    EXPECT_NE(d.title_text().find("E/D"), std::string::npos) << d.title_text();

    ASSERT_EQ(d.marker_count(), 12);
    const ses_shell::SceneMarker carbon = d.marker(0);
    const ses_shell::SceneMarker hydrogen = d.marker(6);
    EXPECT_GT(carbon.radius, 0.0f);
    EXPECT_LT(carbon.radius, 1.337f / 6.0f);
    EXPECT_LT(hydrogen.radius, carbon.radius);
    EXPECT_GT(luma(hydrogen) - luma(carbon), 0.3f);
    EXPECT_GT(luma(carbon), 0.3f);  // still there over the dark background
    for (int i = 0; i < 12; ++i) {
        EXPECT_GT(d.marker(i).opacity, 0.0f) << i;
        EXPECT_LT(d.marker(i).opacity, 1.0f) << i;
    }
    EXPECT_FLOAT_EQ(d.marker(0).opacity,
                    static_cast<float>(ml->marker_opacity()));

    ml->set_marker_opacity(7.0);
    EXPECT_DOUBLE_EQ(ml->marker_opacity(), 1.0);
    EXPECT_FLOAT_EQ(d.marker(3).opacity, 1.0f);
    ml->set_marker_opacity(0.0);
    EXPECT_DOUBLE_EQ(ml->marker_opacity(), ses::kMarkerOpacityMin);
    EXPECT_FLOAT_EQ(d.marker(9).opacity,
                    static_cast<float>(ses::kMarkerOpacityMin));
    EXPECT_DOUBLE_EQ(ml->marker_opacity(), 0.0);
    EXPECT_FLOAT_EQ(d.marker(9).opacity, 0.0f);
    ml->set_marker_opacity(0.5);
    ml->set_marker_opacity(-1.0);
    EXPECT_DOUBLE_EQ(ml->marker_opacity(), 0.0);
    EXPECT_FLOAT_EQ(d.marker(9).opacity, 0.0f);
}


// The pi chain: six z-odd rungs after the twelve sigma ones, with names
// before they are relaxed; GPU-only like the sigma chain. The parity probe
// reads the CPU truth (the boot seed is even about the molecular plane).
TEST(BenzeneDirector, PiChainOnTheCpuPath) {
    ses_shell::BenzeneDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    ASSERT_EQ(ml->state_count(), 12);
    ASSERT_EQ(ml->pi_count(), 6);
    EXPECT_STREQ(ml->orbital_label(12), "pi 1");
    EXPECT_STREQ(ml->orbital_label(17), "pi 6");
    EXPECT_STREQ(ml->orbital_label(18), "");
    EXPECT_FALSE(ml->prepared(12));
    EXPECT_EQ(ml->energy(12), 0.0);
    EXPECT_FALSE(ml->converged(12));
    ml->prepare(12);
    EXPECT_EQ(ml->pending(), -1);
    EXPECT_EQ(ml->shown(), -1);
    EXPECT_GT(ml->mirror_parity(2), 0.99);
}

// Every rung of stripped benzene is wired to its exact D2h mirror sector and
// seeds relaxation with its normalized 1st-order LCAO molecular orbital.
TEST(BenzeneDirector, EveryRungSeedsWithSectorPureFirstOrderLcaoOrbital) {
    ses_shell::BenzeneDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    const int total = ml->state_count() + ml->pi_count();
    ASSERT_EQ(total, ses::kBenzeneOrbitals);
    for (int k = 0; k < total; ++k) {
        EXPECT_FALSE(ml->awaits_relax(k)) << "k=" << k;
        const std::optional<ses::MirrorSector> sec = d.orbital_sector(k);
        ASSERT_TRUE(sec.has_value()) << "k=" << k;
        const ses::BenzeneOrbitalSpec spec = ses::benzene_orbital_spec(k);
        EXPECT_EQ(sec->sx, spec.sector.sx) << "k=" << k;
        EXPECT_EQ(sec->sy, spec.sector.sy) << "k=" << k;
        EXPECT_EQ(sec->sz, spec.sector.sz) << "k=" << k;
    }

    std::vector<ses::Vec3d> carbons;
    carbons.reserve(6);
    for (int i = 0; i < 6; ++i) {
        const ses_shell::SceneMarker m = d.marker(i);
        carbons.push_back({m.x, m.y, m.z});
    }

    // Spot-check core 1 (0), sigma a1g (6), sigma b2u (11), pi a2u (12),
    // and pi e2u (15) on the director's live 256^3 grid.
    for (int k : {0, 6, 11, 12, 15}) {
        const ses::BenzeneOrbitalSpec spec = ses::benzene_orbital_spec(k);
        const ses::Field3D seed = d.orbital_seed(k);
        EXPECT_NEAR(ses::norm_sq(seed), 1.0, 1e-12) << "k=" << k;
        EXPECT_NEAR(ses::mirror_parity(seed, 0),
                    static_cast<double>(spec.sector.sx), 1e-12)
            << "k=" << k;
        EXPECT_NEAR(ses::mirror_parity(seed, 1),
                    static_cast<double>(spec.sector.sy), 1e-12)
            << "k=" << k;
        EXPECT_NEAR(ses::mirror_parity(seed, 2),
                    static_cast<double>(spec.sector.sz), 1e-12)
            << "k=" << k;

        const double near_c = ses::probability_near(seed, carbons, 0.55);
        if (k == 0) {
            EXPECT_GT(near_c, 0.85);
        } else {
            EXPECT_LT(near_c, 0.40) << "k=" << k;
        }
    }
}

// Exact D6h nuclear hexagon, and the CPU-path contracts for <Lz> and chiral
// ring-current superpositions.
TEST(BenzeneDirector, ExactD6hHexagonGeometryAndChiralControlsOnTheCpuPath) {
    ses_shell::BenzeneDirector d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);
    ASSERT_EQ(d.marker_count(), 12);

    constexpr double kRc = 2.63;
    constexpr double kCh = 2.06;
    constexpr double kRh = kRc + kCh;
    const double half = 0.5;
    const double s3 = 0.5 * std::sqrt(3.0);
    const ses::Vec3d unit_hex[6] = {
        {1.0, 0.0, 0.0},   {half, s3, 0.0},   {-half, s3, 0.0},
        {-1.0, 0.0, 0.0},  {-half, -s3, 0.0}, {half, -s3, 0.0},
    };

    std::vector<ses::Vec3d> exact_centers;
    exact_centers.reserve(12);
    double exact_q[12]{};
    for (int i = 0; i < 6; ++i) {
        exact_centers.push_back(kRc * unit_hex[i]);
        exact_q[i] = 6.0;
    }
    for (int i = 0; i < 6; ++i) {
        exact_centers.push_back(kRh * unit_hex[i]);
        exact_q[6 + i] = 1.0;
    }

    // |C| = C-C = kRc, |H| = kRh, C-H = kCh.
    for (int i = 0; i < 6; ++i) {
        const ses_shell::SceneMarker cm = d.marker(i);
        const ses_shell::SceneMarker cm_next = d.marker((i + 1) % 6);
        const ses_shell::SceneMarker hm = d.marker(6 + i);
        EXPECT_FLOAT_EQ(cm.z, 0.0f);
        EXPECT_FLOAT_EQ(hm.z, 0.0f);
        EXPECT_NEAR(std::hypot(cm.x, cm.y), kRc, 1e-5) << "C" << i;
        EXPECT_NEAR(std::hypot(hm.x, hm.y), kRh, 1e-5) << "H" << i;
        EXPECT_NEAR(std::hypot(cm_next.x - cm.x, cm_next.y - cm.y), kRc, 1e-5)
            << "C-C " << i;
        EXPECT_NEAR(std::hypot(hm.x - cm.x, hm.y - cm.y), kCh, 1e-5)
            << "C-H " << i;
    }

    // Nuclear repulsion proves the physics potential centers() are exact D6h too.
    double expected_repulsion = 0.0;
    for (std::size_t i = 0; i < 12; ++i) {
        for (std::size_t j = i + 1; j < 12; ++j) {
            expected_repulsion +=
                exact_q[i] * exact_q[j] /
                ses::length(exact_centers[i] - exact_centers[j]);
        }
    }
    EXPECT_NEAR(ml->nuclear_repulsion(), expected_repulsion, 1e-10);

    // Real boot wavepacket has <Lz> == 0 and no active/pending chiral pair.
    EXPECT_NEAR(ml->mean_lz(), 0.0, 1e-13);
    EXPECT_DOUBLE_EQ(ml->live_lz(), 0.0);
    EXPECT_EQ(ml->chiral_pair_base(), -1);
    EXPECT_EQ(ml->chiral_sign(), 0);
    EXPECT_EQ(ml->pending_chiral_sign(), 0);

    // The CPU path refuses every chiral request; C and V are still its keys.
    EXPECT_FALSE(ml->prepare_chiral(6, +1));
    EXPECT_FALSE(ml->prepare_chiral(12, -1));
    EXPECT_FALSE(ml->prepare_chiral(13, 0));
    EXPECT_FALSE(ml->prepare_chiral(13, +1));
    EXPECT_FALSE(ml->set_chiral(+1));
    EXPECT_FALSE(ml->set_chiral(-1));
    EXPECT_TRUE(d.handle_key('C'));
    EXPECT_TRUE(d.handle_key('V'));

    // live_lz contract (CPU path): numeric right after boot seed and right
    // after position measurement; fail-closed NaN after any real-time step.
    EXPECT_TRUE(std::isfinite(ml->live_lz()));
    d.tick();
    EXPECT_TRUE(std::isnan(ml->live_lz()));

    d.measure_now();
    EXPECT_TRUE(std::isfinite(ml->live_lz()));
    EXPECT_NEAR(ml->live_lz(), ml->mean_lz(), 1e-12);
    d.tick();
    EXPECT_TRUE(std::isnan(ml->live_lz()));
}

// GPU live_lz contract + measure_now readback-failure safety:
//  1. Numeric right after boot seed, seed_random, and measure_now.
//  2. Fail-closed NaN once real-time evolution advances on an untracked state.
//  3. Numeric throughout real-time evolution on an active chiral pair.
//  4. Readback failure during measure_now aborts before touching the active
//     chiral pair or its live_lz readout.
TEST(BenzeneDirector, GpuLiveLzLifecycleAndMeasureReadbackFailureKeepsChiral) {
    GpuBenzene gpu;
    if (const char* why = gpu.boot()) {
        GTEST_SKIP() << why;
    }
    ses_vk::DeviceContext& ctx = gpu.ctx;
    ses_shell::BenzeneDirector& d = *gpu.d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    // Boot seed: numeric before stepping, NaN after one real-time batch.
    d.run_frame();
    EXPECT_TRUE(std::isfinite(ml->live_lz()));
    d.tick();
    d.run_frame();
    EXPECT_TRUE(std::isnan(ml->live_lz()));

    // A singlet and zero chirality are refused with the engine up, too.
    EXPECT_FALSE(ml->prepare_chiral(12, +1));
    EXPECT_FALSE(ml->prepare_chiral(13, 0));
    EXPECT_EQ(ml->pending(), -1);
    EXPECT_EQ(ml->pending_chiral_sign(), 0);

    // Random seed: its own <Lz> right after seed, NaN after one real-time batch.
    ml->seed_random();
    EXPECT_TRUE(std::isfinite(ml->live_lz()));
    EXPECT_NEAR(ml->live_lz(), ml->mean_lz(), 1e-12);
    d.tick();
    d.run_frame();
    EXPECT_TRUE(std::isnan(ml->live_lz()));

    // Position measurement: the packet's <Lz> after collapse, NaN after stepping.
    d.measure_now();
    EXPECT_TRUE(std::isfinite(ml->live_lz()));
    EXPECT_NEAR(ml->live_lz(), ml->mean_lz(), 1e-12);
    d.tick();
    d.run_frame();
    EXPECT_TRUE(std::isnan(ml->live_lz()));

    // Chiral pair (e1g: pi 2 & pi 3, k = 13, 14): zero lower prerequisites.
    ASSERT_TRUE(ml->prepare_chiral(13, +1));
    d.set_time_scale(10);
    for (int frame = 0; frame < 4000 && ml->chiral_sign() != 1; ++frame) {
        d.tick();
        d.run_frame();
    }
    ASSERT_EQ(ml->chiral_sign(), 1);
    ASSERT_EQ(ml->chiral_pair_base(), 13);
    EXPECT_TRUE(std::isfinite(ml->live_lz()));
    EXPECT_GT(ml->live_lz(), 0.35);
    EXPECT_LT(ml->live_lz(), 0.60);

    // Chiral pair stays numeric across real-time evolution (including title
    // cadence every 10 ticks).
    for (int frame = 0; frame < 12; ++frame) {
        d.tick();
        d.run_frame();
        EXPECT_TRUE(std::isfinite(ml->live_lz())) << "frame " << frame;
        EXPECT_GT(ml->live_lz(), 0.35) << "frame " << frame;
        EXPECT_LT(ml->live_lz(), 0.60) << "frame " << frame;
    }

    // Readback failure during measure_now must abort cleanly and keep the
    // active chiral state and live_lz intact.
    const double lz_before_fault = ml->live_lz();
    ctx.fault.begin = true;
    d.measure_now();
    EXPECT_FALSE(ctx.fault.begin) << "measure_now must attempt GPU readback";
    ctx.fault.begin = false;
    EXPECT_EQ(ml->chiral_sign(), 1);
    EXPECT_EQ(ml->chiral_pair_base(), 13);
    EXPECT_DOUBLE_EQ(ml->live_lz(), lz_before_fault);

    // A chiral request whose relax cannot start (table upload refused) leaves
    // the pair on screen alone: psi was not touched.
    ctx.fault.begin = true;
    EXPECT_FALSE(ml->prepare_chiral(15, -1));
    EXPECT_FALSE(ctx.fault.begin) << "the relax tables must be uploaded";
    ctx.fault.begin = false;
    EXPECT_EQ(ml->pending_chiral_sign(), 0);
    EXPECT_EQ(ml->chiral_sign(), 1);
    EXPECT_EQ(ml->chiral_pair_base(), 13);
    EXPECT_DOUBLE_EQ(ml->live_lz(), lz_before_fault);

    // So does a plain orbital request refused the same way.
    ctx.fault.begin = true;
    ml->prepare(15);
    EXPECT_FALSE(ctx.fault.begin) << "the relax tables must be uploaded";
    ctx.fault.begin = false;
    EXPECT_EQ(ml->pending(), -1);
    EXPECT_EQ(ml->chiral_sign(), 1);
    EXPECT_EQ(ml->chiral_pair_base(), 13);
    EXPECT_DOUBLE_EQ(ml->live_lz(), lz_before_fault);

    // Cached standing-wave orbital (pi 2, k = 13): numeric on show, then n/a
    // once real-time evolution advances without tracking <Lz>.
    ml->prepare(13);
    EXPECT_TRUE(std::isfinite(ml->live_lz()));
    d.tick();
    d.run_frame();
    EXPECT_TRUE(std::isnan(ml->live_lz()));
    const std::string title = d.title_text();
    EXPECT_NE(title.find("<Lz> = n/a"), std::string::npos) << title;
}

// Slow 256^3 app-constant audit (run via --gtest_also_run_disabled_tests):
// checks every active D2h mirror sector on BenzeneDirector's real 256^3 grid,
// +-12 bohr box, R = 2.63 bohr carbon ring, and SALC basis, verifying that
// kept overlap eigenvalues exceed the highest required root and clear floor by
// orders of magnitude.
TEST(BenzeneDirector, DISABLED_AppGridAllSectorsHaveWellConditionedLcaoOverlap) {
    ses_shell::BenzeneDirector d;
    const ses::Grid3D& grid = d.grid();
    ASSERT_EQ(grid.x.n, ses_shell::kBzPoints);
    ASSERT_EQ(grid.y.n, ses_shell::kBzPoints);
    ASSERT_EQ(grid.z.n, ses_shell::kBzPoints);
    ASSERT_DOUBLE_EQ(grid.x.xmin, -ses_shell::kBzBox);
    ASSERT_DOUBLE_EQ(grid.x.xmax, ses_shell::kBzBox);

    ASSERT_GE(d.marker_count(), 6);
    const double half = 0.5 * ses_shell::kBzRingR;
    const double s3 = 0.5 * std::sqrt(3.0) * ses_shell::kBzRingR;
    const std::vector<ses::Vec3d> carbons = {
        {ses_shell::kBzRingR, 0.0, 0.0},
        {half, s3, 0.0},
        {-half, s3, 0.0},
        {-ses_shell::kBzRingR, 0.0, 0.0},
        {-half, -s3, 0.0},
        {half, -s3, 0.0},
    };
    for (int i = 0; i < 6; ++i) {
        const ses_shell::SceneMarker m = d.marker(i);
        EXPECT_NEAR(m.x, carbons[static_cast<std::size_t>(i)].x, 1e-5) << i;
        EXPECT_NEAR(m.y, carbons[static_cast<std::size_t>(i)].y, 1e-5) << i;
        EXPECT_NEAR(m.z, carbons[static_cast<std::size_t>(i)].z, 1e-5) << i;
    }

    const ses::lcao_detail::CarbonBasisProfiles profs =
        ses::lcao_detail::make_carbon_profiles(ses_shell::kBzZC,
                                               grid.x.spacing());
    double max_rmax = 0.0;
    for (const ses::lcao_detail::RadialProfile& rp : profs.by_shell) {
        max_rmax = std::max(max_rmax, rp.rg.rmax);
    }
    double max_cx = 0.0;
    double max_cy = 0.0;
    for (const ses::Vec3d& c : carbons) {
        max_cx = std::max(max_cx, std::abs(c.x));
        max_cy = std::max(max_cy, std::abs(c.y));
    }
    const auto active_half = [](const ses::Grid1D& ax, int sign, double reach) {
        const auto full = ses::lcao_detail::exact_half_axis(ax, sign);
        std::vector<ses::lcao_detail::HalfSample> out;
        for (const auto& s : full) {
            if (std::abs(ax.coord(s.idx)) <= reach) {
                out.push_back(s);
            }
        }
        return out;
    };

    struct SectorNeed {
        ses::MirrorSector sec;
        int max_root = -1;
        int sample_k = -1;
    };
    std::vector<SectorNeed> sectors;
    for (int k = 0; k < ses::kBenzeneOrbitals; ++k) {
        const ses::BenzeneOrbitalSpec sp = ses::benzene_orbital_spec(k);
        auto it = std::find_if(
            sectors.begin(), sectors.end(), [&](const SectorNeed& sn) {
                return ses::lcao_detail::same_sector(sn.sec, sp.sector);
            });
        if (it == sectors.end()) {
            sectors.push_back({sp.sector, sp.sector_root, k});
        } else if (sp.sector_root > it->max_root) {
            it->max_root = sp.sector_root;
            it->sample_k = k;
        }
    }

    const double dv = grid.cell_volume();
    for (const SectorNeed& sn : sectors) {
        const auto salcs = ses::lcao_detail::build_sector_salcs(
            carbons, ses_shell::kBzZC, profs, sn.sec);
        const int m = static_cast<int>(salcs.size());
        ASSERT_GT(m, sn.max_root);

        const auto ix_list = active_half(grid.x, sn.sec.sx, max_cx + max_rmax);
        const auto iy_list = active_half(grid.y, sn.sec.sy, max_cy + max_rmax);
        const auto iz_list = active_half(grid.z, sn.sec.sz, max_rmax);
        std::vector<double> s_mat(static_cast<std::size_t>(m * m), 0.0);
        std::vector<double> phi(static_cast<std::size_t>(m), 0.0);
        for (const auto& sz : iz_list) {
            const double z = grid.z.coord(sz.idx);
            for (const auto& sy : iy_list) {
                const double y = grid.y.coord(sy.idx);
                const double wyz = sz.weight * sy.weight;
                for (const auto& sx : ix_list) {
                    const ses::Vec3d pos{grid.x.coord(sx.idx), y, z};
                    double min_r2 = max_rmax * max_rmax;
                    for (const ses::Vec3d& c : carbons) {
                        min_r2 = std::min(min_r2, ses::dot(pos - c, pos - c));
                    }
                    if (min_r2 >= max_rmax * max_rmax) {
                        continue;
                    }
                    const double w = wyz * sx.weight * dv;
                    for (int a = 0; a < m; ++a) {
                        double acc = 0.0;
                        for (const ses::AtomicTerm& tm :
                             salcs[static_cast<std::size_t>(a)].terms) {
                            acc += tm.weight *
                                   ses::lcao_detail::sample_profile(
                                       profs.get(tm.shell), pos - tm.center,
                                       tm.axis);
                        }
                        phi[static_cast<std::size_t>(a)] = acc;
                    }
                    for (int a = 0; a < m; ++a) {
                        for (int b = a; b < m; ++b) {
                            s_mat[static_cast<std::size_t>(a * m + b)] +=
                                w * phi[static_cast<std::size_t>(a)] *
                                phi[static_cast<std::size_t>(b)];
                        }
                    }
                }
            }
        }
        for (int a = 0; a < m; ++a) {
            for (int b = a + 1; b < m; ++b) {
                s_mat[static_cast<std::size_t>(b * m + a)] =
                    s_mat[static_cast<std::size_t>(a * m + b)];
            }
        }

        const ses::SymEigen se = ses::jacobi_eigen(s_mat, m);
        const double s_max = std::max(se.values.back(), 1e-30);
        const double floor = 1e-8 * s_max;
        int rdim = 0;
        double min_kept = s_max;
        for (double ev : se.values) {
            if (ev > floor) {
                ++rdim;
                min_kept = std::min(min_kept, ev);
            }
        }
        const double margin = min_kept / floor;
        std::printf(
            "benzene 256^3 LCAO sector (%+d,%+d,%+d): salcs=%d kept=%d "
            "need=%d min_ev=%.3e floor=%.3e margin=%.1fx\n",
            sn.sec.sx, sn.sec.sy, sn.sec.sz, m, rdim, sn.max_root + 1,
            min_kept, floor, margin);
        EXPECT_GT(rdim, sn.max_root);
        EXPECT_EQ(rdim, m);
        EXPECT_GT(margin, 1.0e4);
        EXPECT_NO_THROW(
            (void)ses::benzene_lcao_terms(grid, carbons, ses_shell::kBzZC,
                                          sn.sample_k));
    }
}

// Imaginary-time orbital relaxation is an eigenstate solver procedure, not
// physical real-time dynamics: at the default unit display time scale (x1),
// real-time frames advance by one dt step per frame while GPU relaxation runs
// multi-step solver batches per frame so a 600-step orbital solve completes in
// tens of frames rather than 600+ single-step frames.
TEST(BenzeneDirector, GpuRelaxationPacingIsDecoupledFromUnitRealTimeScale) {
    GpuBenzene gpu;
    if (const char* why = gpu.boot()) {
        GTEST_SKIP() << why;
    }
    ses_shell::BenzeneDirector& d = *gpu.d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    ASSERT_EQ(d.time_scale(), 1);
    d.run_frame();  // upload boot seed
    const double t0 = d.sim_time();
    d.tick();
    d.run_frame();
    EXPECT_NEAR(d.sim_time() - t0, d.sim_dt(), 1e-12);

    // Zero-prerequisite orbital pi 2 (k = 13, 600 steps per Lanczos cycle):
    // without touching set_time_scale, solver-paced relaxation must finish
    // well within 120 frames (16 steps/frame -> ~38 frames; 1 step/frame -> 600).
    ml->prepare(13);
    ASSERT_EQ(ml->pending(), 13);
    int frames = 0;
    while (frames < 120 && ml->pending() >= 0) {
        d.tick();
        d.run_frame();
        ++frames;
    }
    EXPECT_EQ(d.time_scale(), 1);
    EXPECT_EQ(ml->pending(), -1) << "frames=" << frames;
    EXPECT_TRUE(ml->prepared(13));
    EXPECT_TRUE(ml->converged(13));
    EXPECT_EQ(ml->shown(), 13);

    // Real-time evolution after relaxation lands still honours x1 display scale.
    const double t1 = d.sim_time();
    d.tick();
    d.run_frame();
    EXPECT_NEAR(d.sim_time() - t1, d.sim_dt(), 1e-12);
    // Once live_lz is NaN, only the title tick (one frame in ten) dirties the
    // window title.
    (void)d.take_title_dirty();
    int dirty = 0;
    for (int f = 0; f < 10; ++f) {
        d.tick();
        d.run_frame();
        const bool due = d.take_title_dirty();
        EXPECT_FALSE(f == 0 && due);
        dirty += due ? 1 : 0;
    }
    EXPECT_LE(dirty, 1);
}

TEST(BenzeneDirector, FailedChiralActivationMidRelaxCancelsRelaxCleanly) {
    GpuBenzene gpu;
    if (const char* why = gpu.boot()) {
        GTEST_SKIP() << why;
    }
    ses_vk::DeviceContext& ctx = gpu.ctx;
    ses_shell::BenzeneDirector& d = *gpu.d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);

    for (const int rung : {13, 14}) {
        ml->prepare(rung);
        for (int f = 0; f < 200 && ml->pending() >= 0; ++f) {
            d.tick();
            d.run_frame();
        }
        ASSERT_TRUE(ml->prepared(rung));
    }

    ml->prepare(12);  // a relax in flight
    ASSERT_EQ(ml->pending(), 12);
    d.tick();
    d.run_frame();
    ASSERT_EQ(ml->pending(), 12);

    // Submissions of activate_chiral with the pair's coupling cached.
    enum ActivateBegin { kCopy, kScale, kAxpy, kNormAndPeak };
    ctx.fault.begin_fail_after = kNormAndPeak;
    EXPECT_FALSE(ml->prepare_chiral(13, +1));
    ctx.fault.begin_fail_after = -1;
    EXPECT_EQ(ml->pending(), -1);
    EXPECT_EQ(d.title_text().find("relaxing"), std::string::npos);

    // norm_and_peak cannot tell that the scale or the axpy before it did not
    // run: the superposition would be a wrong mixture.
    for (const int nth : {kScale, kAxpy}) {
        ctx.fault.begin_fail_after = nth;
        EXPECT_FALSE(ml->prepare_chiral(13, +1)) << "begin " << nth;
        ctx.fault.begin_fail_after = -1;
        EXPECT_EQ(ml->chiral_sign(), 0) << "begin " << nth;
    }

    // An amplitude read that did not run leaves <Lz> unknown, not 0.
    ASSERT_TRUE(ml->prepare_chiral(13, +1));
    for (int f = 0; f < 10; ++f) {     // one of ten is the title frame
        ctx.fault.begin_fail_after = 1;  // its norm_and_peak, then <a|psi>
        d.tick();
        d.run_frame();
    }
    ctx.fault.begin_fail_after = -1;
    EXPECT_TRUE(std::isnan(ml->live_lz())) << ml->live_lz();
}

// The title writes the combination psi really is: (a + i s b)/sqrt(2) with
// s = chirality * sgn(ell), ell the pair's own coupling (an arbitrary sign).
TEST(BenzeneDirector, TheChiralCombinationCarriesThePhaseNotTheChirality) {
    using ses_shell::chiral_combination;
    EXPECT_EQ(chiral_combination(0.9, +1, "a", "b"), "(a + i b)");
    EXPECT_EQ(chiral_combination(0.9, -1, "a", "b"), "(a - i b)");
    EXPECT_EQ(chiral_combination(-0.9, +1, "a", "b"), "(a - i b)");
    EXPECT_EQ(chiral_combination(-0.9, -1, "a", "b"), "(a + i b)");
}

// Requests that fail or wait, on the paused scene (no tick refreshes anything):
//  1. A chiral request whose relax cannot start is refused and leaves nothing
//     pending.
//  2. A relax that starts replaces psi: the status line is due, and it does
//     not show an energy nobody measured yet (0, or the previous rung's).
//  3. Leaving the GPU path under a random state keeps that state's <Lz>.
TEST(BenzeneDirector, RefusedAndStartedRequestsAreReportedWhilePaused) {
    GpuBenzene gpu;
    if (const char* why = gpu.boot()) {
        GTEST_SKIP() << why;
    }
    ses_vk::DeviceContext& ctx = gpu.ctx;
    ses_shell::BenzeneDirector& d = *gpu.d;
    ses_shell::MoleculeApi* ml = d.molecule();
    ASSERT_NE(ml, nullptr);
    d.run_frame();

    ctx.fault.begin = true;
    EXPECT_FALSE(ml->prepare_chiral(13, +1));
    EXPECT_FALSE(ctx.fault.begin) << "the relax tables must be uploaded";
    ctx.fault.begin = false;
    EXPECT_EQ(ml->pending(), -1);
    EXPECT_EQ(ml->pending_chiral_sign(), 0);
    EXPECT_FALSE(ml->awaits_relax(13));
    EXPECT_FALSE(ml->awaits_relax(14));

    (void)d.take_title_dirty();
    ml->prepare(13);
    ASSERT_EQ(ml->pending(), 13);
    EXPECT_TRUE(d.take_title_dirty());
    EXPECT_EQ(d.title_text().find("E ~ 0.000"), std::string::npos)
        << d.title_text();

    ml->seed_random();
    const double lz = ml->live_lz();
    ASSERT_GT(std::abs(lz), 1e-3);
    ctx.fault.begin = true;
    d.run_frame();  // the seed's upload fails: CPU path
    ctx.fault.begin = false;
    ASSERT_FALSE(d.gpu_ok());
    EXPECT_DOUBLE_EQ(ml->live_lz(), lz);
    EXPECT_DOUBLE_EQ(ml->live_lz(), ml->mean_lz());
}

}  // namespace
