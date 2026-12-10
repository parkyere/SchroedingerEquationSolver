// Contracts for 1st-order LCAO molecular orbitals of stripped benzene
// (C6H6^41+, single electron over bare C^6+ and H^+ nuclei): symmetry-adapted
// orthonormal basis synthesis, exact D2h mirror-sector purity, band structure,
// and direct sector-scoped relaxation speedup over generic Gaussian seeds.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

import ses.lcao;
import ses.field;
import ses.grid;
import ses.imaginary_time;
import ses.observables;
import ses.potential;
import ses.scenario.molecular_seed;
import ses.vec;

namespace {

using ses::BenzeneBand;
using ses::BenzeneOrbitalSpec;
using ses::Field3D;
using ses::Grid1D;
using ses::Grid3D;
using ses::MirrorSector;
using ses::Vec3d;

constexpr double kRingR = 2.63;
constexpr double kCH = 2.06;
constexpr double kZC = 6.0;
constexpr double kZH = 1.0;

Grid3D make_grid(double half_box, int n) {
    const Grid1D ax{-half_box, half_box, n};
    return {ax, ax, ax};
}

std::vector<Vec3d> snapped_hexagon(const Grid3D& g, double radius) {
    std::vector<Vec3d> out;
    out.reserve(6);
    for (int j = 0; j < 6; ++j) {
        const double th = (std::numbers::pi / 3.0) * j;
        out.push_back(ses::snap_to_grid(
            g, {radius * std::cos(th), radius * std::sin(th), 0.0}));
    }
    return out;
}

std::vector<double> stripped_benzene_potential(
    const Grid3D& g, const std::vector<Vec3d>& carbons,
    const std::vector<Vec3d>& hydrogens) {
    std::vector<double> v =
        ses::regularized_coulomb_potential(g, kZC, carbons);
    const std::vector<double> vh =
        ses::regularized_coulomb_potential(g, kZH, hydrogens);
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] += vh[i];
    }
    return v;
}

double overlap_sq(const Field3D& a, const Field3D& b) {
    const std::complex<double> ip = ses::inner_product(a, b);
    return std::norm(ip);
}

TEST(BenzeneLcao, CatalogCoversCoreSigmaAndPiBandsWithExactD2hSectors) {
    ASSERT_EQ(ses::kBenzeneOrbitals, 18);

    for (int k = 0; k < 6; ++k) {
        const BenzeneOrbitalSpec s = ses::benzene_orbital_spec(k);
        EXPECT_EQ(s.index, k);
        EXPECT_EQ(s.band, BenzeneBand::Core1s);
        EXPECT_EQ(s.sector.sz, 1) << "k=" << k;
    }
    for (int k = 6; k < 12; ++k) {
        const BenzeneOrbitalSpec s = ses::benzene_orbital_spec(k);
        EXPECT_EQ(s.index, k);
        EXPECT_EQ(s.band, BenzeneBand::SigmaCC);
        EXPECT_EQ(s.sector.sz, 1) << "k=" << k;
    }
    for (int k = 12; k < 18; ++k) {
        const BenzeneOrbitalSpec s = ses::benzene_orbital_spec(k);
        EXPECT_EQ(s.index, k);
        EXPECT_EQ(s.band, BenzeneBand::Pi2pz);
        EXPECT_EQ(s.sector.sz, -1) << "k=" << k;
    }

    // Pin the D2h mirror sectors against the measured benzene spectrum:
    // sigma valence: a1g(+++), e1u(-++, +-+), e2g(--+, +++), b2u(+-+)
    EXPECT_EQ(ses::benzene_orbital_spec(6).sector.sx, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(6).sector.sy, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(7).sector.sx, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(7).sector.sy, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(8).sector.sx, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(8).sector.sy, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(9).sector.sx, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(9).sector.sy, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(10).sector.sx, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(10).sector.sy, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(11).sector.sx, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(11).sector.sy, -1);

    // pi band: a2u(++-), e1g(-+-, +--), e2u(---, ++-), b2g(-+-)
    EXPECT_EQ(ses::benzene_orbital_spec(12).sector.sx, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(12).sector.sy, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(13).sector.sx, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(13).sector.sy, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(14).sector.sx, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(14).sector.sy, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(15).sector.sx, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(15).sector.sy, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(16).sector.sx, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(16).sector.sy, 1);
    EXPECT_EQ(ses::benzene_orbital_spec(17).sector.sx, -1);
    EXPECT_EQ(ses::benzene_orbital_spec(17).sector.sy, 1);
}

TEST(BenzeneLcao, SynthesizedBasisIsRealOrthonormalAndPureInEachMirrorSector) {
    const Grid3D g = make_grid(6.4, 64);  // h = 0.20 bohr resolves Z=6 n=1,2
    const std::vector<Vec3d> carbons = snapped_hexagon(g, kRingR);

    std::vector<Field3D> basis;
    basis.reserve(ses::kBenzeneOrbitals);
    for (int k = 0; k < ses::kBenzeneOrbitals; ++k) {
        basis.push_back(ses::synthesize_benzene_lcao(g, carbons, kZC, k));
    }

    for (int k = 0; k < ses::kBenzeneOrbitals; ++k) {
        const BenzeneOrbitalSpec spec = ses::benzene_orbital_spec(k);
        const Field3D& psi = basis[static_cast<std::size_t>(k)];
        EXPECT_NEAR(ses::norm_sq(psi), 1.0, 1e-12) << "k=" << k;
        for (const std::complex<double>& z : psi.data()) {
            ASSERT_EQ(z.imag(), 0.0) << "k=" << k;
        }
        EXPECT_NEAR(ses::mirror_parity(psi, 0),
                    static_cast<double>(spec.sector.sx), 1e-12)
            << "k=" << k;
        EXPECT_NEAR(ses::mirror_parity(psi, 1),
                    static_cast<double>(spec.sector.sy), 1e-12)
            << "k=" << k;
        EXPECT_NEAR(ses::mirror_parity(psi, 2),
                    static_cast<double>(spec.sector.sz), 1e-12)
            << "k=" << k;

        for (int j = k + 1; j < ses::kBenzeneOrbitals; ++j) {
            const Field3D& other = basis[static_cast<std::size_t>(j)];
            EXPECT_LT(std::abs(ses::inner_product(psi, other)), 1e-12)
                << "pair (" << k << ", " << j << ")";
        }
    }
}

TEST(BenzeneLcao, SpatialLocalizationAndVariationalEnergiesSeparateTheBands) {
    const Grid3D g = make_grid(6.4, 64);
    const std::vector<Vec3d> carbons = snapped_hexagon(g, kRingR);
    const std::vector<Vec3d> hydrogens = snapped_hexagon(g, kRingR + kCH);
    const std::vector<double> v =
        stripped_benzene_potential(g, carbons, hydrogens);

    std::array<double, ses::kBenzeneOrbitals> energies{};
    for (int k = 0; k < ses::kBenzeneOrbitals; ++k) {
        const Field3D psi = ses::synthesize_benzene_lcao(g, carbons, kZC, k);
        const double near_c = ses::probability_near(psi, carbons, 0.55);
        energies[static_cast<std::size_t>(k)] = ses::mean_energy(psi, v);

        if (k < 6) {
            EXPECT_GT(near_c, 0.85) << "core 1s sits on C nuclei, k=" << k;
        } else {
            EXPECT_LT(near_c, 0.40) << "valence orbital spreads over ring, k="
                                    << k;
        }
        if (k >= 12) {
            // Molecular plane z = 0 (index nz / 2 = 32) is an exact pi node.
            const int mid_z = g.z.n / 2;
            for (int j = 0; j < g.y.n; ++j) {
                for (int i = 0; i < g.x.n; ++i) {
                    ASSERT_LT(std::abs(psi(i, j, mid_z)), 1e-14) << "k=" << k;
                }
            }
        }
    }

    const double max_core =
        *std::max_element(energies.begin(), energies.begin() + 6);
    const double min_valence =
        *std::min_element(energies.begin() + 6, energies.end());
    EXPECT_LT(max_core, min_valence - 5.0)
        << "1s core LCAO band lies far below valence LCAO orbitals";
    EXPECT_LT(energies[6], energies[12])
        << "sigma a1g bonding ring lies below pi a2u";
    // Hueckel nodal ordering across the pi LCAO band: a2u < e1g < e2u < b2g.
    EXPECT_LT(energies[12], energies[13]);
    EXPECT_LT(energies[13], energies[15]);
    EXPECT_LT(energies[15], energies[17]);
}

TEST(BenzeneLcao, DirectSectorScopedRelaxationFromLcaoBeatsBlindLadderSeeds) {
    const Grid3D g = make_grid(6.4, 64);
    const std::vector<Vec3d> carbons = snapped_hexagon(g, kRingR);
    const std::vector<Vec3d> hydrogens = snapped_hexagon(g, kRingR + kCH);
    const std::vector<double> v =
        stripped_benzene_potential(g, carbons, hydrogens);
    const ses::ImaginaryTimePropagator3D relaxer{g, v, 0.02};

    auto relax_in_sector = [&](Field3D psi, MirrorSector sec,
                               const std::vector<const Field3D*>& lower,
                               int blocks, int block_steps) {
        for (int b = 0; b < blocks; ++b) {
            if (lower.empty()) {
                relaxer.relax(psi, block_steps);
            } else {
                relaxer.relax_deflated(psi, lower, block_steps);
            }
            ses::project_mirror_sector(psi, sec);
            ses::normalize(psi);
        }
        return psi;
    };

    // 1. Excited pi orbital pi 3 (k = 14, e1g_y, sector (+,-,-)): ZERO lower
    //    states in its mirror sector. Converged reference vs 1st-order LCAO vs
    //    the legacy off-mirror pi_seed.
    const MirrorSector pi3_sec = ses::benzene_orbital_spec(14).sector;
    const Field3D pi3_lcao = ses::synthesize_benzene_lcao(g, carbons, kZC, 14);
    const Field3D pi3_exact =
        relax_in_sector(pi3_lcao, pi3_sec, {}, /*blocks=*/12, /*steps=*/25);
    const Field3D pi3_blind = ses_shell::pi_seed(g, 2, kRingR);

    // Before a single relaxation step, LCAO already captures the orbital shape.
    EXPECT_GT(overlap_sq(pi3_lcao, pi3_exact), 0.85);
    EXPECT_LT(overlap_sq(pi3_blind, pi3_exact), 0.35);

    // After just 40 steps (tau = 0.8), LCAO relaxation is already >99.5% pure
    // eigenstate, whereas the blind pi_seed without sector locking lags behind.
    Field3D pi3_lcao_fast =
        relax_in_sector(pi3_lcao, pi3_sec, {}, /*blocks=*/2, /*steps=*/20);
    Field3D pi3_blind_fast = pi3_blind;
    relaxer.relax(pi3_blind_fast, 40);
    EXPECT_GT(overlap_sq(pi3_lcao_fast, pi3_exact), 0.995);
    EXPECT_LT(overlap_sq(pi3_blind_fast, pi3_exact), 0.50);

    // 2. Excited sigma ring orbital valence 4 (k = 9, e2g_xy, sector (-,-,+)):
    //    10th rung of the sigma list, yet needs ONLY ONE prerequisite -- the
    //    single (-,-,+) carbon 1s core (k = 3) -- instead of climbing 0..9.
    const MirrorSector sig4_sec = ses::benzene_orbital_spec(9).sector;
    const Field3D core3 = relax_in_sector(
        ses::synthesize_benzene_lcao(g, carbons, kZC, 3),
        ses::benzene_orbital_spec(3).sector, {}, /*blocks=*/6, /*steps=*/20);

    const Field3D sig4_lcao = ses::synthesize_benzene_lcao(g, carbons, kZC, 9);
    const Field3D sig4_exact = relax_in_sector(
        sig4_lcao, sig4_sec, {&core3}, /*blocks=*/12, /*steps=*/25);
    const Field3D sig4_blind = ses_shell::ladder_seed(g, 9, kRingR);

    EXPECT_GT(overlap_sq(sig4_lcao, sig4_exact), 0.75);
    EXPECT_LT(overlap_sq(sig4_blind, sig4_exact), 0.20);

    const Field3D sig4_fast = relax_in_sector(
        sig4_lcao, sig4_sec, {&core3}, /*blocks=*/3, /*steps=*/20);
    EXPECT_GT(overlap_sq(sig4_fast, sig4_exact), 0.99);
    EXPECT_NEAR(ses::mean_energy(sig4_fast, v), ses::mean_energy(sig4_exact, v),
                5e-3);
}

// Odd-sized origin-symmetric grids have only ONE self-mirror index (i = 0);
// i = n / 2 pairs with n - (n / 2). The Ritz overlap matrix S assembled over
// the mirror octant must match the full-grid inner product so raw Ritz roots
// are already unit-norm and mutually orthogonal without post-hoc Gram-Schmidt.
TEST(BenzeneLcao, OddOriginSymmetricGridAssemblesExactRitzOverlapMatrix) {
    const Grid3D g = make_grid(6.6, 33);
    std::vector<Vec3d> carbons;
    carbons.reserve(6);
    for (int j = 0; j < 6; ++j) {
        const double th = (std::numbers::pi / 3.0) * j;
        carbons.push_back({kRingR * std::cos(th), kRingR * std::sin(th), 0.0});
    }
    const Field3D r0 = ses::synthesize_lcao_raw(
        g, ses::benzene_lcao_terms(g, carbons, kZC, 0));
    const Field3D r6 = ses::synthesize_lcao_raw(
        g, ses::benzene_lcao_terms(g, carbons, kZC, 6));
    EXPECT_NEAR(ses::norm_sq(r0), 1.0, 1e-12);
    EXPECT_NEAR(ses::norm_sq(r6), 1.0, 1e-12);
    EXPECT_LT(std::abs(ses::inner_product(r0, r6)), 1e-12);
}

// On a single-slice z = 0 grid, every 2pz basis function vanishes identically
// on the pi nodal plane so S == 0 (rdim == 0). Release builds must fail loudly
// with std::invalid_argument rather than returning a silent all-zero orbital.
TEST(BenzeneLcao, RankDeficientPlanarPiGridThrowsInvalidArgument) {
    const Grid3D g_planar{Grid1D{-4.0, 4.0, 8}, Grid1D{-4.0, 4.0, 8},
                          Grid1D{0.0, 1.0, 1}};
    std::vector<Vec3d> carbons;
    carbons.reserve(6);
    for (int j = 0; j < 6; ++j) {
        const double th = (std::numbers::pi / 3.0) * j;
        carbons.push_back({kRingR * std::cos(th), kRingR * std::sin(th), 0.0});
    }
    EXPECT_THROW(ses::benzene_lcao_terms(g_planar, carbons, kZC, 12),
                 std::invalid_argument);
}

TEST(BenzeneLcao, ShortCarbonSpanThrowsAndCustomBasisProfilesDoNotCollideWithCache) {
    const Grid3D g = make_grid(6.4, 32);
    const std::vector<Vec3d> short_c = {{kRingR, 0.0, 0.0}, {-kRingR, 0.0, 0.0}};
    EXPECT_THROW(ses::benzene_lcao_terms(g, short_c, kZC, 0),
                 std::invalid_argument);

    const std::vector<Vec3d> carbons = snapped_hexagon(g, kRingR);
    const auto p_std = ses::lcao_detail::make_carbon_profiles(kZC, g.x.spacing());
    auto p_alt = p_std;
    for (double& u : p_alt.by_shell[static_cast<std::size_t>(ses::AtomicShell::P2)].u) {
        u *= 0.25;
    }
    const ses::MirrorSector pi_sec{1, 1, -1};
    const auto terms_std = ses::lcao_detail::solve_sector_roots_terms(
        g, carbons, kZC, p_std, pi_sec, 0);
    const auto terms_alt = ses::lcao_detail::solve_sector_roots_terms(
        g, carbons, kZC, p_alt, pi_sec, 0);
    ASSERT_FALSE(terms_std.empty());
    ASSERT_FALSE(terms_alt.empty());
    ASSERT_EQ(terms_std[0].size(), terms_alt[0].size());
    EXPECT_GT(std::abs(terms_alt[0][0].weight - terms_std[0][0].weight),
              0.5 * std::abs(terms_std[0][0].weight));
}

}  // namespace
