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
import ses.vec;
import ses.wavepacket;

namespace {

using ses::BenzeneBand;
using ses::BenzeneOrbitalSpec;
using ses::Field3D;
using ses::Grid1D;
using ses::Grid3D;
using ses::MirrorSector;
using ses::Vec3d;

constexpr double kRingR = ses::kBenzeneRingR;
constexpr double kCH = ses::kBenzeneCH;
constexpr double kZC = ses::kBenzeneZC;
constexpr double kZH = ses::kBenzeneZH;

Grid3D make_grid(double half_box, int n) {
    const Grid1D ax{-half_box, half_box, n};
    return {ax, ax, ax};
}

std::vector<Vec3d> snapped_hexagon(const Grid3D& g, double radius) {
    std::vector<Vec3d> out = ses::hexagon_ring(radius);
    for (Vec3d& p : out) {
        p = ses::snap_to_grid(g, p);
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

// Index 0 of an even axis has no mirror image: the mirrored synthesis and a plain
// AO sum agree on the other cells only.
double max_diff_off_the_edge(const Field3D& a, const Field3D& b) {
    double worst = 0.0;
    ses::for_each_cell(a.grid(), [&](int i, int j, int k) {
        if (i > 0 && j > 0 && k > 0) {
            worst = std::max(worst, std::abs(a(i, j, k) - b(i, j, k)));
        }
    });
    return worst;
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

// synthesize_benzene_lcao copies one octant by the sector signs; the plain AO
// sum has only the parity its SALC signs give it.
TEST(BenzeneLcao, PlainAoSumCarriesTheMirroredOrbital) {
    const Grid3D g = make_grid(6.4, 32);
    const std::vector<Vec3d> carbons = ses::hexagon_ring(kRingR);
    for (int k = 0; k < ses::kBenzeneOrbitals; ++k) {
        const Field3D mirrored = ses::synthesize_benzene_lcao(g, carbons, kZC, k);
        const Field3D plain = ses::synthesize_lcao_raw(
            g, ses::benzene_lcao_terms(g, carbons, kZC, k));
        EXPECT_LT(max_diff_off_the_edge(mirrored, plain), 1e-10) << "k=" << k;
    }
}

// The SALCs mirror through the origin, whatever the box: an off-centre axis
// must carry the seed of the centred one on the cells they share.
TEST(BenzeneLcao, OffCentreBoxCarriesTheCentredSeed) {
    const Grid1D yz{-6.0, 6.0, 48};
    const Grid3D centred{Grid1D{-7.0, 7.0, 56}, yz, yz};
    const Grid3D shifted{Grid1D{-6.0, 7.0, 52}, yz, yz};  // same h, lattice
    const std::vector<Vec3d> carbons = snapped_hexagon(centred, kRingR);
    for (const int k : {0, 7, 13}) {  // core, sigma x-odd, pi x-odd
        const Field3D a = ses::synthesize_benzene_lcao(centred, carbons, kZC, k);
        const Field3D b = ses::synthesize_benzene_lcao(shifted, carbons, kZC, k);
        std::complex<double> ip{};
        ses::for_each_cell(shifted, [&](int i, int j, int l) {
            ip += std::conj(a(i + 4, j, l)) * b(i, j, l);
        });
        EXPECT_GT(std::norm(ip * shifted.cell_volume()), 0.999) << "k=" << k;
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

// A guess that knows no chemistry: one real Gaussian inside the ring, off
// every mirror plane, so that each parity sector is populated.
Field3D blind_seed(const Grid3D& g, int k) {
    const double theta = (2.0 * k + 1.0) * std::numbers::pi / 8.0;
    const double rho = kRingR * (0.60 + 0.13 * (k % 3));
    const double z0 = (k % 2 == 0 ? 0.25 : -0.25) * kRingR;
    return ses::gaussian_wavepacket(
        g, Vec3d{rho * std::cos(theta), rho * std::sin(theta), z0},
        Vec3d{0.50 * kRingR, 0.50 * kRingR, 0.34 * kRingR}, Vec3d{});
}

Field3D blind_pi_seed(const Grid3D& g, int k) {
    Field3D f = blind_seed(g, k);
    ses::project_mirror_parity(f, 2, -1);
    ses::normalize(f);
    return f;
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
            relaxer.relax_deflated(psi, lower, block_steps);
            ses::project_mirror_sector(psi, sec);
            ses::normalize(psi);
        }
        return psi;
    };

    // 1. Excited pi orbital pi 3 (k = 14, e1g_y, sector (+,-,-)): ZERO lower
    //    states in its mirror sector. Converged reference vs 1st-order LCAO vs
    //    a blind z-odd Gaussian.
    const MirrorSector pi3_sec = ses::benzene_orbital_spec(14).sector;
    const Field3D pi3_lcao = ses::synthesize_benzene_lcao(g, carbons, kZC, 14);
    const Field3D pi3_exact =
        relax_in_sector(pi3_lcao, pi3_sec, {}, /*blocks=*/12, /*steps=*/25);
    const Field3D pi3_blind = blind_pi_seed(g, 4);

    // Before a single relaxation step, LCAO already captures the orbital shape.
    EXPECT_GT(overlap_sq(pi3_lcao, pi3_exact), 0.85);
    EXPECT_LT(overlap_sq(pi3_blind, pi3_exact), 0.35);

    // After just 40 steps (tau = 0.8), LCAO relaxation is already >99.5% pure
    // eigenstate, whereas the blind seed without sector locking lags behind.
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
    const Field3D sig4_blind = blind_seed(g, 9);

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
    const std::vector<Vec3d> carbons = ses::hexagon_ring(kRingR);
    const Field3D r0 = ses::synthesize_lcao_raw(
        g, ses::benzene_lcao_terms(g, carbons, kZC, 0));
    const Field3D r6 = ses::synthesize_lcao_raw(
        g, ses::benzene_lcao_terms(g, carbons, kZC, 6));
    EXPECT_NEAR(ses::norm_sq(r0), 1.0, 1e-12);
    EXPECT_NEAR(ses::norm_sq(r6), 1.0, 1e-12);
    EXPECT_LT(std::abs(ses::inner_product(r0, r6)), 1e-12);
    // The projecting path (no octant copy on an odd grid) returns the Ritz root.
    const Field3D projected = ses::synthesize_benzene_lcao(g, carbons, kZC, 6);
    EXPECT_LT(max_diff_off_the_edge(projected, r6), 1e-10);
}

// On a single-slice z = 0 grid, every 2pz basis function vanishes identically
// on the pi nodal plane so S == 0 (rdim == 0). Release builds must fail loudly
// with std::invalid_argument rather than returning a silent all-zero orbital.
TEST(BenzeneLcao, RankDeficientPlanarPiGridThrowsInvalidArgument) {
    const Grid3D g_planar{Grid1D{-4.0, 4.0, 8}, Grid1D{-4.0, 4.0, 8},
                          Grid1D{0.0, 1.0, 1}};
    const std::vector<Vec3d> carbons = ses::hexagon_ring(kRingR);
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

// inner_product sums on the pool and may throw: noexcept on its caller would
// turn that into std::terminate.
TEST(BenzeneLcao, RealProjectionDoesNotPromiseNoexcept) {
    Field3D f{make_grid(4.0, 8)};
    EXPECT_FALSE(noexcept(ses::lcao_detail::subtract_real_projection(f, f)));
}

}  // namespace
