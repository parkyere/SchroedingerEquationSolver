// RED: H2+ MO seeds (symmetry-resolved) + random seed.
// Deflated relax: each irrep seed -> that irrep's LOWEST orbital (symmetry
// separates sectors; deflation clears the same-irrep tower, hence su/pu
// deflate against {sg} only).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <vector>

import ses.scenario.molecular_seed;
import ses.field;
import ses.grid;
import ses.imaginary_time;
import ses.observables;
import ses.potential;
import ses.vec;

namespace {

using ses::Field3D;
using ses::Grid1D;
using ses::Grid3D;
using ses::Vec3d;
using ses_shell::molecular_orbital_seed;
using ses_shell::MolOrbital;
using ses_shell::random_molecular_seed;

// n=32: origin at index 16; mirror of i is 32-i (i=0 has none).
Grid3D grid() {
    const Grid1D ax{-8.0, 8.0, 32};
    return {ax, ax, ax};
}

struct PlaneVsBulk {
    double node;
    double bulk;
};

PlaneVsBulk plane_vs_bulk(const Field3D& f, int axis, int mid) {
    const Grid3D& g = f.grid();
    PlaneVsBulk r{0.0, 0.0};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const int idx = axis == 0 ? i : (axis == 1 ? j : k);
                const double w = std::norm(f(i, j, k));
                if (idx == mid) {
                    r.node += w;
                } else {
                    r.bulk += w;
                }
            }
        }
    }
    return r;
}

TEST(MolecularSeed, SigmaGIsEvenAndNodeless) {
    const Grid3D g = grid();
    const Field3D s = molecular_orbital_seed(g, MolOrbital::SigmaG);
    EXPECT_NEAR(ses::norm_sq(s), 1.0, 1e-9);
    const auto [node, bulk] = plane_vs_bulk(s, 0, 16);
    EXPECT_GT(node, 0.01 * bulk) << "sigma_g has NO node between the nuclei";
}

TEST(MolecularSeed, SigmaUIsOddUnderXReflection) {
    const Grid3D g = grid();
    const Field3D s = molecular_orbital_seed(g, MolOrbital::SigmaU);
    EXPECT_NEAR(ses::norm_sq(s), 1.0, 1e-9);
    double anti = 0.0;
    double mag = 0.0;
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 1; i < 16; ++i) {
                const std::complex<double> a = s(i, j, k);
                const std::complex<double> b = s(32 - i, j, k);
                anti += std::norm(a + b);  // 0 iff b == -a
                mag += std::norm(a);
            }
        }
    }
    EXPECT_LT(anti, 1e-6 * mag) << "sigma_u is x-odd (perpendicular node)";
    const auto [node, bulk] = plane_vs_bulk(s, 0, 16);
    EXPECT_LT(node, 1e-6 * bulk);
}

TEST(MolecularSeed, PiUyIsOddUnderYReflection) {
    const Grid3D g = grid();
    const Field3D s = molecular_orbital_seed(g, MolOrbital::PiUy);
    EXPECT_NEAR(ses::norm_sq(s), 1.0, 1e-9);
    const auto [node, bulk] = plane_vs_bulk(s, 1, 16);
    EXPECT_LT(node, 1e-6 * bulk) << "pi_u has a nodal plane containing the axis";
    // even in x (not sigma_u): the x=0 plane is not a node.
    const auto [xnode, xbulk] = plane_vs_bulk(s, 0, 16);
    EXPECT_GT(xnode, 0.01 * xbulk);
}

TEST(MolecularSeed, RandomIsNormalizedDeterministicAndArbitrary) {
    const Grid3D g = grid();
    const Field3D a = random_molecular_seed(g, 42);
    const Field3D b = random_molecular_seed(g, 42);
    const Field3D c = random_molecular_seed(g, 7);
    EXPECT_NEAR(ses::norm_sq(a), 1.0, 1e-9);
    double diff_ab = 0.0;
    double diff_ac = 0.0;
    for (int i = 0; i < g.size(); ++i) {
        diff_ab += std::norm(a.data()[static_cast<std::size_t>(i)] -
                             b.data()[static_cast<std::size_t>(i)]);
        diff_ac += std::norm(a.data()[static_cast<std::size_t>(i)] -
                             c.data()[static_cast<std::size_t>(i)]);
    }
    EXPECT_LT(diff_ab, 1e-18) << "same seed reproduces the field";
    EXPECT_GT(diff_ac, 0.1) << "different seeds give different shapes";
    // parity overlap |<psi|P psi>|/<psi|psi>: 1 if eigenstate, <1 when broken.
    std::complex<double> ov{};
    double self = 0.0;
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const int pi = (32 - i) % 32;
                const int pj = (32 - j) % 32;
                const int pk = (32 - k) % 32;
                ov += std::conj(a(i, j, k)) * a(pi, pj, pk);
                self += std::norm(a(i, j, k));
            }
        }
    }
    EXPECT_LT(std::abs(ov) / self, 0.9)
        << "a random shape is not an inversion eigenstate";
}

// The field is the cell-by-cell sum of five Gaussians, whatever the evaluation
// order: same draws, exp of the full r^2 per cell.
TEST(MolecularSeed, RandomMatchesTheDirectBlobSum) {
    const Grid3D g = grid();
    const std::uint64_t seed = 11;
    const Field3D f = random_molecular_seed(g, seed);

    std::mt19937_64 rng{seed};
    std::uniform_real_distribution<double> pos(-1.0, 1.0);
    std::uniform_real_distribution<double> phase(0.0, 2.0 * std::numbers::pi);
    std::uniform_real_distribution<double> amp(0.5, 1.0);
    struct Blob {
        Vec3d c;
        std::complex<double> w;
    };
    std::vector<Blob> blobs(5);
    for (Blob& b : blobs) {
        b.c.x = 0.30 * 8.0 * pos(rng);
        b.c.y = 0.30 * 8.0 * pos(rng);
        b.c.z = 0.30 * 8.0 * pos(rng);
        const double ph = phase(rng);
        b.w = amp(rng) * std::complex<double>{std::cos(ph), std::sin(ph)};
    }
    Field3D want{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const Vec3d r{g.x.coord(i), g.y.coord(j), g.z.coord(k)};
                for (const Blob& b : blobs) {
                    want(i, j, k) +=
                        b.w * std::exp(-ses::dot(r - b.c, r - b.c) / 25.0);
                }
            }
        }
    }
    ses::normalize(want);
    double worst = 0.0;
    for (std::size_t n = 0; n < want.data().size(); ++n) {
        worst = std::max(worst, std::abs(want.data()[n] - f.data()[n]));
    }
    EXPECT_LT(worst, 1e-14);
}

TEST(MolecularSeed, SeedsRelaxToTheOrderedH2plusOrbitals) {
    // 32^3 license grid, R = 2 (nuclei at +-1, on grid points).
    const Grid3D g = grid();
    const std::vector<Vec3d> nuc = {{-1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
    const std::vector<double> v =
        ses::regularized_coulomb_potential(g, 1.0, nuc);
    const ses::ImaginaryTimePropagator3D relaxer{g, v, 0.05};

    Field3D sg = molecular_orbital_seed(g, MolOrbital::SigmaG);
    relaxer.relax(sg, 800);
    const double e_sg = ses::mean_energy(sg, v);

    Field3D su = molecular_orbital_seed(g, MolOrbital::SigmaU);
    relaxer.relax_deflated(su, {&sg}, 800);
    const double e_su = ses::mean_energy(su, v);

    Field3D pu = molecular_orbital_seed(g, MolOrbital::PiUy);
    relaxer.relax_deflated(pu, {&sg}, 800);
    const double e_pu = ses::mean_energy(pu, v);

    // MO energy ordering at R = 2: 1sigma_g < 1sigma_u* < 1pi_u.
    EXPECT_LT(e_sg, e_su) << "bonding below antibonding";
    EXPECT_LT(e_su, e_pu) << "pi_u sits above the antibonding sigma_u";
    // pi_u KEEPS its axis-containing node through the relax (symmetry).
    const auto [node, bulk] = plane_vs_bulk(pu, 1, 16);
    EXPECT_LT(node, 0.05 * bulk) << "pi_u relaxes with its nodal plane intact";
}

// Weight of `f` in the mirror-parity sector (sx, sy, sz), signs +-1.
double sector_weight(const Field3D& f, int sx, int sy, int sz) {
    const Grid3D& g = f.grid();
    double w = 0.0;
    for (int k = 0; k < g.z.n; ++k) {
        const int mk = (g.z.n - k) % g.z.n;
        for (int j = 0; j < g.y.n; ++j) {
            const int mj = (g.y.n - j) % g.y.n;
            for (int i = 0; i < g.x.n; ++i) {
                const int mi = (g.x.n - i) % g.x.n;
                std::complex<double> acc{};
                for (int a = 0; a < 8; ++a) {
                    const bool fx = (a & 1) != 0;
                    const bool fy = (a & 2) != 0;
                    const bool fz = (a & 4) != 0;
                    const double sign = (fx ? sx : 1) * (fy ? sy : 1) *
                                        (fz ? sz : 1);
                    acc += sign * f(fx ? mi : i, fy ? mj : j, fz ? mk : k);
                }
                w += std::norm(acc / 8.0);
            }
        }
    }
    return w * g.cell_volume();
}

TEST(LadderSeed, IsRealAndNormalized) {
    const Grid3D g = grid();
    const Field3D f = ses_shell::ladder_seed(g, 6, 2.63);
    EXPECT_NEAR(ses::norm_sq(f), 1.0, 1e-12);
    for (const std::complex<double>& z : f.data()) {
        ASSERT_EQ(z.imag(), 0.0);
    }
}

TEST(LadderSeed, PopulatesEveryMirrorParitySector) {
    // z-odd (pi) states and every in-plane symmetry class must be
    // reachable by imaginary time, for every state index of the ladder.
    const Grid3D g = grid();
    for (int k = 0; k < 16; ++k) {
        const Field3D f = ses_shell::ladder_seed(g, k, 2.63);
        double total = 0.0;
        for (int sx : {1, -1}) {
            for (int sy : {1, -1}) {
                for (int sz : {1, -1}) {
                    const double w = sector_weight(f, sx, sy, sz);
                    EXPECT_GT(w, 5e-4) << "k=" << k << " sector " << sx << sy
                                       << sz;
                    total += w;
                }
            }
        }
        EXPECT_NEAR(total, 1.0, 1e-9);
    }
}

TEST(LadderSeed, ConsecutiveStatesGetDifferentSeeds) {
    const Grid3D g = grid();
    for (int k = 0; k < 12; ++k) {
        const Field3D a = ses_shell::ladder_seed(g, k, 2.63);
        const Field3D b = ses_shell::ladder_seed(g, k + 1, 2.63);
        EXPECT_LT(std::abs(ses::inner_product(a, b)), 0.9) << "k=" << k;
    }
}


// z-odd (pi) chain seed: the z-odd part of ladder_seed, normalized.
TEST(PiSeed, IsRealZOddAndNormalized) {
    const Grid3D g = grid();
    for (int j = 0; j < 6; ++j) {
        const Field3D f = ses_shell::pi_seed(g, j, 2.63);
        EXPECT_NEAR(ses::norm_sq(f), 1.0, 1e-12) << j;
        EXPECT_NEAR(ses::mirror_parity(f, 2), -1.0, 1e-12) << j;
        for (const std::complex<double>& z : f.data()) {
            ASSERT_EQ(z.imag(), 0.0);
        }
    }
}

TEST(PiSeed, PopulatesEveryZOddSectorAndNoZEvenOne) {
    const Grid3D g = grid();
    for (int j = 0; j < 8; ++j) {
        const Field3D f = ses_shell::pi_seed(g, j, 2.63);
        double total = 0.0;
        for (int sx : {1, -1}) {
            for (int sy : {1, -1}) {
                EXPECT_GT(sector_weight(f, sx, sy, -1), 5e-4)
                    << "j=" << j << " sector " << sx << sy << "-";
                EXPECT_LT(sector_weight(f, sx, sy, 1), 1e-24)
                    << "j=" << j << " sector " << sx << sy << "+";
                total += sector_weight(f, sx, sy, -1);
            }
        }
        EXPECT_NEAR(total, 1.0, 1e-9);
    }
}

// A quarter turn apart: overlap <= 0.64 (an eighth of a turn: >= 0.82).
TEST(PiSeed, ConsecutiveRungsGetDifferentSeeds) {
    const Grid3D g = grid();
    for (int j = 0; j < 6; ++j) {
        const Field3D a = ses_shell::pi_seed(g, j, 2.63);
        const Field3D b = ses_shell::pi_seed(g, j + 1, 2.63);
        EXPECT_LT(std::abs(ses::inner_product(a, b)), 0.75) << "j=" << j;
    }
}

}  // namespace
