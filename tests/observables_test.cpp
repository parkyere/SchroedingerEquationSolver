// probability_in_range(psi, a, b) = sum_{a <= x_i < b} |psi_i|^2 h, half-open
// [a, b). Deliberately NOT scale-invariant: tunneling T is read against the
// initial unit norm, so absorbed flux must shrink -- never inflate -- the total.
// energy_variance(psi, V) = <H^2> - <H>^2, scale-invariant.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <vector>

import ses.field;
import ses.grid;
import ses.observables;
import ses.potential;
import ses.wavepacket;
import ses.ladder;

namespace {

TEST(ProbabilityInRange, DefinitionOnHandmadeField) {
    // h = 1, coords 0..7.
    const ses::Grid1D g{0.0, 8.0, 8};
    ses::Field1D f{g};
    f[2] = std::complex<double>{1.0, 0.0};
    f[5] = std::complex<double>{0.0, 2.0};
    EXPECT_DOUBLE_EQ(ses::probability_in_range(f, 2.0, 3.0), 1.0);
    EXPECT_DOUBLE_EQ(ses::probability_in_range(f, 5.0, 6.0), 4.0);
    EXPECT_DOUBLE_EQ(ses::probability_in_range(f, 3.0, 5.0), 0.0);
    EXPECT_DOUBLE_EQ(ses::probability_in_range(f, 0.0, 8.0), 5.0);
    EXPECT_DOUBLE_EQ(ses::probability_in_range(f, 2.0, 2.0), 0.0);
    EXPECT_DOUBLE_EQ(ses::probability_in_range(f, 0.0, 2.0), 0.0);
}

TEST(ProbabilityInRange, TotalOverTheBoxIsNormSq) {
    const ses::Grid1D g{-16.0, 16.0, 128};
    ses::Field1D f = ses::gaussian_wavepacket(g, 1.0, 2.0, 0.7);
    EXPECT_NEAR(ses::probability_in_range(f, -16.0, 16.0), 1.0, 1e-12);
    for (int i = 0; i < f.size(); ++i) {
        f[i] *= 2.0;
    }
    EXPECT_NEAR(ses::probability_in_range(f, -16.0, 16.0), ses::norm_sq(f), 1e-12);
    EXPECT_NEAR(ses::probability_in_range(f, -16.0, 16.0), 4.0, 1e-12);
}

TEST(ProbabilityInRange, AdjacentHalfOpenIntervalsTileExactly) {
    const ses::Grid1D g{-16.0, 16.0, 128};
    const ses::Field1D f = ses::gaussian_wavepacket(g, -3.0, 1.5, 0.0);
    const double left = ses::probability_in_range(f, -16.0, -2.0);
    const double mid = ses::probability_in_range(f, -2.0, 5.0);
    const double right = ses::probability_in_range(f, 5.0, 16.0);
    EXPECT_DOUBLE_EQ(left + mid + right,
                     ses::probability_in_range(f, -16.0, 16.0));
}

TEST(EnergyVariance, VanishesOnEigenstatesAndIsExactOnTwoLevelMixes) {
    const double omega = 0.25;
    const ses::Grid1D g{-20.0, 20.0, 256};
    const std::vector<double> v = ses::harmonic_potential(g, omega);
    const double sigma = 1.0 / std::sqrt(2.0 * omega);
    ses::Field1D psi0 = ses::gaussian_wavepacket(g, 0.0, sigma, 0.0);
    EXPECT_NEAR(ses::energy_variance(psi0, v), 0.0, 1e-10);

    ses::Field1D psi1{g};
    for (int i = 0; i < g.n; ++i) {
        psi1[i] = std::sqrt(2.0 * omega) * g.coord(i) * psi0[i];
    }
    ses::normalize(psi1);
    EXPECT_NEAR(ses::energy_variance(psi1, v), 0.0, 1e-10);
    EXPECT_NEAR(ses::mean_energy(psi1, v), 1.5 * omega, 1e-10);

    // equal two-level mix: Var = (E1 - E0)^2 / 4
    ses::Field1D mix{g};
    for (int i = 0; i < g.n; ++i) {
        mix[i] = psi0[i] + psi1[i];
    }
    ses::normalize(mix);
    EXPECT_NEAR(ses::mean_energy(mix, v), omega, 1e-10);
    EXPECT_NEAR(ses::energy_variance(mix, v), omega * omega / 4.0, 1e-10);
}

TEST(EnergyVariance, IsScaleInvariant) {
    const ses::Grid1D g{-16.0, 16.0, 128};
    const std::vector<double> v = ses::harmonic_potential(g, 0.5);
    ses::Field1D f = ses::gaussian_wavepacket(g, 1.0, 1.3, 0.4);
    const double var1 = ses::energy_variance(f, v);
    for (int i = 0; i < f.size(); ++i) {
        f[i] *= 3.0;
    }
    EXPECT_NEAR(ses::energy_variance(f, v), var1, 1e-9 * (1.0 + var1));
    EXPECT_GT(var1, 0.0);  // a displaced squeezed packet is no eigenstate
}

TEST(ProbabilityInRange, SymmetricPacketSplitsEvenlyAboutItsCenter) {
    // Centered on grid point x=0: mirror coords are bitwise negatives, so halves
    // agree to round-off. Unpaired wall point x=-16 has envelope ~exp(-32), negligible.
    const ses::Grid1D g{-16.0, 16.0, 128};  // h = 0.25
    const ses::Field1D f = ses::gaussian_wavepacket(g, 0.0, 2.0, 1.3);
    const double left = ses::probability_in_range(f, -16.0, 0.0);
    const double right = ses::probability_in_range(f, 0.25, 16.0);
    EXPECT_NEAR(left, right, 1e-14);
}

// LOCK: exact high-E eigenstate must stay at round-off. Naive <H^2> - <H>^2 has
// an E^2-scaled cancellation floor (~5e-6, passes 1e-8 only by MSVC luck); the
// residual form ||(H - <H>) psi||^2 has no floor -- pinned for every compiler.
TEST(EnergyVariance, HighEnergyEigenstateStaysAtRoundOff) {
    const ses::Grid1D g{-100.0, 100.0, 65536};  // the harmonic1d scene grid
    const double w = 4.0;
    const std::vector<double> v = ses::harmonic_potential(g, w);
    const ses::Field1D psi = ses::ho_eigenstate(g, w, 2500);  // E = 10002 Ha
    EXPECT_LT(ses::energy_variance(psi, v), 1e-8);
}

TEST(MirrorParity, EvenAndOddFieldsReadPlusAndMinusOne) {
    // Three different axis lengths: each mirror uses its own.
    const ses::Grid3D g{ses::Grid1D{-8.0, 8.0, 16}, ses::Grid1D{-8.0, 8.0, 24},
                        ses::Grid1D{-8.0, 8.0, 32}};
    // sigma 1: nothing reaches the box edge, whose cells are their own mirror.
    ses::Field3D even = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.0, 1.0, 1.0}, ses::Vec3d{});
    ses::Field3D odd{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                odd(i, j, k) = g.z.coord(k) * even(i, j, k);
            }
        }
    }
    for (int axis = 0; axis < 3; ++axis) {
        EXPECT_NEAR(ses::mirror_parity(even, axis), 1.0, 1e-12);
    }
    EXPECT_NEAR(ses::mirror_parity(odd, 2), -1.0, 1e-12);
    EXPECT_NEAR(ses::mirror_parity(odd, 0), 1.0, 1e-12);  // only z is odd
    EXPECT_NEAR(ses::mirror_parity(odd, 1), 1.0, 1e-12);
}

// The same three axis lengths.
ses::Grid3D uneven_grid() {
    return ses::Grid3D{ses::Grid1D{-8.0, 8.0, 16}, ses::Grid1D{-8.0, 8.0, 24},
                       ses::Grid1D{-8.0, 8.0, 32}};
}

// (coordinate along `axis`) * even, normalized: odd along that axis only.
ses::Field3D odd_along(const ses::Field3D& even, int axis) {
    const ses::Grid3D& g = even.grid();
    ses::Field3D odd{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                const double u[3] = {g.x.coord(i), g.y.coord(j), g.z.coord(k)};
                odd(i, j, k) = u[axis] * even(i, j, k);
            }
        }
    }
    ses::normalize(odd);
    return odd;
}

TEST(MirrorParity, OddAlongXOrYReadsMinusOneOnThatMirrorOnly) {
    const ses::Field3D even = ses::gaussian_wavepacket(
        uneven_grid(), ses::Vec3d{}, ses::Vec3d{1.0, 1.0, 1.0}, ses::Vec3d{});
    for (int odd_axis = 0; odd_axis < 2; ++odd_axis) {
        SCOPED_TRACE(odd_axis);
        const ses::Field3D odd = odd_along(even, odd_axis);
        for (int axis = 0; axis < 3; ++axis) {
            // 1e-11: the edge cell of the 16-cell axis holds 3e-13 of it.
            EXPECT_NEAR(ses::mirror_parity(odd, axis),
                        axis == odd_axis ? -1.0 : 1.0, 1e-11)
                << "axis " << axis;
        }
    }
}

TEST(MirrorParity, AnOffCentrePacketIsNeitherAndTheNormCancels) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    ses::Field3D f = ses::gaussian_wavepacket(
        g, ses::Vec3d{0.0, 0.0, 1.0}, ses::Vec3d{1.0, 1.0, 1.0}, ses::Vec3d{});
    const double p = ses::mirror_parity(f, 2);
    // Overlap of two unit Gaussians 2 z0 apart: exp(-z0^2 / (2 sigma^2)).
    EXPECT_NEAR(p, std::exp(-0.5), 1e-9);
    for (std::complex<double>& z : f.data()) {
        z = 3.0 * z;
    }
    EXPECT_NEAR(ses::mirror_parity(f, 2), p, 1e-12);
    for (std::complex<double>& z : f.data()) {
        z *= std::complex<double>{0.0, 1.0};  // nor a global phase
    }
    EXPECT_NEAR(ses::mirror_parity(f, 2), p, 1e-12);
    EXPECT_EQ(ses::mirror_parity(ses::Field3D{g}, 2), 0.0);  // empty field
}

TEST(ProbabilityNear, CountsTheWeightInsideAnyBallOnce) {
    // h = 1, coords -4..3. Weights 1, 4, 9 at three cells.
    const ses::Grid1D ax{-4.0, 4.0, 8};
    const ses::Grid3D g{ax, ax, ax};
    ses::Field3D f{g};
    f(4, 4, 4) = std::complex<double>{1.0, 0.0};   // (0, 0, 0)
    f(6, 4, 4) = std::complex<double>{0.0, 2.0};   // (2, 0, 0)
    f(4, 1, 4) = std::complex<double>{3.0, 0.0};   // (0, -3, 0)
    const std::vector<ses::Vec3d> one{ses::Vec3d{0.0, 0.0, 0.0}};
    EXPECT_DOUBLE_EQ(ses::probability_near(f, one, 0.5), 1.0 / 14.0);
    EXPECT_DOUBLE_EQ(ses::probability_near(f, one, 2.5), 5.0 / 14.0);
    EXPECT_DOUBLE_EQ(ses::probability_near(f, one, 2.0), 1.0 / 14.0);  // open ball
    // Overlapping balls must not count a cell twice.
    const std::vector<ses::Vec3d> two{ses::Vec3d{0.0, 0.0, 0.0},
                                      ses::Vec3d{1.0, 0.0, 0.0}};
    EXPECT_DOUBLE_EQ(ses::probability_near(f, two, 1.5), 5.0 / 14.0);
    const std::vector<ses::Vec3d> far{ses::Vec3d{0.0, -3.0, 0.0}};
    EXPECT_DOUBLE_EQ(ses::probability_near(f, far, 0.5), 9.0 / 14.0);
    EXPECT_EQ(ses::probability_near(f, {}, 1.0), 0.0);             // no centres
    EXPECT_EQ(ses::probability_near(ses::Field3D{g}, one, 1.0), 0.0);  // empty
}

TEST(ProbabilityNear, TheBallIsRoundAlongAllThreeAxes) {
    // Unit weights at (2, 0, 0), (0, 2, 0), (0, 0, 2); h = 1.
    const ses::Grid1D ax{-4.0, 4.0, 8};
    const ses::Grid3D g{ax, ax, ax};
    ses::Field3D f{g};
    f(6, 4, 4) = std::complex<double>{1.0, 0.0};
    f(4, 6, 4) = std::complex<double>{1.0, 0.0};
    f(4, 4, 6) = std::complex<double>{1.0, 0.0};
    const std::vector<ses::Vec3d> origin{ses::Vec3d{0.0, 0.0, 0.0}};
    EXPECT_EQ(ses::probability_near(f, origin, 1.5), 0.0);
    EXPECT_DOUBLE_EQ(ses::probability_near(f, origin, 2.5), 1.0);
    for (const ses::Vec3d c : {ses::Vec3d{2.0, 0.0, 0.0}, ses::Vec3d{0.0, 2.0, 0.0},
                               ses::Vec3d{0.0, 0.0, 2.0}}) {
        const std::vector<ses::Vec3d> at{c};
        EXPECT_DOUBLE_EQ(ses::probability_near(f, at, 0.5), 1.0 / 3.0);
    }
}

// even(r) = Gaussian at the centre; odd parts are coordinate * even.
ses::Field3D mirror_mix(const ses::Grid3D& g, double c_even, double c_zodd,
                        double c_xyodd) {
    const ses::Field3D even = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{1.0, 1.0, 1.0}, ses::Vec3d{});
    ses::Field3D zodd{g};
    ses::Field3D xyodd{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                zodd(i, j, k) = g.z.coord(k) * even(i, j, k);
                xyodd(i, j, k) = g.x.coord(i) * g.y.coord(j) * even(i, j, k);
            }
        }
    }
    ses::normalize(zodd);
    ses::normalize(xyodd);
    ses::Field3D f{g};
    for (std::size_t n = 0; n < f.data().size(); ++n) {
        f.data()[n] = c_even * even.data()[n] + c_zodd * zodd.data()[n] +
                      c_xyodd * xyodd.data()[n];
    }
    return f;
}

TEST(MirrorSector, FindsTheSectorHoldingMostOfTheNorm) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    const ses::MirrorSector a =
        ses::dominant_mirror_sector(mirror_mix(g, 0.8, 0.6, 0.0));
    EXPECT_EQ(a.sx, 1);
    EXPECT_EQ(a.sy, 1);
    EXPECT_EQ(a.sz, 1);
    EXPECT_NEAR(a.weight, 0.64, 1e-9);
    const ses::MirrorSector b =
        ses::dominant_mirror_sector(mirror_mix(g, 0.5, 0.3, 0.812403840463596));
    EXPECT_EQ(b.sx, -1);
    EXPECT_EQ(b.sy, -1);
    EXPECT_EQ(b.sz, 1);
    EXPECT_NEAR(b.weight, 0.66, 1e-9);
    // A tie goes to the first sector: an empty field reads +++, weight 0.
    const ses::MirrorSector none = ses::dominant_mirror_sector(ses::Field3D{g});
    EXPECT_EQ(none.sx, 1);
    EXPECT_EQ(none.sy, 1);
    EXPECT_EQ(none.sz, 1);
    EXPECT_EQ(none.weight, 0.0);
}

TEST(MirrorSector, ProjectionKeepsExactlyThatSector) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    ses::Field3D f = mirror_mix(g, 0.8, 0.6, 0.0);
    const ses::MirrorSector s = ses::dominant_mirror_sector(f);
    ses::project_mirror_sector(f, s);
    EXPECT_NEAR(ses::norm_sq(f), 0.64, 1e-9);  // not renormalized
    for (int axis = 0; axis < 3; ++axis) {
        EXPECT_NEAR(ses::mirror_parity(f, axis), 1.0, 1e-12);
    }
    // Idempotent: a pure field is its own projection.
    const ses::Field3D once = f;
    ses::project_mirror_sector(f, s);
    for (std::size_t n = 0; n < f.data().size(); n += 97) {
        EXPECT_NEAR(std::abs(f.data()[n] - once.data()[n]), 0.0, 1e-15);
    }
    // The odd sector of the same mixture.
    ses::Field3D h = mirror_mix(g, 0.8, 0.6, 0.0);
    ses::project_mirror_sector(h, ses::MirrorSector{1, 1, -1, 0.0});
    EXPECT_NEAR(ses::norm_sq(h), 0.36, 1e-9);
    EXPECT_NEAR(ses::mirror_parity(h, 2), -1.0, 1e-12);
}

TEST(MirrorSector, EachAxisIsMirroredOverItsOwnLength) {
    // A field odd along one axis only: that sector holds all of it, and a
    // projection keeps it whole or leaves nothing.
    const ses::Field3D even = ses::gaussian_wavepacket(
        uneven_grid(), ses::Vec3d{}, ses::Vec3d{1.0, 1.0, 1.0}, ses::Vec3d{});
    for (int odd_axis = 0; odd_axis < 3; ++odd_axis) {
        SCOPED_TRACE(odd_axis);
        const ses::Field3D odd = odd_along(even, odd_axis);
        const std::size_t own = std::size_t{1} << odd_axis;
        const std::size_t other = std::size_t{1} << ((odd_axis + 1) % 3);
        const std::array<ses::MirrorSector, 8> s = ses::mirror_sectors(odd);
        for (std::size_t q = 0; q < s.size(); ++q) {
            // 1e-11: the edge cell of the 16-cell axis holds 3e-13 of it.
            EXPECT_NEAR(s[q].weight, q == own ? 1.0 : 0.0, 1e-11) << q;
        }
        ses::Field3D kept = odd;
        ses::project_mirror_sector(kept, s[own]);
        EXPECT_NEAR(ses::norm_sq(kept), 1.0, 1e-11);
        ses::Field3D gone = odd;
        ses::project_mirror_sector(gone, s[other]);
        EXPECT_NEAR(ses::norm_sq(gone), 0.0, 1e-11);
    }
}

TEST(MirrorSector, TheEightSharesAddUpToTheNorm) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    const std::array<ses::MirrorSector, 8> s =
        ses::mirror_sectors(mirror_mix(g, 0.5, 0.3, 0.812403840463596));
    double sum = 0.0;
    for (const ses::MirrorSector& q : s) {
        sum += q.weight;
    }
    EXPECT_NEAR(sum, 1.0, 1e-12);
    EXPECT_NEAR(s[0].weight, 0.25, 1e-9);  // +++
    EXPECT_NEAR(s[4].weight, 0.09, 1e-9);  // z odd
    EXPECT_NEAR(s[3].weight, 0.66, 1e-9);  // x and y odd
    EXPECT_EQ(s[3].sx, -1);
    EXPECT_EQ(s[3].sy, -1);
    EXPECT_EQ(s[3].sz, 1);
}

TEST(MirrorSector, AGlobalPhaseChangesNoShare) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    ses::Field3D f = mirror_mix(g, 0.5, 0.3, 0.812403840463596);
    for (std::complex<double>& z : f.data()) {
        z *= std::complex<double>{0.0, 1.0};
    }
    const std::array<ses::MirrorSector, 8> s = ses::mirror_sectors(f);
    EXPECT_NEAR(s[0].weight, 0.25, 1e-9);
    EXPECT_NEAR(s[4].weight, 0.09, 1e-9);
    EXPECT_NEAR(s[3].weight, 0.66, 1e-9);
}

TEST(MirrorSector, TheLowestSectorIsTheOneWithTheLowerEnergyNotTheHeavierOne) {
    // Harmonic well (omega 1), mirror_mix parts: <H> = 1.875 (even), 3.125
    // (z odd), 4.375 (x and y odd). 36% even under 64% z odd.
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    const ses::Field3D f = mirror_mix(g, 0.6, 0.8, 0.0);
    EXPECT_EQ(ses::dominant_mirror_sector(f).sz, -1);
    const ses::MirrorSector low = ses::lowest_mirror_sector(f, v, 0.05);
    EXPECT_EQ(low.sx, 1);
    EXPECT_EQ(low.sy, 1);
    EXPECT_EQ(low.sz, 1);
    EXPECT_NEAR(low.weight, 0.36, 1e-9);
}

TEST(MirrorSector, TheLowestSectorIsNeitherTheFirstNorTheLighterOne) {
    // 64% z odd (sector 4) over 36% x and y odd (sector 3): the lower one
    // is the heavier and the later in sector order.
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    const ses::Field3D f = mirror_mix(g, 0.0, 0.8, 0.6);
    const ses::MirrorSector low = ses::lowest_mirror_sector(f, v, 0.05);
    EXPECT_EQ(low.sx, 1);
    EXPECT_EQ(low.sy, 1);
    EXPECT_EQ(low.sz, -1);
    EXPECT_NEAR(low.weight, 0.64, 1e-9);
}

TEST(MirrorSector, AShareBelowTheFloorIsNotACandidate) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    const std::vector<double> v = ses::harmonic_potential(g, 1.0, ses::Vec3d{});
    // 1% even under the z-odd part: a trace, not a level.
    const ses::Field3D trace =
        mirror_mix(g, 0.1, std::sqrt(1.0 - 0.01), 0.0);
    const ses::MirrorSector a = ses::lowest_mirror_sector(trace, v, 0.05);
    EXPECT_EQ(a.sz, -1);
    EXPECT_NEAR(a.weight, 0.99, 1e-9);
    // The same field with the floor under the trace: now it counts.
    EXPECT_EQ(ses::lowest_mirror_sector(trace, v, 0.005).sz, 1);
    // A pure field has one candidate whatever the floor.
    const ses::Field3D pure = mirror_mix(g, 0.0, 1.0, 0.0);
    EXPECT_EQ(ses::lowest_mirror_sector(pure, v, 0.05).sz, -1);
}


// Even (sign +1) or odd (-1) part along one axis: (f + sign f(mirror r)) / 2.
// sigma 0.6 on +-8: the self-image edge cells hold < 1e-18.
TEST(MirrorParityPart, KeepsTheEvenOrOddPartAlongOneAxis) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    const ses::Field3D even = ses::gaussian_wavepacket(
        g, ses::Vec3d{}, ses::Vec3d{0.6, 0.6, 0.6}, ses::Vec3d{});
    ses::Field3D zodd{g};
    ses::Field3D f{g};
    for (int k = 0; k < g.z.n; ++k) {
        for (int j = 0; j < g.y.n; ++j) {
            for (int i = 0; i < g.x.n; ++i) {
                zodd(i, j, k) = g.z.coord(k) * even(i, j, k);
                f(i, j, k) = 0.6 * even(i, j, k) + 0.8 * zodd(i, j, k);
            }
        }
    }
    ses::Field3D odd_z = f;
    ses::project_mirror_parity(odd_z, 2, -1);
    ses::Field3D even_z = f;
    ses::project_mirror_parity(even_z, 2, 1);
    for (std::size_t n = 0; n < f.data().size(); ++n) {
        ASSERT_NEAR(std::abs(odd_z.data()[n] - 0.8 * zodd.data()[n]), 0.0, 1e-15)
            << n;
        ASSERT_NEAR(std::abs(even_z.data()[n] - 0.6 * even.data()[n]), 0.0, 1e-15)
            << n;
    }
    // Both parts are even along x: the odd part along x is nothing.
    ses::Field3D odd_x = f;
    ses::project_mirror_parity(odd_x, 0, -1);
    EXPECT_NEAR(ses::norm_sq(odd_x), 0.0, 1e-28);
    ses::Field3D even_x = f;
    ses::project_mirror_parity(even_x, 0, 1);
    EXPECT_NEAR(ses::norm_sq(even_x), ses::norm_sq(f), 1e-14);
}

TEST(MirrorParityPart, TheTwoPartsAreOrthogonalFixedPointsThatAddUp) {
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    const ses::Field3D f = ses::gaussian_wavepacket(
        g, ses::Vec3d{0.7, -1.1, 1.3}, ses::Vec3d{1.2, 1.0, 0.9},
        ses::Vec3d{0.4, 0.0, -0.3});
    ses::Field3D odd = f;
    ses::project_mirror_parity(odd, 2, -1);
    ses::Field3D even = f;
    ses::project_mirror_parity(even, 2, 1);
    for (std::size_t n = 0; n < f.data().size(); ++n) {
        ASSERT_NEAR(std::abs(odd.data()[n] + even.data()[n] - f.data()[n]), 0.0,
                    1e-15)
            << n;
    }
    EXPECT_NEAR(std::abs(ses::inner_product(odd, even)), 0.0, 1e-14);
    EXPECT_NEAR(ses::norm_sq(odd) + ses::norm_sq(even), ses::norm_sq(f), 1e-12);
    EXPECT_GT(ses::norm_sq(odd), 0.05);  // the packet is off the plane
    EXPECT_NEAR(ses::mirror_parity(odd, 2), -1.0, 1e-12);
    EXPECT_NEAR(ses::mirror_parity(even, 2), 1.0, 1e-12);
    ses::Field3D again = odd;
    ses::project_mirror_parity(again, 2, -1);
    for (std::size_t n = 0; n < f.data().size(); ++n) {
        ASSERT_EQ(again.data()[n], odd.data()[n]) << n;
    }
}

TEST(MirrorParityPart, TheBoxEdgeCellIsItsOwnImage) {
    // n = 32 along z: cell 0 (z = -8) maps to itself, cell 5 to cell 27.
    const ses::Grid1D ax{-8.0, 8.0, 32};
    const ses::Grid3D g{ax, ax, ax};
    ses::Field3D f{g};
    f(3, 4, 0) = {2.0, 0.0};
    f(3, 4, 5) = {0.0, 1.0};
    ses::Field3D odd = f;
    ses::project_mirror_parity(odd, 2, -1);
    EXPECT_EQ(odd(3, 4, 0), std::complex<double>{});
    EXPECT_EQ(odd(3, 4, 5), (std::complex<double>{0.0, 0.5}));
    EXPECT_EQ(odd(3, 4, 27), (std::complex<double>{0.0, -0.5}));
    ses::Field3D even = f;
    ses::project_mirror_parity(even, 2, 1);
    EXPECT_EQ(even(3, 4, 0), (std::complex<double>{2.0, 0.0}));
    EXPECT_EQ(even(3, 4, 27), (std::complex<double>{0.0, 0.5}));
}

}  // namespace
