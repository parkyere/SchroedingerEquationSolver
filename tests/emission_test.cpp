// Semiclassical emission (Ehrenfest + Larmor).
// Ehrenfest: dipole accel a = <grad V> = -<r_ddot>, fed to larmor_power.
// Larmor P = (2/3) alpha^3 |a|^2 with alpha^3 = 1/c^3 (a.u.).
// Coherent superposition emission, =0 for an eigenstate (static density);
// eigenstate spontaneous decay is QED, handled by the Einstein-A jumps.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
import ses.observables;
import ses.grid;
import ses.vec;
import ses.decay;
import ses.field;
import ses.wavepacket;
import ses.potential;
import ses.emission;

#define SES_TEST_UTIL_HARMONIC
#include "test_util.h"

namespace {

using ses::Grid3D;
using ses::Vec3d;
using ses_test::cube;

TEST(MeanPotentialGradient, HarmonicGivesOmegaSquaredMeanPosition) {
    const Grid3D g = cube(-12.0, 12.0, 64);
    const double w = 1.3;
    const std::vector<double> v = ses::harmonic_potential(g, w, Vec3d{});
    const ses::Field3D psi = ses::gaussian_wavepacket(
        g, Vec3d{2.0, 1.0, -0.5}, Vec3d{1.4, 1.4, 1.4}, Vec3d{});
    const Vec3d grad = ses::mean_potential_gradient(psi, v, g);
    const Vec3d r = ses::mean_position(psi);
    EXPECT_NEAR(grad.x, w * w * r.x, 1e-3);
    EXPECT_NEAR(grad.y, w * w * r.y, 1e-3);
    EXPECT_NEAR(grad.z, w * w * r.z, 1e-3);
}

TEST(MeanPotentialGradient, FreeParticleIsZero) {
    const Grid3D g = cube(-10.0, 10.0, 32);
    const std::vector<double> v(static_cast<std::size_t>(g.size()), 0.0);
    const ses::Field3D psi = ses::gaussian_wavepacket(
        g, Vec3d{1.0, 0.0, 0.0}, Vec3d{1.5, 1.5, 1.5}, Vec3d{0.0, 0.4, 0.0});
    const Vec3d grad = ses::mean_potential_gradient(psi, v, g);
    EXPECT_NEAR(grad.x, 0.0, 1e-12);
    EXPECT_NEAR(grad.y, 0.0, 1e-12);
    EXPECT_NEAR(grad.z, 0.0, 1e-12);
}

TEST(MeanPotentialGradient, SymmetricCloudInCentralPotentialIsZero) {
    const Grid3D g = cube(-12.0, 12.0, 48);
    const std::vector<double> v = ses::regularized_coulomb_potential(g, 1.0, Vec3d{});
    const ses::Field3D psi =
        ses::gaussian_wavepacket(g, Vec3d{}, Vec3d{2.0, 2.0, 2.0}, Vec3d{});
    const Vec3d grad = ses::mean_potential_gradient(psi, v, g);
    EXPECT_NEAR(grad.x, 0.0, 1e-4);
    EXPECT_NEAR(grad.y, 0.0, 1e-4);
    EXPECT_NEAR(grad.z, 0.0, 1e-4);
}

TEST(LarmorPower, ExactFactorAndQuadraticScaling) {
    const double a3 = std::pow(ses::kFineStructureConstant, 3.0);
    EXPECT_DOUBLE_EQ(ses::larmor_power(Vec3d{2.0, 0.0, 0.0}),
                     (2.0 / 3.0) * a3 * 4.0);
    // isotropic: only |a|^2 matters.
    EXPECT_DOUBLE_EQ(ses::larmor_power(Vec3d{1.0, 2.0, 2.0}),
                     (2.0 / 3.0) * a3 * 9.0);
    EXPECT_DOUBLE_EQ(ses::larmor_power(Vec3d{2.0, 0.0, 0.0}),
                     4.0 * ses::larmor_power(Vec3d{1.0, 0.0, 0.0}));
}

// QED photon record: detecting the E1 photon as a plane wave (n, lambda)
// projects the atom onto c_m ~ conj(e_lambda(n)).D_m -- the J-conserving
// coupling (the record's lambda n is the photon's spin, half of <dL>).

using ses::DipoleMatrixElement;
const double kS2 = 1.0 / std::sqrt(2.0);

// sigma+ / pi / sigma- dipole vectors (z quantization axis).
DipoleMatrixElement dip_sigma_plus() {
    return DipoleMatrixElement{{kS2, 0.0}, {0.0, kS2}, {0.0, 0.0}};
}
DipoleMatrixElement dip_pi() {
    return DipoleMatrixElement{{0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};
}
DipoleMatrixElement dip_sigma_minus() {
    return DipoleMatrixElement{{kS2, 0.0}, {0.0, -kS2}, {0.0, 0.0}};
}

std::complex<double> cdot(const DipoleMatrixElement& a,
                          const DipoleMatrixElement& b) {
    return std::conj(a.x) * b.x + std::conj(a.y) * b.y + std::conj(a.z) * b.z;
}

TEST(HelicityVector, ConventionAlongZAndTransversality) {
    const DipoleMatrixElement ep = ses::helicity_vector(Vec3d{0.0, 0.0, 1.0}, +1);
    // e_+(z) = (x + iy)/sqrt2.
    EXPECT_NEAR(ep.x.real(), kS2, 1e-12);
    EXPECT_NEAR(ep.x.imag(), 0.0, 1e-12);
    EXPECT_NEAR(ep.y.real(), 0.0, 1e-12);
    EXPECT_NEAR(ep.y.imag(), kS2, 1e-12);
    EXPECT_NEAR(std::abs(ep.z), 0.0, 1e-12);
    const Vec3d dirs[] = {Vec3d{1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0},
                          Vec3d{-kS2, kS2, 0.0}, Vec3d{0.0, 0.0, -1.0}};
    for (const Vec3d& n : dirs) {
        const DipoleMatrixElement p = ses::helicity_vector(n, +1);
        const DipoleMatrixElement m = ses::helicity_vector(n, -1);
        EXPECT_NEAR(std::abs(cdot(p, p)), 1.0, 1e-12);  // unit
        EXPECT_NEAR(std::abs(cdot(m, m)), 1.0, 1e-12);
        EXPECT_NEAR(std::abs(n.x * p.x + n.y * p.y + n.z * p.z), 0.0,
                    1e-12);  // transverse
        EXPECT_NEAR(std::abs(n.x * m.x + n.y * m.y + n.z * m.z), 0.0, 1e-12);
        EXPECT_NEAR(std::abs(cdot(p, m)), 0.0, 1e-12);  // conj-orthogonal
    }
}

TEST(ConditionedAmplitudes, AxialDetectionEnforcesDeltaM) {
    const std::vector<DipoleMatrixElement> dip{dip_sigma_plus(), dip_pi(),
                                               dip_sigma_minus()};
    // Along +z with lambda=+1 only the sigma+ component survives (Delta m = -1).
    const auto cp = ses::conditioned_amplitudes(dip, Vec3d{0.0, 0.0, 1.0}, +1);
    ASSERT_EQ(cp.size(), 3u);
    EXPECT_NEAR(std::abs(cp[0]), 1.0, 1e-12);
    EXPECT_NEAR(std::abs(cp[1]), 0.0, 1e-12);
    EXPECT_NEAR(std::abs(cp[2]), 0.0, 1e-12);
    // lambda=-1 picks the sigma- partner instead.
    const auto cm = ses::conditioned_amplitudes(dip, Vec3d{0.0, 0.0, 1.0}, -1);
    ASSERT_EQ(cm.size(), 3u);
    EXPECT_NEAR(std::abs(cm[0]), 0.0, 1e-12);
    EXPECT_NEAR(std::abs(cm[2]), 1.0, 1e-12);
}

TEST(ConditionedAmplitudes, ObliqueDetectionIsTheExactSuperposition) {
    // n = x, lambda=+1: e_+ = (-z + iy)/sqrt2 -> |c| = (1/2, 1/sqrt2, 1/2).
    const std::vector<DipoleMatrixElement> dip{dip_sigma_plus(), dip_pi(),
                                               dip_sigma_minus()};
    const auto c = ses::conditioned_amplitudes(dip, Vec3d{1.0, 0.0, 0.0}, +1);
    ASSERT_EQ(c.size(), 3u);
    EXPECT_NEAR(std::abs(c[0]), 0.5, 1e-12);
    EXPECT_NEAR(std::abs(c[1]), kS2, 1e-12);
    EXPECT_NEAR(std::abs(c[2]), 0.5, 1e-12);
    double n2 = 0.0;
    for (const auto& z : c) {
        n2 += std::norm(z);
    }
    EXPECT_NEAR(n2, 1.0, 1e-12);
}

TEST(ConditionedAmplitudes, HelicityFixesThePhaseForAngularMomentum) {
    // 3d_z2 -> 2p (tesseral D: -x, -y, +2z up to scale). Same n = +z, either
    // helicity: c_y = -i lam c_x, so <L_z> = 2 Im(c_x* c_y) = -lam -- the
    // atom loses exactly the +lam hbar the photon carries.
    const std::vector<DipoleMatrixElement> dip{
        DipoleMatrixElement{{-1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}},
        DipoleMatrixElement{{0.0, 0.0}, {-1.0, 0.0}, {0.0, 0.0}},
        DipoleMatrixElement{{0.0, 0.0}, {0.0, 0.0}, {2.0, 0.0}}};
    for (const int lam : {+1, -1}) {
        const auto c =
            ses::conditioned_amplitudes(dip, Vec3d{0.0, 0.0, 1.0}, lam);
        ASSERT_EQ(c.size(), 3u);
        EXPECT_NEAR(std::abs(c[2]), 0.0, 1e-12);          // pi silent on-axis
        EXPECT_NEAR(std::abs(c[0]), std::abs(c[1]), 1e-12);
        const double lz = 2.0 * std::imag(std::conj(c[0]) * c[1]);
        EXPECT_NEAR(lz, -lam, 1e-12);
    }
}

// Collective jump (equal-gap ladders): per-destination D_to = sum_ch m_ch
// c_from -- rung coherences survive (per-channel jumps cannot interfere).

TEST(CollectiveJump, SingleOccupiedStateGivesItsChannelDipoles) {
    const std::vector<ses::DipoleChannel> ch{{2, 0, 0.0, 0.0, 0.7},
                                             {2, 1, 0.4, 0.0, 0.0}};
    const std::vector<std::complex<double>> c{
        {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};
    const ses::CollectiveDipoles cd = ses::collective_jump_dipoles(ch, c);
    ASSERT_EQ(cd.to_states.size(), 2u);
    ASSERT_EQ(cd.dipoles.size(), 2u);
    EXPECT_EQ(cd.to_states[0], 0);
    EXPECT_EQ(cd.to_states[1], 1);
    EXPECT_NEAR(cd.dipoles[0].z.real(), 0.7, 1e-15);
    EXPECT_NEAR(std::abs(cd.dipoles[0].x) + std::abs(cd.dipoles[0].y), 0.0,
                1e-15);
    EXPECT_NEAR(cd.dipoles[1].x.real(), 0.4, 1e-15);
}

TEST(CollectiveJump, SharedDestinationInterferesCoherently) {
    // Two rungs feeding ONE destination on the same axis: the COMPLEX
    // amplitudes sum.
    const std::vector<ses::DipoleChannel> ch{{1, 0, 0.0, 0.0, 1.0},
                                             {2, 0, 0.0, 0.0, 1.0}};
    const std::vector<std::complex<double>> c{
        {0.0, 0.0}, {0.6, 0.0}, {0.0, 0.8}};
    const ses::CollectiveDipoles cd = ses::collective_jump_dipoles(ch, c);
    ASSERT_EQ(cd.to_states.size(), 1u);
    EXPECT_NEAR(cd.dipoles[0].z.real(), 0.6, 1e-15);
    EXPECT_NEAR(cd.dipoles[0].z.imag(), 0.8, 1e-15);
}

TEST(CollectiveJump, EmptyAmplitudesCarryZeroWeight) {
    const std::vector<ses::DipoleChannel> ch{{1, 0, 0.0, 0.0, 1.0}};
    const std::vector<std::complex<double>> c{{0.0, 0.0}, {0.0, 0.0}};
    const ses::CollectiveDipoles cd = ses::collective_jump_dipoles(ch, c);
    double w = 0.0;
    for (const auto& d : cd.dipoles) {
        w += std::norm(d.x) + std::norm(d.y) + std::norm(d.z);
    }
    EXPECT_NEAR(w, 0.0, 1e-30);
}

TEST(CollectiveJump, HOLadderRateIsNumberWeighted) {
    // z-ladder a_z elements <n-1|z|n> = sqrt(n/(2w)): total dipole weight
    // sum_to |D_to|^2 = <N>/(2w) (damped-HO number-weighted rate), whatever
    // the superposition.
    const double w0 = 0.25;
    const std::vector<ses::DipoleChannel> ch{
        {1, 0, 0.0, 0.0, std::sqrt(1.0 / (2.0 * w0))},
        {2, 1, 0.0, 0.0, std::sqrt(2.0 / (2.0 * w0))}};
    const std::vector<std::complex<double>> c{
        {0.5, 0.0}, {0.5, 0.5}, {-0.5, 0.0}};
    const ses::CollectiveDipoles cd = ses::collective_jump_dipoles(ch, c);
    double wsum = 0.0;
    for (const auto& d : cd.dipoles) {
        wsum += std::norm(d.x) + std::norm(d.y) + std::norm(d.z);
    }
    const double n_mean = 1.0 * std::norm(c[1]) + 2.0 * std::norm(c[2]);
    EXPECT_NEAR(wsum, n_mean / (2.0 * w0), 1e-12);
}

// Frequency grouping: equal gaps collapse (HO limit); distinct gaps split;
// tolerance merges grid-split degenerate shells.

TEST(GroupByGap, EqualGapsCollapseToOneGroup) {
    const std::vector<ses::GroupedChannel> items{
        {{1, 0, 0.0, 0.0, 1.0}, 0.25, 2.0},
        {{2, 1, 0.0, 0.0, 1.4}, 0.25, 2.0},
        {{3, 2, 1.0, 0.0, 0.0}, 0.25, 2.0}};
    const auto g = ses::group_by_gap(items, 1e-3);
    ASSERT_EQ(g.size(), 1u);
    EXPECT_EQ(g[0].channels.size(), 3u);
    EXPECT_DOUBLE_EQ(g[0].gap_e, 0.25);
    EXPECT_DOUBLE_EQ(g[0].k_rate, 2.0);
}

TEST(GroupByGap, DistinctGapsSplitAscending) {
    const std::vector<ses::GroupedChannel> items{
        {{2, 0, 0.0, 0.0, 1.0}, 0.375, 1.0},
        {{2, 1, 0.0, 0.0, 1.0}, 0.069, 3.0},
        {{3, 0, 1.0, 0.0, 0.0}, 0.376, 1.0}};
    const auto g = ses::group_by_gap(items, 0.02);
    ASSERT_EQ(g.size(), 2u);
    EXPECT_DOUBLE_EQ(g[0].gap_e, 0.069);  // ascending order
    EXPECT_EQ(g[0].channels.size(), 1u);
    EXPECT_EQ(g[1].channels.size(), 2u);  // 0.375 + 0.376 merged
}

TEST(GroupByGap, ToleranceControlsDegenerateShellMerging) {
    const std::vector<ses::GroupedChannel> items{
        {{2, 0, 0.0, 0.0, 1.0}, 0.370, 1.0},
        {{3, 1, 0.0, 0.0, 1.0}, 0.375, 1.0}};
    EXPECT_EQ(ses::group_by_gap(items, 0.02).size(), 1u);
    EXPECT_EQ(ses::group_by_gap(items, 1e-3).size(), 2u);
}

// Scripted draws; .at() turns an implementation over-draw into a clear
// failure instead of out-of-bounds UB.
auto make_script(std::vector<double> us) {
    return [us = std::move(us), k = std::size_t{0}]() mutable {
        return us.at(k++);
    };
}

// The draws of one arrival at t1 under total rate R, in stream order. The
// candidate n = +y (cos theta = 0, phi = pi/2) is transverse to the x and z
// dipoles below: f == bound, so the first try is accepted. Linear light:
// w_+ = w_- = f/2.
constexpr double kEquatorDraw = 0.5;
constexpr double kPhiDraw = 0.25;
constexpr double kAcceptDraw = 0.5;
constexpr double kPlusDraw = 0.3;
constexpr double kMinusDraw = 0.7;

std::vector<double> arrival(double rate, double t1, double u_group,
                            double u_helicity = kPlusDraw) {
    return {std::exp(-rate * t1), u_group,     kEquatorDraw,
            kPhiDraw,             kAcceptDraw, u_helicity};
}

void expect_scripted_photon(const ses::PhotonRecord& rec, int helicity) {
    EXPECT_NEAR(rec.n.x, 0.0, 1e-12);
    EXPECT_NEAR(rec.n.y, 1.0, 1e-12);
    EXPECT_NEAR(rec.n.z, 0.0, 1e-12);
    EXPECT_EQ(rec.helicity, helicity);
}

TEST(CollectiveDecayInterval, NoJumpLeavesAmplitudesUntouched) {
    const std::vector<ses::FreqGroup> groups{
        {{{1, 0, 0.0, 0.0, 1.0}}, 0.25, 1.0}};
    std::vector<std::complex<double>> c{{0.0, 0.0}, {1.0, 0.0}};
    // R = 1; u = e^{-5} -> t1 = 5 > dt = 1: survive.
    auto u01 = make_script({std::exp(-5.0)});
    const ses::IntervalResult r =
        ses::collective_decay_interval(groups, c, 1.0, u01);
    EXPECT_TRUE(r.jumps.empty());
    ASSERT_EQ(r.c.size(), 2u);
    EXPECT_NEAR(std::abs(r.c[1]), 1.0, 1e-12);
}

TEST(CollectiveDecayInterval, SingleGroupArrivalCollapsesAndRecords) {
    const std::vector<ses::FreqGroup> groups{
        {{{1, 0, 0.0, 0.0, 1.0}}, 0.25, 2.0}};
    std::vector<std::complex<double>> c{{0.0, 0.0}, {1.0, 0.0}};
    // R = k*|D|^2 = 2; t1 = 0.5 < dt 1.
    auto u01 = make_script(arrival(2.0, 0.5, 0.5));
    const ses::IntervalResult r =
        ses::collective_decay_interval(groups, c, 1.0, u01);
    ASSERT_EQ(r.jumps.size(), 1u);
    EXPECT_DOUBLE_EQ(r.jumps[0].gap_e, 0.25);
    expect_scripted_photon(r.jumps[0].rec, +1);
    EXPECT_EQ(r.jumps[0].dominant_to, 0);
    ASSERT_EQ(r.c.size(), 2u);
    EXPECT_NEAR(std::abs(r.c[0]), 1.0, 1e-12);
    EXPECT_NEAR(std::abs(r.c[1]), 0.0, 1e-12);
}

// Stratified group pick: when rounding leaves the summed rate fractions just
// below 1 and u_group lands in that gap, the pick must fall back to the LAST
// POSITIVE-rate group (as ses::select_stratum does), never a zero-rate group,
// whose zero dipoles would zero every amplitude.
TEST(CollectiveDecayInterval, GroupPickRoundingFallsBackToAPositiveRateGroup) {
    // R_A = 0.1, R_B = 0.3: fl(0.1/0.4) + fl(0.3/0.4) = 1 - 2^-53.
    const std::vector<ses::FreqGroup> groups{
        {{{2, 1, 0.0, 0.0, 1.0}}, 0.3, 0.1},   // A: 2 -> 1 (z)
        {{{2, 0, 1.0, 0.0, 0.0}}, 0.7, 0.3},   // B: 2 -> 0 (x)
        {{{3, 0, 0.0, 0.0, 1.0}}, 0.9, 1.0}};  // C: from the empty state 3
    std::vector<std::complex<double>> c{
        {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}};
    const double u_group = std::nextafter(1.0, 0.0);
    auto u01 = make_script(arrival(0.4, 0.5, u_group));
    const ses::IntervalResult r =
        ses::collective_decay_interval(groups, c, 1.0, u01);
    ASSERT_EQ(r.jumps.size(), 1u);
    EXPECT_DOUBLE_EQ(r.jumps[0].gap_e, 0.7);  // B, the last positive-rate group
    expect_scripted_photon(r.jumps[0].rec, +1);
    ASSERT_EQ(r.c.size(), 4u);
    EXPECT_NEAR(std::abs(r.c[0]), 1.0, 1e-12);
}

TEST(CollectiveDecayInterval, GroupPickProjectsTheEnergy) {
    // State 2 decays through TWO frequency groups: A (2->1, weak) and
    // B (2->0, strong). Picking B must localize c on state 0 ONLY.
    const std::vector<ses::FreqGroup> groups{
        {{{2, 1, 0.0, 0.0, 1.0}}, 0.3, 1.0},   // R_A = 1
        {{{2, 0, 2.0, 0.0, 0.0}}, 0.7, 1.0}};  // R_B = 4
    std::vector<std::complex<double>> c{
        {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};
    // u_group = 0.9 > R_A/R = 0.2 -> group B.
    auto u01 = make_script(arrival(5.0, 0.5, 0.9));
    const ses::IntervalResult r =
        ses::collective_decay_interval(groups, c, 1.0, u01);
    ASSERT_EQ(r.jumps.size(), 1u);
    EXPECT_DOUBLE_EQ(r.jumps[0].gap_e, 0.7);
    expect_scripted_photon(r.jumps[0].rec, +1);
    EXPECT_NEAR(std::abs(r.c[0]), 1.0, 1e-12);  // energy projected onto B
    EXPECT_NEAR(std::abs(r.c[1]), 0.0, 1e-12);
    EXPECT_NEAR(std::abs(r.c[2]), 0.0, 1e-12);
}

TEST(CollectiveDecayInterval, DegenerateShellsTransferCoherently) {
    // Same gap, two source states feeding two destinations on one axis
    // (3p->2s + 3d->2p analogue): the destination ratio must equal the
    // source ratio -- coherence survives the jump.
    const std::vector<ses::FreqGroup> groups{
        {{{2, 0, 0.0, 0.0, 1.0}, {3, 1, 0.0, 0.0, 1.0}}, 0.056, 1.0}};
    std::vector<std::complex<double>> c{
        {0.0, 0.0}, {0.0, 0.0}, {0.6, 0.0}, {0.0, 0.8}};
    auto u01 = make_script(arrival(1.0, 0.5, 0.5));
    const ses::IntervalResult r =
        ses::collective_decay_interval(groups, c, 1.0, u01);
    ASSERT_EQ(r.jumps.size(), 1u);
    const std::complex<double> ratio = r.c[0] / r.c[1];
    const std::complex<double> want =
        std::complex<double>{0.6, 0.0} / std::complex<double>{0.0, 0.8};
    EXPECT_NEAR(ratio.real(), want.real(), 1e-12);
    EXPECT_NEAR(ratio.imag(), want.imag(), 1e-12);
}

TEST(CollectiveDecayInterval, ChainsWithinTheInterval) {
    // Equal-gap ladder 2->1->0 (one group): two scripted arrivals in one
    // interval -> two photons, ground at the end.
    const std::vector<ses::FreqGroup> groups{
        {{{1, 0, 0.0, 0.0, 1.0}, {2, 1, 0.0, 0.0, 1.0}}, 0.25, 1.0}};
    std::vector<std::complex<double>> c{
        {0.0, 0.0}, {0.0, 0.0}, {1.0, 0.0}};
    std::vector<double> script = arrival(1.0, 0.2, 0.5);
    const std::vector<double> second = arrival(1.0, 0.2, 0.5, kMinusDraw);
    script.insert(script.end(), second.begin(), second.end());
    auto u01 = make_script(std::move(script));
    const ses::IntervalResult r =
        ses::collective_decay_interval(groups, c, 1.0, u01);
    ASSERT_EQ(r.jumps.size(), 2u);
    expect_scripted_photon(r.jumps[0].rec, +1);
    expect_scripted_photon(r.jumps[1].rec, -1);
    EXPECT_NEAR(std::abs(r.c[0]), 1.0, 1e-12);
}

TEST(ConditionedAmplitudes, AllZeroDipolesStayZero) {
    const std::vector<DipoleMatrixElement> dip{DipoleMatrixElement{},
                                               DipoleMatrixElement{}};
    const auto c = ses::conditioned_amplitudes(dip, Vec3d{0.0, 0.0, 1.0}, +1);
    ASSERT_EQ(c.size(), 2u);
    EXPECT_NEAR(std::abs(c[0]), 0.0, 1e-15);
    EXPECT_NEAR(std::abs(c[1]), 0.0, 1e-15);
}

// Fixed seed; the statistical gates absorb the implementation-defined
// uniform_real_distribution output.
TEST(PhotonSampling, PiDipoleGivesSinSquaredPatternAndBalancedHelicity) {
    const std::vector<DipoleMatrixElement> dip{dip_pi()};
    std::mt19937 rng(20260823u);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    auto u01 = [&] { return uni(rng); };
    const int n = 20000;
    double cos2 = 0.0;
    double hel = 0.0;
    for (int t = 0; t < n; ++t) {
        const ses::PhotonRecord r = ses::sample_photon_emission(dip, u01);
        const double nrm =
            r.n.x * r.n.x + r.n.y * r.n.y + r.n.z * r.n.z;
        ASSERT_NEAR(nrm, 1.0, 1e-9);
        cos2 += r.n.z * r.n.z;
        hel += r.helicity;
    }
    // sin^2(theta) pattern: <cos^2 theta> = 1/5; linear light = 50/50 helicity.
    EXPECT_NEAR(cos2 / n, 0.2, 0.02);
    EXPECT_NEAR(hel / n, 0.0, 0.03);
}

// Shell dipole vectors: signed tesseral angular factors per destination
// sublevel; radial factor omitted (cancels in conditioning/sampling).

TEST(ShellDipoleVectors, TwoPzToOneS) {
    const auto d = ses::shell_dipole_vectors(1, 0, 0, {0});
    ASSERT_EQ(d.size(), 1u);
    EXPECT_NEAR(d[0].z.real(), 1.0 / std::sqrt(3.0), 1e-12);
    EXPECT_NEAR(std::abs(d[0].x) + std::abs(d[0].y), 0.0, 1e-12);
}

TEST(ShellDipoleVectors, ThreeDz2ToTwoPShellHasTheSinDownSigns) {
    // 3d_z2 -> (2p_z, 2p_x, 2p_y): D = (2z, -x, -y)/sqrt(15).
    const auto d = ses::shell_dipole_vectors(2, 0, 1, {0, 1, -1});
    ASSERT_EQ(d.size(), 3u);
    const double s15 = 1.0 / std::sqrt(15.0);
    EXPECT_NEAR(d[0].z.real(), 2.0 * s15, 1e-12);
    EXPECT_NEAR(d[1].x.real(), -s15, 1e-12);
    EXPECT_NEAR(d[2].y.real(), -s15, 1e-12);
    double sum = 0.0;
    for (const auto& v : d) {
        sum += std::norm(v.x) + std::norm(v.y) + std::norm(v.z);
    }
    EXPECT_NEAR(sum, 2.0 / 5.0, 1e-12);  // tesseral_e1_sq shell sum
}

TEST(ShellDipoleVectors, ForbiddenShellIsAllZero) {
    const auto d = ses::shell_dipole_vectors(1, 0, 1, {0, 1, -1});
    ASSERT_EQ(d.size(), 3u);
    for (const auto& v : d) {
        EXPECT_NEAR(std::abs(v.x) + std::abs(v.y) + std::abs(v.z), 0.0,
                    1e-15);
    }
}

TEST(PhotonSampling, CircularDipoleCorrelatesHelicityWithHemisphere) {
    const std::vector<DipoleMatrixElement> dip{dip_sigma_plus()};
    std::mt19937 rng(9781u);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    auto u01 = [&] { return uni(rng); };
    const int n = 20000;
    double cos2 = 0.0;
    double lam_cos = 0.0;
    for (int t = 0; t < n; ++t) {
        const ses::PhotonRecord r = ses::sample_photon_emission(dip, u01);
        cos2 += r.n.z * r.n.z;
        lam_cos += r.helicity * r.n.z;
    }
    // (1 + cos^2)/2 pattern: <cos^2> = 2/5; sigma+ helicity rides +z:
    // <lambda cos theta> = 1/2.
    EXPECT_NEAR(cos2 / n, 0.4, 0.02);
    EXPECT_NEAR(lam_cos / n, 0.5, 0.02);
}

TEST(ConditionedAmplitudes, ExtremeTinyAndHugeDipolesStayNormalized) {
    for (const double scale : {1.6e-162, 1.0e160}) {
        const std::vector<DipoleMatrixElement> dip{
            DipoleMatrixElement{{0.0, 0.0}, {0.0, 0.0}, {scale, 0.0}}};
        const auto c =
            ses::conditioned_amplitudes(dip, Vec3d{1.0, 0.0, 0.0}, +1);
        ASSERT_EQ(c.size(), 1u);
        EXPECT_TRUE(std::isfinite(c[0].real()) && std::isfinite(c[0].imag()))
            << "scale=" << scale;
        EXPECT_NEAR(std::norm(c[0]), 1.0, 1e-12) << "scale=" << scale;
    }
}

TEST(PhotonSampling, ExtremeTinyAndHugeDipolesTerminateAndProduceUnitDirection) {
    for (const double scale : {1.6e-162, 1.0e160}) {
        const std::vector<DipoleMatrixElement> dip{
            DipoleMatrixElement{{0.0, 0.0}, {0.0, 0.0}, {scale, 0.0}}};
        std::mt19937 rng(4242u);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        int draws = 0;
        auto bounded_u01 = [&]() -> double {
            if (++draws > 10000) {
                throw std::runtime_error("sample_photon_emission hung");
            }
            return uni(rng);
        };
        ses::PhotonRecord r{};
        ASSERT_NO_THROW(r = ses::sample_photon_emission(dip, bounded_u01))
            << "scale=" << scale;
        const double nrm = r.n.x * r.n.x + r.n.y * r.n.y + r.n.z * r.n.z;
        EXPECT_NEAR(nrm, 1.0, 1e-9) << "scale=" << scale;
        EXPECT_TRUE(r.helicity == +1 || r.helicity == -1);
    }
}

}  // namespace
