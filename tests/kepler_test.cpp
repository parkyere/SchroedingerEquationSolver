// Kepler circular-pair seed. Under E_n=-1/(2n^2) the angular coherence
// <e^{i phi}> is localized and orbits CCW at the Kepler rate ~1/n_bar^3.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <span>

import ses.scenario.kepler_seed;
import ses.measurement;

namespace {

using ses_shell::kNumStates;
using ses_shell::kStateSpec;
using ses_shell::state_n;
using ses_shell::StateSpec;

TEST(KeplerSeed, CircularPairTableMatchesTheManifold) {
    const auto pairs = ses_shell::kepler_pairs();
    ASSERT_EQ(pairs.size(), 5u);
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const ses_shell::KeplerPair& p = pairs[i];
        EXPECT_EQ(p.n, static_cast<int>(i) + 2);
        const StateSpec& sc = kStateSpec[p.idx_cos];
        const StateSpec& ss = kStateSpec[p.idx_sin];
        EXPECT_EQ(sc.l, p.n - 1);
        EXPECT_EQ(sc.m, sc.l);
        EXPECT_EQ(ss.level, sc.level);
        EXPECT_EQ(ss.m, -sc.l);
        EXPECT_EQ(state_n(p.idx_cos), p.n);
    }
}

TEST(KeplerSeed, CoefficientsAreNormalizedAndPureMPlus) {
    const auto c = ses_shell::kepler_coefficients(4.5, 1.0);
    ASSERT_EQ(static_cast<int>(c.size()), kNumStates);
    double sum = 0.0;
    int nonzero = 0;
    for (const auto& z : c) {
        sum += std::norm(z);
        nonzero += std::norm(z) > 1e-18 ? 1 : 0;
    }
    EXPECT_NEAR(sum, 1.0, 1e-12);
    EXPECT_EQ(nonzero, 10);  // 5 pairs x (cos,sin)
    for (const ses_shell::KeplerPair& p : ses_shell::kepler_pairs()) {
        const ses::SignedM a =
            ses::signed_m_amplitudes(c[p.idx_cos], c[p.idx_sin]);
        EXPECT_LT(std::abs(a.minus), 1e-12);
        EXPECT_GT(std::abs(a.plus), 0.0);
    }
}

// |a_n|^2 ~ exp(-(n - n_bar)^2 / (2 sigma^2)): sigma is the spread of n.
TEST(KeplerSeed, SigmaIsTheSpreadOfThePrincipalNumber) {
    const double n_bar = 4.0;
    const double sigma = 0.7;
    const auto c = ses_shell::kepler_coefficients(n_bar, sigma);
    const auto weight = [&](const ses_shell::KeplerPair& p) {
        return std::norm(c[p.idx_cos]) + std::norm(c[p.idx_sin]);
    };
    const auto pairs = ses_shell::kepler_pairs();
    for (std::size_t i = 0; i + 1 < pairs.size(); ++i) {
        const double d_lo = pairs[i].n - n_bar;
        const double d_hi = pairs[i + 1].n - n_bar;
        const double want =
            std::exp((d_lo * d_lo - d_hi * d_hi) / (2.0 * sigma * sigma));
        EXPECT_NEAR(weight(pairs[i + 1]) / weight(pairs[i]), want, 1e-12 * want)
            << "n = " << pairs[i].n;
    }
}

TEST(KeplerSeed, PacketOrbitsCcwAtTheKeplerRate) {
    const double n_bar = 4.5;
    const auto c = ses_shell::kepler_coefficients(n_bar, 1.0);
    const auto pairs = ses_shell::kepler_pairs();
    // <e^{i phi}> ~ sum_n a_{n+1}^* a_n, a_n(t) = a_n e^{-i E_n t}, E_n = -1/(2 n^2).
    auto coherence = [&](double t) {
        std::complex<double> acc{};
        for (std::size_t i = 0; i + 1 < pairs.size(); ++i) {
            const double e_lo =
                -0.5 / (static_cast<double>(pairs[i].n) * pairs[i].n);
            const double e_hi =
                -0.5 / (static_cast<double>(pairs[i + 1].n) * pairs[i + 1].n);
            const std::complex<double> a_lo =
                ses::signed_m_amplitudes(c[pairs[i].idx_cos],
                                         c[pairs[i].idx_sin])
                    .plus;
            const std::complex<double> a_hi =
                ses::signed_m_amplitudes(c[pairs[i + 1].idx_cos],
                                         c[pairs[i + 1].idx_sin])
                    .plus;
            acc += std::conj(a_hi) * a_lo *
                   std::exp(std::complex<double>{0.0, (e_hi - e_lo) * t});
        }
        return acc;
    };
    const std::complex<double> a0 = coherence(0.0);
    EXPECT_GT(std::abs(a0), 0.35);
    EXPECT_NEAR(std::arg(a0), 0.0, 1e-12);
    const double w_kepler = 1.0 / (n_bar * n_bar * n_bar);
    const double t_probe = 0.25 * std::numbers::pi / w_kepler;
    const double dphi = std::arg(coherence(t_probe));  // still < pi: no wrap
    // generous 0.7-1.8 window: low-n tail skews the weighted mean fast of n_bar^-3
    EXPECT_GT(dphi, 0.7 * w_kepler * t_probe);
    EXPECT_LT(dphi, 1.8 * w_kepler * t_probe);
}

// ---- the predicate that pins the manifold tables at compile time ----

TEST(ManifoldSpec, ConsistentIsEveryLevelFilledOncePerM) {
    using States = std::array<StateSpec, 4>;
    const std::array<ses_shell::RadialLevelSpec, 2> levels{{{0, 0}, {1, 0}}};
    const States good{{{0, 0, 0, "s"}, {1, 1, 1, "px"}, {1, 1, -1, "py"},
                       {1, 1, 0, "pz"}}};
    EXPECT_TRUE(ses_shell::spec_consistent(good, levels));
    const auto with_row = [&](std::size_t row, const StateSpec& s) {
        States t = good;
        t[row] = s;
        return ses_shell::spec_consistent(t, levels);
    };
    EXPECT_FALSE(with_row(0, {0, 1, 0, "l is not the level's"}));
    EXPECT_FALSE(with_row(3, {1, 1, 1, "m twice"}));
    EXPECT_FALSE(with_row(3, {1, 1, 2, "|m| > l"}));
    EXPECT_FALSE(with_row(3, {2, 1, 0, "no such level"}));
    EXPECT_FALSE(with_row(3, {0, 0, 0, nullptr}));  // a zero-filled row
    EXPECT_FALSE(ses_shell::spec_consistent(
        std::span<const StateSpec>(good).first(3), levels));
}

// ---- the manifold in signed m (slot i = |n, l, m = kStateSpec[i].m>) ----

using Amplitudes = std::array<std::complex<double>, kNumStates>;

// The probability of each signed m within a level, against the pair formula.
TEST(SignedManifold, SlotsAreTheSignedMStatesOfTheirLevel) {
    Amplitudes c{};
    for (int i = 0; i < kNumStates; ++i) {
        c[static_cast<std::size_t>(i)] = {0.01 * (i + 1), 0.07 - 0.003 * i};
    }
    const Amplitudes a = ses_shell::to_signed_m(c);
    for (int i = 0; i < kNumStates; ++i) {
        const std::size_t s = static_cast<std::size_t>(i);
        const StateSpec& sp = kStateSpec[i];
        if (sp.m == 0) {
            EXPECT_EQ(a[s], c[s]);
            continue;
        }
        const int j = ses_shell::m_partner(i);
        ASSERT_EQ(kStateSpec[j].level, sp.level);
        ASSERT_EQ(kStateSpec[j].m, -sp.m);
        const std::size_t t = static_cast<std::size_t>(j);
        const ses::SignedM want = sp.m > 0
                                      ? ses::signed_m_amplitudes(c[s], c[t])
                                      : ses::signed_m_amplitudes(c[t], c[s]);
        EXPECT_LT(std::abs(a[s] - (sp.m > 0 ? want.plus : want.minus)), 1e-15);
    }
}

TEST(SignedManifold, RoundTripsOnTheWholeManifold) {
    Amplitudes c{};
    for (int i = 0; i < kNumStates; ++i) {
        c[static_cast<std::size_t>(i)] = {std::cos(1.0 * i), std::sin(2.5 * i)};
    }
    const Amplitudes back =
        ses_shell::from_signed_m(ses_shell::to_signed_m(c));
    for (std::size_t i = 0; i < c.size(); ++i) {
        EXPECT_LT(std::abs(back[i] - c[i]), 1e-14) << kStateSpec[i].name;
    }
}

// An L_z eigenstate occupies one slot, so an (n, l, m) measurement returns it
// with certainty: the circular orbit's slots are the m = +l ones.
TEST(SignedManifold, CircularStatesOccupyOneSlotPerShell) {
    const Amplitudes a =
        ses_shell::to_signed_m(ses_shell::kepler_coefficients(4.5, 1.0));
    double sum = 0.0;
    for (int i = 0; i < kNumStates; ++i) {
        const StateSpec& sp = kStateSpec[i];
        const double p = std::norm(a[static_cast<std::size_t>(i)]);
        if (sp.l > 0 && sp.m == sp.l && state_n(i) == sp.l + 1) {
            EXPECT_GT(p, 0.0) << sp.name;
            sum += p;
        } else {
            EXPECT_LT(p, 1e-24) << sp.name;
        }
    }
    EXPECT_NEAR(sum, 1.0, 1e-12);
}

}  // namespace
