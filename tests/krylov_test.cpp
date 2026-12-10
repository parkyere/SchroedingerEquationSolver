// Restarted Lanczos (Krylov-Ritz) on a step-wise propagator: the small
// symmetric eigen-solver, the projected-matrix bookkeeping and the order of
// operations a caller executes on its own vectors. Contract for
// core/src/krylov.ixx.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>
import ses.krylov;
import ses.imaginary_time;
import ses.observables;
import ses.grid;
import ses.field;
import ses.fft;
import ses.vec;
import ses.wavepacket;
import ses.potential;

namespace {

using ses::KrylovAction;
using ses::KrylovCommand;
using ses::KrylovPlan;
using ses::KrylovSequencer;

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// The caller's side of the sequencer on plain real vectors: one propagator
// step multiplies component i by exp(-E_i dtau) and renormalizes.
struct DiagonalRig {
    std::vector<double> energies;
    double dtau = 0.002;
    std::vector<double> work;
    std::vector<std::vector<double>> basis;
    std::vector<std::vector<double>> lower;
    std::vector<int> sector;   // symmetry sector of each eigen-component
    int keep_sector = -1;      // Purify keeps it when it holds anything
    std::vector<double> kept;  // share of the norm each Purify kept
    std::vector<KrylovAction> trace;   // runs of equal actions collapsed
    std::vector<KrylovCommand> log;    // every command
    double noise = 0.0;        // per-step round-off stand-in (fp32 engine)
    std::uint32_t lcg = 12345u;
    int steps = 0;
    int max_steps_command = 0;
    std::vector<int> block_lengths;   // steps between consecutive Reduce
    std::vector<int> deflate_gaps;    // steps between consecutive Deflate
    int since_reduce = 0;
    int since_deflate = 0;
    bool reduce_pending_second = false;
    // A run that never ends fails here instead of hanging the suite.
    static constexpr std::size_t kRunawayCommands = 100000;

    double normalize() {
        const double n = std::sqrt(dot(work, work));
        if (n > 1e-300) {
            for (double& v : work) {
                v /= n;
            }
        }
        return n;
    }

    void one_step() {
        for (std::size_t i = 0; i < work.size(); ++i) {
            work[i] *= std::exp(-energies[i] * dtau);
        }
        if (noise > 0.0) {
            const double scale = noise * std::sqrt(dot(work, work));
            for (double& v : work) {
                lcg = lcg * 1664525u + 1013904223u;
                v += scale * (static_cast<double>(lcg >> 8) / 8388608.0 - 1.0);
            }
        }
    }

    void run(KrylovSequencer& seq, int budget) {
        while (!seq.done()) {
            ASSERT_LT(log.size(), kRunawayCommands) << "the run does not end";
            const KrylovCommand cmd = seq.next(budget);
            if (trace.empty() || trace.back() != cmd.action) {
                trace.push_back(cmd.action);
            }
            log.push_back(cmd);
            switch (cmd.action) {
                case KrylovAction::Purify: {
                    // Keep the sector holding most of the norm (or the
                    // preferred one).
                    std::vector<double> w(8, 0.0);
                    for (std::size_t i = 0; i < work.size(); ++i) {
                        w[static_cast<std::size_t>(sector[i])] +=
                            work[i] * work[i];
                    }
                    std::size_t best = 0;
                    for (std::size_t q = 1; q < w.size(); ++q) {
                        if (w[q] > w[best]) {
                            best = q;
                        }
                    }
                    if (keep_sector >= 0 &&
                        w[static_cast<std::size_t>(keep_sector)] > 0.0) {
                        best = static_cast<std::size_t>(keep_sector);
                    }
                    const double share = w[best] / dot(work, work);
                    for (std::size_t i = 0; i < work.size(); ++i) {
                        if (static_cast<std::size_t>(sector[i]) != best) {
                            work[i] = 0.0;
                        }
                    }
                    normalize();
                    kept.push_back(share);
                    seq.purified(share);
                    break;
                }
                case KrylovAction::Steps: {
                    double gain = 0.0;
                    for (int s = 0; s < cmd.count; ++s) {
                        one_step();
                        gain += std::log(normalize());
                    }
                    steps += cmd.count;
                    since_reduce += cmd.count;
                    since_deflate += cmd.count;
                    max_steps_command = std::max(max_steps_command, cmd.count);
                    seq.steps_done(cmd.count, gain);
                    break;
                }
                case KrylovAction::Deflate: {
                    for (const std::vector<double>& l : lower) {
                        const double c = dot(l, work);
                        for (std::size_t i = 0; i < work.size(); ++i) {
                            work[i] -= c * l[i];
                        }
                    }
                    deflate_gaps.push_back(since_deflate);
                    since_deflate = 0;
                    seq.deflated(normalize());
                    break;
                }
                case KrylovAction::Reduce: {
                    std::vector<double> c(static_cast<std::size_t>(cmd.column + 1));
                    for (int i = 0; i <= cmd.column; ++i) {
                        const std::vector<double>& q =
                            basis[static_cast<std::size_t>(i)];
                        c[static_cast<std::size_t>(i)] = dot(q, work);
                        for (std::size_t k = 0; k < work.size(); ++k) {
                            work[k] -= c[static_cast<std::size_t>(i)] * q[k];
                        }
                    }
                    if (!reduce_pending_second) {
                        block_lengths.push_back(since_reduce);
                        since_reduce = 0;
                    }
                    reduce_pending_second = !reduce_pending_second;
                    seq.reduced(c, normalize());
                    break;
                }
                case KrylovAction::Store: {
                    if (basis.size() <= static_cast<std::size_t>(cmd.column)) {
                        basis.resize(static_cast<std::size_t>(cmd.column + 1));
                    }
                    basis[static_cast<std::size_t>(cmd.column)] = work;
                    seq.stored();
                    break;
                }
                case KrylovAction::Combine: {
                    const std::vector<double>& y = seq.ritz().y;
                    std::vector<double> x(work.size(), 0.0);
                    for (std::size_t j = 0; j < y.size(); ++j) {
                        for (std::size_t k = 0; k < x.size(); ++k) {
                            x[k] += y[j] * basis[j][k];
                        }
                    }
                    work = x;
                    normalize();
                    seq.combined();
                    break;
                }
                case KrylovAction::Done:
                    break;
            }
        }
    }
};

// Valence-band-like cluster with far junk above it (Ha).
const std::vector<double> kCluster{-15.52, -15.36, -14.95, -14.63, -13.92,
                                   -12.0,  -8.0,   0.0,    30.0,   200.0};

// A pair 6 mHa apart at the bottom (more states than Krylov vectors, or the
// basis would span the whole space and be exact in one cycle).
const std::vector<double> kPair{-15.360, -15.354, -14.95, -14.63, -14.10,
                                -13.70,  -13.20,  -12.0,  -10.0,  -8.0,
                                0.0,     30.0,    200.0};

std::vector<double> generic_start(std::size_t n) {
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = 1.0 + 0.1 * static_cast<double>(i % 3);
    }
    return v;
}

TEST(JacobiEigen, DiagonalizesAKnownSymmetricMatrix) {
    // tridiag(1, 2, 1): eigenvalues 2 - sqrt2, 2, 2 + sqrt2.
    const std::vector<double> a{2, 1, 0, 1, 2, 1, 0, 1, 2};
    const ses::SymEigen e = ses::jacobi_eigen(a, 3);
    ASSERT_EQ(e.n, 3);
    EXPECT_NEAR(e.values[0], 2.0 - std::sqrt(2.0), 1e-13);
    EXPECT_NEAR(e.values[1], 2.0, 1e-13);
    EXPECT_NEAR(e.values[2], 2.0 + std::sqrt(2.0), 1e-13);
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 3; ++i) {
            double av = 0.0;
            for (int j = 0; j < 3; ++j) {
                av += a[static_cast<std::size_t>(i * 3 + j)] * e.vec(j, k);
            }
            EXPECT_NEAR(av, e.values[static_cast<std::size_t>(k)] * e.vec(i, k),
                        1e-13);
        }
        for (int l = 0; l < 3; ++l) {
            double ov = 0.0;
            for (int i = 0; i < 3; ++i) {
                ov += e.vec(i, k) * e.vec(i, l);
            }
            EXPECT_NEAR(ov, k == l ? 1.0 : 0.0, 1e-13);
        }
    }
}

TEST(JacobiEigen, OneByOneAndAlreadyDiagonalInputs) {
    const ses::SymEigen one = ses::jacobi_eigen({-3.5}, 1);
    EXPECT_DOUBLE_EQ(one.values[0], -3.5);
    EXPECT_DOUBLE_EQ(one.vec(0, 0), 1.0);
    const ses::SymEigen d = ses::jacobi_eigen({5, 0, 0, -1}, 2);
    EXPECT_DOUBLE_EQ(d.values[0], -1.0);  // ascending
    EXPECT_DOUBLE_EQ(d.values[1], 5.0);
    EXPECT_DOUBLE_EQ(std::abs(d.vec(1, 0)), 1.0);
    EXPECT_DOUBLE_EQ(std::abs(d.vec(0, 1)), 1.0);
}

TEST(RitzEnergy, InvertsThePropagatorEigenvalue) {
    EXPECT_NEAR(ses::ritz_energy(std::exp(15.5 * 0.5), 0.5), -15.5, 1e-12);
    EXPECT_NEAR(ses::ritz_energy(std::exp(-0.3 * 2.0), 2.0), 0.3, 1e-12);
}

TEST(KrylovRitz, FullBasisRecoversTheDominantPairExactly) {
    // U = diag(4, 2, 1); exact Lanczos from (1,1,1)/sqrt3 by hand.
    const std::vector<double> lam{4.0, 2.0, 1.0};
    std::vector<std::vector<double>> q;
    std::vector<double> w{1.0, 1.0, 1.0};
    ses::KrylovRitz kr(3);
    for (int j = 0; j < 3; ++j) {
        const double n = std::sqrt(dot(w, w));
        for (double& v : w) {
            v /= n;
        }
        q.push_back(w);
        for (std::size_t i = 0; i < 3; ++i) {
            w[i] = lam[i] * q.back()[i];
        }
        std::vector<double> h;
        for (const std::vector<double>& b : q) {
            const double c = dot(b, w);
            h.push_back(c);
            for (std::size_t i = 0; i < 3; ++i) {
                w[i] -= c * b[i];
            }
        }
        kr.record(h, std::sqrt(dot(w, w)));
    }
    EXPECT_TRUE(kr.full());
    const ses::RitzPair p = kr.top();
    EXPECT_NEAR(p.theta, 4.0, 1e-12);
    EXPECT_LT(p.residual, 1e-10);
    std::vector<double> x(3, 0.0);
    for (std::size_t j = 0; j < 3; ++j) {
        for (std::size_t i = 0; i < 3; ++i) {
            x[i] += p.y[j] * q[j][i];
        }
    }
    EXPECT_NEAR(std::abs(x[0]), 1.0, 1e-10);
}

TEST(KrylovRitz, APartialBasisReportsTheResidualOfItsRitzVector) {
    // Two Lanczos columns of U = diag(4, 2, 1) from (1,1,1)/sqrt3: the
    // reported residual is ||U x - theta x|| / theta of x = sum y_j q_j.
    const std::vector<double> lam{4.0, 2.0, 1.0};
    std::vector<std::vector<double>> q;
    std::vector<double> w{1.0, 1.0, 1.0};
    ses::KrylovRitz kr(3);
    for (int j = 0; j < 2; ++j) {
        const double n = std::sqrt(dot(w, w));
        for (double& v : w) {
            v /= n;
        }
        q.push_back(w);
        for (std::size_t i = 0; i < 3; ++i) {
            w[i] = lam[i] * q.back()[i];
        }
        std::vector<double> h;
        for (const std::vector<double>& b : q) {
            const double c = dot(b, w);
            h.push_back(c);
            for (std::size_t i = 0; i < 3; ++i) {
                w[i] -= c * b[i];
            }
        }
        kr.record(h, std::sqrt(dot(w, w)));
    }
    EXPECT_FALSE(kr.full());
    const ses::RitzPair p = kr.top();
    std::vector<double> r(3, 0.0);
    for (std::size_t i = 0; i < 3; ++i) {
        const double xi = p.y[0] * q[0][i] + p.y[1] * q[1][i];
        r[i] = (lam[i] - p.theta) * xi;
    }
    const double direct = std::sqrt(dot(r, r)) / p.theta;
    EXPECT_GT(direct, 0.1);  // far from converged: the formula is on the line
    EXPECT_NEAR(p.residual, direct, 1e-12);
}

TEST(KrylovRitz, TheStartVectorEntersPositively) {
    // A projected matrix whose dominant eigenvector the solver returns with
    // the other sign: Combine must not flip psi between restarts.
    ses::KrylovRitz kr(3);
    kr.record(std::vector<double>{1.62}, 0.12);
    kr.record(std::vector<double>{0.12, 1.64}, 0.99);
    kr.record(std::vector<double>{0.0, 0.99, 1.47}, 0.0);
    const ses::RitzPair p = kr.top();
    EXPECT_GT(p.y[0], 0.0);
    EXPECT_GT(p.y[1], 0.0);
    EXPECT_GT(p.y[2], 0.0);
    EXPECT_NEAR(p.y[0] * p.y[0] + p.y[1] * p.y[1] + p.y[2] * p.y[2], 1.0, 1e-12);
}

TEST(KrylovRitz, ANonPositiveRitzValueHasNoResidualToMeet) {
    // U = e^{-H tau} is positive: theta <= 0 means the column was garbage.
    ses::KrylovRitz kr(2);
    kr.record(std::vector<double>{0.0}, 0.0);
    const ses::RitzPair p = kr.top();
    EXPECT_FALSE(p.residual < 1.0);
    ses::KrylovRitz negative(2);
    negative.record(std::vector<double>{-1.0}, 0.5);  // beta / theta < 0
    EXPECT_FALSE(negative.top().residual < 1.0);
    EXPECT_FALSE(ses::RitzPair{}.residual < 1.0);  // no pair yet
}

// The sequencer driven by hand: the reports alone decide the projected
// column (no vectors behind them).
struct Script {
    KrylovSequencer seq;

    explicit Script(const KrylovPlan& plan) : seq(plan) {}

    KrylovAction action() const { return seq.next(1000).action; }

    // Seed deflation + basis 0.
    void open() {
        ASSERT_EQ(action(), KrylovAction::Deflate);
        seq.deflated(1.0);
        ASSERT_EQ(action(), KrylovAction::Store);
        seq.stored();
    }
    // One block of `steps` with a single deflation at its end.
    void block(int steps, double log_gain, double deflate_norm) {
        const KrylovCommand c = seq.next(1000);
        ASSERT_EQ(c.action, KrylovAction::Steps);
        ASSERT_EQ(c.count, steps);
        seq.steps_done(steps, log_gain);
        ASSERT_EQ(action(), KrylovAction::Deflate);
        seq.deflated(deflate_norm);
    }
    // A first column (theta = h, residual = beta / h) that ends its cycle
    // and the run, up to the final Deflate command.
    void column_to_final_deflate(double h, double beta) {
        block(4, 0.0, 1.0);
        ASSERT_EQ(action(), KrylovAction::Reduce);
        seq.reduced(std::vector<double>{h}, beta);
        seq.reduced(std::vector<double>{0.0}, 1.0);
        ASSERT_EQ(action(), KrylovAction::Combine);
        seq.combined();
        ASSERT_EQ(action(), KrylovAction::Deflate);
    }
    // ... and, nothing deflated away, up to the final Purify command.
    void column_to_final_purify(double h, double beta) {
        column_to_final_deflate(h, beta);
        seq.deflated(1.0);
        ASSERT_EQ(action(), KrylovAction::Purify);
    }
};

KrylovPlan one_command_blocks() {
    KrylovPlan plan;
    plan.basis = 2;
    plan.block_steps = 4;
    plan.deflate_every = 4;
    plan.step = 0.25;  // tau_block = 1
    plan.tolerance = 1e-6;
    return plan;
}

TEST(KrylovSequencer, TheReportsBuildTheProjectedColumn) {
    // h = e^{gain} (c1 + r1 c2), beta = e^{gain} r1 r2, with the deflation
    // norm part of the gain: 3 * 0.5 * (0.8 + 0.6 * 0.5) and 3 * 0.5 * 0.18.
    Script s{one_command_blocks()};
    s.open();
    s.block(4, std::log(3.0), 0.5);
    ASSERT_EQ(s.action(), KrylovAction::Reduce);
    s.seq.reduced(std::vector<double>{0.8}, 0.6);
    ASSERT_EQ(s.action(), KrylovAction::Reduce);  // second pass
    s.seq.reduced(std::vector<double>{0.5}, 0.3);
    EXPECT_NEAR(s.seq.ritz().theta, 1.65, 1e-12);
    EXPECT_NEAR(s.seq.ritz().residual, 0.27 / 1.65, 1e-12);
    EXPECT_NEAR(s.seq.energy(), -std::log(1.65), 1e-12);
    EXPECT_FALSE(s.seq.converged());
    EXPECT_EQ(s.action(), KrylovAction::Store);  // on to column 1
    EXPECT_EQ(s.seq.column(), 1);
    EXPECT_EQ(s.seq.next(1000).column, 1);  // the command names it
}

TEST(KrylovSequencer, NothingIsConvergedBeforeAColumnIsRecorded) {
    Script s{one_command_blocks()};
    EXPECT_FALSE(s.seq.converged());
    s.open();
    EXPECT_FALSE(s.seq.converged());
    EXPECT_FALSE(s.seq.done());
}

TEST(KrylovSequencer, AnUnusableReportEndsTheRunFailed) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    {
        Script s{one_command_blocks()};  // a step that did not run
        s.open();
        ASSERT_EQ(s.action(), KrylovAction::Steps);
        s.seq.steps_done(4, nan);
        EXPECT_TRUE(s.seq.done());
        EXPECT_TRUE(s.seq.failed());
        EXPECT_FALSE(s.seq.converged());
        EXPECT_EQ(s.action(), KrylovAction::Done);
    }
    {
        Script s{one_command_blocks()};  // a norm reduction that did not run
        s.open();
        ASSERT_EQ(s.action(), KrylovAction::Steps);
        s.seq.steps_done(4, 0.0);
        ASSERT_EQ(s.action(), KrylovAction::Deflate);
        s.seq.deflated(0.0);
        EXPECT_TRUE(s.seq.failed());
        EXPECT_FALSE(s.seq.converged());
    }
    {
        Script s{one_command_blocks()};  // the seed itself
        ASSERT_EQ(s.action(), KrylovAction::Deflate);
        s.seq.deflated(nan);
        EXPECT_TRUE(s.seq.failed());
    }
    {
        Script s{one_command_blocks()};  // a projection that is not a number
        s.open();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{nan}, 0.5);
        EXPECT_TRUE(s.seq.failed());
        EXPECT_FALSE(s.seq.converged());
    }
    {
        Script s{one_command_blocks()};  // a remainder that is not a norm
        s.open();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{0.9}, -inf);
        EXPECT_TRUE(s.seq.failed());
    }
    {
        Script s{one_command_blocks()};  // a gain past the double range
        s.open();
        s.block(4, 1e6, 1.0);
        s.seq.reduced(std::vector<double>{0.9}, 0.1);
        s.seq.reduced(std::vector<double>{0.0}, 1.0);
        EXPECT_TRUE(s.seq.failed());
        EXPECT_FALSE(s.seq.converged());
    }
    {
        Script s{one_command_blocks()};  // an infinite gain
        s.open();
        ASSERT_EQ(s.action(), KrylovAction::Steps);
        s.seq.steps_done(4, inf);
        EXPECT_TRUE(s.seq.failed());
    }
    {
        Script s{one_command_blocks()};  // an infinite norm
        s.open();
        ASSERT_EQ(s.action(), KrylovAction::Steps);
        s.seq.steps_done(4, 0.0);
        ASSERT_EQ(s.action(), KrylovAction::Deflate);
        s.seq.deflated(inf);
        EXPECT_TRUE(s.seq.failed());
    }
    {
        Script s{one_command_blocks()};  // an infinite projection
        s.open();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{inf}, 0.5);
        EXPECT_TRUE(s.seq.failed());
    }
    {
        Script s{one_command_blocks()};  // an infinite remainder
        s.open();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{0.9}, inf);
        EXPECT_TRUE(s.seq.failed());
    }
    {
        Script s{one_command_blocks()};  // a negative remainder
        s.open();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{0.9}, -0.5);
        EXPECT_TRUE(s.seq.failed());
    }
}

TEST(KrylovSequencer, AZeroVectorIsNotAConvergedState) {
    // Both projection passes read nothing (the engine returned zeros): the
    // column would have theta 0 and a residual of 0 / 0.
    Script s{one_command_blocks()};
    s.open();
    s.block(4, 0.0, 1.0);
    s.seq.reduced(std::vector<double>{0.0}, 0.0);
    s.seq.reduced(std::vector<double>{0.0}, 0.0);
    EXPECT_TRUE(s.seq.done());
    EXPECT_TRUE(s.seq.failed());
    EXPECT_FALSE(s.seq.converged());
}

TEST(KrylovSequencer, TheCallerCanGiveUp) {
    Script s{one_command_blocks()};
    s.open();
    s.seq.fail();  // e.g. no memory for a basis vector
    EXPECT_TRUE(s.seq.done());
    EXPECT_TRUE(s.seq.failed());
    EXPECT_FALSE(s.seq.converged());
}

TEST(KrylovSequencer, AFailedRunCarriesNoMeasuredResidual) {
    // A pair inside the tolerance, then the run ends failed: that residual
    // does not speak for what the caller holds.
    KrylovPlan plan = one_command_blocks();
    plan.tolerance = 0.5;
    {
        Script s{plan};  // the caller gives up
        s.open();
        s.column_to_final_deflate(0.9, 0.3);
        ASSERT_LT(s.seq.ritz().residual, plan.tolerance);
        s.seq.fail();
        EXPECT_TRUE(std::isinf(s.seq.ritz().residual));
    }
    {
        Script s{plan};  // an unusable report
        s.open();
        s.column_to_final_deflate(0.9, 0.3);
        s.seq.deflated(std::numeric_limits<double>::quiet_NaN());
        ASSERT_TRUE(s.seq.failed());
        EXPECT_TRUE(std::isinf(s.seq.ritz().residual));
    }
}

TEST(KrylovSequencer, FindsTheLowestStateOfAClusteredSpectrum) {
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.work = generic_start(kCluster.size());
    rig.normalize();
    KrylovSequencer seq{KrylovPlan{}};
    rig.run(seq, 16);
    EXPECT_TRUE(seq.converged());
    EXPECT_FALSE(seq.failed());
    // Convergence ends the third cycle after its second column: no block is
    // spent on a pair that already meets the tolerance.
    EXPECT_EQ(seq.cycle(), 3);
    EXPECT_EQ(rig.steps, (6 + 6 + 2) * KrylovPlan{}.block_steps);
    EXPECT_GT(rig.work[0] * rig.work[0], 0.998);
    EXPECT_NEAR(seq.energy(), -15.52, 2e-3);
    // No lower states: the run still opens and closes with a Deflate.
    ASSERT_GE(rig.log.size(), 2u);
    EXPECT_EQ(rig.log[0].action, KrylovAction::Deflate);
    EXPECT_EQ(rig.log[1].action, KrylovAction::Store);
    EXPECT_EQ(rig.log.back().action, KrylovAction::Deflate);
    EXPECT_EQ(rig.log[rig.log.size() - 2].action, KrylovAction::Combine);
}

TEST(KrylovSequencer, TheCycleCapEndsARunThatDoesNotConverge) {
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.work = generic_start(kCluster.size());
    rig.normalize();
    KrylovPlan plan;
    plan.tolerance = 1e-9;
    plan.max_cycles = 2;
    KrylovSequencer seq{plan};
    rig.run(seq, 16);
    EXPECT_EQ(seq.cycle(), 2);
    EXPECT_EQ(rig.steps, 2 * plan.basis * plan.block_steps);
    EXPECT_FALSE(seq.converged());
    EXPECT_FALSE(seq.failed());
}

TEST(KrylovSequencer, AnInvariantSubspaceEndsTheCycle) {
    // Two eigen-components: the second column leaves no remainder, so the
    // cycle closes there (and the exact Ritz vector closes the next ones
    // after a single block) instead of filling the basis with round-off.
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.work.assign(kCluster.size(), 0.0);
    rig.work[0] = 0.6;
    rig.work[2] = 0.8;
    KrylovPlan plan;
    plan.tolerance = 0.0;  // never met: only the remainder can end a cycle
    plan.max_cycles = 3;
    KrylovSequencer seq{plan};
    rig.run(seq, 16);
    EXPECT_EQ(seq.cycle(), 3);
    EXPECT_EQ(rig.steps, (2 + 1 + 1) * plan.block_steps);
    EXPECT_NEAR(rig.work[0] * rig.work[0], 1.0, 1e-12);
}

TEST(KrylovSequencer, BeatsPlainPowerIterationAtEqualCost) {
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.work = generic_start(kCluster.size());
    rig.normalize();
    KrylovSequencer seq{KrylovPlan{}};
    rig.run(seq, 16);
    const double krylov_error = 1.0 - rig.work[0] * rig.work[0];

    DiagonalRig power;
    power.energies = kCluster;
    power.work = generic_start(kCluster.size());
    power.normalize();
    for (int s = 0; s < rig.steps; ++s) {
        power.one_step();
        power.normalize();
    }
    const double power_error = 1.0 - power.work[0] * power.work[0];
    EXPECT_LT(krylov_error * 10.0, power_error);
}

TEST(KrylovSequencer, DeflationLandsOnTheNextState) {
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.work = generic_start(kCluster.size());
    std::vector<double> ground(kCluster.size(), 0.0);
    ground[0] = 1.0;
    rig.lower.push_back(ground);
    KrylovSequencer seq{KrylovPlan{}};
    rig.run(seq, 16);
    EXPECT_LT(std::abs(rig.work[0]), 1e-12);
    EXPECT_GT(rig.work[1] * rig.work[1], 0.998);
    EXPECT_NEAR(seq.energy(), -15.36, 2e-3);
}

TEST(KrylovSequencer, ADeepLowerStateStaysOutUnderRoundOff) {
    // A core 12 Ha below the target regrows e^{12 * 0.5} per block from the
    // round-off of every step: projecting it out at each block end keeps
    // the Krylov vectors (and the answer) clean.
    DiagonalRig rig;
    rig.energies = {-27.5, -15.52, -15.36, -14.95, -14.63, -13.92,
                    -12.0, -8.0,   0.0,    30.0,   200.0};
    rig.noise = 1e-7;
    rig.work = generic_start(rig.energies.size());
    std::vector<double> core(rig.energies.size(), 0.0);
    core[0] = 1.0;
    rig.lower.push_back(core);
    KrylovPlan plan;
    plan.deflate_every = plan.block_steps;  // once per block
    KrylovSequencer seq{plan};
    rig.run(seq, 16);
    EXPECT_TRUE(seq.converged());
    EXPECT_LT(std::abs(rig.work[0]), 1e-12);
    EXPECT_GT(rig.work[1] * rig.work[1], 0.998);
    EXPECT_NEAR(seq.energy(), -15.52, 2e-3);
}

TEST(KrylovSequencer, StepsRespectTheBudgetAndTheDeflationPeriod) {
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.work = generic_start(kCluster.size());
    KrylovPlan plan;
    plan.block_steps = 100;
    plan.deflate_every = 32;
    KrylovSequencer seq{plan};
    rig.run(seq, 7);
    EXPECT_LE(rig.max_steps_command, 7);
    ASSERT_FALSE(rig.block_lengths.empty());
    for (int len : rig.block_lengths) {
        EXPECT_EQ(len, 100);
    }
    for (int gap : rig.deflate_gaps) {
        EXPECT_LE(gap, 32);
    }
}

std::vector<int> first_block(const std::vector<KrylovCommand>& log) {
    // Steps counts (> 0) and Deflates (0) from the first Store to the
    // first Reduce.
    std::vector<int> out;
    bool open = false;
    for (const KrylovCommand& c : log) {
        if (c.action == KrylovAction::Store) {
            open = true;
        } else if (c.action == KrylovAction::Reduce) {
            break;
        } else if (open) {
            out.push_back(c.action == KrylovAction::Steps ? c.count : 0);
        }
    }
    return out;
}

TEST(KrylovSequencer, ABlockDeflatesOnThePeriodAndAtItsEnd) {
    {
        DiagonalRig rig;
        rig.energies = kCluster;
        rig.work = generic_start(kCluster.size());
        KrylovPlan plan;
        plan.block_steps = 100;
        plan.deflate_every = 32;
        KrylovSequencer seq{plan};
        rig.run(seq, 1000);
        EXPECT_EQ(first_block(rig.log),
                  (std::vector<int>{32, 0, 32, 0, 32, 0, 4, 0}));
    }
    {
        // Block end on a period boundary: one Deflate there, not two.
        DiagonalRig rig;
        rig.energies = kCluster;
        rig.work = generic_start(kCluster.size());
        KrylovPlan plan;
        plan.block_steps = 64;
        plan.deflate_every = 32;
        KrylovSequencer seq{plan};
        rig.run(seq, 1000);
        EXPECT_EQ(first_block(rig.log), (std::vector<int>{32, 0, 32, 0}));
    }
    {
        // A budget below the period splits the Steps, not the cadence.
        DiagonalRig rig;
        rig.energies = kCluster;
        rig.work = generic_start(kCluster.size());
        KrylovPlan plan;
        plan.block_steps = 40;
        plan.deflate_every = 32;
        KrylovSequencer seq{plan};
        rig.run(seq, 20);
        EXPECT_EQ(first_block(rig.log),
                  (std::vector<int>{20, 12, 0, 8, 0}));
    }
}

TEST(KrylovSequencer, AnEigenvectorStartFinishesInOneBlock) {
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.work.assign(kCluster.size(), 0.0);
    rig.work[2] = 1.0;
    KrylovSequencer seq{KrylovPlan{}};
    rig.run(seq, 16);
    EXPECT_EQ(rig.steps, KrylovPlan{}.block_steps);
    EXPECT_TRUE(seq.converged());
    EXPECT_NEAR(seq.energy(), -14.95, 1e-9);
}

TEST(KrylovSequencer, AQuasiDegeneratePairEndsInsideThePair) {
    // 6 mHa apart, below what the residual tolerance resolves: the run ends
    // on a mixture of the two (a caller that needs the members separates
    // them by symmetry, see Purify below).
    DiagonalRig rig;
    rig.energies = kPair;
    rig.work = generic_start(rig.energies.size());
    KrylovSequencer seq{KrylovPlan{}};
    rig.run(seq, 16);
    EXPECT_TRUE(seq.converged());
    EXPECT_EQ(seq.cycle(), 2);
    const double pair =
        rig.work[0] * rig.work[0] + rig.work[1] * rig.work[1];
    EXPECT_GT(pair, 1.0 - 1e-4);
    // The tolerance cannot tell the members apart: 2 tol / tau_block = 10 mHa.
    EXPECT_LT(rig.work[0] * rig.work[0], 0.999);
}

TEST(KrylovSequencer, APairFifteenMilliHartreeApartResolvesToItsLowerMember) {
    // Above 2 tol / tau_block = 10 mHa an even mixture of a pair no longer passes.
    // The residual RISES over the restart in which the Ritz vector slides
    // onto the lower member: a run must not be cut there.
    DiagonalRig rig;
    rig.energies = {-15.50, -15.485, -14.90, -14.60, -14.10, -13.70, -13.20,
                    -12.0,  -10.0,   -8.0,   0.0,    30.0,   200.0};
    rig.work = generic_start(rig.energies.size());
    KrylovSequencer seq{KrylovPlan{}};
    rig.run(seq, 16);
    EXPECT_TRUE(seq.converged());
    EXPECT_EQ(seq.cycle(), 3);
    EXPECT_GT(rig.work[0] * rig.work[0], 0.999);
}

TEST(KrylovSequencer, ARoundOffFloorAboveTheToleranceEndsAtTheCapUnconverged) {
    // Round-off in every step puts a floor under the residual. The run then
    // ends at the cycle cap and says so; what it holds is still the state.
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.noise = 1e-5;
    rig.work = generic_start(kCluster.size());
    KrylovPlan plan;
    plan.tolerance = 1e-9;
    KrylovSequencer seq{plan};
    rig.run(seq, 16);
    EXPECT_FALSE(seq.converged());
    EXPECT_FALSE(seq.failed());
    EXPECT_EQ(seq.cycle(), plan.max_cycles);
    EXPECT_GT(rig.work[0] * rig.work[0], 0.998);
}

TEST(KrylovSequencer, PurifyIsOffUnlessThePlanAsksForIt) {
    DiagonalRig rig;
    rig.energies = kCluster;
    rig.work = generic_start(kCluster.size());
    KrylovSequencer seq{KrylovPlan{}};
    rig.run(seq, 16);
    for (const KrylovAction a : rig.trace) {
        EXPECT_NE(a, KrylovAction::Purify);
    }
}

TEST(KrylovSequencer, PurifyRunsBeforeEveryRestartAndBeforeDone) {
    DiagonalRig rig;
    rig.energies = kPair;
    rig.sector.assign(kPair.size(), 0);
    rig.work = generic_start(kPair.size());
    KrylovPlan plan;
    plan.purify = true;
    plan.tolerance = 1e-12;  // never met: several restarts
    plan.max_cycles = 3;
    KrylovSequencer seq{plan};
    rig.run(seq, 16);
    int combines = 0;
    int purifies = 0;
    for (std::size_t i = 0; i < rig.trace.size(); ++i) {
        if (rig.trace[i] == KrylovAction::Combine) {
            ++combines;
            // Restart: Combine, Purify, Store. End: Combine, Deflate, Purify.
            ASSERT_LT(i + 2, rig.trace.size());
            const bool restart = rig.trace[i + 1] == KrylovAction::Purify &&
                                 rig.trace[i + 2] == KrylovAction::Store;
            const bool end = rig.trace[i + 1] == KrylovAction::Deflate &&
                             rig.trace[i + 2] == KrylovAction::Purify;
            EXPECT_TRUE(restart || end) << "after Combine #" << combines;
        }
        if (rig.trace[i] == KrylovAction::Purify) {
            ++purifies;
        }
    }
    EXPECT_EQ(combines, 3);
    EXPECT_EQ(purifies, 3);
    EXPECT_EQ(rig.trace.back(), KrylovAction::Purify);
}

TEST(KrylovSequencer, PurifyingTakesTheQuasiDegeneratePartnerOutOfTheSpace) {
    // The pair members sit in different symmetry sectors (as the e1u / e2g
    // ring pairs do on the D2h lattice): after the first restart the partner
    // is gone, and the run meets a tolerance the bare pair cannot.
    KrylovPlan plan;
    plan.tolerance = 2e-4;
    plan.max_cycles = 4;

    DiagonalRig bare;
    bare.energies = kPair;
    bare.sector.assign(kPair.size(), 0);
    bare.work = generic_start(kPair.size());
    KrylovSequencer s0{plan};
    bare.run(s0, 16);

    DiagonalRig pure;
    pure.energies = kPair;
    pure.sector.assign(kPair.size(), 0);
    pure.sector[1] = 1;  // the partner
    pure.sector[3] = 1;
    pure.work = generic_start(kPair.size());
    plan.purify = true;
    KrylovSequencer s1{plan};
    pure.run(s1, 16);

    EXPECT_TRUE(s1.converged());
    EXPECT_LE(s1.cycle(), 3);
    const double member = std::max(pure.work[0] * pure.work[0],
                                   pure.work[1] * pure.work[1]);
    EXPECT_GT(member, 1.0 - 1e-6);
    EXPECT_LT(pure.steps, bare.steps);
}

// ||U x - theta x|| / theta of the rig's work vector at its own Rayleigh
// quotient theta, U = one block.
double propagator_residual(const DiagonalRig& rig, double tau) {
    double theta = 0.0;
    double norm = 0.0;
    for (std::size_t i = 0; i < rig.work.size(); ++i) {
        const double w = rig.work[i] * rig.work[i];
        theta += w * std::exp(-rig.energies[i] * tau);
        norm += w;
    }
    theta /= norm;
    double r = 0.0;
    for (std::size_t i = 0; i < rig.work.size(); ++i) {
        const double d = std::exp(-rig.energies[i] * tau) - theta;
        r += rig.work[i] * rig.work[i] * d * d;
    }
    return std::sqrt(r / norm) / theta;
}

// An exact state of sector 0 carrying 6 % of a sector-1 pair that sits 6 mHa
// either side of it (tau_block = 0.5): the mixture's residual is
// 3e-3 sqrt(0.06) = 7.3e-4, the pair part's own is 3e-3. Purify keeps the
// light sector (as a lowest-<H> pick can).
DiagonalRig light_sector_rig() {
    DiagonalRig rig;
    rig.energies = {-15.000, -15.006, -14.994};
    rig.sector = {0, 1, 1};
    rig.work = {std::sqrt(0.94), std::sqrt(0.03), std::sqrt(0.03)};
    rig.keep_sector = 1;
    return rig;
}

KrylovPlan light_sector_plan(double tolerance) {
    KrylovPlan plan;
    plan.purify = true;
    plan.tolerance = tolerance;
    return plan;
}

TEST(KrylovSequencer, WhatPurificationKeepsIsMeasuredNotInferred) {
    // The mixture passes in one block; the 6 % of it that is kept does not.
    // The run goes on from the kept part and ends on a state.
    DiagonalRig rig = light_sector_rig();
    const KrylovPlan plan = light_sector_plan(1e-3);  // between the two
    KrylovSequencer seq{plan};
    rig.run(seq, 16);
    ASSERT_FALSE(rig.kept.empty());
    EXPECT_NEAR(rig.kept.front(), 0.06, 1e-9);
    EXPECT_TRUE(seq.converged());
    EXPECT_EQ(seq.cycle(), 2);
    EXPECT_LT(propagator_residual(rig, plan.block_steps * plan.step),
              plan.tolerance);
    EXPECT_GT(rig.work[1] * rig.work[1], 1.0 - 1e-9);  // the lower member
}

TEST(KrylovSequencer, AKeptPartThatWouldPassIsStillMeasured) {
    // Tolerance above both residuals: one more block on the kept part, and
    // the residual reported is that block's.
    DiagonalRig rig = light_sector_rig();
    const KrylovPlan plan = light_sector_plan(5e-3);
    KrylovSequencer seq{plan};
    rig.run(seq, 16);
    EXPECT_TRUE(seq.converged());
    EXPECT_EQ(seq.cycle(), 2);
    EXPECT_EQ(rig.steps, 2 * plan.block_steps);
    EXPECT_NEAR(seq.ritz().residual,
                propagator_residual(rig, plan.block_steps * plan.step), 1e-9);
    EXPECT_GT(seq.ritz().residual, 2.9e-3);  // the pair part's, not 7.3e-4
}

TEST(KrylovSequencer, AtTheCapAKeptPartNobodyMeasuredIsNotConverged) {
    DiagonalRig rig = light_sector_rig();
    KrylovPlan plan = light_sector_plan(5e-3);  // even its bound would pass
    plan.max_cycles = 1;
    KrylovSequencer seq{plan};
    rig.run(seq, 16);
    EXPECT_TRUE(seq.done());
    EXPECT_FALSE(seq.converged());
    EXPECT_FALSE(seq.failed());
    EXPECT_EQ(seq.cycle(), 1);
    EXPECT_FALSE(seq.ritz().residual < 1.0);  // no pair for what is kept
}

TEST(KrylovSequencer, TheFinalPurifyKeepsTheVerdictOnlyForANearlyPureVector) {
    KrylovPlan plan = one_command_blocks();
    plan.purify = true;
    plan.tolerance = 0.5;
    {
        Script s{plan};  // 0.995 kept: the estimate stands, over sqrt(kept)
        s.open();
        s.column_to_final_purify(0.9, 0.3);
        s.seq.purified(0.995);
        EXPECT_TRUE(s.seq.done());
        EXPECT_TRUE(s.seq.converged());
        EXPECT_NEAR(s.seq.ritz().residual, (0.3 / 0.9) / std::sqrt(0.995),
                    1e-12);
    }
    {
        Script s{plan};  // round-off above a whole share is no discount
        s.open();
        s.column_to_final_purify(0.9, 0.3);
        s.seq.purified(1.0 + 1e-9);
        EXPECT_TRUE(s.seq.done());
        EXPECT_TRUE(s.seq.converged());
        EXPECT_DOUBLE_EQ(s.seq.ritz().residual, 0.3 / 0.9);
    }
    {
        Script s{plan};  // 0.98 kept: on from the kept part
        s.open();
        s.column_to_final_purify(0.9, 0.3);
        s.seq.purified(0.98);
        EXPECT_FALSE(s.seq.done());
        EXPECT_FALSE(s.seq.converged());
        ASSERT_EQ(s.action(), KrylovAction::Store);
        EXPECT_EQ(s.seq.column(), 0);
        EXPECT_EQ(s.seq.next(1000).column, 0);
        s.seq.stored();
        s.column_to_final_purify(0.95, 0.1);
        s.seq.purified(1.0);
        EXPECT_TRUE(s.seq.done());
        EXPECT_TRUE(s.seq.converged());
        EXPECT_EQ(s.seq.cycle(), 2);
        EXPECT_NEAR(s.seq.ritz().residual, 0.1 / 0.95, 1e-12);
    }
}

TEST(KrylovSequencer, ATraceKeptAfterABreakdownIsNotAState) {
    // Breakdown: the estimate collapses to ~0 while the vector keeps its
    // round-off. A projection that keeps only that trace holds noise;
    // 0 / sqrt(trace) would call it converged.
    KrylovPlan plan = one_command_blocks();
    plan.purify = true;
    Script s{plan};
    s.open();
    s.column_to_final_purify(0.9, 1e-30);
    s.seq.purified(1e-28);
    EXPECT_FALSE(s.seq.done());
    EXPECT_FALSE(s.seq.converged());
    EXPECT_EQ(s.action(), KrylovAction::Store);
}

TEST(KrylovSequencer, AnUnusableKeptShareEndsTheRunFailed) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    KrylovPlan plan = one_command_blocks();
    plan.purify = true;
    plan.tolerance = 0.5;
    // Not a number, not positive, or more than the whole vector.
    for (const double kept : {nan, inf, 0.0, -0.25, 4.0}) {
        Script s{plan};  // the result's purification
        s.open();
        s.column_to_final_purify(0.9, 0.3);
        s.seq.purified(kept);
        EXPECT_TRUE(s.seq.done()) << kept;
        EXPECT_TRUE(s.seq.failed()) << kept;
        EXPECT_FALSE(s.seq.converged()) << kept;
    }
    {
        plan.tolerance = 1e-6;
        Script s{plan};  // a restart's
        s.open();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{0.9}, 0.3);
        s.seq.reduced(std::vector<double>{0.0}, 1.0);
        ASSERT_EQ(s.action(), KrylovAction::Store);
        s.seq.stored();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{0.3, 0.8}, 0.2);
        s.seq.reduced(std::vector<double>{0.0, 0.0}, 1.0);
        ASSERT_EQ(s.action(), KrylovAction::Combine);
        s.seq.combined();
        ASSERT_EQ(s.action(), KrylovAction::Purify);
        s.seq.purified(nan);
        EXPECT_TRUE(s.seq.done());
        EXPECT_TRUE(s.seq.failed());
    }
}

TEST(KrylovSequencer, TheWorkVectorIsOrthogonalizedFromTheFirstReduceToCombine) {
    // What a caller may show or keep: the restart vector and its propagated
    // image, then the Ritz vector -- not what the Reduce passes leave.
    Script s{one_command_blocks()};
    EXPECT_FALSE(s.seq.orthogonalized());  // the seed
    s.open();
    EXPECT_FALSE(s.seq.orthogonalized());  // basis 0 under the propagator
    ASSERT_EQ(s.action(), KrylovAction::Steps);
    s.seq.steps_done(4, 0.0);
    EXPECT_FALSE(s.seq.orthogonalized());
    ASSERT_EQ(s.action(), KrylovAction::Deflate);
    s.seq.deflated(1.0);
    ASSERT_EQ(s.action(), KrylovAction::Reduce);
    EXPECT_TRUE(s.seq.orthogonalized());   // the Reduce in hand rewrites it
    s.seq.reduced(std::vector<double>{0.9}, 0.3);
    EXPECT_TRUE(s.seq.orthogonalized());
    s.seq.reduced(std::vector<double>{0.0}, 1.0);
    ASSERT_EQ(s.action(), KrylovAction::Store);  // column 1
    EXPECT_TRUE(s.seq.orthogonalized());
    s.seq.stored();
    s.block(4, 0.0, 1.0);
    EXPECT_TRUE(s.seq.orthogonalized());
    s.seq.reduced(std::vector<double>{0.3, 0.8}, 0.2);
    s.seq.reduced(std::vector<double>{0.0, 0.0}, 1.0);
    ASSERT_EQ(s.action(), KrylovAction::Combine);
    EXPECT_TRUE(s.seq.orthogonalized());   // until the Combine ran
    s.seq.combined();
    EXPECT_FALSE(s.seq.orthogonalized());  // the Ritz vector, a restart
    ASSERT_EQ(s.action(), KrylovAction::Store);
    s.seq.stored();
    EXPECT_FALSE(s.seq.orthogonalized());

    KrylovPlan plan = one_command_blocks();
    plan.deflate_every = 2;  // a deflation inside the block
    Script mid{plan};
    mid.open();
    ASSERT_EQ(mid.seq.next(1000).count, 2);
    mid.seq.steps_done(2, 0.0);
    ASSERT_EQ(mid.action(), KrylovAction::Deflate);
    mid.seq.deflated(1.0);
    EXPECT_FALSE(mid.seq.orthogonalized());  // still basis 0's image
    ASSERT_EQ(mid.action(), KrylovAction::Steps);
    mid.seq.steps_done(2, 0.0);
    mid.seq.deflated(1.0);
    EXPECT_TRUE(mid.seq.orthogonalized());
}

TEST(KrylovSequencer, AFailedRunKeepsWhatItSaysOfTheWorkVector) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    {
        Script s{one_command_blocks()};  // first pass: projections subtracted,
        s.open();                        // the norm did not read
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{0.9}, nan);
        ASSERT_TRUE(s.seq.failed());
        EXPECT_TRUE(s.seq.orthogonalized());
    }
    {
        Script s{one_command_blocks()};  // second pass
        s.open();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{0.9}, 0.3);
        s.seq.reduced(std::vector<double>{0.0}, nan);
        ASSERT_TRUE(s.seq.failed());
        EXPECT_TRUE(s.seq.orthogonalized());
    }
    {
        Script s{one_command_blocks()};  // a Combine that could not run
        s.open();
        s.block(4, 0.0, 1.0);
        s.seq.reduced(std::vector<double>{0.9}, 1e-30);
        s.seq.reduced(std::vector<double>{0.0}, 1.0);
        ASSERT_EQ(s.action(), KrylovAction::Combine);
        s.seq.fail();
        EXPECT_TRUE(s.seq.orthogonalized());
    }
    {
        Script s{one_command_blocks()};  // a step on the restart vector
        s.open();
        ASSERT_EQ(s.action(), KrylovAction::Steps);
        s.seq.steps_done(4, nan);
        ASSERT_TRUE(s.seq.failed());
        EXPECT_FALSE(s.seq.orthogonalized());
    }
    {
        KrylovPlan plan = one_command_blocks();  // the result's deflation
        plan.tolerance = 0.5;
        Script s{plan};
        s.open();
        s.column_to_final_deflate(0.9, 0.3);
        s.seq.deflated(nan);
        ASSERT_TRUE(s.seq.failed());
        EXPECT_FALSE(s.seq.orthogonalized());
    }
}

TEST(KrylovSequencer, WhatTheFinalDeflationKeepsIsMeasuredToo) {
    // The lower states leave the Ritz vector after its residual was read:
    // the final Purify's rule, on the share norm^2.
    KrylovPlan plan = one_command_blocks();
    plan.tolerance = 0.5;
    {
        Script s{plan};  // 0.995 kept: the estimate stands, over the norm
        s.open();
        s.column_to_final_deflate(0.9, 0.3);
        s.seq.deflated(std::sqrt(0.995));
        EXPECT_TRUE(s.seq.done());
        EXPECT_TRUE(s.seq.converged());
        EXPECT_NEAR(s.seq.ritz().residual, (0.3 / 0.9) / std::sqrt(0.995),
                    1e-12);
    }
    {
        Script s{plan};  // fp32 round-off above a unit norm is no discount
        s.open();
        s.column_to_final_deflate(0.9, 0.3);
        s.seq.deflated(1.0 + 1e-5);
        EXPECT_TRUE(s.seq.done());
        EXPECT_FALSE(s.seq.failed());
        EXPECT_TRUE(s.seq.converged());
        EXPECT_DOUBLE_EQ(s.seq.ritz().residual, 0.3 / 0.9);
    }
    {
        Script s{plan};  // 0.98 kept: on from what is left
        s.open();
        s.column_to_final_deflate(0.9, 0.3);
        s.seq.deflated(std::sqrt(0.98));
        EXPECT_FALSE(s.seq.done());
        EXPECT_FALSE(s.seq.converged());
        ASSERT_EQ(s.action(), KrylovAction::Store);
        s.seq.stored();
        s.column_to_final_deflate(0.95, 0.1);
        s.seq.deflated(1.0);
        EXPECT_TRUE(s.seq.done());
        EXPECT_TRUE(s.seq.converged());
        EXPECT_EQ(s.seq.cycle(), 2);
        EXPECT_NEAR(s.seq.ritz().residual, 0.1 / 0.95, 1e-12);
    }
}

TEST(KrylovSequencer, AKeptPartPricedPastTheToleranceIsMeasuredInOneMoreCycle) {
    // The estimate 0.3333 passes 0.334; over sqrt(0.995) it is 0.33417.
    for (const bool purify : {false, true}) {
        SCOPED_TRACE(purify);
        KrylovPlan plan = one_command_blocks();
        plan.tolerance = 0.334;
        plan.purify = purify;
        Script s{plan};
        s.open();
        if (purify) {
            s.column_to_final_purify(0.9, 0.3);
            s.seq.purified(0.995);
        } else {
            s.column_to_final_deflate(0.9, 0.3);
            s.seq.deflated(std::sqrt(0.995));
        }
        EXPECT_FALSE(s.seq.done());
        EXPECT_FALSE(s.seq.failed());
        EXPECT_FALSE(s.seq.converged());
        EXPECT_NEAR(s.seq.ritz().residual, (0.3 / 0.9) / std::sqrt(0.995),
                    1e-12);
        ASSERT_EQ(s.action(), KrylovAction::Store);
        EXPECT_EQ(s.seq.next(1000).column, 0);
    }
}

TEST(KrylovSequencer, ARestartFromTheKeptPartStartsAFreshCycle) {
    // Two columns, then a final deflation that keeps 98%: the next cycle is
    // at column 0 again, over an empty projected matrix.
    KrylovPlan plan = one_command_blocks();
    plan.tolerance = 0.3;
    Script s{plan};
    s.open();
    s.block(4, 0.0, 1.0);
    s.seq.reduced(std::vector<double>{0.9}, 0.3);  // 0.333: not there yet
    s.seq.reduced(std::vector<double>{0.0}, 1.0);
    ASSERT_EQ(s.action(), KrylovAction::Store);
    ASSERT_EQ(s.seq.next(1000).column, 1);
    s.seq.stored();
    s.block(4, 0.0, 1.0);
    s.seq.reduced(std::vector<double>{0.3, 0.5}, 0.01);
    s.seq.reduced(std::vector<double>{0.0, 0.0}, 1.0);
    ASSERT_EQ(s.action(), KrylovAction::Combine);  // the basis is full
    ASSERT_TRUE(s.seq.converged());
    s.seq.combined();
    ASSERT_EQ(s.action(), KrylovAction::Deflate);
    s.seq.deflated(std::sqrt(0.98));
    ASSERT_EQ(s.action(), KrylovAction::Store);
    ASSERT_EQ(s.seq.next(1000).column, 0);
    s.seq.stored();
    s.column_to_final_deflate(0.95, 0.1);
    EXPECT_NEAR(s.seq.ritz().theta, 0.95, 1e-12);  // one column, no old ones
    s.seq.deflated(1.0);
    EXPECT_TRUE(s.seq.done());
    EXPECT_TRUE(s.seq.converged());
    EXPECT_EQ(s.seq.cycle(), 2);
}

TEST(KrylovSequencer, AtTheCapWhatTheFinalDeflationLeftIsNotConverged) {
    // Breakdown: an estimate of ~0, and a deflation that leaves round-off.
    KrylovPlan plan = one_command_blocks();
    plan.tolerance = 0.5;
    plan.max_cycles = 1;
    Script s{plan};
    s.open();
    s.column_to_final_deflate(0.9, 1e-30);
    s.seq.deflated(1e-6);
    EXPECT_TRUE(s.seq.done());
    EXPECT_FALSE(s.seq.failed());
    EXPECT_FALSE(s.seq.converged());
    EXPECT_FALSE(s.seq.ritz().residual < 1.0);  // no pair for what is left
}

TEST(KrylovSequencer, APurifyAfterALossyFinalDeflationDoesNotRestoreTheVerdict) {
    KrylovPlan plan = one_command_blocks();
    plan.tolerance = 0.5;
    plan.purify = true;
    Script s{plan};
    s.open();
    s.column_to_final_deflate(0.9, 0.3);
    s.seq.deflated(0.5);  // a quarter kept
    ASSERT_EQ(s.action(), KrylovAction::Purify);  // the restart vector's sector
    s.seq.purified(1.0);
    EXPECT_FALSE(s.seq.done());
    EXPECT_FALSE(s.seq.converged());
    EXPECT_EQ(s.action(), KrylovAction::Store);
}

TEST(KrylovSequencer, AFinalDeflationThatGrowsAUnitVectorEndsTheRunFailed) {
    KrylovPlan plan = one_command_blocks();
    plan.tolerance = 0.5;
    // A Combine result that was not normalized; then a share of 1.0016
    // (the slack is on the share, not on the norm).
    for (const double norm : {1.01, 1.0008}) {
        SCOPED_TRACE(norm);
        Script s{plan};
        s.open();
        s.column_to_final_deflate(0.9, 0.3);
        s.seq.deflated(norm);
        EXPECT_TRUE(s.seq.done());
        EXPECT_TRUE(s.seq.failed());
        EXPECT_FALSE(s.seq.converged());
    }
}

// The same order of operations on a real split-operator propagator.
struct OscillatorRig {
    ses::Grid3D grid;
    std::vector<double> half_v;
    std::vector<double> kin;
    ses::Field3D work;
    std::vector<ses::Field3D> basis;
    std::vector<ses::Field3D> lower;

    OscillatorRig(const ses::Grid3D& g, const std::vector<double>& v, double dtau,
                  const ses::Field3D& start)
        : grid(g), work(start) {
        const ses::ImaginaryTimePropagator3D itp{g, v, dtau};
        half_v = itp.half_potential_weight();
        kin = itp.kinetic_weight();
    }

    double normalize() {
        const double n = std::sqrt(ses::norm_sq(work));
        if (n > 1e-300) {
            for (std::complex<double>& z : work.data()) {
                z = z / n;
            }
        }
        return n;
    }

    void weight(const std::vector<double>& w) {
        for (std::size_t i = 0; i < w.size(); ++i) {
            work.data()[i] = w[i] * work.data()[i];
        }
    }

    void subtract(const ses::Field3D& q, double c) {
        for (std::size_t i = 0; i < q.data().size(); ++i) {
            work.data()[i] = work.data()[i] - c * q.data()[i];
        }
    }

    void run(KrylovSequencer& seq, int budget) {
        int commands = 0;
        while (!seq.done()) {
            ASSERT_LT(++commands, 5000) << "the run does not end";
            const KrylovCommand cmd = seq.next(budget);
            switch (cmd.action) {
                case KrylovAction::Steps: {
                    double gain = 0.0;
                    for (int s = 0; s < cmd.count; ++s) {
                        weight(half_v);
                        ses::fft(work);
                        weight(kin);
                        ses::ifft(work);
                        weight(half_v);
                        gain += std::log(normalize());
                    }
                    seq.steps_done(cmd.count, gain);
                    break;
                }
                case KrylovAction::Deflate: {
                    for (const ses::Field3D& l : lower) {
                        subtract(l, ses::inner_product(l, work).real());
                    }
                    seq.deflated(normalize());
                    break;
                }
                case KrylovAction::Reduce: {
                    std::vector<double> c(static_cast<std::size_t>(cmd.column + 1));
                    for (int i = 0; i <= cmd.column; ++i) {
                        const ses::Field3D& q = basis[static_cast<std::size_t>(i)];
                        c[static_cast<std::size_t>(i)] =
                            ses::inner_product(q, work).real();
                        subtract(q, c[static_cast<std::size_t>(i)]);
                    }
                    seq.reduced(c, normalize());
                    break;
                }
                case KrylovAction::Store: {
                    if (basis.size() <= static_cast<std::size_t>(cmd.column)) {
                        basis.push_back(work);
                    } else {
                        basis[static_cast<std::size_t>(cmd.column)] = work;
                    }
                    seq.stored();
                    break;
                }
                case KrylovAction::Purify:
                    seq.purified(1.0);  // nothing to project here
                    break;
                case KrylovAction::Combine: {
                    const std::vector<double>& y = seq.ritz().y;
                    ses::Field3D x{grid};
                    for (std::size_t j = 0; j < y.size(); ++j) {
                        for (std::size_t i = 0; i < x.data().size(); ++i) {
                            x.data()[i] = x.data()[i] + y[j] * basis[j].data()[i];
                        }
                    }
                    work = x;
                    normalize();
                    seq.combined();
                    break;
                }
                case KrylovAction::Done:
                    break;
            }
        }
    }
};

TEST(KrylovOscillator3D, GroundThenDeflatedFirstExcitedState) {
    const ses::Grid1D axis{-8.0, 8.0, 32};
    const ses::Grid3D grid{axis, axis, axis};
    const std::vector<double> v =
        ses::harmonic_potential(grid, 1.0, ses::Vec3d{});
    // Off-centre, wrong width: every low state is in the seed.
    const ses::Field3D seed = ses::gaussian_wavepacket(
        grid, ses::Vec3d{0.7, -0.4, 0.3}, ses::Vec3d{1.6, 1.3, 1.9},
        ses::Vec3d{});
    KrylovPlan plan;
    plan.step = 0.01;
    plan.block_steps = 25;  // tau_block = 0.25
    plan.deflate_every = 8;
    plan.basis = 6;
    plan.tolerance = 1e-4;
    plan.max_cycles = 8;

    OscillatorRig ground{grid, v, plan.step, seed};
    KrylovSequencer s0{plan};
    ground.run(s0, 5);
    EXPECT_TRUE(s0.converged());
    EXPECT_NEAR(ses::mean_energy(ground.work, v), 1.5, 2e-3);
    EXPECT_NEAR(s0.energy(), 1.5, 2e-3);

    OscillatorRig excited{grid, v, plan.step, seed};
    excited.lower.push_back(ground.work);
    KrylovSequencer s1{plan};
    excited.run(s1, 5);
    EXPECT_LT(std::abs(ses::inner_product(ground.work, excited.work)), 1e-9);
    // Threefold-degenerate first shell: any member, energy 2.5.
    EXPECT_NEAR(ses::mean_energy(excited.work, v), 2.5, 5e-3);
}

TEST(JacobiEigen, DiagonalizesExtremeMagnitudeMatricesWithoutPrematureBreak) {
    for (const double s : {1.0e-170, 1.0e160}) {
        const ses::SymEigen e =
            ses::jacobi_eigen({2.0 * s, 1.0 * s, 1.0 * s, 2.0 * s}, 2);
        ASSERT_EQ(e.n, 2);
        EXPECT_NEAR(e.values[0], 1.0 * s, 1e-12 * s) << "s=" << s;
        EXPECT_NEAR(e.values[1], 3.0 * s, 1e-12 * s) << "s=" << s;
    }
}

TEST(KrylovSequencer, ScaledCoefficientOverflowEndsTheRunFailed) {
    Script s{one_command_blocks()};
    s.open();
    // scale = exp(709) is finite (~8.2e307), but 10 * scale overflows to +Inf.
    s.block(4, 709.0, 1.0);
    s.seq.reduced(std::vector<double>{10.0}, 1.0);
    s.seq.reduced(std::vector<double>{0.0}, 1.0);
    EXPECT_TRUE(s.seq.done());
    EXPECT_TRUE(s.seq.failed());
    EXPECT_FALSE(s.seq.converged());
}

}  // namespace
