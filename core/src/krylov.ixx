module;
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>
export module ses.krylov;

// Restarted Lanczos (Krylov-Ritz) for the dominant eigenpair of a real
// symmetric positive operator U known only by its action; U = e^{-H tau}
// makes "dominant" the lowest E. Vector algebra stays with the caller (CPU
// fields or GPU buffers): this module owns the projected matrix, the small
// eigenproblem and the order of operations. Contract: tests/krylov_test.cpp.

export namespace ses {

// Symmetric n x n eigen-decomposition (cyclic Jacobi). values ascending;
// eigenvector k = column k of `vectors` (row-major), orthonormal.
struct SymEigen {
    int n = 0;
    std::vector<double> values;
    std::vector<double> vectors;

    double vec(int row, int k) const noexcept {
        return vectors[static_cast<std::size_t>(row * n + k)];
    }
};

inline SymEigen jacobi_eigen(std::vector<double> a, int n) {
    assert(n >= 1 && a.size() == static_cast<std::size_t>(n * n));
    const auto at = [n](std::vector<double>& m, int i, int j) -> double& {
        return m[static_cast<std::size_t>(i * n + j)];
    };
    std::vector<double> v(static_cast<std::size_t>(n * n), 0.0);
    for (int i = 0; i < n; ++i) {
        at(v, i, i) = 1.0;
    }
    double max_abs = 0.0;
    for (double x : a) {
        max_abs = std::max(max_abs, std::abs(x));
    }
    int scale_exp = 0;
    if (std::isfinite(max_abs) && max_abs > 0.0 &&
        (max_abs < 1.0e-100 || max_abs > 1.0e100)) {
        std::frexp(max_abs, &scale_exp);
        for (double& x : a) {
            x = std::ldexp(x, -scale_exp);
        }
    }
    constexpr int kMaxSweeps = 64;
    constexpr double kOffDiagonalFloor = 1e-30;  // off^2 / diag^2: done
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double off = 0.0;
        double diag = 0.0;
        for (int i = 0; i < n; ++i) {
            diag += at(a, i, i) * at(a, i, i);
            for (int j = i + 1; j < n; ++j) {
                off += at(a, i, j) * at(a, i, j);
            }
        }
        if (!std::isfinite(off) || !std::isfinite(diag) || off == 0.0 ||
            off <= kOffDiagonalFloor * diag) {
            break;
        }
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = at(a, p, q);
                if (apq == 0.0) {
                    continue;
                }
                // Rotation angle that zeroes a_pq (smaller root: stable).
                const double theta = (at(a, q, q) - at(a, p, p)) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) /
                                 (std::abs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (int k = 0; k < n; ++k) {
                    const double akp = at(a, k, p);
                    const double akq = at(a, k, q);
                    at(a, k, p) = c * akp - s * akq;
                    at(a, k, q) = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    const double apk = at(a, p, k);
                    const double aqk = at(a, q, k);
                    at(a, p, k) = c * apk - s * aqk;
                    at(a, q, k) = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = at(v, k, p);
                    const double vkq = at(v, k, q);
                    at(v, k, p) = c * vkp - s * vkq;
                    at(v, k, q) = s * vkp + c * vkq;
                }
            }
        }
    }
    std::vector<int> order(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        order[static_cast<std::size_t>(i)] = i;
    }
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        return at(a, x, x) < at(a, y, y);
    });
    SymEigen out;
    out.n = n;
    out.values.resize(static_cast<std::size_t>(n));
    out.vectors.resize(static_cast<std::size_t>(n * n));
    for (int k = 0; k < n; ++k) {
        const int src = order[static_cast<std::size_t>(k)];
        const double ev = at(a, src, src);
        out.values[static_cast<std::size_t>(k)] =
            scale_exp != 0 ? std::ldexp(ev, scale_exp) : ev;
        for (int i = 0; i < n; ++i) {
            out.vectors[static_cast<std::size_t>(i * n + k)] = at(v, i, src);
        }
    }
    return out;
}

// U = e^{-H tau}: E = -ln(theta) / tau.
inline double ritz_energy(double theta, double tau) noexcept {
    return -std::log(theta) / tau;
}

struct RitzPair {
    double theta = 0.0;     // dominant Ritz value of U (e^{-E tau} for e^{-H tau})
    std::vector<double> y;  // unit coefficients over the recorded basis
    // ||U x - theta x|| / theta; infinite = no usable pair.
    double residual = std::numeric_limits<double>::infinity();
};

// Projected matrix T_ij = <q_i|U|q_j> over an orthonormal Krylov basis,
// filled one column per operator application.
class KrylovRitz {
public:
    explicit KrylovRitz(int capacity)
        : m_(capacity), t_(static_cast<std::size_t>(capacity * capacity), 0.0) {
        assert(capacity >= 1);
    }

    bool full() const noexcept { return n_ == m_; }

    void reset() noexcept {
        n_ = 0;
        beta_ = 0.0;
        std::fill(t_.begin(), t_.end(), 0.0);
    }

    // Next column j (j = columns recorded so far): h[i] = <q_i|U q_j> for
    // i = 0..j; beta = norm of U q_j after those projections are removed.
    void record(std::span<const double> h, double beta) {
        assert(n_ < m_ && static_cast<int>(h.size()) == n_ + 1);
        for (int i = 0; i <= n_; ++i) {
            const double v = h[static_cast<std::size_t>(i)];
            t_[static_cast<std::size_t>(i * m_ + n_)] = v;
            t_[static_cast<std::size_t>(n_ * m_ + i)] = v;
        }
        beta_ = beta;
        ++n_;
    }

    RitzPair top() const {
        assert(n_ >= 1);
        std::vector<double> a(static_cast<std::size_t>(n_ * n_));
        for (int i = 0; i < n_; ++i) {
            for (int j = 0; j < n_; ++j) {
                a[static_cast<std::size_t>(i * n_ + j)] =
                    t_[static_cast<std::size_t>(i * m_ + j)];
            }
        }
        const SymEigen e = jacobi_eigen(std::move(a), n_);
        RitzPair r;
        r.theta = e.values[static_cast<std::size_t>(n_ - 1)];
        r.y.resize(static_cast<std::size_t>(n_));
        for (int i = 0; i < n_; ++i) {
            r.y[static_cast<std::size_t>(i)] = e.vec(i, n_ - 1);
        }
        // Sign convention: the start vector enters positively.
        if (r.y[0] < 0.0) {
            for (double& c : r.y) {
                c = -c;
            }
        }
        // U is positive: a theta <= 0 came from unusable input.
        if (std::isfinite(r.theta) && r.theta > 0.0 && std::isfinite(beta_)) {
            r.residual =
                std::abs(beta_ * r.y[static_cast<std::size_t>(n_ - 1)]) / r.theta;
        }
        return r;
    }

private:
    int m_;
    int n_ = 0;
    double beta_ = 0.0;
    std::vector<double> t_;
};

struct KrylovPlan {
    int basis = 6;            // Krylov vectors per restart cycle, >= 2
    int block_steps = 250;    // propagator steps per operator application
    int deflate_every = 64;   // lower-state projection period inside a block
    int max_cycles = 5;
    // Residual of U on the Ritz vector. For U = e^{-H tau} (tau = one block)
    // levels closer than ~2 tol / tau stay mixed (any mixture of them passes).
    double tolerance = 2.5e-3;
    // Caller projects each restart vector (and the result) onto one sector
    // of a symmetry of U: a quasi-degenerate partner of another sector leaves
    // the space.
    bool purify = false;
    double step = 0.002;        // dtau: tau_block = block_steps * step
};

enum class KrylovAction {
    Steps,    // run `count` propagator steps on the work vector
    Deflate,  // project the caller's lower states out, renormalize
    Reduce,   // Gram-Schmidt against basis 0..column, renormalize
    Store,    // work vector -> basis slot `column`
    Combine,  // work vector <- sum y_j basis_j, renormalized
    Purify,   // work vector <- one symmetry sector of it, renormalized
    Done,
};

struct KrylovCommand {
    KrylovAction action = KrylovAction::Done;
    int count = 0;   // Steps: how many, 1..budget
    int column = 0;  // Reduce / Store: basis index
};

// Order of operations for restarted Lanczos on a step-wise propagator. The
// caller executes each command on its vectors and reports back; one report
// per command. Work vector must be normalized by the caller after Deflate /
// Reduce / Combine (the reported norms are the pre-normalization ones).
// A report that is not a usable number ends the run failed(): nothing the
// caller holds is a state then.
class KrylovSequencer {
public:
    explicit KrylovSequencer(const KrylovPlan& plan)
        : plan_(plan), ritz_(plan.basis) {
        // basis 1 would restart from its own start vector for ever.
        assert(plan.basis >= 2 && plan.block_steps >= 1 &&
               plan.deflate_every >= 1 && plan.max_cycles >= 1);
    }

    bool done() const noexcept { return phase_ == Phase::Done; }
    bool failed() const noexcept { return failed_; }
    int cycle() const noexcept { return cycle_; }
    int column() const noexcept { return column_; }
    // True from a cycle's first Reduce until its Combine reports: the work
    // vector is what the projections leave, not a state to show or to keep.
    // A run that fails in between leaves it so.
    bool orthogonalized() const noexcept { return orthogonalized_; }
    // Ritz pair of the last solved block (valid once a column was recorded).
    // Once done: the residual bounds that of what the caller holds; infinite
    // = unmeasured.
    const RitzPair& ritz() const noexcept { return pair_; }
    // Of the split propagator: off <H> by its dtau^2 error.
    double energy() const noexcept {
        return ritz_energy(pair_.theta, plan_.block_steps * plan_.step);
    }
    bool converged() const noexcept { return pair_.residual < plan_.tolerance; }

    // budget >= 1: propagator steps the caller can still run this turn.
    KrylovCommand next(int budget) const noexcept {
        assert(budget >= 1);
        switch (phase_) {
            case Phase::Seed:
            case Phase::BlockDeflate:
            case Phase::FinalDeflate:
                return {.action = KrylovAction::Deflate, .column = column_};
            case Phase::Store:
                return {.action = KrylovAction::Store, .column = column_};
            case Phase::Steps: {
                const int until_deflate =
                    plan_.deflate_every - steps_in_block_ % plan_.deflate_every;
                const int left = plan_.block_steps - steps_in_block_;
                return {.action = KrylovAction::Steps,
                        .count = std::min({budget, until_deflate, left}),
                        .column = column_};
            }
            case Phase::Reduce:
            case Phase::Reduce2:
                return {.action = KrylovAction::Reduce, .column = column_};
            case Phase::Combine:
                return {.action = KrylovAction::Combine, .column = column_};
            case Phase::Purify:
            case Phase::FinalPurify:
                return {.action = KrylovAction::Purify, .column = column_};
            case Phase::Done:
                break;
        }
        return {};
    }

    // Steps: n executed, log_gain = ln(amplitude growth) summed over them.
    void steps_done(int n, double log_gain) noexcept {
        assert(phase_ == Phase::Steps);
        if (!std::isfinite(log_gain)) {
            fail();
            return;
        }
        steps_in_block_ += n;
        log_gain_ += log_gain;
        if (steps_in_block_ >= plan_.block_steps ||
            steps_in_block_ % plan_.deflate_every == 0) {
            phase_ = Phase::BlockDeflate;
        }
    }

    // Deflate: norm of the work vector after the projections, before the
    // caller renormalized it. The last one of a run acts on the unit Ritz
    // vector: norm^2 is the share it kept (priced as the final Purify's).
    void deflated(double norm) noexcept {
        if (!(std::isfinite(norm) && norm > 0.0)) {
            fail();
            return;
        }
        switch (phase_) {
            case Phase::Seed:
                phase_ = Phase::Store;  // basis 0 = the deflated seed
                break;
            case Phase::BlockDeflate:
                log_gain_ += std::log(norm);
                if (steps_in_block_ >= plan_.block_steps) {
                    phase_ = Phase::Reduce;
                    orthogonalized_ = true;  // from the Reduce in hand on
                } else {
                    phase_ = Phase::Steps;
                }
                break;
            case Phase::FinalDeflate: {
                const double share = norm * norm;
                if (share > 1.0 + kShareSlack) {
                    fail();  // a projection does not grow a unit vector
                    break;
                }
                price_kept(share);
                if (plan_.purify) {
                    phase_ = Phase::FinalPurify;
                } else {
                    settle();
                }
                break;
            }
            default:
                assert(false && "deflated() outside a Deflate command");
                fail();
                break;
        }
    }

    void stored() noexcept {
        assert(phase_ == Phase::Store);
        steps_in_block_ = 0;
        log_gain_ = 0.0;
        phase_ = Phase::Steps;
    }

    // Reduce: c[i] = <q_i|work> for i = 0..column (measured before each is
    // subtracted), remainder = norm left afterwards.
    void reduced(std::span<const double> c, double remainder) {
        assert(static_cast<int>(c.size()) == column_ + 1);
        const bool usable =
            std::isfinite(remainder) && remainder >= 0.0 &&
            std::all_of(c.begin(), c.end(),
                        [](double v) { return std::isfinite(v); });
        if (!usable) {
            fail();
            return;
        }
        switch (phase_) {
            case Phase::Reduce:
                coeff_.assign(c.begin(), c.end());
                remainder_ = remainder;
                phase_ = Phase::Reduce2;  // second pass: fp cancellation
                break;
            case Phase::Reduce2:
                // Second-pass coefficients are relative to the first remainder.
                for (std::size_t i = 0; i < coeff_.size(); ++i) {
                    coeff_[i] += remainder_ * c[i];
                }
                remainder_ *= remainder;
                record_column();
                break;
            default:
                assert(false && "reduced() outside a Reduce command");
                fail();
                break;
        }
    }

    // The residual is not monotone over restarts (it rises while the Ritz
    // vector slides onto the lower member of a close pair): only the
    // tolerance or the cycle cap ends a run.
    void combined() noexcept {
        assert(phase_ == Phase::Combine);
        orthogonalized_ = false;  // the work vector is the Ritz vector
        ++cycle_;
        if (converged() || cycle_ >= plan_.max_cycles) {
            phase_ = Phase::FinalDeflate;
            return;
        }
        // Restart from the Ritz vector (one sector of it when purifying).
        begin_cycle(plan_.purify ? Phase::Purify : Phase::Store);
    }

    // Purify: kept = |P v|^2 / |v|^2 of the sector projection P, in (0, 1].
    void purified(double kept) noexcept {
        if (!(kept > 0.0 && kept <= 1.0 + kShareSlack)) {
            fail();
            return;
        }
        switch (phase_) {
            case Phase::Purify:
                phase_ = Phase::Store;
                break;
            case Phase::FinalPurify:
                price_kept(kept);
                settle();
                break;
            default:
                assert(false && "purified() outside a Purify command");
                fail();
                break;
        }
    }

    // The caller could not execute a command.
    void fail() noexcept {
        failed_ = true;
        pair_.residual = std::numeric_limits<double>::infinity();
        phase_ = Phase::Done;
    }

private:
    enum class Phase {
        Seed, Store, Steps, BlockDeflate, Reduce, Reduce2, Combine, Purify,
        FinalDeflate, FinalPurify, Done,
    };
    static constexpr double kBreakdown = 1e-9;  // invariant subspace reached
    static constexpr double kNearlyPure = 0.99;  // share a no-op projection keeps
    // Round-off above a whole share (an fp32 caller's unit norm reads ~1e-6 off).
    static constexpr double kShareSlack = 1e-3;

    void begin_cycle(Phase first) noexcept {
        ritz_.reset();
        column_ = 0;
        phase_ = first;
    }

    // A final projection P kept `share` of the unit Ritz vector.
    // residual / sqrt(share) bounds the kept part (P commutes with U, same
    // theta) -- used only for share >= kNearlyPure. Below, the estimate does
    // not speak for what is kept: no pair.
    void price_kept(double share) noexcept {
        pair_.residual = share < kNearlyPure
                             ? std::numeric_limits<double>::infinity()
                             : pair_.residual / std::sqrt(std::min(share, 1.0));
    }

    // The last projection is in: done at the tolerance or the cap, else one
    // more cycle measures what is kept.
    void settle() noexcept {
        if (converged() || cycle_ >= plan_.max_cycles) {
            phase_ = Phase::Done;
        } else {
            begin_cycle(Phase::Store);
        }
    }

    void record_column() {
        const double scale = std::exp(log_gain_);
        for (double& v : coeff_) {
            v *= scale;
        }
        const double beta = scale * remainder_;
        const bool finite_col =
            std::isfinite(scale) && std::isfinite(beta) &&
            std::all_of(coeff_.begin(), coeff_.end(),
                        [](double v) { return std::isfinite(v); });
        // <q|U|q> > 0 for U = e^{-H tau}: anything else is a broken report.
        if (!(finite_col && coeff_.back() > 0.0)) {
            fail();
            return;
        }
        ritz_.record(coeff_, beta);
        pair_ = ritz_.top();
        const bool last = ritz_.full() || remainder_ < kBreakdown;
        if (last || converged()) {
            phase_ = Phase::Combine;
        } else {
            ++column_;
            phase_ = Phase::Store;
        }
    }

    KrylovPlan plan_;
    KrylovRitz ritz_;
    RitzPair pair_;
    Phase phase_ = Phase::Seed;
    int cycle_ = 0;
    int column_ = 0;
    int steps_in_block_ = 0;
    double log_gain_ = 0.0;
    double remainder_ = 0.0;
    bool failed_ = false;
    bool orthogonalized_ = false;
    std::vector<double> coeff_;
};

}  // namespace ses
