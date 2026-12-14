// Photon loss of the 3D isotropic oscillator. On the grid: a_q lowers one
// quantum, e^{-theta N} damps, <N> counts, each against closed forms at two
// trap frequencies (at w = 1 a misplaced w is invisible). In the algebra of
// number states: the statistics of photon_loss_interval.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <vector>

import ses.emission;
import ses.field;
import ses.grid;
import ses.ladder;
import ses.oscillator3d;
import ses.vec;
import ses.wavepacket;

namespace {

using Complex = std::complex<double>;

// ---- the operators on the grid ----

class Oscillator3dOmega : public ::testing::TestWithParam<double> {
  protected:
    double omega() const { return GetParam(); }
    // +-7 lengths 1/sqrt(w): edge and Nyquist tails alike, ~1e-11.
    ses::Grid1D axis() const {
        const double half = 7.0 / std::sqrt(omega());
        return ses::Grid1D{-half, half, 32};
    }
    ses::Grid3D grid() const { return {axis(), axis(), axis()}; }
    // |n_x, n_y, n_z>
    ses::Field3D number_state(int nx, int ny, int nz) const {
        const ses::Field1D x = ses::ho_eigenstate(axis(), omega(), nx);
        const ses::Field1D y = ses::ho_eigenstate(axis(), omega(), ny);
        const ses::Field1D z = ses::ho_eigenstate(axis(), omega(), nz);
        ses::Field3D f{grid()};
        ses::for_each_cell(grid(), [&](int i, int j, int k) {
            f(i, j, k) = x[i] * y[j] * z[k];
        });
        return f;
    }
    // a_q |alpha> = alpha_q |alpha>, up to a phase on the state.
    ses::Field3D coherent(const std::array<Complex, 3>& alpha) const {
        const double sigma = 1.0 / std::sqrt(2.0 * omega());
        const double at = std::sqrt(2.0 / omega());
        const double kick = std::sqrt(2.0 * omega());
        return ses::gaussian_wavepacket(
            grid(),
            ses::Vec3d{at * alpha[0].real(), at * alpha[1].real(),
                       at * alpha[2].real()},
            ses::Vec3d{sigma, sigma, sigma},
            ses::Vec3d{kick * alpha[0].imag(), kick * alpha[1].imag(),
                       kick * alpha[2].imag()});
    }
};

const std::array<Complex, 3> kAlpha{Complex{1.1, 0.4}, Complex{-0.6, 0.9},
                                    Complex{0.3, -0.7}};
double mean_n(const std::array<Complex, 3>& a) {
    return std::norm(a[0]) + std::norm(a[1]) + std::norm(a[2]);
}

// ||f - c g||, f and g on one grid.
double distance(const ses::Field3D& f, Complex c, const ses::Field3D& g) {
    ses::Field3D d = f;
    for (std::size_t i = 0; i < d.data().size(); ++i) {
        d.data()[i] -= c * g.data()[i];
    }
    return std::sqrt(ses::norm_sq(d));
}

TEST_P(Oscillator3dOmega, LoweringTakesOneQuantumFromEachAxis) {
    // c . a |2, 1, 1> = c_x sqrt2 |1, 1, 1> + c_y |2, 0, 1> + c_z |2, 1, 0>
    const ses::DipoleMatrixElement c{
        Complex{0.5, 0.1}, Complex{-0.3, 0.6}, Complex{0.2, -0.4}};
    ses::Field3D got = number_state(2, 1, 1);
    ses::lower_quantum(got, omega(), c);
    ses::Field3D want = number_state(1, 1, 1);
    const ses::Field3D y = number_state(2, 0, 1);
    const ses::Field3D z = number_state(2, 1, 0);
    for (std::size_t i = 0; i < want.data().size(); ++i) {
        want.data()[i] = std::sqrt(2.0) * c.x * want.data()[i] +
                         c.y * y.data()[i] + c.z * z.data()[i];
    }
    EXPECT_LT(distance(got, 1.0, want), 1e-7);

    ses::Field3D ground = number_state(0, 0, 0);
    ses::lower_quantum(ground, omega(), c);
    EXPECT_LT(std::sqrt(ses::norm_sq(ground)), 1e-7);
}

TEST_P(Oscillator3dOmega, ACoherentStateOnlyGetsItsAmplitude) {
    const ses::DipoleMatrixElement c{
        Complex{0.5, 0.1}, Complex{-0.3, 0.6}, Complex{0.2, -0.4}};
    const ses::Field3D psi = coherent(kAlpha);
    ses::Field3D got = psi;
    ses::lower_quantum(got, omega(), c);
    EXPECT_LT(distance(got, c.x * kAlpha[0] + c.y * kAlpha[1] + c.z * kAlpha[2],
                       psi),
              1e-6);
}

TEST_P(Oscillator3dOmega, MeanQuantaCountsThem) {
    EXPECT_NEAR(ses::mean_quanta(number_state(0, 0, 0), omega()), 0.0, 1e-8);
    ses::Field3D f = number_state(2, 1, 0);
    EXPECT_NEAR(ses::mean_quanta(f, omega()), 3.0, 1e-7);
    EXPECT_NEAR(ses::mean_quanta(coherent(kAlpha), omega()), mean_n(kAlpha),
                1e-6);
    // The norm divides out: 1/4 of |2, 1, 0>, 3/4 of |0, 0, 1>, twice over.
    const ses::Field3D g = number_state(0, 0, 1);
    for (std::size_t i = 0; i < f.data().size(); ++i) {
        f.data()[i] = f.data()[i] + std::sqrt(3.0) * g.data()[i];
    }
    EXPECT_NEAR(ses::mean_quanta(f, omega()), 1.5, 1e-7);
}

// e^{-theta N} |alpha> = e^{-<N>(1 - e^{-2 theta}) / 2} |alpha e^{-theta}>, in
// one go for any theta; its norm^2 is the chance of no photon.
TEST_P(Oscillator3dOmega, DampingIsExactForAnyLength) {
    for (const double theta : {0.01, 0.4, 3.0, 30.0}) {
        SCOPED_TRACE(theta);
        ses::Field3D got = coherent(kAlpha);
        ses::damp_quanta(got, omega(), theta);
        const double none =
            std::exp(-mean_n(kAlpha) * (1.0 - std::exp(-2.0 * theta)));
        EXPECT_NEAR(ses::norm_sq(got) / none, 1.0, 1e-6);
        std::array<Complex, 3> less = kAlpha;
        for (Complex& a : less) {
            a *= std::exp(-theta);
        }
        const ses::Field3D want = coherent(less);
        EXPECT_NEAR(std::norm(ses::inner_product(want, got)) / none, 1.0, 1e-6);

        ses::Field3D three = number_state(1, 0, 2);
        ses::damp_quanta(three, omega(), theta);
        EXPECT_LT(distance(three, std::exp(-3.0 * theta), number_state(1, 0, 2)),
                  1e-6);
    }
}

INSTANTIATE_TEST_SUITE_P(TrapFrequency, Oscillator3dOmega,
                         ::testing::Values(0.25, 1.0));

// A packet off the centre is nearer to its image across the edge than a box is
// long. At x = 10 of 20, |alpha|^2 = w x^2 / 2 = 12.5; 1.3 is about one step.
TEST(Oscillator3d, DampingKeepsAnOffCentrePacketInItsBox) {
    constexpr double kOmega = 0.25;
    const ses::Grid1D axis{-20.0, 20.0, 64};
    const double sigma = 1.0 / std::sqrt(2.0 * kOmega);
    const auto packet = [&](double x) {
        return ses::gaussian_wavepacket({axis, axis, axis},
                                        ses::Vec3d{x, 0.0, 0.0},
                                        ses::Vec3d{sigma, sigma, sigma},
                                        ses::Vec3d{});
    };
    for (const double theta : {1.3, 2.6}) {
        SCOPED_TRACE(theta);
        ses::Field3D got = packet(10.0);
        ses::damp_quanta(got, kOmega, theta);
        const double left = std::exp(6.25 * std::expm1(-2.0 * theta));
        EXPECT_LT(distance(got, left, packet(10.0 * std::exp(-theta))) / left,
                  1e-10);
    }
}

// 0s: <r^2> = 3 / 2w, <p^2> = 3w / 2. fp32 sums miss them either way, and the
// title must not show "-0.00"; a broken psi stays broken.
TEST(Oscillator3d, QuantaAreNeverNegative) {
    EXPECT_NEAR(ses::quanta_of(0.25, 10.0, 0.75), 1.25, 1e-14);
    EXPECT_FALSE(std::signbit(ses::quanta_of(0.25, 6.0 - 1e-8, 0.375)));
    EXPECT_TRUE(std::isnan(
        ses::quanta_of(0.25, std::numeric_limits<double>::quiet_NaN(), 0.375)));
}

// ---- the statistics, in number states ----

constexpr int kTop = 30;  // quanta on the axis of a coherent state

// psi = sum c |n_x, n_y, n_z>, exact under every operator.
class NumberStates {
  public:
    NumberStates(int nx, int ny, int nz) : axes_{nx, ny, nz}, c_(size()) {}

    Complex& at(int x, int y, int z) { return c_[index(x, y, z)]; }
    double norm() const {
        double n = 0.0;
        for (const Complex& a : c_) {
            n += std::norm(a);
        }
        return n;
    }
    double overlap(const NumberStates& o) const {
        Complex s{};
        for (std::size_t i = 0; i < c_.size(); ++i) {
            s += std::conj(o.c_[i]) * c_[i];
        }
        return std::norm(s) / (norm() * o.norm());
    }

    // What ses::photon_loss_interval acts through.
    std::optional<double> quanta() {
        if (refuse()) {
            return std::nullopt;
        }
        double n = 0.0;
        each([&](int x, int y, int z) {
            n += (x + y + z) * std::norm(at(x, y, z));
        });
        return n / norm();
    }
    bool hold() {
        ++holds;
        return !refuse();
    }
    bool damp(double theta) {
        if (refuse()) {
            return false;
        }
        each([&](int x, int y, int z) {
            at(x, y, z) *= std::exp(-theta * (x + y + z));
        });
        return true;
    }
    bool keep() {
        kept_ = c_;
        const double s = 1.0 / std::sqrt(norm());
        for (Complex& a : kept_) {
            a *= s;
        }
        return !refuse();
    }
    std::optional<double> lower(const ses::DipoleMatrixElement& e) {
        if (refuse()) {
            return std::nullopt;
        }
        c_ = kept_;
        NumberStates from = *this;
        each([&](int x, int y, int z) {
            Complex s{};
            if (x < axes_[0]) {
                s += e.x * std::sqrt(x + 1.0) * from.at(x + 1, y, z);
            }
            if (y < axes_[1]) {
                s += e.y * std::sqrt(y + 1.0) * from.at(x, y + 1, z);
            }
            if (z < axes_[2]) {
                s += e.z * std::sqrt(z + 1.0) * from.at(x, y, z + 1);
            }
            at(x, y, z) = s;
        });
        return norm();
    }

    int steps_until_refusal = -1;  // < 0: never
    int holds = 0;

  private:
    std::size_t size() const {
        return static_cast<std::size_t>((axes_[0] + 1) * (axes_[1] + 1) *
                                        (axes_[2] + 1));
    }
    std::size_t index(int x, int y, int z) const {
        return static_cast<std::size_t>(
            x + (axes_[0] + 1) * (y + (axes_[1] + 1) * z));
    }
    template <class Body>
    void each(Body&& body) const {
        for (int z = 0; z <= axes_[2]; ++z) {
            for (int y = 0; y <= axes_[1]; ++y) {
                for (int x = 0; x <= axes_[0]; ++x) {
                    body(x, y, z);
                }
            }
        }
    }
    bool refuse() { return steps_until_refusal >= 0 && steps_until_refusal-- == 0; }

    std::array<int, 3> axes_;  // quanta each axis holds
    std::vector<Complex> c_;
    std::vector<Complex> kept_;
};

struct Uniform {
    std::mt19937 rng{20261214};
    std::uniform_real_distribution<double> u{0.0, 1.0};
    double operator()() { return u(rng); }
};

constexpr double kGamma = 0.07;

// Each of three quanta leaves on its own with probability 1 - e^{-gamma T}: a
// binomial count, whether T is one interval or twelve.
TEST(PhotonLoss, EveryQuantumLeavesOnItsOwn) {
    constexpr double kT = 12.0;
    constexpr int kRuns = 20000;
    const double p = -std::expm1(-kGamma * kT);
    for (const int pieces : {1, 12}) {
        SCOPED_TRACE(pieces);
        Uniform u;
        std::array<int, 4> seen{};
        for (int run = 0; run < kRuns; ++run) {
            NumberStates psi(1, 1, 1);
            psi.at(1, 1, 1) = 1.0;
            std::size_t photons = 0;
            for (int i = 0; i < pieces; ++i) {
                const auto got = ses::photon_loss_interval(
                    psi, kGamma, kT / pieces, std::ref(u));
                ASSERT_TRUE(got.has_value());
                photons += got->size();
            }
            ASSERT_LE(photons, 3u);
            ++seen[photons];
            EXPECT_NEAR(*psi.quanta(), 3.0 - static_cast<double>(photons),
                        1e-12);
        }
        const std::array<double, 4> choose{1.0, 3.0, 3.0, 1.0};
        for (int k = 0; k < 4; ++k) {
            const double want = choose[static_cast<std::size_t>(k)] *
                                std::pow(p, k) * std::pow(1.0 - p, 3 - k);
            EXPECT_NEAR(seen[static_cast<std::size_t>(k)], kRuns * want,
                        4.0 * std::sqrt(kRuns * want * (1.0 - want)))
                << k << " photons";
        }
    }
}

// A superposition of shells: the count is Poisson and whatever the record, the
// state is the coherent one of amplitude alpha e^{-gamma T / 2}.
TEST(PhotonLoss, ACoherentStateStaysCoherentWhateverTheRecord) {
    constexpr double kT = 9.0;
    constexpr int kRuns = 4000;
    const double alpha = std::sqrt(2.0);
    const auto coherent = [](double a) {
        NumberStates s(kTop, 0, 0);
        double c = std::exp(-0.5 * a * a);
        for (int n = 0; n <= kTop; ++n) {
            s.at(n, 0, 0) = c;
            c *= a / std::sqrt(n + 1.0);
        }
        return s;
    };
    const NumberStates want = coherent(alpha * std::exp(-0.5 * kGamma * kT));
    Uniform u;
    double sum = 0.0;
    double squares = 0.0;
    for (int run = 0; run < kRuns; ++run) {
        NumberStates psi = coherent(alpha);
        const auto got =
            ses::photon_loss_interval(psi, kGamma, kT, std::ref(u));
        ASSERT_TRUE(got.has_value());
        const double k = static_cast<double>(got->size());
        sum += k;
        squares += k * k;
        ASSERT_GT(psi.overlap(want), 1.0 - 1e-7);
    }
    const double mean = -alpha * alpha * std::expm1(-kGamma * kT);
    const double variance = squares / kRuns - (sum / kRuns) * (sum / kRuns);
    EXPECT_NEAR(sum / kRuns, mean, 4.0 * std::sqrt(mean / kRuns));
    EXPECT_NEAR(variance / mean, 1.0, 0.1);
}

// The photon's direction and spin are those of the dipole that emitted it:
// 1 - n_z^2 from |0, 0, 1>; and from the m = +1 orbit <helicity n_z> = 1/2,
// the photon's half of the hbar the state gives up.
TEST(PhotonLoss, ThePhotonRemembersItsDipole) {
    constexpr int kRuns = 20000;
    constexpr double kLong = 400.0;  // gamma T = 28: the quantum leaves
    Uniform u;
    double along_z = 0.0;
    double spin_z = 0.0;
    for (int run = 0; run < kRuns; ++run) {
        NumberStates pz(0, 0, 1);
        pz.at(0, 0, 1) = 1.0;
        const auto a = ses::photon_loss_interval(pz, kGamma, kLong, std::ref(u));
        ASSERT_TRUE(a && a->size() == 1u);
        along_z += a->front().n.z * a->front().n.z;

        NumberStates orbit(1, 1, 0);
        orbit.at(1, 0, 0) = std::sqrt(0.5);
        orbit.at(0, 1, 0) = Complex{0.0, std::sqrt(0.5)};
        const auto b =
            ses::photon_loss_interval(orbit, kGamma, kLong, std::ref(u));
        ASSERT_TRUE(b && b->size() == 1u);
        spin_z += b->front().helicity * b->front().n.z;
    }
    EXPECT_NEAR(along_z / kRuns, 0.2, 0.01);
    EXPECT_NEAR(spin_z / kRuns, 0.5, 0.01);
}

// Two quanta on one axis: the jump keeps the superposition the photon left
// undecided, (|2,0,0> + |0,2,0>)/sqrt2 -> e_x* |1,0,0> + e_y* |0,1,0>.
TEST(PhotonLoss, TheJumpIsTheOperatorOfThePhotonSeen) {
    Uniform u;
    int checked = 0;
    for (int run = 0; run < 400 && checked < 100; ++run) {
        NumberStates psi(2, 2, 0);
        psi.at(2, 0, 0) = std::sqrt(0.5);
        psi.at(0, 2, 0) = std::sqrt(0.5);
        const auto got = ses::photon_loss_interval(psi, kGamma, 6.0, std::ref(u));
        ASSERT_TRUE(got.has_value());
        if (got->size() != 1u) {
            continue;
        }
        ++checked;
        const ses::DipoleMatrixElement e =
            ses::helicity_vector(got->front().n, got->front().helicity);
        NumberStates want(2, 2, 0);
        want.at(1, 0, 0) = std::conj(e.x);
        want.at(0, 1, 0) = std::conj(e.y);
        EXPECT_NEAR(psi.overlap(want), 1.0, 1e-9);
    }
    EXPECT_EQ(checked, 100);
}

// The ground state has nothing to lose: one look, no draw, psi untouched.
TEST(PhotonLoss, TheGroundStateIsLeftAlone) {
    NumberStates ground(1, 1, 1);
    ground.at(0, 0, 0) = 1.0;
    int draws = 0;
    const auto got = ses::photon_loss_interval(ground, kGamma, 1000.0, [&] {
        ++draws;
        return 0.5;
    });
    ASSERT_TRUE(got.has_value());
    EXPECT_TRUE(got->empty());
    EXPECT_EQ(draws, 0);
    EXPECT_EQ(ground.holds, 0);
    EXPECT_EQ(std::norm(ground.at(0, 0, 0)), 1.0);
}

// A refused step ends the interval without a result. hold() comes before the
// first change that more steps follow, so the caller can put psi back; a lone
// damping needs none.
TEST(PhotonLoss, ARefusedStepIsNoInterval) {
    const auto fresh = [] {
        NumberStates psi(1, 1, 1);
        psi.at(1, 1, 1) = 1.0;
        return psi;
    };
    const auto steps = [&](double dt) {
        constexpr int kFar = 1 << 20;
        NumberStates psi = fresh();
        psi.steps_until_refusal = kFar;
        Uniform u;
        EXPECT_TRUE(ses::photon_loss_interval(psi, kGamma, dt, std::ref(u)));
        return kFar - psi.steps_until_refusal;
    };
    const int all = steps(400.0);
    ASSERT_GT(all, 12);
    for (int nth = 0; nth < all; ++nth) {
        SCOPED_TRACE(nth);
        NumberStates psi = fresh();
        psi.steps_until_refusal = nth;
        Uniform u;
        EXPECT_FALSE(ses::photon_loss_interval(psi, kGamma, 400.0, std::ref(u)));
        EXPECT_EQ(psi.holds, nth == 0 ? 0 : 1);
    }
    NumberStates quiet = fresh();
    Uniform u;
    const auto got = ses::photon_loss_interval(quiet, kGamma, 1e-6, std::ref(u));
    ASSERT_TRUE(got && got->empty());
    EXPECT_EQ(quiet.holds, 0);
}

}  // namespace
