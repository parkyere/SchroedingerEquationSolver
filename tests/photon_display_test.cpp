// Photon display policy: streak helix (spatial screw sense = -helicity, the
// field's own: Re[(th + i lam ph) e^{i(ks - wt)}] = th cos - lam ph sin; comoving
// phase), constant display speed (Lyman-alpha = 2 s), flash 1/3 peak, and the
// 16-slot concurrent-flight pool. Contract for core/src/photon_display.ixx.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>
import ses.vec;
import ses.photon_display;

namespace {

using ses::Vec3d;

constexpr double kLymanAlpha = 0.375;  // 3/8 Ha, 2p -> 1s

// Flash: linear decay with the peak capped at 1/3 (full bright hurt the eye).

TEST(FlashIntensity, PeakIsOneThirdAndDecaysLinearly) {
    EXPECT_NEAR(ses::flash_intensity(25, 25), 1.0 / 3.0, 1e-12);
    EXPECT_NEAR(ses::flash_intensity(12, 24), 1.0 / 6.0, 1e-12);
    EXPECT_DOUBLE_EQ(ses::flash_intensity(0, 25), 0.0);
    EXPECT_DOUBLE_EQ(ses::flash_intensity(5, 0), 0.0);  // guard
}

// Flight pool: 16 concurrent streaks (3 overlapping 5-photon cascades);
// overflow evicts the most-spent.

TEST(PhotonFlightPool, CapacityCoversThreeOverlappingCascades) {
    EXPECT_EQ(ses::kMaxPhotonFlights, 16);  // 3 x 5-photon Yrast + margin
    ses::PhotonFlightPool pool;
    for (int i = 0; i < ses::kMaxPhotonFlights; ++i) {
        pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1}, kLymanAlpha, 120);
        EXPECT_EQ(pool.count(), i + 1);
    }
}

TEST(PhotonFlightPool, OverflowEvictsTheMostSpentFlight) {
    ses::PhotonFlightPool pool;
    // Tag flights by delta_e; ages diverge via interleaved advances.
    pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1}, 0.1, 100);
    for (int t = 0; t < 50; ++t) {
        pool.advance();  // flight 0.1 at progress 0.5
    }
    pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1}, 0.2, 100);
    for (int t = 0; t < 10; ++t) {
        pool.advance();  // 0.1 -> 0.6, 0.2 -> 0.1
    }
    for (int i = 2; i < ses::kMaxPhotonFlights; ++i) {
        // Filler tags out of the 0.x band (0.01*10 rounds to exactly 0.1).
        pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1},
                   10.0 + static_cast<double>(i), 100);
    }
    ASSERT_EQ(pool.count(), ses::kMaxPhotonFlights);
    // Overflow spawn: 0.1 is the most spent and must be the one evicted.
    pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1}, 0.5, 100);
    ASSERT_EQ(pool.count(), ses::kMaxPhotonFlights);
    bool saw_01 = false;
    bool saw_05 = false;
    for (int i = 0; i < pool.count(); ++i) {
        const ses::PhotonFlightPool::Flight* f = pool.active(i);
        ASSERT_NE(f, nullptr);
        saw_01 = saw_01 || f->delta_e == 0.1;
        saw_05 = saw_05 || f->delta_e == 0.5;
    }
    EXPECT_FALSE(saw_01);
    EXPECT_TRUE(saw_05);
}

// "Most spent" is the largest age / total, not the largest age: a young flight
// of a short streak is nearer its end than an old flight of a long one.
TEST(PhotonFlightPool, OverflowEvictsByFractionSpentNotByAge) {
    ses::PhotonFlightPool pool;
    pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1}, 0.1, 400);  // long
    for (int t = 0; t < 30; ++t) {
        pool.advance();
    }
    pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1}, 0.2, 40);  // short
    for (int t = 0; t < 30; ++t) {
        pool.advance();  // long: 60 / 400 = 0.15   short: 30 / 40 = 0.75
    }
    for (int i = 2; i < ses::kMaxPhotonFlights; ++i) {
        pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1},
                   10.0 + static_cast<double>(i), 100);
    }
    ASSERT_EQ(pool.count(), ses::kMaxPhotonFlights);
    pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1}, 0.5, 100);
    bool saw_long = false;
    bool saw_short = false;
    for (int i = 0; i < pool.count(); ++i) {
        const ses::PhotonFlightPool::Flight* f = pool.active(i);
        ASSERT_NE(f, nullptr);
        saw_long = saw_long || f->delta_e == 0.1;
        saw_short = saw_short || f->delta_e == 0.2;
    }
    EXPECT_TRUE(saw_long) << "the oldest flight is only 15% spent";
    EXPECT_FALSE(saw_short) << "the 75%-spent flight is the one to go";
}

TEST(PhotonFlightPool, AdvanceExpiresFlightsPastTheirTotal) {
    ses::PhotonFlightPool pool;
    pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, +1}, kLymanAlpha, 2);
    pool.spawn(ses::PhotonRecord{Vec3d{0.0, 0.0, 1.0}, -1}, kLymanAlpha, 120);
    pool.advance();
    pool.advance();
    EXPECT_EQ(pool.count(), 2);  // age == total: still drawn
    pool.advance();
    EXPECT_EQ(pool.count(), 1);  // short flight expired past its total
    const ses::PhotonFlightPool::Flight* f = pool.active(0);
    ASSERT_NE(f, nullptr);
    EXPECT_EQ(f->rec.helicity, -1);  // the long flight survives
}

// Flights live on the wall clock: the same elapsed ticks age them equally
// whether they come one per call, three per call (slow frames) or with idle
// calls in between (a display faster than the tick).
TEST(PhotonFlightPool, AgesByElapsedTicksNotByCalls) {
    const ses::PhotonRecord rec{Vec3d{0.0, 0.0, 1.0}, +1};
    ses::PhotonFlightPool even;
    ses::PhotonFlightPool slow;
    ses::PhotonFlightPool fast;
    for (ses::PhotonFlightPool* p : {&even, &slow, &fast}) {
        p->spawn(rec, kLymanAlpha, 120);
    }
    for (int t = 0; t < 60; ++t) {
        even.advance(1);
        slow.advance(t % 3 == 0 ? 3 : 0);
        fast.advance(0);
        fast.advance(1);
    }
    for (const ses::PhotonFlightPool* p : {&even, &slow, &fast}) {
        ASSERT_EQ(p->count(), 1);
        EXPECT_EQ(p->active(0)->age_frames, 60);
    }
    slow.advance(61);  // past the total in one jump
    EXPECT_EQ(slow.count(), 0);
}

// Photon streak: helix e^{i lambda k s} in the (theta_hat, phi_hat) frame,
// comoving phase (crests ride with the head), ~2 s wall flight, late fade.

TEST(PhotonStreak, FlightConstantsMatchTheUserSpec) {
    EXPECT_EQ(ses::kPhotonFlightTicks, 120);  // Lyman-alpha baseline: 2 s
    // Must exit the +-80 box even along the corner diagonal.
    EXPECT_GE(ses::kPhotonTravel, std::sqrt(3.0) * 80.0);
}

TEST(PhotonStreak, TravelAddsTheFourWavelengthTail) {
    for (const double de : {kLymanAlpha, 0.75, 0.0694}) {
        EXPECT_DOUBLE_EQ(ses::photon_travel(de),
                         ses::kPhotonTravel +
                             ses::kPhotonTurns *
                                 ses::photon_display_wavelength(de));
    }
}

TEST(PhotonStreak, LymanAlphaTwoSecondsOthersSameDisplaySpeed) {
    EXPECT_EQ(ses::photon_flight_frames(kLymanAlpha), ses::kPhotonFlightTicks);
    // Constant speed: frames scale with travel (round to whole frames).
    for (const double de : {0.75, 0.486, 0.0694}) {
        const double want = ses::kPhotonFlightTicks * ses::photon_travel(de) /
                            ses::photon_travel(kLymanAlpha);
        EXPECT_NEAR(ses::photon_flight_frames(de), want, 0.51) << de;
    }
    // Softer than Lyman-alpha flies farther -> lives longer; harder shorter.
    EXPECT_GT(ses::photon_flight_frames(0.0694), ses::kPhotonFlightTicks);
    EXPECT_LT(ses::photon_flight_frames(0.75), ses::kPhotonFlightTicks);
}

TEST(PhotonStreak, WavelengthIsInverseInEnergy) {
    EXPECT_DOUBLE_EQ(ses::photon_display_wavelength(kLymanAlpha), 25.0);
    EXPECT_DOUBLE_EQ(ses::photon_display_wavelength(0.75), 12.5);
}

TEST(PhotonStreak, AlphaHoldsThenFadesToZero) {
    EXPECT_DOUBLE_EQ(ses::photon_streak_alpha(0.0), 1.0);
    EXPECT_DOUBLE_EQ(ses::photon_streak_alpha(0.5), 1.0);
    EXPECT_LT(ses::photon_streak_alpha(0.95), ses::photon_streak_alpha(0.75));
    EXPECT_DOUBLE_EQ(ses::photon_streak_alpha(1.0), 0.0);
    double prev = 1.0;
    for (int i = 0; i <= 20; ++i) {
        const double a = ses::photon_streak_alpha(i / 20.0);
        EXPECT_LE(a, prev + 1e-12);
        prev = a;
    }
}

TEST(PhotonStreak, HelixTwistSenseFollowsHelicity) {
    const double de = kLymanAlpha;
    for (const int lam : {+1, -1}) {
        const ses::PhotonRecord ph{Vec3d{0.0, 0.0, 1.0}, lam};
        const auto v = ses::photon_streak_vertices(ph, de, 0.5);
        ASSERT_EQ(v.size(),
                  static_cast<std::size_t>(ses::kPhotonStreakPoints));
        const double sh = 0.5 * ses::photon_travel(de);
        const std::size_t body = v.size() - 1;
        double prev_s = -1.0;
        for (std::size_t i = 0; i < body; ++i) {
            const double s = v[i].z;  // n = z: axial coordinate
            EXPECT_GT(s, prev_s);
            prev_s = s;
            const double tr =
                std::sqrt(v[i].x * v[i].x + v[i].y * v[i].y);
            EXPECT_NEAR(tr, ses::kPhotonStreakRadius, 1e-9);
        }
        // Comoving phase: at the head s = sh the transverse is +R x_hat...
        const Vec3d& head = v[body - 1];
        EXPECT_NEAR(head.z, sh, 1e-9);
        EXPECT_NEAR(head.x, ses::kPhotonStreakRadius, 1e-9);
        EXPECT_NEAR(head.y, 0.0, 1e-9);
        // ...and the fully-unspooled tail start sits 4 whole turns behind:
        // same phase, same +R x_hat transverse.
        EXPECT_NEAR(v[0].z,
                    sh - ses::kPhotonTurns * ses::photon_display_wavelength(de),
                    1e-9);
        EXPECT_NEAR(v[0].x, ses::kPhotonStreakRadius, 1e-9);
        EXPECT_NEAR(v[0].y, 0.0, 1e-9);
        // Screw sense: along +n the field of helicity lam rotates th -> -lam ph
        // (a left-handed screw for lam = +1, which rotates right-handed in
        // TIME at a fixed point). The mirror image is the other helicity.
        for (std::size_t i = 0; i + 1 < body; ++i) {
            const double cross = v[i].x * v[i + 1].y - v[i].y * v[i + 1].x;
            EXPECT_LT(lam * cross, 0.0);
        }
    }
}

// Off the pole the helix lives in the (theta_hat, phi_hat) frame of the
// emission direction: transverse to n, radius R, phase 0 along theta_hat at
// the head, and the same screw sense about n as on the z axis -- also in the
// lower hemisphere, where a frame built from |n_z| would turn the other way.
TEST(PhotonStreak, TiltedDirectionsKeepTheFrameAndTheScrewSense) {
    const double de = kLymanAlpha;
    const double sh = 0.5 * ses::photon_travel(de);
    struct Dir {
        double theta;
        double phi;
    };
    for (const Dir d : {Dir{0.6, 0.9}, Dir{1.3, -2.2}, Dir{2.4, 0.4},
                        Dir{2.9, 3.0}, Dir{0.5 * std::numbers::pi, 1.0}}) {
        const Vec3d n{std::sin(d.theta) * std::cos(d.phi),
                      std::sin(d.theta) * std::sin(d.phi), std::cos(d.theta)};
        const Vec3d th{std::cos(d.theta) * std::cos(d.phi),
                       std::cos(d.theta) * std::sin(d.phi), -std::sin(d.theta)};
        for (const int lam : {+1, -1}) {
            const auto v =
                ses::photon_streak_vertices(ses::PhotonRecord{n, lam}, de, 0.5);
            ASSERT_EQ(v.size(),
                      static_cast<std::size_t>(ses::kPhotonStreakPoints));
            const std::size_t body = v.size() - 1;
            std::vector<Vec3d> tr(body);  // transverse parts
            double prev_s = -1.0;
            for (std::size_t i = 0; i < body; ++i) {
                const double s = ses::dot(v[i], n);
                EXPECT_GT(s, prev_s);
                prev_s = s;
                tr[i] = v[i] - s * n;
                EXPECT_NEAR(ses::length(tr[i]), ses::kPhotonStreakRadius, 1e-9)
                    << "theta " << d.theta << " phi " << d.phi;
            }
            // Head: axial sh, transverse +R theta_hat.
            EXPECT_NEAR(ses::dot(v[body - 1], n), sh, 1e-9);
            EXPECT_NEAR(ses::length(tr[body - 1] -
                                    ses::kPhotonStreakRadius * th),
                        0.0, 1e-9)
                << "theta " << d.theta << " phi " << d.phi;
            // Screw sense about n: -lam, as on the pole.
            for (std::size_t i = 0; i + 1 < body; ++i) {
                EXPECT_LT(lam * ses::dot(ses::cross(tr[i], tr[i + 1]), n), 0.0);
            }
            // Tip on the axis.
            const Vec3d tip = v.back();
            EXPECT_NEAR(ses::length(tip - ses::dot(tip, n) * n), 0.0, 1e-9);
        }
    }
}

// The drawn field is the sampled photon's own polarization,
// Re[e_lambda(n) e^{i k (s - s_head)}], poles included.
TEST(PhotonStreak, TheHelixIsTheSampledPolarizationVector) {
    const double de = kLymanAlpha;
    const double k = 2.0 * std::numbers::pi / ses::photon_display_wavelength(de);
    const double sh = 0.5 * ses::photon_travel(de);
    const double amp = std::sqrt(2.0) * ses::kPhotonStreakRadius;  // |Re e| = 1/sqrt 2
    for (const Vec3d& n : {Vec3d{0.0, 0.0, 1.0}, Vec3d{0.0, 0.0, -1.0},
                           Vec3d{0.36, 0.48, 0.8}, Vec3d{-0.8, 0.36, -0.48}}) {
        for (const int lam : {+1, -1}) {
            const auto v =
                ses::photon_streak_vertices(ses::PhotonRecord{n, lam}, de, 0.5);
            const auto e = ses::helicity_vector(n, lam);
            for (std::size_t i = 0; i + 1 < v.size(); ++i) {
                const double s = ses::dot(v[i], n);
                const std::complex<double> ph = std::polar(amp, k * (s - sh));
                const Vec3d want{(e.x * ph).real(), (e.y * ph).real(),
                                 (e.z * ph).real()};
                EXPECT_NEAR(ses::length(v[i] - s * n - want), 0.0, 1e-9)
                    << "n_z " << n.z << " lam " << lam << " i " << i;
            }
        }
    }
}

TEST(PhotonStreak, TipIsOnAxisAheadAndTailAnchorsAtTheNucleus) {
    const ses::PhotonRecord ph{Vec3d{0.0, 0.0, 1.0}, +1};
    // Early flight (head < tail length): still anchored at the nucleus.
    const auto early = ses::photon_streak_vertices(ph, kLymanAlpha, 0.1);
    ASSERT_FALSE(early.empty());
    EXPECT_NEAR(early.front().z, 0.0, 1e-9);
    // The tip is on-axis, strictly ahead of every body vertex.
    const Vec3d tip = early.back();
    EXPECT_NEAR(std::sqrt(tip.x * tip.x + tip.y * tip.y), 0.0, 1e-9);
    for (std::size_t i = 0; i + 1 < early.size(); ++i) {
        EXPECT_LT(early[i].z, tip.z);
    }
    // Full flight reaches past the wavelength-scaled travel.
    const auto done = ses::photon_streak_vertices(ph, kLymanAlpha, 1.0);
    ASSERT_FALSE(done.empty());
    EXPECT_GE(done.back().z, ses::photon_travel(kLymanAlpha));
}

// A vanishing photon energy unrolls an unbounded tail (lambda ~ 1/dE): the
// frame count must saturate, not overflow the int it is returned in (the
// overflow came back as 0 or a negative count).
TEST(PhotonStreak, AVanishingEnergySaturatesTheFlightFrames) {
    for (const double de : {1e-9, 1e-12, 1e-300}) {
        EXPECT_GT(ses::photon_flight_frames(de), ses::kPhotonFlightTicks) << de;
    }
    EXPECT_GE(ses::photon_flight_frames(1e-12), ses::photon_flight_frames(1e-9));
    EXPECT_EQ(ses::photon_flight_frames(1e-300), ses::photon_flight_frames(1e-200));
}

}  // namespace
