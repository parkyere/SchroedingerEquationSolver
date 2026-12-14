module;
#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <span>
#include <string_view>
#include <vector>
export module ses.scenario.manifold_spec;
import ses.measurement;


export namespace ses_shell {

enum StateIndex : int {
    kS1 = 0, kP2X = 1, kP2Y = 2, kP2Z = 3, kS2 = 4,
    k3S = 5, k3PX = 6, k3PY = 7, k3PZ = 8,
    k3DXY = 9, k3DYZ = 10, k3DZ0 = 11, k3DZX = 12, k3DX2Y2 = 13,
    k4S = 14, k4F0 = 26,
    k5S = 30,
    k6S = 55,
};
inline constexpr int kNumStates = 91;

// By l; spectroscopy skips j.
inline constexpr std::string_view kOrbitalLetters = "spdfghiklm";

// l, radial nodes k; n = l + k + 1.
struct RadialLevelSpec {
    int l;
    int k;
};
inline constexpr int kNumLevels = 21;
inline constexpr RadialLevelSpec kLevelSpec[] = {
    {0, 0}, {0, 1}, {1, 0}, {0, 2}, {1, 1}, {2, 0},
    {0, 3}, {1, 2}, {2, 1}, {3, 0},
    {0, 4}, {1, 3}, {2, 2}, {3, 1}, {4, 0},
    {0, 5}, {1, 4}, {2, 3}, {3, 2}, {4, 1}, {5, 0},
};

struct StateSpec {
    int level;  // index into kLevelSpec
    int l;
    int m;
    const char* name;
};
inline constexpr StateSpec kStateSpec[] = {
    {0, 0, 0, "1s"},
    {2, 1, 1, "2p_x"}, {2, 1, -1, "2p_y"}, {2, 1, 0, "2p_z"},
    {1, 0, 0, "2s"},
    {3, 0, 0, "3s"},
    {4, 1, 1, "3p_x"}, {4, 1, -1, "3p_y"}, {4, 1, 0, "3p_z"},
    {5, 2, -2, "3d_xy"}, {5, 2, -1, "3d_yz"}, {5, 2, 0, "3d_z2"},
    {5, 2, 1, "3d_zx"}, {5, 2, 2, "3d_x2y2"},
    {6, 0, 0, "4s"},
    {7, 1, 1, "4p_x"}, {7, 1, -1, "4p_y"}, {7, 1, 0, "4p_z"},
    {8, 2, -2, "4d_xy"}, {8, 2, -1, "4d_yz"}, {8, 2, 0, "4d_z2"},
    {8, 2, 1, "4d_zx"}, {8, 2, 2, "4d_x2y2"},
    {9, 3, -3, "4f_-3"}, {9, 3, -2, "4f_-2"}, {9, 3, -1, "4f_-1"},
    {9, 3, 0, "4f_0"}, {9, 3, 1, "4f_+1"}, {9, 3, 2, "4f_+2"},
    {9, 3, 3, "4f_+3"},
    {10, 0, 0, "5s"},
    {11, 1, 1, "5p_x"}, {11, 1, -1, "5p_y"}, {11, 1, 0, "5p_z"},
    {12, 2, -2, "5d_xy"}, {12, 2, -1, "5d_yz"}, {12, 2, 0, "5d_z2"},
    {12, 2, 1, "5d_zx"}, {12, 2, 2, "5d_x2y2"},
    {13, 3, -3, "5f_-3"}, {13, 3, -2, "5f_-2"}, {13, 3, -1, "5f_-1"},
    {13, 3, 0, "5f_0"}, {13, 3, 1, "5f_+1"}, {13, 3, 2, "5f_+2"},
    {13, 3, 3, "5f_+3"},
    {14, 4, -4, "5g_-4"}, {14, 4, -3, "5g_-3"}, {14, 4, -2, "5g_-2"},
    {14, 4, -1, "5g_-1"}, {14, 4, 0, "5g_0"}, {14, 4, 1, "5g_+1"},
    {14, 4, 2, "5g_+2"}, {14, 4, 3, "5g_+3"}, {14, 4, 4, "5g_+4"},
    {15, 0, 0, "6s"},
    {16, 1, 1, "6p_x"}, {16, 1, -1, "6p_y"}, {16, 1, 0, "6p_z"},
    {17, 2, -2, "6d_xy"}, {17, 2, -1, "6d_yz"}, {17, 2, 0, "6d_z2"},
    {17, 2, 1, "6d_zx"}, {17, 2, 2, "6d_x2y2"},
    {18, 3, -3, "6f_-3"}, {18, 3, -2, "6f_-2"}, {18, 3, -1, "6f_-1"},
    {18, 3, 0, "6f_0"}, {18, 3, 1, "6f_+1"}, {18, 3, 2, "6f_+2"},
    {18, 3, 3, "6f_+3"},
    {19, 4, -4, "6g_-4"}, {19, 4, -3, "6g_-3"}, {19, 4, -2, "6g_-2"},
    {19, 4, -1, "6g_-1"}, {19, 4, 0, "6g_0"}, {19, 4, 1, "6g_+1"},
    {19, 4, 2, "6g_+2"}, {19, 4, 3, "6g_+3"}, {19, 4, 4, "6g_+4"},
    {20, 5, -5, "6h_-5"}, {20, 5, -4, "6h_-4"}, {20, 5, -3, "6h_-3"},
    {20, 5, -2, "6h_-2"}, {20, 5, -1, "6h_-1"}, {20, 5, 0, "6h_0"},
    {20, 5, 1, "6h_+1"}, {20, 5, 2, "6h_+2"}, {20, 5, 3, "6h_+3"},
    {20, 5, 4, "6h_+4"}, {20, 5, 5, "6h_+5"},
};

// Every level holds each m = -l..l exactly once.
constexpr bool spec_consistent(std::span<const StateSpec> states,
                               std::span<const RadialLevelSpec> levels) {
    std::size_t capacity = 0;
    for (const RadialLevelSpec& lev : levels) {
        capacity += static_cast<std::size_t>(2 * lev.l + 1);
    }
    if (states.size() != capacity) {
        return false;
    }
    for (std::size_t i = 0; i < states.size(); ++i) {
        const StateSpec& s = states[i];
        if (s.level < 0 || static_cast<std::size_t>(s.level) >= levels.size() ||
            s.l != levels[static_cast<std::size_t>(s.level)].l ||
            s.m < -s.l || s.m > s.l) {
            return false;
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (states[j].level == s.level && states[j].m == s.m) {
                return false;
            }
        }
    }
    return true;
}

inline constexpr int state_n(int idx) {
    return kLevelSpec[kStateSpec[idx].level].l +
           kLevelSpec[kStateSpec[idx].level].k + 1;
}

// The level's -m slot (idx itself at m = 0).
inline constexpr int m_partner(int idx) {
    int j = 0;
    while (kStateSpec[j].level != kStateSpec[idx].level ||
           kStateSpec[j].m != -kStateSpec[idx].m) {
        ++j;
    }
    return j;
}

// Amplitudes over kStateSpec: on its real orbitals, or (signed) with slot i
// holding |n, l, m = kStateSpec[i].m>, the L_z eigenstate.
using ManifoldAmplitudes = std::array<std::complex<double>, kNumStates>;

inline ManifoldAmplitudes to_signed_m(const ManifoldAmplitudes& c) {
    ManifoldAmplitudes a = c;
    for (int i = 0; i < kNumStates; ++i) {
        if (kStateSpec[i].m <= 0) {
            continue;
        }
        const std::size_t cos_i = static_cast<std::size_t>(i);
        const std::size_t sin_i = static_cast<std::size_t>(m_partner(i));
        const ses::SignedM s = ses::signed_m_amplitudes(c[cos_i], c[sin_i]);
        a[cos_i] = s.plus;
        a[sin_i] = s.minus;
    }
    return a;
}

inline ManifoldAmplitudes from_signed_m(const ManifoldAmplitudes& a) {
    ManifoldAmplitudes c = a;
    for (int i = 0; i < kNumStates; ++i) {
        if (kStateSpec[i].m <= 0) {
            continue;
        }
        const std::size_t cos_i = static_cast<std::size_t>(i);
        const std::size_t sin_i = static_cast<std::size_t>(m_partner(i));
        const ses::RealPair plus = ses::pair_from_signed_m(a[cos_i], +1);
        const ses::RealPair minus = ses::pair_from_signed_m(a[sin_i], -1);
        c[cos_i] = plus.c_cos + minus.c_cos;
        c[sin_i] = plus.c_sin + minus.c_sin;
    }
    return c;
}

// Projection-index l cap.
inline constexpr int manifold_l_max() {
    int m = 0;
    for (const RadialLevelSpec& lev : kLevelSpec) {
        m = lev.l > m ? lev.l : m;
    }
    return m;
}
inline constexpr int kProjLMax = manifold_l_max();

// What a projective measurement resolves: |n, l, signed m>, or one of the three.
enum class MeasuredBasis { State, NShell, LTotal, MZ };
inline constexpr int kMOffset = kProjLMax;

// Outcome key of slot s: its index, n - 1, l, or m + kMOffset.
inline constexpr int outcome_key(MeasuredBasis b, int s) {
    switch (b) {
        case MeasuredBasis::State:
            return s;
        case MeasuredBasis::NShell:
            return state_n(s) - 1;
        case MeasuredBasis::LTotal:
            return kStateSpec[s].l;
        case MeasuredBasis::MZ:
            return kStateSpec[s].m + kMOffset;
    }
    return -1;
}

// Population a projection cannot tell from rounding (fp32).
inline constexpr double kPopNoiseFloor = 1e-4;
// 1 - |<sampled|grid>|^2 of the 1s at h = 0.625 (cusp): 0.0049 flushed, 0.0055
// relaxed. ~1/n^3 up the s states.
inline constexpr double kCuspMiss = 0.006;

// Born weight of every outcome, from SIGNED amplitudes; 1 - sum is the
// continuum's. Neither rounding nor what the sampled s orbitals miss of the
// grid's own is one.
inline std::vector<double> born_weights(MeasuredBasis basis,
                                        const ManifoldAmplitudes& amp) {
    std::array<double, kNumStates> pop{};
    std::array<double, kNumStates> miss{};
    for (int s = 0; s < kNumStates; ++s) {
        const std::size_t i = static_cast<std::size_t>(s);
        const int n = state_n(s);
        pop[i] = std::norm(amp[i]);
        miss[i] = kStateSpec[s].l == 0 ? kCuspMiss / (n * n * n) * pop[i] : 0.0;
    }
    const double tracked = std::accumulate(pop.begin(), pop.end(), 0.0);
    const double missable = std::accumulate(miss.begin(), miss.end(), 0.0);
    const double missed = std::clamp(1.0 - tracked, 0.0, missable);
    const double share = missable > 0.0 ? missed / missable : 0.0;
    const double sum = tracked + missed;
    const double scale =
        sum > 0.0 && 1.0 - sum <= kPopNoiseFloor ? 1.0 / sum : 1.0;
    std::vector<double> weight(kNumStates, 0.0);
    for (int s = 0; s < kNumStates; ++s) {
        const std::size_t i = static_cast<std::size_t>(s);
        weight[static_cast<std::size_t>(outcome_key(basis, s))] +=
            scale * (pop[i] + share * miss[i]);
    }
    return weight;
}

constexpr bool spec_is(int idx, int n, int l, int m) {
    return state_n(idx) == n && kStateSpec[idx].l == l && kStateSpec[idx].m == m;
}

// Sizes derived, then pinned: a short table would silently zero-fill.
static_assert(std::size(kLevelSpec) == kNumLevels);
static_assert(std::size(kStateSpec) == kNumStates);
// m_partner would run off an m-incomplete table.
static_assert(spec_consistent(kStateSpec, kLevelSpec));
// A reorder/insert under the named indices must fail HERE, not at runtime.
static_assert(spec_is(kS1, 1, 0, 0) && spec_is(kS2, 2, 0, 0) &&
              spec_is(k3S, 3, 0, 0) && spec_is(k4S, 4, 0, 0) &&
              spec_is(k5S, 5, 0, 0) && spec_is(k6S, 6, 0, 0));
static_assert(spec_is(kP2X, 2, 1, 1) && spec_is(kP2Y, 2, 1, -1) &&
              spec_is(kP2Z, 2, 1, 0) && spec_is(k3PX, 3, 1, 1) &&
              spec_is(k3PY, 3, 1, -1) && spec_is(k3PZ, 3, 1, 0));
static_assert(spec_is(k3DXY, 3, 2, -2) && spec_is(k3DYZ, 3, 2, -1) &&
              spec_is(k3DZ0, 3, 2, 0) && spec_is(k3DZX, 3, 2, 1) &&
              spec_is(k3DX2Y2, 3, 2, 2) && spec_is(k4F0, 4, 3, 0));

struct ShellChannel {
    int from;
    int to;
    double a_true;         // Einstein A (au)
    double gamma_display;  // uniformly accelerated display rate
    double rint = 0.0;     // SIGNED radial dipole integral (collective jumps)
};


}  // namespace ses_shell
