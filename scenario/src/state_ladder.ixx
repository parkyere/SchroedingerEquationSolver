module;
#include <algorithm>
#include <cstddef>
#include <span>
#include <string>
export module ses.scenario.state_ladder;

// Stepwise walk over a deflation chain (benzene Excite / De-excite) and the
// names of its states. shown = ladder state on screen (-1 none); pending = top
// state requested during a relax (-1 idle); never both in LadderCursor.
// CONTRACT: tests/state_ladder_test.cpp.

export namespace ses_shell {

struct LadderStep {
    bool accepted = false;  // false = refused (top, ground, nothing shown)
    int target = -1;        // state to prepare
};

// Repeated presses during a relax queue upward from the pending top.
constexpr LadderStep ladder_up(int shown, int pending, int count) noexcept {
    const int base = pending >= 0 ? pending : shown;  // nothing shown -> ground
    const int target = base + 1;
    return target < count ? LadderStep{true, target} : LadderStep{};
}

constexpr LadderStep ladder_down(int shown, int pending) noexcept {
    const int base = shown >= 0 ? shown : pending;
    return base > 0 ? LadderStep{true, base - 1} : LadderStep{};
}

// Chain order: the lowest state at or below `want` not prepared yet (-1 =
// all of them are).
constexpr int ladder_next(std::span<const bool> prepared, int want) noexcept {
    const int top = static_cast<int>(prepared.size()) - 1;
    for (int k = 0; k <= want && k <= top; ++k) {
        if (!prepared[static_cast<std::size_t>(k)]) {
            return k;
        }
    }
    return -1;
}

// met[i] = rung i's own relax met its tolerance. Rung k is relaxed orthogonal
// to the rungs under it, so its residual stands for H only if theirs do.
constexpr bool ladder_certified(std::span<const bool> met, int k) noexcept {
    const std::span<const bool> upto = met.first(static_cast<std::size_t>(k) + 1);
    return std::all_of(upto.begin(), upto.end(), [](bool b) { return b; });
}

// Rungs [base, base + count) of a chain (benzene: sigma 0..11, then the
// z-odd pi chain): walks, chain order and verdicts stay on one track.
struct LadderTrack {
    int base = 0;
    int count = 0;
    constexpr bool holds(int k) const noexcept {
        return k >= base && k < base + count;
    }
};

// Track of rung k: the first `first` rungs, then the next `second`.
constexpr LadderTrack ladder_track(int k, int first, int second) noexcept {
    return k < first ? LadderTrack{0, first} : LadderTrack{first, second};
}

// ladder_certified over track t's own rungs (k on t).
constexpr bool track_certified(std::span<const bool> met, LadderTrack t,
                               int k) noexcept {
    return ladder_certified(met.subspan(static_cast<std::size_t>(t.base),
                                        static_cast<std::size_t>(t.count)),
                            k - t.base);
}

// Rung k waits on the chain in flight (pending = its top, -1 idle).
constexpr bool awaits_relax(int k, int pending, LadderTrack t) noexcept {
    return pending >= 0 && t.holds(k) && t.holds(pending) && k <= pending;
}

// Bijection from D2h mirror parities (sx, sy, sz in {+1, -1}) to [0, 8).
constexpr int mirror_sector_id(int sx, int sy, int sz) noexcept {
    return (sx < 0 ? 1 : 0) | (sy < 0 ? 2 : 0) | (sz < 0 ? 4 : 0);
}

// Lowest unprepared rung at or below `want` on track `t` sharing `want`'s
// symmetry sector (-1 = none, or `want` outside `t`). Orthogonal sectors
// commute with e^{-H tau} and need not relax ahead of `want`.
constexpr int sector_next(std::span<const bool> prepared,
                          std::span<const int> sectors, LadderTrack t,
                          int want) noexcept {
    if (!t.holds(want) || want < 0 ||
        static_cast<std::size_t>(want) >= prepared.size() ||
        static_cast<std::size_t>(want) >= sectors.size()) {
        return -1;
    }
    const int target_sec = sectors[static_cast<std::size_t>(want)];
    for (int k = t.base; k <= want; ++k) {
        const std::size_t idx = static_cast<std::size_t>(k);
        if (sectors[idx] == target_sec && !prepared[idx]) {
            return k;
        }
    }
    return -1;
}

// Rung k's residual speaks for H iff k and every lower rung of its own sector
// on track `t` met its tolerance.
constexpr bool sector_certified(std::span<const bool> met,
                                std::span<const int> sectors, LadderTrack t,
                                int k) noexcept {
    if (!t.holds(k) || k < 0 ||
        static_cast<std::size_t>(k) >= met.size() ||
        static_cast<std::size_t>(k) >= sectors.size()) {
        return false;
    }
    const int target_sec = sectors[static_cast<std::size_t>(k)];
    for (int i = t.base; i <= k; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        if (sectors[idx] == target_sec && !met[idx]) {
            return false;
        }
    }
    return true;
}

// Rung k is either in flight or queued as a same-sector prerequisite of
// `pending` on track `t`.
constexpr bool sector_awaits_relax(std::span<const bool> prepared,
                                   std::span<const int> sectors, LadderTrack t,
                                   int pending, int k) noexcept {
    if (pending < 0 || !t.holds(k) || !t.holds(pending) || k > pending) {
        return false;
    }
    const std::size_t ik = static_cast<std::size_t>(k);
    const std::size_t ip = static_cast<std::size_t>(pending);
    if (ik >= prepared.size() || ik >= sectors.size() ||
        ip >= sectors.size()) {
        return false;
    }
    return sectors[ik] == sectors[ip] && !prepared[ik];
}

// One of benzene's four doubly-degenerate D6h ring pairs (0-based indices):
//   0: {7, 8}   sigma e1u (|m| = 1)
//   1: {9, 10}  sigma e2g (|m| = 2)
//   2: {13, 14} pi    e1g (|m| = 1)
//   3: {15, 16} pi    e2u (|m| = 2)
struct DegeneratePair {
    int first = -1;
    int second = -1;
    int index = -1;
    const char* irrep = "";

    constexpr bool valid() const noexcept {
        return first >= 0 && second > first && index >= 0;
    }
    constexpr bool holds(int k) const noexcept {
        return valid() && (k == first || k == second);
    }
    constexpr int partner(int k) const noexcept {
        return k == first ? second : (k == second ? first : -1);
    }
};

constexpr DegeneratePair benzene_degenerate_pair(int k) noexcept {
    switch (k) {
        case 7:
        case 8:
            return {7, 8, 0, "e1u"};
        case 9:
        case 10:
            return {9, 10, 1, "e2g"};
        case 13:
        case 14:
            return {13, 14, 2, "e1g"};
        case 15:
        case 16:
            return {15, 16, 3, "e2u"};
        default:
            return {};
    }
}

// What psi holds and which relax runs.
struct LadderCursor {
    int shown = -1;   // ladder state psi was last set to; -1 = none
    int target = -1;  // state being relaxed; -1 = idle
    int want = 0;     // top of the requested chain

    constexpr int pending() const noexcept { return target >= 0 ? want : -1; }
    constexpr void request(int k) noexcept { want = k; }
    // Rung the requested chain must start now: its lowest one not prepared
    // yet; -1 = none (all cached, or that rung is the one in flight).
    constexpr int next_relax(std::span<const bool> prepared) const noexcept {
        const int next = ladder_next(prepared, want);
        return next == target ? -1 : next;
    }
    // psi <- the seed of state k.
    constexpr void relax_started(int k) noexcept {
        target = k;
        shown = -1;
    }
    // psi = the relaxed target.
    constexpr void relax_landed() noexcept {
        shown = target;
        target = -1;
    }
    // Cancelled or failed: the relax is off, shown is left as it is.
    constexpr void relax_stopped() noexcept { target = -1; }
    // psi <- cached state k (a relax in flight is dropped).
    constexpr void cached_shown(int k) noexcept {
        shown = k;
        target = -1;
    }
    // psi <- something that is no state of the ladder (collapse, random).
    constexpr void psi_replaced() noexcept {
        shown = -1;
        target = -1;
    }
    constexpr LadderStep up(int count) const noexcept {
        return ladder_up(shown, pending(), count);
    }
    constexpr LadderStep down() const noexcept {
        return ladder_down(shown, pending());
    }
    // The walk on track t: a state of another track counts as none.
    constexpr LadderStep up(LadderTrack t) const noexcept {
        return from_track(
            ladder_up(to_track(shown, t), to_track(pending(), t), t.count), t);
    }
    constexpr LadderStep down(LadderTrack t) const noexcept {
        return from_track(ladder_down(to_track(shown, t), to_track(pending(), t)),
                          t);
    }
    // next_relax on track t (prepared covers it); -1 also for a request on
    // another track.
    constexpr int next_relax(std::span<const bool> prepared,
                             LadderTrack t) const noexcept {
        if (!t.holds(want)) {
            return -1;
        }
        const int next = ladder_next(
            prepared.subspan(static_cast<std::size_t>(t.base),
                             static_cast<std::size_t>(t.count)),
            want - t.base);
        return next < 0 || next + t.base == target ? -1 : next + t.base;
    }
    // Sector-scoped next_relax: climbs only same-sector prerequisites on t.
    constexpr int next_relax(std::span<const bool> prepared, LadderTrack t,
                             std::span<const int> sectors) const noexcept {
        const int next = sector_next(prepared, sectors, t, want);
        return next < 0 || next == target ? -1 : next;
    }
    static constexpr int to_track(int k, LadderTrack t) noexcept {
        return t.holds(k) ? k - t.base : -1;
    }
    static constexpr LadderStep from_track(LadderStep s, LadderTrack t) noexcept {
        return s.accepted ? LadderStep{true, s.target + t.base} : s;
    }
};

// <P_z> of a captured state -> +1 (even, sigma), -1 (odd, pi), 0 (mixed:
// not a parity eigenstate, e.g. an unresolved sigma/pi degeneracy).
constexpr int z_parity_class(double parity) noexcept {
    constexpr double kPure = 0.9;
    return parity > kPure ? 1 : (parity < -kPure ? -1 : 0);
}

// "C 1s core 3/6", "valence 2 (sigma)", "valence 5 (pi)", "valence 1";
// a rung that is not certified is said so, not passed off as a state.
std::string ladder_label(int k, int core_states, int z_parity, bool certified) {
    std::string s;
    if (k < core_states) {
        s = "C 1s core " + std::to_string(k + 1) + "/" +
            std::to_string(core_states);
    } else {
        s = "valence " + std::to_string(k - core_states + 1);
        switch (z_parity) {  // z_parity_class
            case 1:
                s += " (sigma)";
                break;
            case -1:
                s += " (pi)";
                break;
            default:
                break;
        }
    }
    if (!certified) {
        s += " ~unconverged";
    }
    return s;
}

// "pi 2"; uncertified as in ladder_label.
std::string pi_label(int j, bool certified) {
    std::string s = "pi " + std::to_string(j + 1);
    if (!certified) {
        s += " ~unconverged";
    }
    return s;
}

}  // namespace ses_shell
