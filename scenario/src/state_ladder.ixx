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

}  // namespace ses_shell
