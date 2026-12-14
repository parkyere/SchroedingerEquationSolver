module;
#include <numbers>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
export module ses.scenario.selftest_arcs;
export import ses.scenario.manifold_spec;
import ses.scenario;  // Rung / LaserAxis / kTimeScaleMax
import ses.scenario.kepler_seed;
import ses.volume;  // changed_pixels


// Templated on ShellT so the shell class stays private to main.cpp. Arcs
// chain scheduler timers (never wall-clock): a slow GPU stretches the run
// instead of false-failing.


export namespace ses_shell {

// Arc registry: main iterates this to register every CLI flag and force the
// arc's scene, and the has_arg lookups below use the same "--" + flag
// strings. A new arc missing here is a hard po error, not a silent no-op.
// scene nullptr = no forcing: physics arcs then boot hydrogen, render arcs
// keep --scene.
struct ArcSpec {
    const char* flag;   // long option name, no leading "--"
    const char* scene;  // forced boot scene, nullptr = default policy
    bool render;        // needs offscreen frames (vs headless physics arc)
};
inline constexpr ArcSpec kArcSpecs[] = {
    {"dump-frame", nullptr, true},
    {"dump-frame-late", nullptr, true},
    {"dump-frame-mid", nullptr, true},
    {"dump-frame-near", nullptr, true},
    {"dump-frame-slice", nullptr, true},
    {"dump-frame-surface", nullptr, true},
    {"dump-frame-switch", nullptr, true},
    {"selftest-anderson", "anderson1d", false},
    {"selftest-benzene", "benzene", false},
    {"selftest-benzene-ring", "benzene", false},
    {"selftest-benzene-pi", "benzene", false},
    {"selftest-benzene-shell", "benzene", true},
    {"selftest-billiard", "billiard2d", false},
    {"selftest-bouncer", "bouncer1d", false},
    {"selftest-bloch", "bloch1d", false},
    {"selftest-carpet", "carpet1d", false},
    {"selftest-cascade", nullptr, false},
    {"selftest-cat", "harmonic1d", false},
    {"selftest-corral", "corral2d", false},
    {"selftest-decay", nullptr, false},
    {"selftest-doubleslit2d", "doubleslit2d", false},
    {"selftest-dw1d", "doublewell1d", false},
    {"selftest-efield", nullptr, false},
    {"selftest-energy", nullptr, false},
    {"selftest-gpu-loss", "tunnel", true},
    {"selftest-h2p", "h2plus", false},
    {"selftest-h2p-orbitals", "h2plus", false},
    {"selftest-rotor", "h2plus", false},
    {"selftest-kepler", nullptr, false},
    {"selftest-ladder1d", "harmonic1d", false},
    {"selftest-landau", "landau2d", false},
    {"selftest-magnetic", nullptr, false},
    {"selftest-manifold", nullptr, false},
    {"selftest-morse1d", "morse1d", false},
    {"selftest-partial", nullptr, false},
    {"selftest-probe-fault", "h2plus", false},
    {"selftest-project-fault", nullptr, false},
    {"selftest-pt1d", "ptwell1d", false},
    {"selftest-qdot", "qdot2d", false},
    {"selftest-qpc2d", "qpc2d", false},
    {"selftest-rabi", nullptr, false},
    {"selftest-rotate", nullptr, false},
    {"selftest-rutherford", "rutherford3d", false},
    {"selftest-scene", "hydrogen", true},
    {"selftest-spin", "spin", false},
    {"selftest-spins", "spins", false},
    {"selftest-trapdecay", "harmonic", false},
    {"selftest-tunnel", "tunnel", false},
    {"selftest-tunnel1d", "tunnel1d", false},
};

// Capped: a manifold that never arms (GPU init failure) must FAIL, not hang.
// 3000 polls, 7 frames each.
template <typename ShellT, typename F>
void run_when_manifold_ready(ShellT* shell, F fn, int polls = 0) {
    constexpr int kMaxPolls = 3000;
    if (shell->manifold_ready()) {
        fn();
        return;
    }
    if (polls >= kMaxPolls) {
        std::fprintf(stderr,
                     "selftest: manifold STALLED after %d polls  [FAIL]\n",
                     polls);
        shell->request_exit(1);
        return;
    }
    shell->sched().after(100, [shell, fn, polls] {
        run_when_manifold_ready(shell, fn, polls + 1);
    });
}

template <typename ShellT, typename Done>
void selftest_scene_wait_running(ShellT* shell, const char* name, int polls,
                                 Done done, double t_start = -1.0) {
    constexpr int kMaxPolls = 60;
    const double t = shell->director().sim_time();
    if (t_start >= 0.0 && t - t_start >= 0.2) {
        std::fprintf(stderr, "selftest-scene: %s advanced %.2f au in %d polls\n",
                     name, t - t_start, polls);
        done(true);
        return;
    }
    if (polls >= kMaxPolls) {
        std::fprintf(stderr, "selftest-scene: %s STALLED at %.3f au\n", name, t);
        done(false);
        return;
    }
    const double anchor = t_start >= 0.0 ? t_start : t;
    shell->sched().after(500, [shell, name, polls, done, anchor] {
        selftest_scene_wait_running(shell, name, polls + 1, done, anchor);
    });
}

// A scene hop, then the running check. after(1): the swap runs before the
// next callback, so the clock anchor is the new scene's, not the one left.
template <typename ShellT, typename Done>
void selftest_hop(ShellT* shell, const char* scene, Done done) {
    shell->request_scene(scene);
    shell->sched().after(1, [shell, scene, done] {
        selftest_scene_wait_running(shell, scene, 0, done);
    });
}

// The scene kArcSpecs forces for the arc.
constexpr const char* arc_scene(std::string_view flag) {
    for (const ArcSpec& a : kArcSpecs) {
        if (flag == a.flag) {
            return a.scene;
        }
    }
    return nullptr;
}

// Poll (64 ms, up to 1000 polls) until the photon streak overlay shows; flips
// *seen once. The streak lives ~2 s, so the final checkpoint cannot observe it
// directly.
template <typename ShellT>
void selftest_watch_streak(ShellT* shell, int polls,
                           std::shared_ptr<bool> seen) {
    if (*seen || polls >= 1000) {
        return;
    }
    if (shell->director().overlay_curve_count() > 0) {
        *seen = true;
        return;
    }
    shell->sched().after(64, [shell, polls, seen] {
        selftest_watch_streak(shell, polls + 1, seen);
    });
}

template <typename ShellT, typename Done>
void selftest_wait_sim_time(ShellT* shell, double t_target, int polls,
                            Done done) {
    if (shell->director().sim_time() >= t_target) {
        done(true);
        return;
    }
    if (polls >= 1200) {
        done(false);
        return;
    }
    shell->sched().after(100, [shell, t_target, polls, done] {
        selftest_wait_sim_time(shell, t_target, polls + 1, done);
    });
}

// FAIL + exit(1) unless the capability is exposed (and, with `runs`, the
// scene came up); returns null on failure. The per-arc guard boilerplate
// lives here.
template <typename ShellT, typename ApiT>
ApiT* require_api(ShellT* shell, const char* name, ApiT* api) {
    if (api != nullptr) {
        return api;
    }
    std::fprintf(stderr, "%s: no api  [FAIL]\n", name);
    shell->request_exit(1);
    return nullptr;
}
template <typename ShellT, typename ApiT>
ApiT* require_api(ShellT* shell, const char* name, ApiT* api, bool runs) {
    if (runs && api != nullptr) {
        return api;
    }
    std::fprintf(stderr, "%s: scene not running or no api  [FAIL]\n", name);
    shell->request_exit(1);
    return nullptr;
}

// body(api) once the arc's forced scene runs and exposes it; else FAIL.
template <typename ShellT, typename ApiT, typename Body>
void with_scene_api(ShellT* shell, const char* name, ApiT* (ShellT::*api)(),
                    Body body) {
    shell->sched().after(1000, [shell, name, api, body] {
        selftest_scene_wait_running(
            shell, arc_scene(name), 0, [shell, name, api, body](bool runs) {
                ApiT* a = require_api(shell, name, (shell->*api)(), runs);
                if (a != nullptr) {
                    body(a);
                }
            });
    });
}

// One half of an even two-state superposition (a collapse gives 0 or 1).
inline bool is_half(double p) { return p > 0.35 && p < 0.65; }

template <typename ShellT>
bool title_has(ShellT* shell, const char* what) {
    return shell->director().title_text().find(what) != std::string::npos;
}

// The 2D scenes look the same after a fall back to the CPU: say so.
template <typename ShellT>
bool stepped_on_gpu(ShellT* shell, const char* name) {
    const bool on_gpu = shell->director().steps_on_gpu();
    if (!on_gpu) {
        std::fprintf(stderr, "%s: the CPU stepped this scene\n", name);
    }
    return on_gpu;
}

// Bounded every()-poll: pred true -> on_ok once; else after timeout_ms ->
// on_timeout (0 = uncapped). every() re-arms relative to each poll, so the
// deadline can land between polls: it re-checks pred first, so on_timeout
// runs only if pred never held (a handler that trusted otherwise could
// return without request_exit and hang a headless run).
template <typename ShellT, typename Pred, typename Ok, typename Timeout>
void poll_until(ShellT* shell, std::uint64_t period_ms,
                std::uint64_t timeout_ms, Pred pred, Ok on_ok,
                Timeout on_timeout) {
    auto poll = std::make_shared<int>(-1);
    auto done = std::make_shared<bool>(false);
    *poll = shell->sched().every(period_ms, [shell, poll, done, pred, on_ok] {
        if (!pred()) {
            return;
        }
        shell->sched().cancel(*poll);
        *done = true;
        on_ok();
    });
    if (timeout_ms > 0) {
        shell->sched().after(timeout_ms,
                             [shell, poll, done, pred, on_ok, on_timeout] {
            if (*done) {
                return;
            }
            shell->sched().cancel(*poll);
            *done = true;
            if (pred()) {
                on_ok();
                return;
            }
            on_timeout();
        });
    }
}

// A leg hands its verdict to the continuation it is given.
using ArcVerdict = std::function<void(bool)>;
using ArcLeg = std::function<void(ArcVerdict)>;
using ArcLegs = std::shared_ptr<const std::vector<ArcLeg>>;

// Every leg in order, a failed one included, then done(ok and every verdict).
inline void run_legs_from(ArcLegs legs, std::size_t i, bool ok, ArcVerdict done) {
    if (i == legs->size()) {
        done(ok);
        return;
    }
    (*legs)[i]([legs, i, ok, done](bool leg_ok) {
        run_legs_from(legs, i + 1, ok && leg_ok, done);
    });
}
inline void run_legs(bool ok_in, std::vector<ArcLeg> legs, ArcVerdict done) {
    run_legs_from(std::make_shared<std::vector<ArcLeg>>(std::move(legs)), 0,
                  ok_in, std::move(done));
}

// ---- --selftest-benzene-ring legs ------------------------------------------

constexpr int kBenzeneRing = 6;  // first valence state
constexpr int kBenzenePair = 7;  // a member of the first ring pair
constexpr double kBenzeneRingE = -15.471;  // Ha, converged
constexpr double kBenzeneETol = 0.05;  // Ha; an H nucleus missing moves 1.4

// A chain that stopped (allocation, capture, a failed command) ends the
// wait: pending() goes idle short of state k.
template <typename ShellT, typename Next>
void benzene_wait_state(ShellT* shell, const char* name, int k,
                        std::uint64_t timeout_ms, Next next) {
    poll_until(
        shell, 160, timeout_ms,
        [shell, k] {
            auto* m = shell->ml();
            return m->shown() == k || m->pending() < 0;
        },
        [shell, name, k, next] {
            if (shell->ml()->shown() != k) {
                std::fprintf(stderr,
                             "%s: chain stopped short of state %d  [FAIL]\n",
                             name, k + 1);
                shell->request_exit(1);
                return;
            }
            next();
        },
        [shell, name, k] {
            std::fprintf(stderr, "%s: state %d TIMEOUT  [FAIL]\n", name,
                         k + 1);
            shell->request_exit(1);
        });
}

template <typename ShellT, typename Next>
void benzene_hold_real_time(ShellT* shell, const char* name, int k, Next next) {
    shell->set_real_time();
    shell->set_time_scale(kTimeScaleMax);
    const double t0 = shell->director().sim_time();
    selftest_wait_sim_time(shell, t0 + 2.0, 0, [shell, name, k, next](bool ok_t) {
        const double f = shell->ml()->shown_fidelity();
        const bool ok = ok_t && f > 0.999;
        std::fprintf(stderr,
                     "%s: |<state %d|psi>|^2 = %.5f after 2 au real time  "
                     "[%s]\n",
                     name, k + 1, f, ok ? "PASS" : "FAIL");
        if (!ok) {
            shell->request_exit(1);
            return;
        }
        next();
    });
}

// Before key 1: the scene that put state k in psi runs it in real time on
// its own, where an eigenstate only turns its phase, and takes Tab. Then the
// hold after key 1.
template <typename ShellT, typename Next>
void benzene_hold_around_key_1(ShellT* shell, const char* name, int k, Next next) {
    const double t0 = shell->director().sim_time();
    selftest_wait_sim_time(shell, t0 + 2.0, 0, [shell, name, k, next](bool ok_t) {
        const double f = shell->ml()->shown_fidelity();
        shell->toggle_view_mode();
        const bool surface = !shell->cloud_view();
        shell->toggle_view_mode();
        const bool tab = surface && shell->cloud_view();
        const bool ok = ok_t && f > 0.999 && tab;
        std::fprintf(stderr,
                     "%s: before key 1: %s, |<state %d|psi>|^2 = %.5f, Tab x2 "
                     "shows Surface, Cloud (%d)  [%s]\n",
                     name, ok_t ? "2 au of real time ran" : "the clock stalled",
                     k + 1, f, tab ? 1 : 0, ok ? "PASS" : "FAIL");
        if (!ok) {
            shell->request_exit(1);
            return;
        }
        benzene_hold_real_time(shell, name, k, next);
    });
}

// The pair state is up as a surface. Excite from there starts a relax, which
// takes the view to Cloud.
template <typename ShellT>
bool benzene_excite_from_surface(ShellT* shell, const char* name) {
    auto* m = shell->ml();
    const bool surface = !shell->cloud_view();
    const bool up = m->excite(Rung::Up);
    const bool flight = shell->cloud_view() && m->pending() == kBenzenePair + 1;
    const bool ok = surface && up && flight;
    std::fprintf(stderr,
                 "%s: Tab on state %d shows Surface (%d); Excite from it "
                 "relaxes state %d in Cloud (%d, %d)  [%s]\n",
                 name, kBenzenePair + 1, surface ? 1 : 0, kBenzenePair + 2,
                 up ? 1 : 0, flight ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

// A frame later that relax's seed is on the device, stepped or not: psi is
// no longer the pair state. De-excite drops the relax for the cached pair
// state, and Tab is taken again.
template <typename ShellT>
bool benzene_de_excite_in_flight(ShellT* shell, const char* name) {
    auto* m = shell->ml();
    const bool down = m->excite(Rung::Down);
    const bool back = m->shown() == kBenzenePair && m->pending() == -1 &&
                      m->shown_fidelity() > 0.999;
    shell->toggle_view_mode();
    const bool tab = !shell->cloud_view();
    shell->toggle_view_mode();
    const bool cloud = shell->cloud_view();
    const bool ok = down && back && tab && cloud;
    std::fprintf(stderr,
                 "%s: De-excite in that relax puts state %d back in psi (%d, "
                 "%d); Tab x2 shows Surface, Cloud (%d, %d)  [%s]\n",
                 name, kBenzenePair + 1, down ? 1 : 0, back ? 1 : 0, tab ? 1 : 0,
                 cloud ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

// A relax that has just started holds its seed on the CPU side. M and key 1
// drop it: no state on screen, nothing pending, Tab taken again. The cached
// pair state then goes back in over the second seed.
template <typename ShellT>
bool benzene_cancel_checks(ShellT* shell, const char* name) {
    auto* m = shell->ml();
    const auto in_flight = [m] {
        m->prepare(kBenzenePair + 1);  // not cached: a relax starts
        return m->pending() == kBenzenePair + 1;
    };
    const auto dropped = [shell, m] {
        const bool idle = m->shown() == -1 && m->pending() == -1;
        shell->toggle_view_mode();
        const bool surface = !shell->cloud_view();
        shell->toggle_view_mode();
        return idle && surface && shell->cloud_view();
    };
    const bool f1 = in_flight();
    shell->measure_now();  // M
    const bool meas = dropped();
    const bool f2 = in_flight();
    shell->set_real_time();  // key 1
    const bool key1 = dropped();
    m->prepare(kBenzenePair);  // cached
    const bool ok = f1 && meas && f2 && key1;
    std::fprintf(stderr,
                 "%s: a relax of state %d is dropped by M (%d, %d) and by key 1 "
                 "(%d, %d)  [%s]\n",
                 name, kBenzenePair + 2, f1 ? 1 : 0, meas ? 1 : 0, f2 ? 1 : 0,
                 key1 ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

// Frames later the cached state is what psi still holds, not the dropped
// relax's seed. De-excite then walks back over the cached states at once; M
// on the last one leaves no state of the ladder on screen.
template <typename ShellT>
void benzene_walk_down_leg(ShellT* shell, const char* name) {
    auto* m = shell->ml();
    const bool back = m->shown() == kBenzenePair && m->shown_fidelity() > 0.999;
    // psi itself, not the label: the cached state went in.
    const auto steps_down_to = [m](int k) {
        return m->excite(Rung::Down) && m->shown() == k &&
               m->shown_fidelity() > 0.999;
    };
    const bool d1 = steps_down_to(kBenzenePair - 1);
    const bool d2 = steps_down_to(kBenzenePair - 2);
    const double near = m->core_proximity(0.55);  // the last one: a core
    shell->measure_now();
    const bool gone = m->shown() == -1 && m->pending() == -1;
    const bool ok = back && d1 && d2 && near > 0.9 && gone;
    std::fprintf(stderr,
                 "%s: frames later state %d is in psi (%d); De-excite x2 puts "
                 "states %d, %d in psi (%d, %d), P(d_C < 0.55) = %.3f; after M "
                 "state on screen %d  [%s]\n",
                 name, kBenzenePair + 1, back ? 1 : 0, kBenzenePair,
                 kBenzenePair - 1, d1 ? 1 : 0, d2 ? 1 : 0, near, m->shown() + 1,
                 ok ? "PASS" : "FAIL");
    shell->request_exit(ok ? 0 : 1);
}

template <typename ShellT>
void benzene_cancel_leg(ShellT* shell, const char* name) {
    if (!benzene_cancel_checks(shell, name)) {
        shell->request_exit(1);
        return;
    }
    // >= 1 frame: a seed left as the CPU truth would go to the device here
    shell->sched().after(300, [shell, name] {
        benzene_walk_down_leg(shell, name);
    });
}

template <typename ShellT>
void benzene_surface_leg(ShellT* shell, const char* name) {
    shell->toggle_view_mode();  // Tab on the pair state
    // frames that extract the surface (headless: nothing is drawn)
    shell->sched().after(500, [shell, name] {
        if (!benzene_excite_from_surface(shell, name)) {
            shell->request_exit(1);
            return;
        }
        // >= 1 frame: the seed goes to the device (the relax steps if a
        // tick is due)
        shell->sched().after(300, [shell, name] {
            if (!benzene_de_excite_in_flight(shell, name)) {
                shell->request_exit(1);
                return;
            }
            benzene_hold_around_key_1(shell, name, kBenzenePair, [shell, name] {
                benzene_cancel_leg(shell, name);
            });
        });
    });
}

template <typename ShellT>
void benzene_pair_leg(ShellT* shell, const char* name) {
    auto* m = shell->ml();
    const double gap = m->energy(kBenzenePair) - m->energy(kBenzeneRing);
    const double purity = m->mirror_purity();
    const bool conv = m->converged(kBenzenePair);
    // 0.145 Ha converged.
    const bool pass = conv && gap > 0.12 && gap < 0.17 && purity > 0.9999;
    std::fprintf(stderr,
                 "%s: state %d: E - E(state %d) = %.4f Ha, mirror purity "
                 "%.6f, converged %d  [%s]\n",
                 name, kBenzenePair + 1, kBenzeneRing + 1, gap, purity,
                 conv ? 1 : 0, pass ? "PASS" : "FAIL");
    if (!pass) {
        shell->request_exit(1);
        return;
    }
    benzene_hold_around_key_1(shell, name, kBenzenePair, [shell, name] {
        benzene_surface_leg(shell, name);
    });
}

template <typename ShellT>
void benzene_ring_leg(ShellT* shell, const char* name) {
    auto* m = shell->ml();
    const double e_core = m->energy(0);
    const double e_ring = m->energy(kBenzeneRing);
    const double near = m->core_proximity(0.55);
    const bool conv = m->converged(kBenzeneRing);
    // Sector-scoped LCAO relax: state 7 (+++) needs only its two (+++) core
    // prerequisites (states 1 and 5), skipping the four other-sector cores.
    const bool same_sec = m->prepared(0) && m->converged(0) &&
                          m->prepared(4) && m->converged(4);
    const bool skipped_other = !m->prepared(1) && !m->prepared(2) &&
                               !m->prepared(3) && !m->prepared(5);
    const bool pass = conv && same_sec && skipped_other &&
                      e_ring > e_core + 5.0 &&
                      std::abs(e_ring - kBenzeneRingE) < kBenzeneETol &&
                      near < 0.3;
    std::fprintf(stderr,
                 "%s: E(core) = %.3f, E(state %d) = %.3f Ha, P(d_C < 0.55) = "
                 "%.3f, converged %d, sector cores %d, skipped other %d  [%s]\n",
                 name, e_core, kBenzeneRing + 1, e_ring, near, conv ? 1 : 0,
                 same_sec ? 1 : 0, skipped_other ? 1 : 0,
                 pass ? "PASS" : "FAIL");
    if (!pass) {
        shell->request_exit(1);
        return;
    }
    benzene_hold_around_key_1(shell, name, kBenzeneRing, [shell, name] {
        if (!shell->ml()->excite(Rung::Up)) {
            std::fprintf(stderr, "%s: Excite refused at state %d  [FAIL]\n",
                         name, kBenzeneRing + 1);
            shell->request_exit(1);
            return;
        }
        shell->set_time_scale(kTimeScaleMax);
        benzene_wait_state(shell, name, kBenzenePair, 300000, [shell, name] {
            benzene_pair_leg(shell, name);
        });
    });
}

// ---- --selftest-benzene-shell ----------------------------------------------

// Paused Surface view: the glass shells are the only marker pixels. One dial
// value per step, the frame rendered after it is grabbed.
constexpr std::array kShellDial{1.0, 1.0, 0.5, 0.0, 0.0};
constexpr int kShellSteps = static_cast<int>(kShellDial.size());
constexpr int kShellTol = 12;     // channel steps, above the frame dither
constexpr int kShellStill = 60;   // pixels two frames of one dial may differ in
// Pixels the 12 shells must change between dial 1 and 0 (282 at the default
// camera).
constexpr int kShellSeen = 150;

using ShellFrames = std::vector<std::vector<std::uint8_t>>;

// Still paused: the flow switched on draws whole trails on the next frame.
// The packet's v = 0.64 au gives 4.5-bohr streaks, ~6e4 px; 512 streaks left
// as dots stay under kTrailSeen.
constexpr int kTrailSeen = 5000;

template <typename ShellT>
void paused_flow_leg(ShellT* shell, const char* name) {
    auto bare = std::make_shared<std::vector<std::uint8_t>>();
    const bool drawn = !shell->flow_on() && shell->grab_frame(bare.get());
    shell->toggle_flow();
    shell->sched().after(1, [shell, name, bare, drawn] {
        std::vector<std::uint8_t> flow;
        const int trails =
            drawn && shell->grab_frame(&flow)
                ? ses::changed_pixels(*bare, flow, kShellTol)
                : -1;
        const bool pass = trails >= kTrailSeen;
        std::fprintf(stderr,
                     "%s: flow switched on while paused: %d px of trails on "
                     "the next frame (>= %d)  [%s]\n",
                     name, trails, kTrailSeen, pass ? "PASS" : "FAIL");
        shell->request_exit(pass ? 0 : 1);
    });
}

// Paused cloud: the absorbance dial moves and that frame is lost before its
// submit. The next one must still rebuild the self-shadow: it matches a frame
// drawn after the dial went away and came back (a stale shadow is ~1e5 px
// off).
constexpr double kDenseFog = 2.0;

template <typename ShellT>
void lost_rebuild_leg(ShellT* shell, const char* name) {
    const double fog = shell->absorbance();
    auto thin = std::make_shared<std::vector<std::uint8_t>>();
    const bool drawn = shell->grab_frame(thin.get());
    shell->set_absorbance(kDenseFog);
    shell->arm_begin_fault(true);
    shell->sched().after(1, [shell, name, fog, thin, drawn] {
        std::vector<std::uint8_t> none;
        const bool tried = !shell->begin_fault_armed();
        shell->arm_begin_fault(false);
        const bool lost = tried && !shell->grab_frame(&none);
        shell->sched().after(1, [shell, name, fog, thin, drawn, lost] {
            auto next = std::make_shared<std::vector<std::uint8_t>>();
            const bool back = shell->grab_frame(next.get());
            shell->set_absorbance(fog);
            shell->sched().after(1, [shell, name, fog, thin, next, drawn, lost,
                                     back] {
                shell->set_absorbance(kDenseFog);
                shell->sched().after(1, [shell, name, fog, thin, next, drawn,
                                         lost, back] {
                    std::vector<std::uint8_t> rebuilt;
                    const bool ok = drawn && back && shell->grab_frame(&rebuilt);
                    const int dial =
                        ok ? ses::changed_pixels(*thin, rebuilt, kShellTol) : -1;
                    const int off =
                        ok ? ses::changed_pixels(*next, rebuilt, kShellTol) : -1;
                    const bool pass = lost && dial >= kShellSeen && off >= 0 &&
                                      off <= kShellStill;
                    std::fprintf(stderr,
                                 "%s: fog dial changed %d px, its first frame "
                                 "lost %d, the next differs from a rebuilt one "
                                 "in %d px (<= %d)  [%s]\n",
                                 name, dial, lost ? 1 : 0, off, kShellStill,
                                 pass ? "PASS" : "FAIL");
                    if (!pass) {
                        shell->request_exit(1);
                        return;
                    }
                    shell->set_absorbance(fog);
                    shell->sched().after(1, [shell, name] {
                        paused_flow_leg(shell, name);
                    });
                });
            });
        });
    });
}

// The camera moved off an averaged still picture, and the new window's first
// frame lost before its submit: the next frame starts the window over, not
// blending into the old camera's average.
template <typename ShellT>
void accumulation_restart_leg(ShellT* shell, const char* name) {
    shell->toggle_pause();
    shell->sched().after(400, [shell, name] {
        auto still = std::make_shared<std::vector<std::uint8_t>>();
        const bool settled = shell->grab_frame(still.get());
        shell->debug_set_camera_distance(20.0);
        shell->sched().after(1, [shell, name, still, settled] {
            auto moved = std::make_shared<std::vector<std::uint8_t>>();
            const bool drawn = settled && shell->grab_frame(moved.get());
            const int shift =
                drawn ? ses::changed_pixels(*still, *moved, kShellTol) : -1;
            shell->arm_begin_fault(true);
            shell->sched().after(1, [shell, name, moved, shift] {
                const bool tried = !shell->begin_fault_armed();
                shell->arm_begin_fault(false);
                shell->sched().after(1, [shell, name, moved, shift, tried] {
                    std::vector<std::uint8_t> next;
                    const int off =
                        shell->grab_frame(&next)
                            ? ses::changed_pixels(*moved, next, kShellTol)
                            : -1;
                    const bool pass = shift >= kShellSeen && tried &&
                                      off >= 0 && off <= kShellStill;
                    std::fprintf(stderr,
                                 "%s: camera moved %d px, first averaged frame "
                                 "lost %d, the next differs from the moved view "
                                 "in %d px (<= %d)  [%s]\n",
                                 name, shift, tried ? 1 : 0, off, kShellStill,
                                 pass ? "PASS" : "FAIL");
                    if (!pass) {
                        shell->request_exit(1);
                        return;
                    }
                    lost_rebuild_leg(shell, name);
                });
            });
        });
    });
}

// The scene pushed off the GPU path on a live device: a frame whose fallback
// volume failed to upload must not read as rendered, the next one must.
template <typename ShellT>
void fallback_upload_leg(ShellT* shell, const char* name) {
    if (!shell->cloud_view()) {
        shell->toggle_view_mode();
    }
    shell->arm_begin_fault(true);
    shell->reset_simulation();  // the state upload fails: CPU path
    shell->sched().after(1, [shell, name] {
        std::vector<std::uint8_t> rgba;
        const bool on_cpu = !shell->director().gpu_ok() &&
                            !shell->begin_fault_armed();
        const bool drawn = shell->grab_frame(&rgba);
        shell->arm_begin_fault(true);
        shell->director().mark_display_dirty();
        // One loop iteration per scheduler poll: exactly one frame in between.
        shell->sched().after(1, [shell, name, on_cpu, drawn] {
            const bool tried = !shell->begin_fault_armed();
            shell->arm_begin_fault(false);
            std::vector<std::uint8_t> lost;
            const bool refused = !shell->grab_frame(&lost);
            shell->director().mark_display_dirty();
            shell->sched().after(1, [shell, name, on_cpu, drawn, tried,
                                     refused] {
                std::vector<std::uint8_t> back;
                const bool recovered = shell->grab_frame(&back);
                const bool pass =
                    on_cpu && drawn && tried && refused && recovered;
                std::fprintf(stderr,
                             "%s: CPU path %d, frame drawn %d; volume upload "
                             "failed %d, frame refused %d, next frame drawn "
                             "%d  [%s]\n",
                             name, on_cpu ? 1 : 0, drawn ? 1 : 0,
                             tried ? 1 : 0, refused ? 1 : 0, recovered ? 1 : 0,
                             pass ? "PASS" : "FAIL");
                if (!pass) {
                    shell->request_exit(1);
                    return;
                }
                selftest_hop(shell, "harmonic", [shell, name](bool runs) {
                    if (!runs || !shell->director().gpu_ok() ||
                        !shell->cloud_view()) {
                        std::fprintf(stderr,
                                     "%s: no harmonic cloud on the GPU path  "
                                     "[FAIL]\n",
                                     name);
                        shell->request_exit(1);
                        return;
                    }
                    accumulation_restart_leg(shell, name);
                });
            });
        });
    });
}

template <typename ShellT>
void benzene_shell_verdict(ShellT* shell, const char* name,
                           const ShellFrames& f) {
    const int still_full = ses::changed_pixels(f[0], f[1], kShellTol);
    const int full_none = ses::changed_pixels(f[1], f[3], kShellTol);
    const int half_none = ses::changed_pixels(f[2], f[3], kShellTol);
    const int full_half = ses::changed_pixels(f[1], f[2], kShellTol);
    const int still_none = ses::changed_pixels(f[3], f[4], kShellTol);
    const bool still = still_full >= 0 && still_full <= kShellStill &&
                       still_none >= 0 && still_none <= kShellStill;
    const bool fades = full_none >= kShellSeen && half_none > kShellStill &&
                       full_half > kShellStill;
    const bool floor = shell->ml()->marker_opacity() == 0.0;
    const bool pass = still && fades && floor;
    std::fprintf(stderr,
                 "%s: pixels changed, dial 1 vs 1: %d, 0 vs 0: %d (still %s); "
                 "1 vs 0: %d, 0.5 vs 0: %d, 1 vs 0.5: %d (shell fades %s); "
                 "dial floor %.2f  [%s]\n",
                 name, still_full, still_none, still ? "yes" : "NO", full_none,
                 half_none, full_half, fades ? "yes" : "NO",
                 shell->ml()->marker_opacity(), pass ? "PASS" : "FAIL");
    if (!pass) {
        shell->request_exit(1);
        return;
    }
    fallback_upload_leg(shell, name);
}

template <typename ShellT>
void benzene_shell_step(ShellT* shell, const char* name, int i,
                        std::shared_ptr<ShellFrames> frames) {
    if (i == kShellSteps) {
        benzene_shell_verdict(shell, name, *frames);
        return;
    }
    shell->ml()->set_marker_opacity(kShellDial[static_cast<std::size_t>(i)]);
    shell->sched().after(400, [shell, name, i, frames] {
        shell->sched().after(200, [shell, name, i, frames] {
            std::vector<std::uint8_t> rgba;
            if (!shell->grab_frame(&rgba)) {
                std::fprintf(stderr, "%s: frame %d not read back  [FAIL]\n",
                             name, i);
                shell->request_exit(1);
                return;
            }
            frames->push_back(std::move(rgba));
            benzene_shell_step(shell, name, i + 1, frames);
        });
    });
}

// ---- --selftest-benzene-pi -------------------------------------------------

constexpr int kBenzenePi = 12;  // first z-odd (pi) rung
constexpr int kBenzenePiRungs = 3;  // a2u and the e1g pair
constexpr std::array<double, kBenzenePiRungs> kBenzenePiE{
    -14.336, -14.277, -14.277};  // Ha, converged

// Mirror sector of psi, one sign per axis; 0 = that mirror mixes it.
template <typename ShellT>
std::array<int, 3> benzene_sector(ShellT* shell) {
    std::array<int, 3> s{};
    for (int axis = 0; axis < 3; ++axis) {
        const double p = shell->ml()->mirror_parity(axis);
        s[static_cast<std::size_t>(axis)] = p > 0.99 ? 1 : (p < -0.99 ? -1 : 0);
    }
    return s;
}

// pi 1..3 after the chain: named, converged, ascending, at their levels,
// and in the D2h sectors of a2u (+,+,-) and of the e1g pair, one member in
// (-,+,-) and one in (+,-,-). E / D walk the pi chain; pi 1 holds under
// real time.
template <typename ShellT>
void benzene_pi_leg(ShellT* shell, const char* name) {
    auto* m = shell->ml();
    bool named = true;
    bool conv = true;
    bool ordered = true;
    bool window = true;
    bool on_screen = true;  // the sectors were read off that rung
    std::array<std::array<int, 3>, kBenzenePiRungs> sec{};
    std::array<double, kBenzenePiRungs> e{};
    for (int j = 0; j < kBenzenePiRungs; ++j) {
        const int k = kBenzenePi + j;
        const std::size_t at = static_cast<std::size_t>(j);
        named = named && m->prepared(k) &&
                std::string{m->orbital_label(k)} == "pi " + std::to_string(j + 1);
        conv = conv && m->converged(k);
        e[at] = m->energy(k);
        window = window && std::abs(e[at] - kBenzenePiE[at]) < kBenzeneETol;
        ordered = ordered && (j == 0 || e[at] >= e[at - 1]);
        m->prepare(k);  // cached: on screen at once
        on_screen = on_screen && m->shown() == k;
        sec[at] = benzene_sector(shell);
    }
    const std::array<int, 3> a2u{1, 1, -1};
    const std::array<int, 3> e1g_x{-1, 1, -1};
    const std::array<int, 3> e1g_y{1, -1, -1};
    const bool sectors = sec[0] == a2u &&
                         ((sec[1] == e1g_x && sec[2] == e1g_y) ||
                          (sec[1] == e1g_y && sec[2] == e1g_x));
    // e1g is degenerate on exact D6h nuclei: < 0.2 mHa is the grid's share.
    const double split = e[2] - e[1];
    const bool degen = split >= 0.0 && split < 2e-4;
    const bool own_track = !m->prepared(0);  // no sigma rung relaxed first
    const bool ok = named && conv && ordered && degen && window && on_screen &&
                    sectors && own_track;
    std::fprintf(stderr,
                 "%s: pi 1..3 E = %.5f, %.5f, %.5f Ha (e1g pair split %.3f mHa, "
                 "D6h degen %d); sectors (%+d%+d%+d) (%+d%+d%+d) (%+d%+d%+d); "
                 "named %d, converged %d, ascending %d, at their levels %d, "
                 "on screen %d, sigma untouched %d  [%s]\n",
                 name, e[0], e[1], e[2], split * 1e3, degen ? 1 : 0, sec[0][0],
                 sec[0][1], sec[0][2], sec[1][0], sec[1][1], sec[1][2],
                 sec[2][0], sec[2][1], sec[2][2], named ? 1 : 0, conv ? 1 : 0,
                 ordered ? 1 : 0, window ? 1 : 0, on_screen ? 1 : 0,
                 own_track ? 1 : 0, ok ? "PASS" : "FAIL");
    if (!ok) {
        shell->request_exit(1);
        return;
    }
    m->prepare(kBenzenePi);
    const bool up = m->excite(Rung::Up) && m->shown() == kBenzenePi + 1;
    const bool down = m->excite(Rung::Down) && m->shown() == kBenzenePi;
    std::fprintf(stderr,
                 "%s: E on pi 1 shows pi 2 (%d), D shows pi 1 again (%d)  [%s]\n",
                 name, up ? 1 : 0, down ? 1 : 0, up && down ? "PASS" : "FAIL");
    if (!(up && down)) {
        shell->request_exit(1);
        return;
    }

    // Chiral e1g superpositions on 256^3 GPU: standing wave has <Lz> == 0 and
    // refuses chiral on singlet pi 1; Chiral + and Chiral - on e1g (pi 2, 3)
    // yield opposite sign-locked <Lz> (~ +-0.46 hbar) and conserve <Lz> under
    // real-time propagation.
    const double lz_standing = m->mean_lz();
    const bool singlet_refused = !m->prepare_chiral(kBenzenePi, +1);
    const bool plus_ok = m->prepare_chiral(kBenzenePi + 1, +1) &&
                         m->chiral_sign() == 1 &&
                         m->chiral_pair_base() == kBenzenePi + 1;
    const double live_plus = m->live_lz();
    const double lz_plus = m->mean_lz();
    const bool minus_ok = m->prepare_chiral(kBenzenePi + 1, -1) &&
                          m->chiral_sign() == -1 &&
                          m->chiral_pair_base() == kBenzenePi + 1;
    const double live_minus = m->live_lz();
    const double lz_minus = m->mean_lz();
    const bool chiral_ok =
        singlet_refused && std::abs(lz_standing) < 1e-3 && plus_ok &&
        minus_ok && lz_plus > 0.35 && lz_plus < 0.60 && lz_minus < -0.35 &&
        lz_minus > -0.60 && std::abs(lz_plus + lz_minus) < 1e-3 &&
        std::abs(live_plus - lz_plus) < 2e-3 &&
        std::abs(live_minus - lz_minus) < 2e-3;
    std::fprintf(stderr,
                 "%s: <Lz> standing %.4f, chiral+ %.4f (live %.4f), chiral- "
                 "%.4f (live %.4f), singlet refused %d  [%s]\n",
                 name, lz_standing, lz_plus, live_plus, lz_minus, live_minus,
                 singlet_refused ? 1 : 0, chiral_ok ? "PASS" : "FAIL");
    if (!chiral_ok) {
        shell->request_exit(1);
        return;
    }
    shell->set_real_time();
    shell->set_time_scale(kTimeScaleMax);
    const double t0 = shell->director().sim_time();
    selftest_wait_sim_time(
        shell, t0 + 2.0, 0, [shell, name, lz_minus](bool ok_t) {
            auto* m1 = shell->ml();
            const double live_after = m1->live_lz();
            const double lz_after = m1->mean_lz();
            const bool held = ok_t && std::abs(lz_after - lz_minus) < 2e-3 &&
                              std::abs(live_after - lz_after) < 2e-3;
            std::fprintf(stderr,
                         "%s: chiral- <Lz> after 2 au real time = %.4f "
                         "(live %.4f, drift %.5f)  [%s]\n",
                         name, lz_after, live_after,
                         std::abs(lz_after - lz_minus),
                         held ? "PASS" : "FAIL");
            if (!held) {
                shell->request_exit(1);
                return;
            }
            m1->prepare(kBenzenePi);
            benzene_hold_real_time(shell, name, kBenzenePi, [shell] {
                shell->request_exit(0);
            });
        });
}

// ---- --selftest-probe-fault ------------------------------------------------

// One probe over a failed read-back: the one-shot begin fault fails the next
// read-back without latching device loss. The probe must have tried it (the
// fault is consumed) and report NaN, not a value off the stale CPU copy.
template <typename ShellT, typename Probe>
bool probe_fails_closed(ShellT* shell, const char* name, const char* what,
                        Probe probe) {
    shell->arm_begin_fault(true);
    const double v = probe();
    const bool tried = !shell->begin_fault_armed();
    shell->arm_begin_fault(false);
    const bool ok = tried && std::isnan(v);
    std::fprintf(stderr,
                 "%s: %s over a failed read-back = %g (read-back tried %d)  "
                 "[%s]\n",
                 name, what, v, tried ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

// The next read-back works again and the scene kept the GPU path.
template <typename ShellT, typename Probe>
bool probe_recovers(ShellT* shell, const char* name, const char* what,
                    Probe probe) {
    const double v = probe();
    const bool gpu = shell->director().gpu_ok();
    const bool ok = std::isfinite(v) && gpu;
    std::fprintf(stderr, "%s: %s read back again = %g, GPU path kept %d  [%s]\n",
                 name, what, v, gpu ? 1 : 0, ok ? "PASS" : "FAIL");
    return ok;
}

// Hydrogen <x>, <y>, <z>, then the verdict of both scenes.
template <typename ShellT>
void probe_fault_hydrogen_leg(ShellT* shell, const char* name, bool h2p_ok) {
    auto* h = shell->hy();
    bool ok = probe_fails_closed(shell, name, "hydrogen <x>",
                                 [h] { return h->mean_x(); });
    ok = probe_fails_closed(shell, name, "hydrogen <y>",
                            [h] { return h->mean_y(); }) && ok;
    ok = probe_fails_closed(shell, name, "hydrogen <z>",
                            [h] { return h->mean_z(); }) && ok;
    ok = probe_recovers(shell, name, "hydrogen <z>",
                        [h] { return h->mean_z(); }) && ok;
    shell->request_exit(h2p_ok && ok ? 0 : 1);
}

// The MoleculeApi probes and <H_el> on H2+, then hydrogen.
template <typename ShellT>
void probe_fault_h2p_leg(ShellT* shell, const char* name) {
    auto* m = shell->ml();
    auto* r = shell->ro();
    bool ok = probe_fails_closed(shell, name, "containment(6)",
                                 [m] { return m->containment(6.0); });
    ok = probe_fails_closed(shell, name, "core_proximity(0.55)",
                            [m] { return m->core_proximity(0.55); }) && ok;
    ok = probe_fails_closed(shell, name, "mirror_purity",
                            [m] { return m->mirror_purity(); }) && ok;
    ok = probe_fails_closed(shell, name, "mirror_parity(z)",
                            [m] { return m->mirror_parity(2); }) && ok;
    ok = probe_fails_closed(shell, name, "mean_lz",
                            [m] { return m->mean_lz(); }) && ok;
    ok = probe_fails_closed(shell, name, "H2+ <H_el>",
                            [r] { return r->electronic_energy(); }) && ok;
    ok = probe_recovers(shell, name, "H2+ <H_el>",
                        [r] { return r->electronic_energy(); }) && ok;
    shell->request_scene("hydrogen");
    poll_until(
        shell, 500, 60000,
        [shell] {
            return shell->hy() != nullptr && shell->director().sim_time() > 0.2;
        },
        [shell, name, ok] { probe_fault_hydrogen_leg(shell, name, ok); },
        [shell, name] {
            std::fprintf(stderr, "%s: hydrogen not running  [FAIL]\n", name);
            shell->request_exit(1);
        });
}

// ---- --selftest-project-fault ----------------------------------------------

// The project seam fails the one-shot begin of the first project_psi (the
// trap's trials: mean_quanta) to reach it, whatever one-shots run before;
// nothing latches, so the scene keeps the GPU path.

constexpr double kProjectFaultClockTol = 1e-6;  // au
// Fields set for one act, a relax exit or a real-time switch, and undone in
// the same callback.
constexpr double kProjectFaultExitE = 0.002;  // au
constexpr double kProjectFaultExitB = 0.01;   // au
// Field-ionizes 2pz within the poll window.
constexpr double kProjectFaultIonizeField = 0.03;  // au
// Held before the 2pz trial: 2pz -> 1s at 0.125/au (display), no jump over
// it exp(-12.5).
constexpr double kProjectFaultJumpHold = 100.0;  // au

// The decay clock: every accrued interval is in one of the three.
inline double decay_clock(const ProjectionAudit& a) {
    return a.tried_time + a.pending_time + a.dropped_time;
}

// Something was held at `at`; by `a1` exactly it was dropped and no hold is
// left: new_state() does dropped += held (the same double op as here),
// then held = 0.
inline bool project_fault_dropped_held(const ProjectionAudit& at,
                                       const ProjectionAudit& a1) {
    return at.held_time > 0.0 && a1.held_time == 0.0 &&
           a1.dropped_time == at.dropped_time + at.held_time;
}

// A measurement over a failed deposit is cancelled; `kept` = a control or
// readout the request found, still in the title. done(ok).
template <typename ShellT, typename Request, typename Done>
void project_fault_cancel(ShellT* shell, const char* name, const char* what,
                          const char* kept, Request request, Done done) {
    const ProjectionAudit a0 = shell->director().projection_audit();
    const bool fresh = !title_has(shell, "cancelled");
    request();
    shell->arm_project_fault(true);  // the measurement's deposit
    shell->sched().after(800, [shell, name, what, kept, a0, fresh, done] {
        const bool tried = !shell->project_fault_armed();
        shell->arm_project_fault(false);
        const ProjectionAudit a1 = shell->director().projection_audit();
        const long long cancelled =
            a1.measures_cancelled - a0.measures_cancelled;
        const bool said = fresh && title_has(shell, "cancelled");
        const bool left = title_has(shell, kept);
        const bool drew_none = a1.rng_next == a0.rng_next;
        const bool ok = tried && cancelled == 1 && said && left && drew_none;
        std::fprintf(stderr,
                     "%s: %s over a failed deposit: cancelled %lld, title "
                     "says so %d, '%s' kept %d, drew nothing %d (deposit "
                     "tried %d)  [%s]\n",
                     name, what, cancelled, said ? 1 : 0, kept, left ? 1 : 0,
                     drew_none ? 1 : 0, tried ? 1 : 0, ok ? "PASS" : "FAIL");
        done(ok);
    });
}

// Decay armed just before: one title-tick trial skipped, its interval held,
// then tried with all accrued since.
template <typename ShellT, typename Next>
void project_fault_skip_window(ShellT* shell, const char* name,
                               const char* scene, Next next) {
    const double t0 = shell->director().sim_time();
    const ProjectionAudit a0 = shell->director().projection_audit();
    const auto never = [shell, name, scene](const char* what) {
        std::fprintf(stderr, "%s: %s %s  [FAIL]\n", name, scene, what);
        shell->request_exit(1);
    };
    shell->sched().after(1000, [shell, name, scene, next, t0, a0, never] {
        const ProjectionAudit armed = shell->director().projection_audit();
        shell->arm_project_fault(true);
        poll_until(
            shell, 1, 5000, [shell] { return !shell->project_fault_armed(); },
            [shell, name, scene, next, t0, a0, armed, never] {
                const ProjectionAudit at = shell->director().projection_audit();
                const double sim_at = shell->director().sim_time();
                // No trial between arming and the failed tick, none on it;
                // that tick held all of pending (this 1 ms check runs
                // before the next batch, the only thing that accrues).
                const bool held =
                    at.trials_skipped - armed.trials_skipped == 1 &&
                    at.tried_time == armed.tried_time && at.pending_time > 0.0 &&
                    at.held_time == at.pending_time;
                const bool drew_none = at.rng_next == armed.rng_next;
                poll_until(
                    shell, 1, 5000,
                    [shell, at] {
                        return shell->director().projection_audit().tried_time !=
                               at.tried_time;
                    },
                    [shell, name, scene, next, t0, a0, at, sim_at, held,
                     drew_none] {
                        // Read before the batch after the trial's.
                        const ProjectionAudit t =
                            shell->director().projection_audit();
                        const double since =
                            shell->director().sim_time() - sim_at;
                        const bool drew_hold =
                            at.held_time > 0.0 && t.pending_time == 0.0 &&
                            t.held_time == 0.0 &&
                            t.dropped_time == at.dropped_time &&
                            std::abs(t.tried_time - at.tried_time -
                                     (at.held_time + since)) <
                                kProjectFaultClockTol;
                        shell->sched().after(1000, [shell, name, scene, next, t0,
                                                    a0, held, drew_none,
                                                    drew_hold] {
                            const ProjectionAudit a1 =
                                shell->director().projection_audit();
                            const double stepped =
                                shell->director().sim_time() - t0;
                            const long long skipped =
                                a1.trials_skipped - a0.trials_skipped;
                            const double clock =
                                decay_clock(a1) - decay_clock(a0);
                            const bool none_dropped =
                                a1.dropped_time == a0.dropped_time;
                            const bool kept = std::abs(clock - stepped) <
                                              kProjectFaultClockTol;
                            const bool gpu = shell->director().gpu_ok();
                            const bool ok = skipped == 1 && held && drew_none &&
                                            drew_hold && none_dropped && kept &&
                                            gpu;
                            std::fprintf(
                                stderr,
                                "%s: %s decay trial over a failed deposit: "
                                "skipped %lld, interval held %d, drew nothing "
                                "%d, the next trial tried the hold and all "
                                "since %d, "
                                "nothing dropped %d, decay clock %.4f au over "
                                "%.4f au stepped, GPU path kept %d  [%s]\n",
                                name, scene, skipped, held ? 1 : 0,
                                drew_none ? 1 : 0, drew_hold ? 1 : 0,
                                none_dropped ? 1 : 0, clock, stepped,
                                gpu ? 1 : 0, ok ? "PASS" : "FAIL");
                            next(ok);
                        });
                    },
                    [never] { never("no trial after the skip"); });
            },
            [never] { never("title tick never tried a deposit"); });
    });
}

// Decay still armed: prepare() with nothing held drops nothing; after two
// skips in a row (the top pacing between them, x1 again after) it drops just
// their hold.
template <typename ShellT, typename Prepare, typename Next>
void project_fault_drop_window(ShellT* shell, const char* name,
                               const char* scene, Prepare prepare, Next next) {
    const auto never = [shell, name, scene] {
        std::fprintf(stderr,
                     "%s: %s title tick never tried a deposit  [FAIL]\n",
                     name, scene);
        shell->request_exit(1);
    };
    const auto skipped_twice = [shell, name, scene, prepare, next, never](
                                   bool none_held) {
        shell->arm_project_fault(true);
        poll_until(
            shell, 1, 5000, [shell] { return !shell->project_fault_armed(); },
            [shell, name, scene, prepare, next, never, none_held] {
                const ProjectionAudit s1 = shell->director().projection_audit();
                const double sim_s1 = shell->director().sim_time();
                // x16: the second skip's batch steps 16 dt, so the tie
                // fails an accrual of one dt per batch.
                shell->set_time_scale(kTimeScaleMax);
                shell->arm_project_fault(true);  // the next title tick's too
                poll_until(
                    shell, 1, 5000,
                    [shell] { return !shell->project_fault_armed(); },
                    [shell, name, scene, prepare, next, none_held, s1,
                     sim_s1] {
                        const ProjectionAudit at =
                            shell->director().projection_audit();
                        const double sim_at = shell->director().sim_time();
                        // Nothing held before the first skip (none_held), so
                        // a hold at s1 is that skip's, with no trial since.
                        const bool twice =
                            s1.held_time > 0.0 &&
                            s1.held_time == s1.pending_time &&
                            at.trials_skipped == s1.trials_skipped + 1 &&
                            at.tried_time == s1.tried_time &&
                            at.dropped_time == s1.dropped_time &&
                            at.pending_time > s1.pending_time &&
                            std::abs(at.pending_time - s1.pending_time -
                                     (sim_at - sim_s1)) <
                                kProjectFaultClockTol &&
                            at.held_time == at.pending_time;
                        shell->set_time_scale(1);
                        prepare();
                        const ProjectionAudit a1 =
                            shell->director().projection_audit();
                        const double moved = decay_clock(a1) - decay_clock(at);
                        const bool untried = a1.tried_time == at.tried_time;
                        const bool gone = project_fault_dropped_held(at, a1) &&
                                          untried &&
                                          std::abs(moved) < kProjectFaultClockTol;
                        const bool ok = none_held && twice && gone;
                        std::fprintf(stderr,
                                     "%s: %s new state over two skipped "
                                     "trials in a row: held %.4f of %.4f au "
                                     "pending (two skips, all held, x16 set "
                                     "at the first, the second the first's + "
                                     "all stepped, none tried or dropped "
                                     "between %d), "
                                     "dropped %.4f (%.4f "
                                     "left), tried untouched %d, clock moved "
                                     "%.1e au; with nothing held dropped "
                                     "nothing, pending kept %d  [%s]\n",
                                     name, scene, at.held_time, at.pending_time,
                                     twice ? 1 : 0,
                                     a1.dropped_time - at.dropped_time,
                                     a1.held_time, untried ? 1 : 0, moved,
                                     none_held ? 1 : 0, ok ? "PASS" : "FAIL");
                        next(ok);
                    },
                    never);
            },
            never);
    };
    poll_until(
        shell, 1, 5000,
        [shell] {
            const ProjectionAudit a = shell->director().projection_audit();
            return a.pending_time > 0.0 && a.held_time == 0.0;
        },
        [shell, prepare, skipped_twice] {
            const ProjectionAudit b0 = shell->director().projection_audit();
            prepare();
            const ProjectionAudit b1 = shell->director().projection_audit();
            skipped_twice(b1.dropped_time == b0.dropped_time &&
                          b1.pending_time == b0.pending_time &&
                          b1.held_time == 0.0);
        },
        [shell, name, scene] {
            std::fprintf(stderr,
                         "%s: %s nothing pending, or a hold, before the new "
                         "state  [FAIL]\n",
                         name, scene);
            shell->request_exit(1);
        });
}

// Right after a skipped trial: the seam armed again, so a title batch next
// skips too (held = pending) instead of trying the hold; then() at the poll
// after the first batch with no title tick (pending > held, no trial
// since). Each chained skip's frame runs 2+ fewer ticks after its title
// tick than the skip before it (<= 8 ticks a frame, title ticks 10 apart;
// the first skip's <= 7), so at most 3 chain.
template <typename ShellT, typename Then>
void project_fault_past_hold(ShellT* shell, const char* name,
                             const char* scene, Then then) {
    const ProjectionAudit s = shell->director().projection_audit();
    shell->arm_project_fault(true);
    poll_until(
        shell, 1, 5000,
        [shell, s] {
            const ProjectionAudit a = shell->director().projection_audit();
            return a.pending_time != s.pending_time ||
                   a.tried_time != s.tried_time;
        },
        [shell, name, scene, then, s] {
            const ProjectionAudit a = shell->director().projection_audit();
            if (a.tried_time != s.tried_time) {
                std::fprintf(stderr,
                             "%s: %s: a trial ran with the seam armed  "
                             "[FAIL]\n",
                             name, scene);
                shell->request_exit(1);
                return;
            }
            if (a.trials_skipped != s.trials_skipped) {
                project_fault_past_hold(shell, name, scene, then);
                return;
            }
            shell->arm_project_fault(false);
            then();
        },
        [shell, name, scene] {
            std::fprintf(stderr,
                         "%s: %s: decay clock still after the skip  [FAIL]\n",
                         name, scene);
            shell->request_exit(1);
        });
}

// then() a batch after a skipped trial, the hold of that skip standing.
template <typename ShellT, typename Then>
void project_fault_over_hold(ShellT* shell, const char* name, const char* what,
                             Then then) {
    shell->arm_project_fault(true);
    poll_until(
        shell, 1, 5000, [shell] { return !shell->project_fault_armed(); },
        [shell, name, what, then] {
            project_fault_past_hold(shell, name, what, then);
        },
        [shell, name, what] {
            std::fprintf(stderr,
                         "%s: %s: title tick never tried a deposit  [FAIL]\n",
                         name, what);
            shell->request_exit(1);
        });
}

// Decay still armed: a made measurement over a held interval drops just the
// hold (exactly: a trial first would have cleared it). The frame that
// services it may then try the rest, which clears the hold too, so "left"
// cannot show the drop: the decay clock does, a hold also left pending or
// tried moves it by the hold.
template <typename ShellT, typename Request, typename Next>
void project_fault_measure_drop(ShellT* shell, const char* name,
                                const char* what, Request request, Next next) {
    project_fault_over_hold(shell, name, what, [shell, name, what, request,
                                                next] {
        const ProjectionAudit at = shell->director().projection_audit();
        const double sim_at = shell->director().sim_time();
        request();
        const auto report = [shell, name, what, next, at, sim_at] {
            const ProjectionAudit a1 =
                shell->director().projection_audit();
            const double dropped = a1.dropped_time - at.dropped_time;
            const double stepped =
                shell->director().sim_time() - sim_at;
            const double clock = decay_clock(a1) - decay_clock(at);
            const bool kept =
                std::abs(clock - stepped) < kProjectFaultClockTol;
            const bool none_cancelled =
                a1.measures_cancelled == at.measures_cancelled;
            const double rest_dt =
                at.pending_time - at.held_time + stepped;
            const bool rest =
                a1.tried_time == at.tried_time
                    ? std::abs(a1.pending_time - rest_dt) <
                          kProjectFaultClockTol
                    : stepped > 0.0 && a1.pending_time == 0.0 &&
                          std::abs(a1.tried_time - at.tried_time -
                                   rest_dt) < kProjectFaultClockTol;
            const bool ok = at.pending_time > at.held_time &&
                            none_cancelled &&
                            project_fault_dropped_held(at, a1) &&
                            rest && kept;
            std::fprintf(stderr,
                         "%s: %s over a held interval: dropped %.4f "
                         "of %.4f au held (%.4f pending, %.4f left), "
                         "the rest and all stepped kept pending or "
                         "tried %d (%.4f pending), decay clock %.4f "
                         "au over %.4f au stepped, none cancelled %d"
                         "  [%s]\n",
                         name, what, dropped, at.held_time,
                         at.pending_time, a1.held_time, rest ? 1 : 0,
                         a1.pending_time, clock, stepped,
                         none_cancelled ? 1 : 0, ok ? "PASS" : "FAIL");
            next(ok);
        };
        poll_until(
            shell, 1, 2000,
            [shell, at] {
                return shell->director()
                           .projection_audit()
                           .dropped_time != at.dropped_time;
            },
            report, report);
    });
}

// Decay still armed: a measurement cancelled over a held interval is no new
// state. The service runs before the batch, so its project_psi reaches the
// seam first; that frame's trial may then try all of pending.
template <typename ShellT, typename Request, typename Next>
void project_fault_cancel_keeps(ShellT* shell, const char* name,
                                const char* what, Request request, Next next) {
    project_fault_over_hold(shell, name, what, [shell, name, what, request,
                                                next] {
        const ProjectionAudit at = shell->director().projection_audit();
        const double sim_at = shell->director().sim_time();
        request();
        shell->arm_project_fault(true);  // the measurement's deposit
        poll_until(
            shell, 1, 2000,
            [shell] { return !shell->project_fault_armed(); },
            [shell, name, what, next, at, sim_at] {
                const ProjectionAudit a1 =
                    shell->director().projection_audit();
                const double stepped =
                    shell->director().sim_time() - sim_at;
                const long long cancelled =
                    a1.measures_cancelled - at.measures_cancelled;
                const bool none_dropped =
                    a1.dropped_time == at.dropped_time;
                const bool kept =
                    a1.tried_time == at.tried_time
                        ? a1.held_time == at.held_time &&
                              std::abs(a1.pending_time -
                                       at.pending_time - stepped) <
                                  kProjectFaultClockTol
                        : stepped > 0.0 && a1.held_time == 0.0 &&
                              a1.pending_time == 0.0 &&
                              std::abs(a1.tried_time - at.tried_time -
                                       (at.pending_time + stepped)) <
                                  kProjectFaultClockTol;
                const bool ok = at.held_time > 0.0 &&
                                at.pending_time > at.held_time &&
                                cancelled == 1 && none_dropped && kept;
                std::fprintf(stderr,
                             "%s: %s cancelled over a held interval: "
                             "cancelled %lld, nothing dropped %d, "
                             "the hold kept or tried with all "
                             "pending %d (held %.4f -> %.4f au, "
                             "pending %.4f -> %.4f au, %.4f au "
                             "stepped)  [%s]\n",
                             name, what, cancelled,
                             none_dropped ? 1 : 0, kept ? 1 : 0,
                             at.held_time, a1.held_time,
                             at.pending_time, a1.pending_time, stepped,
                             ok ? "PASS" : "FAIL");
                next(ok);
            },
            [shell, name, what] {
                shell->arm_project_fault(false);
                std::fprintf(stderr,
                             "%s: %s: the measurement never tried a "
                             "deposit  [FAIL]\n",
                             name, what);
                shell->request_exit(1);
            });
    });
}

// Decay re-armed over a held interval drops all of pending, the hold with it
// (restart_decay_clock does dropped += pending, the same double op as here);
// a new state then finds no hold.
template <typename ShellT, typename Rearm, typename Prepare, typename Next>
void project_fault_rearm_window(ShellT* shell, const char* name,
                                const char* scene, Rearm rearm,
                                Prepare prepare, Next next) {
    project_fault_over_hold(shell, name, scene, [shell, name, scene, rearm,
                                                 prepare, next] {
        const ProjectionAudit at = shell->director().projection_audit();
        rearm();
        const ProjectionAudit a1 = shell->director().projection_audit();
        prepare();
        const ProjectionAudit a2 = shell->director().projection_audit();
        const double moved = decay_clock(a1) - decay_clock(at);
        const bool untried = a1.tried_time == at.tried_time;
        const bool restarted =
            at.held_time > 0.0 && at.pending_time > at.held_time &&
            a1.pending_time == 0.0 && untried &&
            a1.dropped_time == at.dropped_time + at.pending_time &&
            std::abs(moved) < kProjectFaultClockTol;
        const bool none_left = a2.dropped_time == a1.dropped_time;
        const bool ok = restarted && none_left;
        std::fprintf(stderr,
                     "%s: %s decay re-armed over a held interval: pending "
                     "%.4f (held %.4f) -> %.4f au, dropped %.4f, tried "
                     "untouched %d, clock moved %.1e au; a new state then "
                     "dropped nothing %d  [%s]\n",
                     name, scene, at.pending_time, at.held_time,
                     a1.pending_time, a1.dropped_time - at.dropped_time,
                     untried ? 1 : 0, moved, none_left ? 1 : 0,
                     ok ? "PASS" : "FAIL");
        next(ok);
    });
}

// relax() re-enters the relax; a measurement that is made then ends it.
template <typename ShellT, typename Relax, typename Request, typename Next>
void project_fault_made_ends_relax(ShellT* shell, const char* name,
                                   const char* what, Relax relax,
                                   Request request, Next next) {
    relax();
    const long long c0 =
        shell->director().projection_audit().measures_cancelled;
    const bool was = title_has(shell, "relaxing");
    request();
    shell->sched().after(800, [shell, name, what, next, c0, was] {
        const bool none_cancelled =
            shell->director().projection_audit().measures_cancelled == c0;
        const bool ended = !title_has(shell, "relaxing");
        const bool ok = was && none_cancelled && ended;
        std::fprintf(stderr,
                     "%s: %s made while relaxing: relax ended %d (none "
                     "cancelled %d)  [%s]\n",
                     name, what, ended ? 1 : 0, none_cancelled ? 1 : 0,
                     ok ? "PASS" : "FAIL");
        next(ok);
    });
}

// relax() starts a relax and exit() ends it at once: true if the title said
// "relaxing" before exit() and not after. undo() then clears the control
// exit() set.
template <typename ShellT, typename Relax, typename Exit, typename Undo>
bool project_fault_relax_ended(ShellT* shell, Relax relax, Exit exit,
                               Undo undo) {
    relax();
    const bool was = title_has(shell, "relaxing");
    exit();
    const bool ended = !title_has(shell, "relaxing");
    undo();
    return was && ended;
}

// Pending at `at` was more than the hold, and by `a1` just the hold left it
// (new_state() does pending -= held, the same double op as here).
inline bool project_fault_rest_kept(const ProjectionAudit& at,
                                    const ProjectionAudit& a1) {
    return at.pending_time > at.held_time &&
           a1.pending_time == at.pending_time - at.held_time;
}

// Decay still armed: act() makes a new state over a held interval and drops
// just the hold; act() returns its own check (false = failed).
template <typename ShellT, typename Act, typename Next>
void project_fault_act_drop(ShellT* shell, const char* name, const char* what,
                            Act act, Next next) {
    project_fault_over_hold(shell, name, what, [shell, name, what, act,
                                                next] {
        const ProjectionAudit at = shell->director().projection_audit();
        const bool act_ok = act();
        const ProjectionAudit a1 = shell->director().projection_audit();
        const double moved = decay_clock(a1) - decay_clock(at);
        const bool untried = a1.tried_time == at.tried_time;
        const bool rest = project_fault_rest_kept(at, a1);
        const bool ok = act_ok && project_fault_dropped_held(at, a1) &&
                        rest && untried &&
                        std::abs(moved) < kProjectFaultClockTol;
        std::fprintf(stderr,
                     "%s: %s over a held interval: dropped %.4f of "
                     "%.4f au held (%.4f left), rest kept pending %d "
                     "(%.4f of %.4f au), tried untouched %d, clock "
                     "moved %.1e au, act check %d  [%s]\n",
                     name, what, a1.dropped_time - at.dropped_time,
                     at.held_time, a1.held_time, rest ? 1 : 0,
                     a1.pending_time, at.pending_time, untried ? 1 : 0,
                     moved, act_ok ? 1 : 0, ok ? "PASS" : "FAIL");
        // next frame
        shell->sched().after(0, [next, ok] { next(ok); });
    });
}

template <typename ShellT, typename Act>
ArcLeg project_fault_act_leg(ShellT* shell, const char* name, const char* what,
                             Act act) {
    return [shell, name, what, act](ArcVerdict next) {
        project_fault_act_drop(shell, name, what, act, next);
    };
}

// Decay still armed: a relax started over a held interval runs to its plateau
// (solver-paced, decoupled from time_scale; no sim time) and its exit drops
// just the hold.
template <typename ShellT, typename Relax, typename Next>
void project_fault_plateau_drop(ShellT* shell, const char* name,
                                const char* what, Relax relax, Next next) {
    project_fault_over_hold(shell, name, what, [shell, name, what, relax,
                                                next] {
        const ProjectionAudit at = shell->director().projection_audit();
        const double sim_at = shell->director().sim_time();
        relax();
        const bool was = title_has(shell, "relaxing");
        shell->set_time_scale(kTimeScaleMax);
        const auto report = [shell, name, what, next, at, sim_at,
                             was] {
            shell->set_time_scale(1);
            const ProjectionAudit a1 =
                shell->director().projection_audit();
            const bool ended =
                !title_has(shell, "relaxing");
            const bool untried = a1.tried_time == at.tried_time;
            const bool rest = project_fault_rest_kept(at, a1);
            const double stepped =
                shell->director().sim_time() - sim_at;
            const double clock = decay_clock(a1) - decay_clock(at);
            const bool kept =
                std::abs(clock - stepped) < kProjectFaultClockTol;
            const bool ok = was && ended && untried && rest &&
                            stepped == 0.0 && kept &&
                            project_fault_dropped_held(at, a1);
            std::fprintf(stderr,
                         "%s: %s: relax on %d, ended %d, dropped %.4f "
                         "of %.4f au held (%.4f left), rest kept "
                         "pending %d (%.4f of %.4f au), tried "
                         "untouched %d, decay clock %.4f au over "
                         "%.4f au stepped  [%s]\n",
                         name, what, was ? 1 : 0, ended ? 1 : 0,
                         a1.dropped_time - at.dropped_time,
                         at.held_time, a1.held_time, rest ? 1 : 0,
                         a1.pending_time, at.pending_time,
                         untried ? 1 : 0, clock, stepped,
                         ok ? "PASS" : "FAIL");
            next(ok);
        };
        poll_until(
            shell, 1, 60000,
            [shell, at] {
                return shell->director()
                           .projection_audit()
                           .dropped_time != at.dropped_time;
            },
            report, report);
    });
}

// set() switches something in real time, no new state (returns whether it
// took); M then is one; undo() clears what set() set.
template <typename ShellT, typename Set, typename Undo>
bool project_fault_then_m(ShellT* shell, Set set, Undo undo) {
    const ProjectionAudit b0 = shell->director().projection_audit();
    const bool took = set();
    const ProjectionAudit b1 = shell->director().projection_audit();
    shell->measure_now();
    undo();
    return took && b1.tried_time == b0.tried_time &&
           b1.pending_time == b0.pending_time &&
           b1.held_time == b0.held_time && b1.dropped_time == b0.dropped_time;
}

// Key 1 for project_fault_then_m: true if no relax is left (none was: then()
// runs in real time).
template <typename ShellT>
bool project_fault_key1(ShellT* shell) {
    shell->set_real_time();
    return !title_has(shell, "relaxing");
}

// Trap, decay armed: a re-arm (D twice) over a held interval. Ends the arc.
template <typename ShellT>
void project_fault_trap_rearm(ShellT* shell, const char* name, bool ok_in) {
    project_fault_rearm_window(
        shell, name, "trap",
        [shell] {
            shell->press('D');
            shell->press('D');
        },
        [shell] { shell->press('5'); },
        [shell, ok_in](bool rearm_ok) {
            shell->request_exit(ok_in && rearm_ok ? 0 : 1);
        });
}

// Trap, decay armed: each act is a new state over a held interval (key 1
// alone is none). Then the re-arm.
template <typename ShellT>
void project_fault_trap_acts(ShellT* shell, const char* name, bool ok_in) {
    const auto relax = [shell] { shell->press('2'); };
    run_legs(
        ok_in,
        {project_fault_act_leg(
             shell, name, "trap M after key 1 in real time",
             [shell] {
                 return project_fault_then_m(
                     shell, [shell] { return project_fault_key1(shell); },
                     [] {});
             }),
         project_fault_act_leg(shell, name, "trap R",
                               [shell] {
                                   shell->reset_simulation();
                                   return true;
                               }),
         project_fault_act_leg(
             shell, name, "trap relax ended by key 1",
             [shell, relax] {
                 return project_fault_relax_ended(
                     shell, relax, [shell] { shell->set_real_time(); }, [] {});
             }),
         [shell, name, relax](ArcVerdict next) {
             project_fault_plateau_drop(shell, name, "trap relax plateau", relax,
                                        next);
         }},
        [shell, name](bool ok) { project_fault_trap_rearm(shell, name, ok); });
}

// Trap, decay armed: the hold over a skip, a new state and key E. Then the
// acts.
template <typename ShellT>
void project_fault_trap_decay(ShellT* shell, const char* name, bool ok_in) {
    const auto key_e = [shell] { shell->press('E'); };
    run_legs(
        ok_in,
        {[shell, name](ArcVerdict next) {
             project_fault_skip_window(shell, name, "trap", next);
         },
         [shell, name](ArcVerdict next) {
             project_fault_drop_window(
                 shell, name, "trap", [shell] { shell->press('5'); }, next);
         },
         [shell, name, key_e](ArcVerdict next) {
             project_fault_measure_drop(shell, name, "trap key E", key_e, next);
         },
         [shell, name, key_e](ArcVerdict next) {
             project_fault_cancel_keeps(shell, name, "trap key E", key_e, next);
         }},
        [shell, name](bool ok) { project_fault_trap_acts(shell, name, ok); });
}

// Trap: its key E over a failed deposit, paused mid-relax, is cancelled and
// leaves the relax on; a made one ends it. Then its decay legs (the same base
// paths, through the trap's own keys).
template <typename ShellT>
void project_fault_trap_leg(ShellT* shell, const char* name, bool ok_in) {
    shell->request_scene("harmonic");
    poll_until(
        shell, 500, 60000,
        [shell] {
            return shell->hy() == nullptr && shell->director().sim_time() > 0.2;
        },
        [shell, name, ok_in] {
            shell->press('5');  // builds the ladder, one rung up
            shell->sched().after(1500, [shell, name, ok_in] {
                shell->toggle_pause();  // the relax cannot finish under the check
                shell->press('2');
                project_fault_cancel(
                    shell, name, "trap key E while relaxing", "relaxing",
                    [shell] { shell->press('E'); },
                    [shell, name, ok_in](bool ok) {
                        project_fault_made_ends_relax(
                            shell, name, "trap key E",
                            [shell] { shell->press('2'); },
                            [shell] { shell->press('E'); },
                            [shell, name, ok_in, ok](bool made_ok) {
                                shell->toggle_pause();
                                shell->press('D');  // decay on: pending restarts at 0
                                project_fault_trap_decay(
                                    shell, name, ok_in && ok && made_ok);
                            });
                    });
            });
        },
        [shell, name] {
            std::fprintf(stderr, "%s: trap not running  [FAIL]\n", name);
            shell->request_exit(1);
        });
}

// Hydrogen, decay still armed: a re-arm over a held interval drops all
// pending. Then the trap.
template <typename ShellT>
void project_fault_hydrogen_rearm(ShellT* shell, const char* name,
                                  bool ok_in) {
    project_fault_rearm_window(
        shell, name, "hydrogen",
        [shell] {
            shell->hy()->set_decay(false);
            shell->hy()->set_decay(true);
        },
        [shell] { shell->hy()->excite_n3(); },
        [shell, name, ok_in](bool rearm_ok) {
            shell->hy()->set_decay(false);
            project_fault_trap_leg(shell, name, ok_in && rearm_ok);
        });
}

// project_fault_then_m's set(): `on` switches a control on in real time;
// true if the title then shows `shown`.
template <typename ShellT, typename On>
auto project_fault_switch_on(ShellT* shell, On on, const char* shown) {
    return [shell, on, shown] {
        on();
        return title_has(shell, shown);
    };
}

// Hydrogen, decay still armed: each act is a new state over a held interval
// (a switch in real time alone is none: M after it is). Then the re-arm.
template <typename ShellT>
void project_fault_hydrogen_acts(ShellT* shell, const char* name, bool ok_in) {
    const auto relax = [shell] { shell->hy()->set_relaxing(); };
    const auto e_on = [shell] { shell->hy()->set_efield_e0(kProjectFaultExitE); };
    const auto e_off = [shell] { shell->hy()->set_efield_e0(0.0); };
    const auto b_on = [shell] { shell->hy()->set_bfield_b(kProjectFaultExitB); };
    const auto b_off = [shell] { shell->hy()->set_bfield_b(0.0); };
    const auto laser_on = [shell] {
        shell->hy()->set_laser_axis(LaserAxis::Z);
    };
    const auto laser_off = [shell] {
        shell->hy()->set_laser_axis(LaserAxis::Off);
    };
    const auto act_leg = [shell, name](const char* what, auto act) {
        return project_fault_act_leg(shell, name, what, act);
    };
    run_legs(
        ok_in,
        {act_leg("hydrogen M after key 1 in real time",
                 [shell] {
                     return project_fault_then_m(
                         shell, [shell] { return project_fault_key1(shell); },
                         [] {});
                 }),
         act_leg("hydrogen M after an E field in real time",
                 [shell, e_on, e_off] {
                     return project_fault_then_m(
                         shell, project_fault_switch_on(shell, e_on, "E-field"),
                         e_off);
                 }),
         act_leg("hydrogen M after a B field in real time",
                 [shell, b_on, b_off] {
                     return project_fault_then_m(
                         shell, project_fault_switch_on(shell, b_on, "B-field"),
                         b_off);
                 }),
         act_leg("hydrogen M after the laser in real time",
                 [shell, laser_on, laser_off] {
                     return project_fault_then_m(
                         shell,
                         project_fault_switch_on(shell, laser_on, "laser Z"),
                         laser_off);
                 }),
         act_leg("hydrogen K",
                 [shell] {
                     shell->hy()->seed_kepler();
                     return true;
                 }),
         act_leg("hydrogen prepare 2pz",
                 [shell] {
                     shell->hy()->debug_prepare_state(kP2Z);
                     return true;
                 }),
         act_leg("hydrogen prepare (2s + 2pz)",
                 [shell] {
                     shell->hy()->debug_prepare_superposition(kS2, kP2Z);
                     return true;
                 }),
         act_leg("hydrogen R",
                 [shell] {
                     shell->reset_simulation();
                     return true;
                 }),
         act_leg("hydrogen relax ended by key 1",
                 [shell, relax] {
                     return project_fault_relax_ended(
                         shell, relax, [shell] { shell->set_real_time(); },
                         [] {});
                 }),
         act_leg("hydrogen relax ended by the laser",
                 [shell, relax, laser_on, laser_off] {
                     return project_fault_relax_ended(shell, relax, laser_on,
                                                      laser_off);
                 }),
         act_leg("hydrogen relax ended by an E field",
                 [shell, relax, e_on, e_off] {
                     return project_fault_relax_ended(shell, relax, e_on, e_off);
                 }),
         act_leg("hydrogen relax ended by a B field",
                 [shell, relax, b_on, b_off] {
                     return project_fault_relax_ended(shell, relax, b_on, b_off);
                 }),
         [shell, name, relax](ArcVerdict next) {
             project_fault_plateau_drop(shell, name, "hydrogen relax plateau",
                                        relax, next);
         }},
        [shell, name](bool ok) {
            project_fault_hydrogen_rearm(shell, name, ok);
        });
}

// Hydrogen, decay still armed: key E and an n-shell over a held interval,
// made, then cancelled. Then the acts.
template <typename ShellT>
void project_fault_hydrogen_drops(ShellT* shell, const char* name,
                                  bool ok_in) {
    const auto key_e = [shell] { shell->hy()->measure_energy_now(); };
    const auto n_shell = [shell] { shell->hy()->measure_n_shell_now(); };
    run_legs(
        ok_in,
        {[shell, name, key_e](ArcVerdict next) {
             project_fault_measure_drop(shell, name, "hydrogen key E", key_e,
                                        next);
         },
         [shell, name, n_shell](ArcVerdict next) {
             project_fault_measure_drop(shell, name, "hydrogen n-shell", n_shell,
                                        next);
         },
         [shell, name, key_e](ArcVerdict next) {
             project_fault_cancel_keeps(shell, name, "hydrogen key E", key_e,
                                        next);
         },
         [shell, name, n_shell](ArcVerdict next) {
             project_fault_cancel_keeps(shell, name, "hydrogen n-shell", n_shell,
                                        next);
         }},
        [shell, name](bool ok) {
            project_fault_hydrogen_acts(shell, name, ok);
        });
}

// Hydrogen 2pz, decay armed (a0, sim0 read at the prepare): trials skipped
// back to back (the seam armed again in the poll that sees each skip, before
// the next title batch) at the top pacing until the hold passes
// kProjectFaultJumpHold, then once more at x1. The trial after them tries it
// all and jumps; it clears the hold before the jump's new state, so nothing
// is dropped.
template <typename ShellT, typename Next>
void project_fault_jump_hold(ShellT* shell, const char* name,
                             ProjectionAudit a0, double sim0, bool last,
                             Next next) {
    shell->arm_project_fault(true);
    poll_until(
        shell, 1, 15000, [shell] { return !shell->project_fault_armed(); },
        [shell, name, a0, sim0, last, next] {
            const ProjectionAudit at = shell->director().projection_audit();
            const double sim_at = shell->director().sim_time();
            const bool all_held =
                at.tried_time == a0.tried_time &&
                at.dropped_time == a0.dropped_time &&
                at.held_time == at.pending_time &&
                std::abs(at.pending_time - a0.pending_time - (sim_at - sim0)) <
                    kProjectFaultClockTol;
            if (all_held && !last) {
                const bool past = at.held_time > kProjectFaultJumpHold;
                shell->set_time_scale(past ? 1 : kTimeScaleMax);
                project_fault_jump_hold(shell, name, a0, sim0, past, next);
                return;
            }
            shell->set_time_scale(1);
            const long long p_at = shell->hy()->photon_count();
            poll_until(
                shell, 1, 5000,
                [shell, at] {
                    return shell->director().projection_audit().tried_time !=
                           at.tried_time;
                },
                [shell, name, a0, next, at, sim_at, p_at, all_held] {
                    // Read before the batch after the trial's.
                    const ProjectionAudit t =
                        shell->director().projection_audit();
                    const double since = shell->director().sim_time() - sim_at;
                    const long long photons =
                        shell->hy()->photon_count() - p_at;
                    const bool long_hold =
                        all_held && at.held_time > kProjectFaultJumpHold;
                    const bool cleared =
                        t.pending_time == 0.0 && t.held_time == 0.0;
                    const bool none_dropped = t.dropped_time == a0.dropped_time;
                    const bool drew_hold =
                        std::abs(t.tried_time - at.tried_time -
                                 (at.held_time + since)) <
                        kProjectFaultClockTol;
                    const bool ok = long_hold && photons >= 1 && cleared &&
                                    none_dropped && drew_hold;
                    std::fprintf(stderr,
                                 "%s: hydrogen 2pz trial over a held "
                                 "interval: %lld skips held %.4f of %.4f au "
                                 "pending (all held: the prepare's + all "
                                 "stepped, none tried or dropped %d), the "
                                 "next trial jumped %d (its photons %lld), "
                                 "pending and held 0 %d, "
                                 "nothing dropped since the prepare %d, tried "
                                 "the hold and all since %d (%.4f au since)  "
                                 "[%s]\n",
                                 name, at.trials_skipped - a0.trials_skipped,
                                 at.held_time, at.pending_time,
                                 all_held ? 1 : 0, photons >= 1 ? 1 : 0,
                                 photons, cleared ? 1 : 0,
                                 none_dropped ? 1 : 0, drew_hold ? 1 : 0,
                                 since, ok ? "PASS" : "FAIL");
                    next(ok);
                },
                [shell, name] {
                    std::fprintf(stderr,
                                 "%s: hydrogen no trial after the hold  "
                                 "[FAIL]\n",
                                 name);
                    shell->request_exit(1);
                });
        },
        [shell, name] {
            std::fprintf(stderr,
                         "%s: hydrogen title tick never tried a deposit  "
                         "[FAIL]\n",
                         name);
            shell->request_exit(1);
        });
}

// Hydrogen, decay still armed: prepare 2pz (a new state, nothing held), read
// a0 and sim0, then project_fault_jump_hold from the top pacing.
template <typename ShellT, typename Next>
void project_fault_jump_window(ShellT* shell, const char* name, Next next) {
    shell->hy()->debug_prepare_state(kP2Z);
    const ProjectionAudit a0 = shell->director().projection_audit();
    const double sim0 = shell->director().sim_time();
    shell->set_time_scale(kTimeScaleMax);
    project_fault_jump_hold(shell, name, a0, sim0, false, next);
}

// Hydrogen decay from the ground: nothing to emit, only the clock moves; then
// a 2pz jump over a long hold and a new state over a held interval.
template <typename ShellT>
void project_fault_decay_leg(ShellT* shell, const char* name, bool ok_in) {
    auto* h = shell->hy();
    h->debug_prepare_state(kS1);
    h->set_decay(true);  // pending restarts at 0
    run_legs(
        ok_in,
        {[shell, name](ArcVerdict next) {
             project_fault_skip_window(shell, name, "hydrogen", next);
         },
         [shell, name](ArcVerdict next) {
             project_fault_jump_window(shell, name, next);
         },
         [shell, name](ArcVerdict next) {
             project_fault_drop_window(
                 shell, name, "hydrogen", [shell] { shell->hy()->excite_n3(); },
                 next);
         }},
        [shell, name](bool ok) {
            project_fault_hydrogen_drops(shell, name, ok);
        });
}

// Laser readouts over a failed title-tick deposit: P(1s) and P(2pz) NaN for
// that tick, the Rabi peak unchanged; the next ticks read them again.
template <typename ShellT>
void project_fault_laser_leg(ShellT* shell, const char* name, bool ok_in) {
    auto* h = shell->hy();
    h->debug_prepare_state(kS1);
    h->set_laser_axis(LaserAxis::Z);
    shell->sched().after(600, [shell, name, ok_in] {
        const double peak0 = shell->hy()->peak_excited_population();
        shell->arm_project_fault(true);  // the next title tick's deposit
        poll_until(
            shell, 1, 5000, [shell] { return !shell->project_fault_armed(); },
            [shell, name, ok_in, peak0] {
                auto* h = shell->hy();
                const double g = h->laser_ground_population();
                const double x = h->laser_excited_population();
                const double peak = h->peak_excited_population();
                shell->sched().after(600, [shell, name, ok_in, g, x, peak,
                                           peak0] {
                    auto* h = shell->hy();
                    const double g2 = h->laser_ground_population();
                    const double x2 = h->laser_excited_population();
                    const bool unknown =
                        std::isnan(g) && std::isnan(x) && peak == peak0;
                    const bool back = g2 > 0.5 && x2 >= 0.0 && x2 < 0.5;
                    const bool gpu = shell->director().gpu_ok();
                    const bool ok = unknown && back && gpu;
                    std::fprintf(stderr,
                                 "%s: laser P(1s), P(2pz) over a failed "
                                 "deposit = %g, %g (Rabi peak %g -> %g); next "
                                 "ticks %.3f, %.3f, GPU path kept %d  [%s]\n",
                                 name, g, x, peak0, peak, g2, x2, gpu ? 1 : 0,
                                 ok ? "PASS" : "FAIL");
                    h->set_laser_axis(LaserAxis::Off);
                    project_fault_decay_leg(shell, name, ok_in && ok);
                });
            },
            [shell, name] {
                std::fprintf(stderr,
                             "%s: laser title tick never tried a deposit  "
                             "[FAIL]\n",
                             name);
                shell->request_exit(1);
            });
    });
}

// Prepare 2pz and field-ionize it until the absorbed-flux tally reads > 1%;
// then paused (the tally cannot move) and, the batch drained, then().
template <typename ShellT, typename Then>
void project_fault_ionize(ShellT* shell, const char* name, Then then) {
    shell->hy()->debug_prepare_state(kP2Z);
    shell->hy()->set_efield_e0(kProjectFaultIonizeField);
    shell->set_time_scale(kTimeScaleMax);
    poll_until(
        shell, 200, 60000,
        [shell] { return shell->hy()->ionized_fraction() > 0.01; },
        [shell, then] {
            shell->hy()->set_efield_e0(0.0);
            shell->set_time_scale(1);
            shell->toggle_pause();
            shell->sched().after(200, then);
        },
        [shell, name] {
            std::fprintf(stderr, "%s: 2pz ionized <= 1%% in 60 s  [FAIL]\n",
                         name);
            shell->request_exit(1);
        });
}

// A decay jump is a new state: over a fresh field-ionized psi, decay armed
// and MCWF damping off (the no-jump branch would steer the psi onto its 2s
// part, away from the photon), the first photon restarts the tally. Then
// the laser leg (decay off, damping back on).
template <typename ShellT>
void project_fault_jump_leg(ShellT* shell, const char* name, bool ok_in) {
    project_fault_ionize(shell, name, [shell, name, ok_in] {
        auto* h = shell->hy();
        const double before = h->ionized_fraction();
        const long long p0 = h->photon_count();
        h->set_mcwf_damping(false);
        h->set_decay(true);
        shell->toggle_pause();
        shell->set_time_scale(kTimeScaleMax);
        const auto report = [shell, name, ok_in, before, p0] {
            auto* h = shell->hy();
            const bool jumped = h->photon_count() > p0;
            const double after = h->ionized_fraction();
            const bool ok = jumped && after == 0.0;
            std::fprintf(stderr,
                         "%s: decay armed over a %.2f%% tally: photon %d, "
                         "tally %.4f%% after it (restarted %d)  [%s]\n",
                         name, before * 100.0, jumped ? 1 : 0, after * 100.0,
                         ok ? 1 : 0, ok ? "PASS" : "FAIL");
            shell->set_time_scale(1);
            h->set_decay(false);
            h->set_mcwf_damping(true);
            project_fault_laser_leg(shell, name, ok_in && ok);
        };
        poll_until(
            shell, 1, 120000,
            [shell, p0] { return shell->hy()->photon_count() > p0; }, report,
            report);
    });
}

// A made n-shell is a new state in either verdict (a shell; or the deficit,
// psi <- (1 - P) psi): over an ionized psi, paused, it restarts the tally.
// Made on the psi found, then on fresh ionizations until the deficit is
// drawn (a Born draw; at most `tries` in all). Then the jump leg.
template <typename ShellT>
void project_fault_deficit_leg(ShellT* shell, const char* name, bool ok_in,
                               int tries) {
    const double before = shell->hy()->ionized_fraction();
    const long long c0 =
        shell->director().projection_audit().measures_cancelled;
    shell->hy()->measure_n_shell_now();  // no fault armed: this one measures
    shell->sched().after(800, [shell, name, ok_in, tries, before, c0] {
        const int n = shell->hy()->last_partial_outcome();
        const double after = shell->hy()->ionized_fraction();
        const bool made =
            shell->director().projection_audit().measures_cancelled == c0;
        const bool ok = made && before > 0.0 && after == 0.0;
        std::fprintf(stderr,
                     "%s: n-shell made over a %.2f%% tally: outcome %d, "
                     "tally %.4f%% after it (restarted %d)  [%s]\n",
                     name, before * 100.0, n, after * 100.0, ok ? 1 : 0,
                     ok ? "PASS" : "FAIL");
        shell->toggle_pause();
        if (n != kPartialOutcomeContinuum && tries > 1) {
            project_fault_ionize(shell, name, [shell, name, ok_in, ok, tries] {
                project_fault_deficit_leg(shell, name, ok_in && ok, tries - 1);
            });
            return;
        }
        project_fault_jump_leg(shell, name, ok_in && ok);
    });
}

// The absorbed-flux tally survives a cancelled measurement: field-ionize 2pz
// until it reads > 1%, then, paused (the tally cannot move), key E over a
// failed deposit leaves it exactly as it was and on the title (an outcome
// would restart it); then the same for an n-shell after a reset and a fresh
// ionization (a fresh title: no "cancelled"). Then the deficit leg on that
// psi.
template <typename ShellT>
void project_fault_ionized_leg(ShellT* shell, const char* name, bool ok_in) {
    shell->director().reset_simulation();  // a fresh title: no "cancelled"
    project_fault_ionize(shell, name, [shell, name, ok_in] {
        const double before = shell->hy()->ionized_fraction();
        project_fault_cancel(
            shell, name, "key E after ionization", "ionized",
            [shell] { shell->hy()->measure_energy_now(); },
            [shell, name, ok_in, before](bool e_ok) {
                const double after = shell->hy()->ionized_fraction();
                const bool e_kept = after == before;
                std::fprintf(stderr,
                             "%s: ionized %.2f%% -> %.2f%% over the cancelled "
                             "key E (tally kept %d)  [%s]\n",
                             name, before * 100.0, after * 100.0,
                             e_kept ? 1 : 0, e_kept ? "PASS" : "FAIL");
                shell->toggle_pause();
                shell->director().reset_simulation();  // a fresh title again
                project_fault_ionize(shell, name, [shell, name, ok_in, e_ok,
                                                   e_kept] {
                    const double before = shell->hy()->ionized_fraction();
                    project_fault_cancel(
                        shell, name, "n-shell after ionization", "ionized",
                        [shell] { shell->hy()->measure_n_shell_now(); },
                        [shell, name, ok_in, before, e_ok, e_kept](bool n_ok) {
                            const double after =
                                shell->hy()->ionized_fraction();
                            const bool n_kept = after == before;
                            std::fprintf(stderr,
                                         "%s: ionized %.2f%% -> %.2f%% over "
                                         "the cancelled n-shell (tally kept "
                                         "%d)  [%s]\n",
                                         name, before * 100.0, after * 100.0,
                                         n_kept ? 1 : 0,
                                         n_kept ? "PASS" : "FAIL");
                            project_fault_deficit_leg(
                                shell, name,
                                ok_in && e_ok && e_kept && n_ok && n_kept, 6);
                        });
                });
            });
    });
}

// Still paused: an n-shell, then a key E, each made mid-relax, ends the relax;
// an n-shell made mid key 3 relax (to 2p, deflated) ends that one. Then the
// ionization leg.
template <typename ShellT>
void project_fault_relax_made(ShellT* shell, const char* name, bool ok_in) {
    const auto relax = [shell] { shell->hy()->set_relaxing(); };
    const auto n_shell = [shell] { shell->hy()->measure_n_shell_now(); };
    run_legs(
        ok_in,
        {[shell, name, relax, n_shell](ArcVerdict next) {
             project_fault_made_ends_relax(shell, name, "n-shell", relax,
                                           n_shell, next);
         },
         [shell, name, relax](ArcVerdict next) {
             project_fault_made_ends_relax(
                 shell, name, "key E", relax,
                 [shell] { shell->hy()->measure_energy_now(); }, next);
         },
         [shell, name, n_shell](ArcVerdict next) {
             project_fault_made_ends_relax(
                 shell, name, "n-shell (key 3 relax)",
                 [shell] { shell->hy()->relax_to_excited(); }, n_shell, next);
         }},
        [shell, name](bool ok) {
            shell->toggle_pause();
            project_fault_ionized_leg(shell, name, ok);
        });
}

// Paused (the relax cannot finish under the check): key E, then (after a
// reset clears the "cancelled" label and the relax is re-entered) an n-shell
// measurement over a failed deposit leave the relax on.
template <typename ShellT>
void project_fault_relax_leg(ShellT* shell, const char* name, bool ok_in) {
    shell->toggle_pause();
    shell->hy()->set_relaxing();
    project_fault_cancel(
        shell, name, "key E while relaxing", "relaxing",
        [shell] { shell->hy()->measure_energy_now(); },
        [shell, name, ok_in](bool e_ok) {
            shell->director().reset_simulation();
            shell->hy()->set_relaxing();
            project_fault_cancel(
                shell, name, "n-shell while relaxing", "relaxing",
                [shell] { shell->hy()->measure_n_shell_now(); },
                [shell, name, ok_in, e_ok](bool n_ok) {
                    project_fault_relax_made(shell, name,
                                             ok_in && e_ok && n_ok);
                });
        });
}

// An n-shell measurement over a failed deposit, the laser on: cancelled the
// same way; (1s + 2pz) / sqrt 2 spans two shells, so both halves staying
// means psi untouched. The next n-shell measures and cuts the laser.
template <typename ShellT>
void project_fault_partial_leg(ShellT* shell, const char* name, bool ok_in) {
    auto* h = shell->hy();
    h->debug_prepare_superposition(kS1, kP2Z);
    h->set_laser_axis(LaserAxis::Z);
    const int before = h->last_partial_outcome();
    project_fault_cancel(
        shell, name, "n-shell", "laser Z:",
        [shell] { shell->hy()->measure_n_shell_now(); },
        [shell, name, ok_in, before](bool cancel_ok) {
            auto* h = shell->hy();
            const int outcome = h->last_partial_outcome();
            const double pg = h->probe_population(kS1);
            const double pz = h->probe_population(kP2Z);
            const bool untouched = outcome == before &&
                                   is_half(pg) && is_half(pz);
            const bool ok = cancel_ok && untouched;
            std::fprintf(stderr,
                         "%s: n-shell over a failed deposit: outcome %d -> "
                         "%d, P(1s)=%.2f P(2pz)=%.2f  [%s]\n",
                         name, before, outcome, pg, pz,
                         untouched ? "PASS" : "FAIL");
            const long long c1 =
                shell->director().projection_audit().measures_cancelled;
            h->measure_n_shell_now();  // no fault armed: this one measures
            shell->sched().after(800, [shell, name, ok_in, ok, c1] {
                const int n = shell->hy()->last_partial_outcome();
                const bool none_cancelled =
                    shell->director().projection_audit().measures_cancelled ==
                    c1;
                const bool cut = !title_has(shell, "laser");
                const bool measured = (n == 1 || n == 2) && none_cancelled;
                std::fprintf(stderr,
                             "%s: n-shell again: outcome %d, laser cut %d  "
                             "[%s]\n",
                             name, n, cut ? 1 : 0,
                             measured && cut ? "PASS" : "FAIL");
                project_fault_relax_leg(shell, name,
                                        ok_in && ok && measured && cut);
            });
        });
}

// Key E over a failed deposit, the laser on: cancelled (no outcome; psi
// untouched: both halves stay). The next key E measures, cuts the laser and
// flushes once (the flush runs only with the drive off).
template <typename ShellT>
void project_fault_energy_leg(ShellT* shell, const char* name, bool ok_in) {
    auto* h = shell->hy();
    h->set_laser_axis(LaserAxis::Z);
    const int before = h->last_measured_index();
    project_fault_cancel(
        shell, name, "key E", "laser Z:",
        [shell] { shell->hy()->measure_energy_now(); },
        [shell, name, ok_in, before](bool cancel_ok) {
            auto* h = shell->hy();
            const int outcome = h->last_measured_index();
            const double ps = h->probe_population(kS2);
            const double pz = h->probe_population(kP2Z);
            const bool untouched = outcome == before &&
                                   is_half(ps) && is_half(pz);
            const bool ok = cancel_ok && untouched;
            std::fprintf(stderr,
                         "%s: key E over a failed deposit: outcome %d -> %d, "
                         "P(2s)=%.2f P(2pz)=%.2f  [%s]\n",
                         name, before, outcome, ps, pz,
                         untouched ? "PASS" : "FAIL");
            const ProjectionAudit b1 = shell->director().projection_audit();
            h->measure_energy_now();  // no fault armed: this one measures
            shell->sched().after(800, [shell, name, ok_in, ok, b1] {
                const int idx = shell->hy()->last_measured_index();
                const ProjectionAudit a1 = shell->director().projection_audit();
                const bool none_cancelled =
                    a1.measures_cancelled == b1.measures_cancelled;
                const bool cut = !title_has(shell, "laser");
                const long long flushed = a1.flushes - b1.flushes;
                const bool measured =
                    (idx == kS2 || idx == kP2Z) && none_cancelled;
                const bool ok_e = measured && cut && flushed == 1;
                std::fprintf(stderr,
                             "%s: key E again: outcome %d, laser cut %d, "
                             "flushed %lld  [%s]\n",
                             name, idx, cut ? 1 : 0, flushed,
                             ok_e ? "PASS" : "FAIL");
                project_fault_partial_leg(shell, name, ok_in && ok && ok_e);
            });
        });
}

// Hydrogen probe_population over a failed deposit: NaN; the next deposit
// reads P(2s) of the prepared (2s + 2pz) / sqrt 2, about one half.
template <typename ShellT>
void project_fault_probe_leg(ShellT* shell, const char* name) {
    auto* h = shell->hy();
    shell->arm_project_fault(true);
    const double p = h->probe_population(kS2);
    const bool tried = !shell->project_fault_armed();
    shell->arm_project_fault(false);
    const double q = h->probe_population(kS2);
    const bool gpu = shell->director().gpu_ok();
    const bool ok = tried && std::isnan(p) && is_half(q) && gpu;
    std::fprintf(stderr,
                 "%s: P(2s) over a failed deposit = %g (deposit tried %d), "
                 "next deposit %.3f, GPU path kept %d  [%s]\n",
                 name, p, tried ? 1 : 0, q, gpu ? 1 : 0, ok ? "PASS" : "FAIL");
    project_fault_energy_leg(shell, name, ok);
}

// next() once the relax is over; one that never ends is a FAIL.
template <typename ShellT, typename Next>
void after_relax(ShellT* shell, const char* name, Next next) {
    poll_until(
        shell, 160, 20000,
        [shell] { return !title_has(shell, "relaxing"); }, next,
        [shell, name] {
            std::fprintf(stderr, "%s: relax TIMEOUT  [FAIL]\n", name);
            shell->request_exit(1);
        });
}

// ---- --selftest-magnetic ---------------------------------------------------

constexpr double kMagneticArcB = 0.08;  // au, along z

// The field still on, the x-dipole of (2s + 2p_x) / sqrt 2 must turn by
// +(B/2) t: H = +(B/2) L_z for the electron, so +z turns x toward y.
template <typename ShellT>
void magnetic_direction_leg(ShellT* shell, const char* name, bool ok_in) {
    shell->hy()->debug_prepare_superposition(kS2, kP2X);
    const double t0 = shell->director().sim_time();
    const double x0 = shell->hy()->mean_x();
    selftest_wait_sim_time(
        shell, t0 + 15.0, 0, [shell, name, ok_in, t0, x0](bool ok_t) {
            const double sgn = x0 < 0.0 ? -1.0 : 1.0;
            const double x = sgn * shell->hy()->mean_x();
            const double y = sgn * shell->hy()->mean_y();
            const double turned = std::atan2(y, x);
            const double want =
                0.5 * kMagneticArcB * (shell->director().sim_time() - t0);
            const bool ok = ok_t && std::abs(x0) > 1.0 &&
                            std::abs(turned - want) < 0.1;
            std::fprintf(stderr,
                         "%s: (2s + 2px) dipole, <x> = %.2f at first, turned "
                         "%.3f rad of %.3f  [%s]\n",
                         name, x0, turned, want, ok ? "PASS" : "FAIL");
            shell->request_exit(ok_in && ok ? 0 : 1);
        });
}

// ---- --selftest-scene ------------------------------------------------------

template <typename ShellT>
struct SceneLeg {
    const char* scene;
    bool gpu;                // 3D scenes step on the GPU, 1D ones on the CPU
    bool emits;              // the status reports the coherent state's power
    bool (*is_it)(ShellT*);  // that scene's capability seams
};

// "emit P = " of the status line (au), NaN without one.
template <typename ShellT>
double status_emit_power(ShellT* shell) {
    const std::string tag = "emit P = ";
    const std::string& s = shell->status_text();
    const std::size_t at = s.find(tag);
    return at == std::string::npos
               ? std::numeric_limits<double>::quiet_NaN()
               : std::strtod(s.c_str() + at + tag.size(), nullptr);
}

// Hops through legs[i..]: each scene must run, be the one asked for, step on
// its own path and have its frame drawn by the rebuilt renderer.
template <typename ShellT>
void selftest_scene_legs(ShellT* shell, const char* name,
                         std::vector<SceneLeg<ShellT>> legs, std::size_t i,
                         bool ok_in) {
    if (i == legs.size()) {
        std::fprintf(stderr, "%s: %zu hops  [%s]\n", name, i,
                     ok_in ? "PASS" : "FAIL");
        shell->request_exit(ok_in ? 0 : 1);
        return;
    }
    const char* scene = legs[i].scene;
    selftest_hop(shell, scene, [shell, name, legs, i, ok_in](bool runs) {
        const SceneLeg<ShellT>& leg = legs[i];
        const bool is_it = leg.is_it(shell);
        const bool path = shell->director().gpu_ok() == leg.gpu;
        // (2/3) alpha^3 (w^2 x0 cos wt)^2 = 6.48e-8 cos^2 wt, w = 0.25,
        // x0 = 8, read at t ~ 1.2 au.
        const double p = status_emit_power(shell);
        const bool emits = !leg.emits || (p > 4.0e-8 && p < 6.6e-8);
        std::vector<std::uint8_t> rgba;
        const bool drawn = shell->grab_frame(&rgba);
        const bool ok = runs && is_it && path && emits && drawn;
        std::fprintf(stderr,
                     "%s: %s: runs %d, the scene asked for %d, on its %s path "
                     "%d, frame drawn %d, emit P = %.2e au  [%s]\n",
                     name, leg.scene, runs ? 1 : 0, is_it ? 1 : 0,
                     leg.gpu ? "GPU" : "CPU", path ? 1 : 0, drawn ? 1 : 0, p,
                     ok ? "PASS" : "FAIL");
        selftest_scene_legs(shell, name, legs, i + 1, ok_in && ok);
    });
}

// Shared arc tail: grab the frame, report, exit.
template <typename ShellT>
void dump_and_exit(ShellT* shell, const char* tag, const char* path,
                   bool ok_pre, bool with_time) {
    const bool ok = ok_pre && shell->dump_frame_bmp(path);
    if (with_time) {
        std::fprintf(stderr, "%s: %ux%u (t = %.2f au)  [%s]\n", tag,
                     shell->frame_width(), shell->frame_height(),
                     shell->director().sim_time(), ok ? "PASS" : "FAIL");
    } else {
        std::fprintf(stderr, "%s: %ux%u  [%s]\n", tag, shell->frame_width(),
                     shell->frame_height(), ok ? "PASS" : "FAIL");
    }
    shell->request_exit(ok ? 0 : 1);
}

// --dump-frame-late/-mid: evolve to t_target at full dial, then grab.
template <typename ShellT>
void selftest_dump_after_time(ShellT* shell, const char* tag, const char* path,
                              double t_target) {
    run_when_manifold_ready(shell, [shell, tag, path, t_target] {
        shell->set_time_scale(kTimeScaleMax);
        selftest_wait_sim_time(shell, t_target, 0,
                               [shell, tag, path](bool ok_wait) {
            dump_and_exit(shell, tag, path, ok_wait, true);
        });
    });
}

// Static {flag, register-fn} table (registration counterpart of kArcSpecs);
// each body gets name = flag + 2 for its stderr tags, so the arc name is
// written once per arc here.
template <typename ShellT>
void register_verification_arcs(ShellT* the_shell) {
    using ArcFn = void (*)(ShellT*, const char*);
    struct Arc {
        const char* flag;
        ArcFn run;
    };
    static const Arc kArcs[] = {
        // Frame readback exercises the whole ses_vk path end to end.
        {"--dump-frame", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->sched().after(2000, [shell, name] {
                    dump_and_exit(shell, name, "frame_dump.bmp", true, true);
                });
            });
        }},

        // After real evolution: interference scenes need the transit done
        // before anything is on screen.
        {"--dump-frame-late", +[](ShellT* shell, const char* name) {
            selftest_dump_after_time(shell, name, "frame_dump_late.bmp", 60.0);
        }},

        // Mid-evolution (t = 25 au): interference scenes with the packet still
        // in flight -- fringes on screen, before the absorber eats the cloud.
        {"--dump-frame-mid", +[](ShellT* shell, const char* name) {
            selftest_dump_after_time(shell, name, "frame_dump_mid.bmp", 25.0);
        }},

        // From inside the box: the volume pass rasterizes the proxy back faces
        // (front-face culled), which only an interior eye exercises.
        {"--dump-frame-near", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                std::fprintf(stderr, "%s: manifold ready, zooming in\n", name);
                shell->debug_set_camera_distance(4.0);
                shell->sched().after(2000, [shell, name] {
                    std::fprintf(stderr, "%s: grabbing\n", name);
                    dump_and_exit(shell, name, "frame_dump_near.bmp", true,
                                  false);
                });
            });
        }},

        // Surface mode: exercises mc_prepare/extract + the indirect draw end
        // to end.
        {"--dump-frame-surface", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->toggle_view_mode();
                shell->sched().after(2000, [shell, name] {
                    // The GPU-extracted surface, not a cloud or a host mesh.
                    const bool surface =
                        !shell->cloud_view() &&
                        shell->director().surface_vbuf() != nullptr;
                    dump_and_exit(shell, name, "frame_dump_surface.bmp",
                                  surface, false);
                });
            });
        }},

        // Cross-section: exercises both the volume clip path and the slice
        // pipeline.
        {"--dump-frame-slice", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                if (shell->hy() == nullptr) {
                    std::fprintf(stderr, "%s: requires the hydrogen "
                                         "scene (--scene=hydrogen)  [FAIL]\n",
                                 name);
                    shell->request_exit(1);
                    return;
                }
                shell->hy()->debug_prepare_state(k3DZ0);
                shell->enable_cross_section_demo();
                shell->sched().after(2500, [shell, name] {
                    dump_and_exit(shell, name, "frame_dump_slice.bmp", true,
                                  false);
                });
            });
        }},

        // Live scene switching (the panel combo's path): GPU -> GPU -> CPU ->
        // CPU -> GPU, the renderer reinit-safety gauntlet. NOT manifold-gated
        // on purpose: switching away mid-atlas-build is part of the contract.
        {"--selftest-scene", +[](ShellT* shell, const char* name) {
            shell->sched().after(2000, [shell, name] {
                const bool hy_ok = shell->hy() != nullptr;
                std::fprintf(stderr, "%s: hydrogen booted %d\n", name,
                             hy_ok ? 1 : 0);
                const auto harmonic = +[](ShellT* s) {
                    return s->hy() == nullptr && s->tn() == nullptr &&
                           s->ln() == nullptr;
                };
                const auto tunnel = +[](ShellT* s) {
                    return s->tn() != nullptr && s->ln() == nullptr;
                };
                const auto harmonic1d = +[](ShellT* s) {
                    return s->ln() != nullptr && s->hy() == nullptr;
                };
                const std::vector<SceneLeg<ShellT>> legs{
                    {"harmonic", true, true, harmonic},
                    {"tunnel", true, false, tunnel},
                    {"harmonic1d", false, false, harmonic1d},
                    {"tunnel1d", false, false, tunnel},
                    {"harmonic", true, true, harmonic},
                };
                selftest_scene_legs(shell, name, legs, 0, hy_ok);
            });
        }},

        // Renderer survival across a scene switch (different grid -> full
        // SceneRenderer rebuild), verified headless. Condition-polled, not
        // wall-clocked: the swap defers compute init to the loop's init block,
        // which runs AFTER the poll -- a fixed-delay dump could read a
        // never-rendered target.
        {"--dump-frame-switch", +[](ShellT* shell, const char* name) {
            shell->sched().after(2000, [shell, name] {
                selftest_hop(shell, "harmonic", [shell, name](bool runs) {
                    if (!runs || !shell->director().gpu_ok()) {
                        std::fprintf(stderr,
                                     "%s: harmonic not running on the GPU path  "
                                     "[FAIL]\n",
                                     name);
                        shell->request_exit(1);
                        return;
                    }
                    shell->sched().after(1000, [shell, name] {  // let a few frames settle
                        dump_and_exit(shell, name, "frame_dump_switch.bmp",
                                      true, false);
                    });
                });
            });
        }},

        // >= 1 photon expected (tau_display = 14 au vs the window).
        {"--selftest-trapdecay", +[](ShellT* shell, const char* name) {
            shell->sched().after(320, [shell, name] {
                shell->press('5');  // 1p_z: one rung above ground
                shell->sched().after(320, [shell, name] {
                    const long long baseline = shell->director().photon_count();
                    shell->press('D');  // arm: the window starts now
                    shell->set_time_scale(kTimeScaleMax);
                    auto streak = std::make_shared<bool>(false);
                    selftest_watch_streak(shell, 0, streak);
                    const auto finish = [shell, name, baseline, streak] {
                        const long long fresh =
                            shell->director().photon_count() - baseline;
                        // 1p_z has one quantum to give.
                        const bool ground =
                            title_has(shell, "<N> = 0.00");
                        const bool pass = fresh >= 1 && *streak && ground;
                        std::fprintf(stderr,
                                     "%s: photons = %lld, streak %d, landed on "
                                     "0s %d  [%s]\n",
                                     name, fresh, *streak ? 1 : 0,
                                     ground ? 1 : 0, pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    };
                    poll_until(
                        shell, 160, 60000,
                        [shell, baseline, streak] {
                            return (shell->director().photon_count() -
                                    baseline) >= 1 &&
                                   *streak;
                        },
                        finish, finish);
                });
            });
        }},

        // Prepare 2p with decay OFF: an armed 2p would fire its one photon
        // before the baseline (the n<=6 seed converges fast enough to lose
        // that race), so arm exactly when the window opens. >= 1 jump
        // (tau_display ~ 8 au vs ~75 au).
        {"--selftest-decay", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);    // hold the prepared 2p
                shell->hy()->relax_to_excited();  // caches ready: no block
                const auto armed = [shell, name] {
                    const long long baseline = shell->hy()->photon_count();
                    shell->set_real_time();
                    shell->set_time_scale(kTimeScaleMax);
                    shell->hy()->set_decay(true);  // the window starts NOW
                    auto streak = std::make_shared<bool>(false);
                    selftest_watch_streak(shell, 0, streak);
                    const auto finish = [shell, name, baseline, streak] {
                        const long long fresh =
                            shell->hy()->photon_count() - baseline;
                        const int nl = shell->hy()->spectro_count();
                        const double ev =
                            nl > 0 ? shell->hy()->spectro_ev(nl - 1) : 0.0;
                        const bool line_ok =
                            fresh < 1 || std::abs(ev - 10.20) < 0.15;
                        const bool pass = fresh >= 1 && line_ok && *streak;
                        std::fprintf(stderr,
                                     "%s: photons = %lld, last line "
                                     "%.2f eV, streak %d  [%s]\n",
                                     name, fresh, ev, *streak ? 1 : 0,
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    };
                    poll_until(
                        shell, 160, 60000,
                        [shell, baseline, streak] {
                            return (shell->hy()->photon_count() - baseline) >=
                                       1 &&
                                   *streak;
                        },
                        finish, finish);
                };
                after_relax(shell, name, armed);
            });
        }},

        // Relax to 1s; a projective energy measurement must report the 1s
        // eigenstate.
        {"--selftest-energy", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // keep the relaxed state stationary
                shell->hy()->set_relaxing();    // cool to 1s
                const auto measure_leg = [shell, name] {
                    shell->hy()->measure_energy_now();
                    shell->sched().after(160, [shell, name] {
                        const int idx = shell->hy()->last_measured_index();
                        const bool pass = idx == kS1;
                        std::fprintf(
                            stderr, "%s: measured %s  [%s]\n", name,
                            idx >= 0
                                ? kStateSpec[static_cast<std::size_t>(idx)].name
                                : "outside-manifold",
                            pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    });
                };
                after_relax(shell, name, measure_leg);
            });
        }},

        // Relax to 1s (<z>~0), switch on a sub-ionization +z field: V = +E z
        // must take <z> to -z.
        {"--selftest-efield", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // keep the state put
                shell->hy()->set_relaxing();    // cool to 1s
                const auto after_cool = [shell, name] {
                    const double z0 = shell->hy()->mean_z();
                    shell->set_real_time();
                    shell->set_time_scale(kTimeScaleMax);
                    shell->hy()->set_efield_e0(0.02);  // sub-ionization: clean polarization
                    const auto after_stark = [shell, name, z0] {
                        const double z1 = shell->hy()->mean_z();
                        const bool pol = z0 - z1 > 0.03;
                        // x1: real time goes on after the relax ends.
                        shell->set_time_scale(1);
                        shell->hy()->set_relaxing();
                        const auto finish = [shell, name, z0, z1, pol] {
                            const double z2 = shell->hy()->mean_z();
                            // alpha E = 0.099 a0 against the field; the box
                            // ground of the full tilt is the wall at -80.
                            const bool relax_pol =
                                z0 - z2 > 0.06 && z0 - z2 < 0.14;
                            const bool pass = pol && relax_pol;
                            std::fprintf(stderr,
                                         "%s: <z> %.4f -> %.4f -> "
                                         "relaxed %.4f Bohr  [%s]\n",
                                         name, z0, z1, z2,
                                         pass ? "PASS" : "FAIL");
                            shell->request_exit(pass ? 0 : 1);
                        };
                        after_relax(shell, name, finish);
                    };
                    poll_until(
                        shell, 160, 15000,
                        [shell, z0] {
                            return z0 - shell->hy()->mean_z() > 0.03;
                        },
                        after_stark, after_stark);
                };
                after_relax(shell, name, after_cool);
            });
        }},

        // Relax to 1s, laser ON (Z), require peak P(2pz) >= 0.5; then decay
        // ON, require >= 2 photons (unpumped ground-start emits zero, so 2 is
        // unambiguous).
        {"--selftest-rabi", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // study the clean coherent flop
                shell->hy()->set_relaxing();    // cool to 1s
                const auto pump_leg = [shell, name] {
                    shell->set_real_time();
                    shell->set_time_scale(kTimeScaleMax);  // explicit dial (no hidden pump boost)
                    shell->hy()->set_laser_axis(LaserAxis::Z);  // cached: instant
                    const auto fluor_leg = [shell, name] {
                        const double peak =
                            shell->hy()->peak_excited_population();
                        std::fprintf(stderr, "%s: peak P(2pz) = %.3f  [%s]\n",
                                     name, peak, peak >= 0.5 ? "PASS" : "FAIL");
                        if (peak < 0.5) {
                            shell->request_exit(1);
                            return;
                        }
                        const long long baseline = shell->hy()->photon_count();
                        shell->hy()->set_decay(true);  // back ON: fluorescence
                        const auto finish = [shell, name, baseline] {
                            const long long fresh =
                                shell->hy()->photon_count() - baseline;
                            std::fprintf(stderr, "%s: photons = %lld  [%s]\n",
                                         name, fresh,
                                         fresh >= 2 ? "PASS" : "FAIL");
                            shell->request_exit(fresh >= 2 ? 0 : 1);
                        };
                        poll_until(
                            shell, 160, 180000,
                            [shell, baseline] {
                                return (shell->hy()->photon_count() -
                                        baseline) >= 2;
                            },
                            finish, finish);
                    };
                    poll_until(
                        shell, 160, 60000,
                        [shell] {
                            return shell->hy()->peak_excited_population() >=
                                   0.5;
                        },
                        fluor_leg, fluor_leg);
                };
                after_relax(shell, name, pump_leg);
            });
        }},

        // Rotation arc: 2p_z rotated 90 deg about x must land ENTIRELY on
        // 2p_y -- rotation commutes with H, so the degenerate 2p shell is
        // closed under it (populations are also free-evolution invariants,
        // making the probe timing uncritical).
        {"--selftest-rotate", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // no jumps during the probe
                shell->hy()->debug_prepare_state(kP2Z);
                shell->hy()->rotate_state(0, 0.5 * std::numbers::pi);
                shell->sched().after(1500, [shell, name] {
                    const double py = shell->hy()->probe_population(kP2Y);
                    const double pz = shell->hy()->probe_population(kP2Z);
                    const double px = shell->hy()->probe_population(kP2X);
                    const bool pass = py > 0.95 && pz < 0.02 && px < 0.02;
                    std::fprintf(stderr,
                                 "%s: P(2p_y) = %.3f, P(2p_z) = %.3f, "
                                 "P(2p_x) = %.3f  [%s]\n",
                                 name, py, pz, px, pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                });
            });
        }},

        // Rotor arc ON THE H2+ SCENE (the ion rotates in place; no separate
        // scene): a J = j_max kick about x must carry the axis z-hat to
        // -y-hat after a quarter period (R_x(+): z -> -y) while the electron
        // follows adiabatically and J stays put (sigma_g exerts no torque).
        // Budgets over the 0.27 mHa egg-box of the band-limited Coulomb:
        // <H_el> drift < 2 mHa, J within 0.2%.
        {"--selftest-rotor", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ro, [shell, name](RotorApi*) {
                // The atlas makes prepared(0) immediate; the cap's E(R)
                // scan (~10 s, background) must have landed too.
                poll_until(
                    shell, 160, 300000,
                    [shell] {
                        return shell->ml()->prepared(0) &&
                               shell->ro()->j_max() > 0;
                    },
                    [shell, name] {
                        auto* r = shell->ro();
                        const double e0 = r->electronic_energy();
                        const int jm = r->j_max();
                        if (!r->kick(0, static_cast<double>(jm))) {
                            std::fprintf(stderr,
                                         "%s: kick(x, J_max = %d) refused  "
                                         "[FAIL]\n",
                                         name, jm);
                            shell->request_exit(1);
                            return;
                        }
                        const double t_end = shell->director().sim_time() +
                                             0.25 * r->period();
                        shell->set_time_scale(kTimeScaleMax);
                        selftest_wait_sim_time(
                            shell, t_end, 0,
                            [shell, name, e0, jm](bool ok) {
                                auto* r = shell->ro();
                                const ses::Vec3d n = r->axis();
                                const double de =
                                    std::abs(r->electronic_energy() - e0);
                                const bool pass =
                                    ok && n.y < -0.95 && std::abs(n.x) < 0.1 &&
                                    std::abs(n.z) < 0.3 && de < 2.0e-3 &&
                                    std::abs(r->j() - jm) < 0.002 * jm;
                                std::fprintf(
                                    stderr,
                                    "%s: J %d (the cap), axis after T/4 = (%.3f, "
                                    "%.3f, %.3f), <H_el> drift %.2e Ha, "
                                    "J %.3f  [%s]\n",
                                    name, jm, n.x, n.y, n.z, de, r->j(),
                                    pass ? "PASS" : "FAIL");
                                shell->request_exit(pass ? 0 : 1);
                            });
                    },
                    [shell, name] {
                        std::fprintf(stderr,
                                     "%s: ground relax TIMEOUT  [FAIL]\n",
                                     name);
                        shell->request_exit(1);
                    });
            });
        }},

        // 3d_z2, decay armed once it is in psi: 3d cannot reach 1s directly
        // (dl = 2), so exactly two photons, 3 -> 2 (1.89 eV) then 2 -> 1
        // (10.20 eV). The 120 s window is the worst-case FAIL bound.
        {"--selftest-cascade", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                auto* h = shell->hy();
                h->set_decay(false);
                h->excite_n3();  // first in the cycle: 3d_z2
                const double p3d = h->probe_population(k3DZ0);
                const long long baseline = h->photon_count();
                h->set_decay(true);
                shell->set_time_scale(kTimeScaleMax);
                const auto finish = [shell, name, p3d, baseline] {
                    auto* h2 = shell->hy();
                    const long long fresh = h2->photon_count() - baseline;
                    const int nl = h2->spectro_count();
                    const double first = h2->spectro_ev(nl - 2);
                    const double last = h2->spectro_ev(nl - 1);
                    const bool lines = std::abs(first - 1.89) < 0.15 &&
                                       std::abs(last - 10.20) < 0.15;
                    const bool pass = p3d > 0.95 && fresh == 2 && lines;
                    std::fprintf(stderr,
                                 "%s: P(3dz2) = %.3f, photons = %lld, last "
                                 "lines %.2f, %.2f eV  [%s]\n",
                                 name, p3d, fresh, first, last,
                                 pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                };
                poll_until(
                    shell, 160, 120000,
                    [shell, baseline] {
                        return shell->hy()->photon_count() - baseline >= 2;
                    },
                    finish, finish);
            });
        }},

        // Kepler packet arc: the circular-state superposition orbits CCW at
        // the Kepler rate 1/n_bar^3 (correspondence principle). The band is
        // wide because the low-n tail and grid radial overlaps skew the
        // weighted-mean rate.
        {"--selftest-kepler", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // pure orbital beat
                shell->hy()->seed_kepler();
                shell->set_time_scale(kTimeScaleMax);
                struct Orbit {
                    double phi_prev = 0.0;
                    double phi_acc = 0.0;
                    double t0 = -1.0;
                    double t_last = -1.0;  // sim time of the last probe
                    double r_lo = 1e9;
                    double r_hi = 0.0;
                    double z_hi = 0.0;
                };
                auto ob = std::make_shared<Orbit>();
                const double pi = std::numbers::pi;
                const auto sample = [shell, ob, pi] {
                    const double x = shell->hy()->mean_x();
                    const double y = shell->hy()->mean_y();
                    const double phi = std::atan2(y, x);
                    const double r = std::sqrt(x * x + y * y);
                    ob->r_lo = std::min(ob->r_lo, r);
                    ob->r_hi = std::max(ob->r_hi, r);
                    ob->z_hi =
                        std::max(ob->z_hi, std::abs(shell->hy()->mean_z()));
                    const double t = shell->director().sim_time();
                    if (ob->t0 < 0.0) {
                        ob->t0 = t;
                    } else {
                        double d = phi - ob->phi_prev;
                        while (d > pi) d -= 2.0 * pi;
                        while (d < -pi) d += 2.0 * pi;
                        ob->phi_acc += d;
                    }
                    ob->t_last = t;
                    ob->phi_prev = phi;
                };
                const auto finish = [shell, name, ob] {
                    const double dt = ob->t_last - ob->t0;
                    const double n_bar = kKeplerNBar;
                    const double w_pred = 1.0 / (n_bar * n_bar * n_bar);
                    const double rate = dt > 0.0 ? ob->phi_acc / dt : 0.0;
                    const bool ccw = ob->phi_acc > 0.0;
                    const bool rate_ok =
                        rate > 0.6 * w_pred && rate < 2.0 * w_pred;
                    const bool radius_ok = ob->r_lo > 8.0 && ob->r_hi < 35.0;
                    const bool planar_ok = ob->z_hi < 4.0;
                    const bool pass =
                        dt > 40.0 && ccw && rate_ok && radius_ok && planar_ok;
                    std::fprintf(stderr,
                                 "%s: dphi = %.2f rad over %.0f au "
                                 "(rate %.4f vs 1/n^3 %.4f), r in [%.1f, %.1f], "
                                 "|z| < %.2f  [%s]\n",
                                 name, ob->phi_acc, dt, rate, w_pred, ob->r_lo,
                                 ob->r_hi, ob->z_hi, pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                };
                poll_until(
                    shell, 320, 90000,
                    [sample, ob] {
                        sample();
                        return ob->t0 >= 0.0 && (ob->t_last - ob->t0) >= 48.0;
                    },
                    finish, finish);
            });
        }},

        // Magnetic arc: B along z turns 2p_x toward 2p_y at B/2. The share
        // P(2p_y) / (P(2p_x) + P(2p_y)) = sin^2(B t / 2) is exact: the
        // diamagnetic term is even about z and mixes only the radial parts.
        {"--selftest-magnetic", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // pure precession
                shell->hy()->debug_prepare_state(kP2X);
                shell->hy()->set_bfield_b(kMagneticArcB);
                shell->set_time_scale(kTimeScaleMax);
                const double t0 = shell->director().sim_time();
                auto max_py = std::make_shared<double>(0.0);
                auto off = std::make_shared<double>(0.0);
                const auto finish = [shell, name, max_py, off] {
                    const bool ok = *max_py > 0.35 && *off < 0.05;
                    std::fprintf(stderr,
                                 "%s: max P(2p_y) = %.3f, its share off "
                                 "sin^2(B t / 2) by <= %.3f  [%s]\n",
                                 name, *max_py, *off, ok ? "PASS" : "FAIL");
                    magnetic_direction_leg(shell, name, ok);
                };
                poll_until(
                    shell, 160, 90000,
                    [shell, max_py, off, t0] {
                        const double px = shell->hy()->probe_population(kP2X);
                        const double py = shell->hy()->probe_population(kP2Y);
                        const double s = std::sin(
                            0.5 * kMagneticArcB *
                            (shell->director().sim_time() - t0));
                        *off = std::max(*off, std::abs(py / (px + py) - s * s));
                        *max_py = std::max(*max_py, py);
                        return *max_py > 0.35;
                    },
                    finish, finish);
            });
        }},

        // Deterministic channel-table checks, then an X-pol pump from 1s: 2p_x
        // fills and 2p_z stays empty (mirror z), so the photons that follow
        // prove a non-2p_z channel fires.
        {"--selftest-manifold", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                const double a_pz = shell->hy()->channel_a(kP2Z, kS1);
                const double a_px = shell->hy()->channel_a(kP2X, kS1);
                const double a_2s1s = shell->hy()->channel_a(kS2, kS1);
                std::fprintf(stderr,
                             "%s: A(2pz->1s)=%.3e A(2px->1s)=%.3e "
                             "A(2s->1s)=%.3e  E(1s)=%.4f E(2pz)=%.4f E(2s)=%.4f\n",
                             name, a_pz, a_px, a_2s1s,
                             shell->hy()->state_energy(kS1),
                             shell->hy()->state_energy(kP2Z),
                             shell->hy()->state_energy(kS2));
                const bool selection = a_pz > 0.0 && a_2s1s < 1e-3 * a_pz;
                const bool degeneracy =
                    a_pz > 0.0 && std::abs(a_px / a_pz - 1.0) < 0.05;
                const bool ordering =
                    shell->hy()->state_energy(kS1) <
                        shell->hy()->state_energy(kP2Z) &&
                    shell->hy()->state_energy(kS1) <
                        shell->hy()->state_energy(kS2);
                // n=3 shell: cascade paths open; 3s->1s and 3d->1s are
                // E1-forbidden.
                const double a_3s2p = shell->hy()->channel_a(k3S, kP2Z);
                const double a_3d2p = shell->hy()->channel_a(k3DZ0, kP2Z);
                const double a_3s1s = shell->hy()->channel_a(k3S, kS1);
                const double a_3d1s = shell->hy()->channel_a(k3DZ0, kS1);
                const bool cascade = a_3s2p > 0.0 && a_3d2p > 0.0;
                const bool dl_rule = a_3d2p > 0.0 && a_3s1s < 1e-3 * a_3d2p &&
                                     a_3d1s < 1e-3 * a_3d2p;
                std::fprintf(stderr,
                             "%s: A(3s->2pz)=%.3e A(3dz2->2pz)=%.3e "
                             "A(3s->1s)=%.3e A(3dz2->1s)=%.3e\n",
                             name, a_3s2p, a_3d2p, a_3s1s, a_3d1s);
                std::fprintf(stderr,
                             "%s: selection %s, degeneracy %s, ordering "
                             "%s, cascade %s, dl-rule %s\n",
                             name, selection ? "PASS" : "FAIL",
                             degeneracy ? "PASS" : "FAIL",
                             ordering ? "PASS" : "FAIL",
                             cascade ? "PASS" : "FAIL",
                             dl_rule ? "PASS" : "FAIL");
                if (!(selection && degeneracy && ordering && cascade &&
                      dl_rule)) {
                    shell->request_exit(1);
                    return;
                }
                shell->hy()->set_decay(false);  // the pump fills 2p_x first
                shell->hy()->set_relaxing();    // cool to 1s for the X-pol pump
                const auto pump_leg = [shell, name] {
                    shell->set_real_time();
                    shell->set_time_scale(kTimeScaleMax);  // explicit dial (no hidden pump boost)
                    shell->hy()->set_laser_axis(LaserAxis::X);  // cached: no block
                    auto px = std::make_shared<double>(0.0);
                    auto pz = std::make_shared<double>(0.0);
                    const auto fluor_leg = [shell, name, px, pz] {
                        const bool pumped = *px > 0.3 && *pz < 0.05;
                        std::fprintf(stderr,
                                     "%s: x-pol pump: P(2px) = %.3f, max "
                                     "P(2pz) = %.3f  [%s]\n",
                                     name, *px, *pz, pumped ? "PASS" : "FAIL");
                        if (!pumped) {
                            shell->request_exit(1);
                            return;
                        }
                        const long long baseline = shell->hy()->photon_count();
                        shell->hy()->set_decay(true);
                        const auto finish = [shell, name, baseline] {
                            const long long fresh =
                                shell->hy()->photon_count() - baseline;
                            std::fprintf(stderr,
                                         "%s: x-pol photons = %lld  [%s]\n",
                                         name, fresh,
                                         fresh >= 2 ? "PASS" : "FAIL");
                            shell->request_exit(fresh >= 2 ? 0 : 1);
                        };
                        poll_until(
                            shell, 160, 180000,
                            [shell, baseline] {
                                return (shell->hy()->photon_count() -
                                        baseline) >= 2;
                            },
                            finish, finish);
                    };
                    poll_until(
                        shell, 160, 60000,
                        [shell, px, pz] {
                            *px = shell->hy()->probe_population(kP2X);
                            *pz = std::max(
                                *pz, shell->hy()->probe_population(kP2Z));
                            return *px > 0.3;
                        },
                        fluor_leg, fluor_leg);
                };
                after_relax(shell, name, pump_leg);
            });
        }},

        // (2s+2pz)/sqrt2 is a DEGENERATE shell superposition: an n-shell
        // measurement must return n=2 with BOTH populations intact
        // (intra-shell coherence survives); a following l measurement picks
        // one l -> pure subspace; L_z on p_x gives +-1 with an equal cos/sin
        // ring; an immediate repeat must agree.
        {"--selftest-partial", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // jumps would race the assertions
                shell->hy()->debug_prepare_superposition(kS2, kP2Z);
                shell->hy()->measure_n_shell_now();
                shell->sched().after(800, [shell, name] {
                    const double ps = shell->hy()->probe_population(kS2);
                    const double pz = shell->hy()->probe_population(kP2Z);
                    const bool n_ok =
                        shell->hy()->last_partial_outcome() == 2 &&
                        is_half(ps) && is_half(pz);
                    std::fprintf(stderr,
                                 "%s: n-shell -> %d, P(2s)=%.2f "
                                 "P(2pz)=%.2f  [%s]\n",
                                 name, shell->hy()->last_partial_outcome(), ps,
                                 pz, n_ok ? "PASS" : "FAIL");
                    shell->hy()->measure_l_now();
                    shell->sched().after(800, [shell, name, n_ok] {
                        const int l = shell->hy()->last_partial_outcome();
                        const double ps = shell->hy()->probe_population(kS2);
                        const double pz = shell->hy()->probe_population(kP2Z);
                        const bool l_ok = (l == 0 && ps > 0.98) ||
                                          (l == 1 && pz > 0.98);
                        std::fprintf(stderr,
                                     "%s: l -> %d, P(2s)=%.2f "
                                     "P(2pz)=%.2f  [%s]\n",
                                     name, l, ps, pz, l_ok ? "PASS" : "FAIL");
                        shell->hy()->debug_prepare_state(kP2X);
                        shell->hy()->measure_m_now();
                        shell->sched().after(800, [shell, name, n_ok, l_ok] {
                            const int m1 = shell->hy()->last_partial_outcome();
                            const double px =
                                shell->hy()->probe_population(kP2X);
                            const double py =
                                shell->hy()->probe_population(kP2Y);
                            const bool ring_ok =
                                (m1 == 1 || m1 == -1) && is_half(px) &&
                                is_half(py);
                            std::fprintf(stderr,
                                         "%s: m -> %+d, "
                                         "P(px)=%.2f P(py)=%.2f  [%s]\n",
                                         name, m1, px, py,
                                         ring_ok ? "PASS" : "FAIL");
                            shell->hy()->measure_m_now();
                            shell->sched().after(800, [shell, name, n_ok, l_ok,
                                                       ring_ok, m1] {
                                const bool rep_ok =
                                    shell->hy()->last_partial_outcome() == m1;
                                const bool pass =
                                    n_ok && l_ok && ring_ok && rep_ok;
                                std::fprintf(
                                    stderr,
                                    "%s: repeat m -> %+d "
                                    "(repeatability %s)  [%s]\n",
                                    name, shell->hy()->last_partial_outcome(),
                                    rep_ok ? "PASS" : "FAIL",
                                    pass ? "PASS" : "FAIL");
                                shell->request_exit(pass ? 0 : 1);
                            });
                        });
                    });
                });
            });
        }},

        // Spin arc: Larmor quarter turn, resonant Rabi inversion under the RF
        // drive, then the Hahn echo refocus. Grid-free; exact-rotation
        // contracts in spin_test.
        {"--selftest-spin", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                auto* sp = require_api(shell, name, shell->sp());
                if (sp == nullptr) {
                    return;
                }
                // Read at x1: the 7-frame poll lags T/4 by <= 0.112 au
                // (<y> >= cos(0.056)).
                const double omega_l = sp->b(2);  // boot B is +z: omega_L = |B|
                const double t_quarter =
                    0.25 * 2.0 * std::numbers::pi / omega_l;
                selftest_wait_sim_time(shell, t_quarter, 0, [shell,
                                                             name](bool ok1) {
                    const double y_quarter = shell->sp()->bloch_y();
                    shell->set_time_scale(kTimeScaleMax);  // long Rabi/echo legs
                    shell->sp()->toggle_rf();
                    auto min_z = std::make_shared<double>(1.0);
                    const int probe = shell->sched().every(120, [shell, min_z] {
                        *min_z = std::min(*min_z, shell->sp()->bloch_z());
                    });
                    // One full nutation (2 pi / Omega_R = 126 au): -1 only
                    // comes on the far side.
                    const double t_mark = shell->director().sim_time();
                    selftest_wait_sim_time(
                        shell, t_mark + 130.0, 0,
                        [shell, name, ok1, y_quarter, min_z, probe](bool ok2) {
                            shell->sched().cancel(probe);
                            shell->sp()->toggle_rf();
                            shell->sp()->spin_echo();
                            const double t2 = shell->director().sim_time();
                            selftest_wait_sim_time(
                                shell,
                                t2 + 2.0 * shell->sp()->echo_tau() + 2.0, 0,
                                [shell, name, ok1, ok2, y_quarter,
                                 min_z](bool ok3) {
                                    const double echo =
                                        shell->sp()->echo_peak();
                                    const bool larmor_ok = y_quarter > 0.98;
                                    const bool rabi_ok = *min_z < -0.8;
                                    const bool echo_ok = echo > 0.9;
                                    const bool pass = ok1 && ok2 && ok3 &&
                                                      larmor_ok && rabi_ok &&
                                                      echo_ok;
                                    std::fprintf(
                                        stderr,
                                        "%s: quarter-turn <y> "
                                        "%.2f, Rabi min<z> %.2f, echo %.2f  "
                                        "[%s]\n",
                                        name, y_quarter, *min_z, echo,
                                        pass ? "PASS" : "FAIL");
                                    shell->request_exit(pass ? 0 : 1);
                                });
                        });
                });
            });
        }},

        // Spin-lattice arc: damped J>0 orders a random boot into a
        // ferromagnet, J<0 into Neel. Contracts: tests/spinlattice_test.cpp.
        {"--selftest-spins", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                auto* sn = require_api(shell, name, shell->sn());
                if (sn == nullptr) {
                    return;
                }
                shell->set_time_scale(kTimeScaleMax);
                sn->set_alpha(0.1);
                const double b_boot = sn->b(2);
                sn->set_b(2, 0.0);  // the boot B aligns the spins even at J = 0
                sn->set_j(0.5);
                sn->seed_random();
                selftest_wait_sim_time(shell, 120.0, 0, [shell, name,
                                                         b_boot](bool ok1) {
                    const double m_ferro = shell->sn()->magnetization();
                    shell->sn()->set_b(2, b_boot);
                    shell->sn()->set_j(-0.5);
                    shell->sn()->seed_random();
                    selftest_wait_sim_time(
                        shell, 240.0, 0, [shell, name, ok1, m_ferro](bool ok2) {
                            const double neel = shell->sn()->staggered();
                            const double m_res = shell->sn()->magnetization();
                            // Third leg: the EXACT 2^16 engine lets the Neel
                            // product entangle -- the mean arrow length must
                            // SHRINK below unity (mean-field cannot).
                            shell->sn()->set_exact(true);
                            shell->sn()->set_alpha(0.0);
                            shell->sn()->set_b(2, 0.1);
                            shell->sn()->seed_neel();  // resets sim_time to 0
                            const double arrow0 = shell->sn()->arrow_mean();
                            selftest_wait_sim_time(
                                shell, 6.0, 0,
                                [shell, name, ok1, ok2, m_ferro, neel, m_res,
                                 arrow0](bool ok3) {
                                    const double arrow1 =
                                        shell->sn()->arrow_mean();
                                    const bool gpu =
                                        shell->director().steps_on_gpu();
                                    const bool pass =
                                        ok1 && ok2 && ok3 && m_ferro > 0.85 &&
                                        neel > 0.85 && m_res < 0.35 &&
                                        arrow0 > 0.95 && arrow1 < 0.9 && gpu;
                                    std::fprintf(
                                        stderr,
                                        "%s: ferro |M| %.2f, "
                                        "Neel %.2f (|M| %.2f), exact arrows "
                                        "%.2f -> %.2f, on the GPU %d  [%s]\n",
                                        name, m_ferro, neel, m_res, arrow0,
                                        arrow1, gpu ? 1 : 0,
                                        pass ? "PASS" : "FAIL");
                                    shell->request_exit(pass ? 0 : 1);
                                });
                        });
                });
            });
        }},

        // Bouncer arc: boot relax lands in the soft-floor Airy window; a drop
        // carries E ~ g h. Airy spacing pinned by tests/bouncer1d_test.cpp.
        {"--selftest-bouncer", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                auto* bo = require_api(shell, name, shell->bo());
                if (bo == nullptr) {
                    return;
                }
                const double e_g = bo->energy();
                const double e1 = bo->airy_e1();
                bo->drop();
                const double e_d = bo->energy();
                const bool ground_ok = e_g < e1 && e_g > e1 - 0.35;
                const bool drop_ok = e_d > 0.85 * 80.0 && e_d < 1.15 * 80.0;
                const bool pass = ground_ok && drop_ok;
                std::fprintf(stderr,
                             "%s: ground %.3f (Airy %.3f, soft "
                             "floor), drop E %.1f (g h = 80)  [%s]\n",
                             name, e_g, e1, e_d, pass ? "PASS" : "FAIL");
                shell->request_exit(pass ? 0 : 1);
            });
        }},

        // QPC arc: the staircase foot vs the first channel at scene scale.
        // Full 4-point staircase pinned by tests/qpc2d_test.cpp.
        {"--selftest-qpc2d", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::qp,
                           [shell, name](QpcApi* qp) {
                const double t_run = 60.0;
                shell->set_time_scale(kTimeScaleMax);
                qp->set_gap(2.0);  // below the first mode
                selftest_wait_sim_time(shell, t_run, 0, [shell, name,
                                                         t_run](bool ok1) {
                    const double t_closed = shell->qp()->transmitted();
                    shell->qp()->set_gap(4.5);  // one channel open
                    selftest_wait_sim_time(
                        shell, t_run, 0,
                        [shell, name, ok1, t_closed](bool ok2) {
                            const double t_open =
                                shell->qp()->transmitted();
                            const bool pass = stepped_on_gpu(shell, name) &&
                                              ok1 && ok2 && t_open > 0.1 &&
                                              t_open < 0.3 &&
                                              t_closed < 0.3 * t_open;
                            std::fprintf(
                                stderr,
                                "%s: transmitted gap 2.0 = "
                                "%.3f, gap 4.5 = %.3f  [%s]\n",
                                name, t_closed, t_open,
                                pass ? "PASS" : "FAIL");
                            shell->request_exit(pass ? 0 : 1);
                        });
                });
            });
        }},

        // Carpet arc: full revival at T_rev = L^2/pi. Maxima tracked at row
        // cadence by the director (frame polling would miss the ~2 au peak).
        {"--selftest-carpet", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::cp,
                           [shell, name](CarpetApi* cp) {
                const double t_rev = cp->revival_time();
                shell->set_time_scale(kTimeScaleMax);
                selftest_wait_sim_time(
                    shell, 1.05 * t_rev, 0, [shell, name](bool ok1) {
                        auto* c2 = shell->cp();
                        const double mid = c2->mid_scramble_max();
                        const double best = c2->best_revival();
                        // A few-mode ring packet has large fractional
                        // revivals (~0.63 mid-carpet): the honest gate is
                        // the full revival standing clear above every mid
                        // one.
                        const bool pass = ok1 && best > 0.95 &&
                                          mid < 0.85 && best > mid + 0.2;
                        std::fprintf(stderr,
                                     "%s: mid-carpet max "
                                     "%.2f, revival %.2f (T_rev %.0f au)  "
                                     "[%s]\n",
                                     name, mid, best, c2->revival_time(),
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    });
            });
        }},

        // Cat + photon-loss arc: the cat's <n> bleeds at kappa and photons
        // click (jumps fire). Parity-flip pinned in tests/mcwf1d_test.cpp.
        {"--selftest-cat", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ln,
                           [shell, name](Ladder1dApi* ln) {
                ln->cat();
                const double w = ln->omega();
                const double n0 = ln->level_energy() / w - 0.5;
                ln->toggle_loss();
                const double t_mark = shell->director().sim_time();
                shell->set_time_scale(kTimeScaleMax);
                selftest_wait_sim_time(
                    shell, t_mark + 80.0, 0, [shell, name, w, n0](bool ok1) {
                        auto* l2 = shell->ln();
                        const double n1 = l2->level_energy() / w - 0.5;
                        const long long jumps = l2->jump_count();
                        const bool pass = ok1 && n0 > 4.0 &&
                                          n1 < 0.35 * n0 && jumps >= 3;
                        std::fprintf(stderr,
                                     "%s: <n> %.2f -> %.2f over "
                                     "80 au (kappa 0.05), photons %lld  "
                                     "[%s]\n",
                                     name, n0, n1, jumps,
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    });
            });
        }},

        // 1D ladder arc: the Fock chain through the Ladder1dApi seam. Two
        // raises land n=2 with <H> = 2.5 w; two lowers return to ground; the
        // third lower is REFUSED by the operator (a|0> = 0), level untouched.
        {"--selftest-ladder1d", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ln,
                           [shell, name](Ladder1dApi* ln) {
                const double w0 = ln->omega();  // boot stiffness (scene truth)
                const bool up_ok = ln->ladder(Rung::Up) &&
                                   ln->ladder(Rung::Up) && ln->level() == 2;
                const double e2 = ln->level_energy();
                const bool e_ok = std::abs(e2 - 2.5 * w0) < 1e-3;
                const bool down_ok = ln->ladder(Rung::Down) &&
                                     ln->ladder(Rung::Down) &&
                                     ln->level() == 0;
                const bool refuse_ok =
                    !ln->ladder(Rung::Down) && ln->level() == 0;
                // Superposition: Var(H) classifies it (level -1); the
                // ladder acts linearly (no refusal -- every component is
                // reachable).
                ln->random_superposition();
                // a+ maps the strip's weights p_n to (n+1) p_n on n+1.
                double norm_up = 0.0;
                double n_up = 0.0;
                for (int i = 0; i < ln->spectrum_count(); ++i) {
                    const double n1 =
                        ln->spectrum_ev(i) / (w0 * kHaToEv) + 0.5;
                    const double p = n1 * ln->spectrum_weight(i);
                    norm_up += p;
                    n_up += n1 * p;
                }
                const double e_mix = w0 * (n_up / norm_up + 0.5);
                const bool mix_ok =
                    ln->level() == -1 && ln->ladder(Rung::Up) &&
                    ln->level() == -1 &&
                    std::abs(ln->level_energy() - e_mix) < 1e-3;
                // Quench: stiffen the well under the kept psi; reset must
                // land in the NEW well's ground E = w/2.
                ln->set_omega(0.5);
                shell->reset_simulation();
                const double e_ground = 0.5 * ln->omega();  // new w/2
                const bool quench_ok =
                    ln->omega() == 0.5 && ln->level() == 0 &&
                    std::abs(ln->level_energy() - e_ground) < 1e-3 &&
                    ln->max_level() > 10;  // stiffer well: higher clean cap
                // 20 up + 20 down at w = 0.5 land exactly back on the ground.
                bool trip_ok = ln->level() == 0;
                for (int i = 0; i < 20 && trip_ok; ++i) {
                    trip_ok = ln->ladder(Rung::Up);
                }
                trip_ok = trip_ok && ln->level() == 20;
                for (int i = 0; i < 20 && trip_ok; ++i) {
                    trip_ok = ln->ladder(Rung::Down);
                }
                trip_ok = trip_ok && ln->level() == 0 &&
                          std::abs(ln->level_energy() - e_ground) < 1e-3;
                // A quenched state is no eigenstate: the truncated Fock basis
                // ladders it, its band the cap.
                ln->set_omega(1.0);
                const int cap_mix = ln->max_level();
                // The w = 0.5 ground is a squeezed S|0> here: <H> = 0.625,
                // and a+ S|0> ~ S|1> has three times that.
                const bool fock_ok =
                    ln->level() == -1 && cap_mix >= 50 &&
                    std::abs(ln->level_energy() - 0.625) < 1e-3 &&
                    ln->ladder(Rung::Up) &&
                    std::abs(ln->level_energy() - 1.875) < 5e-3;
                // On an eigenstate the cap is the box's representability ceiling.
                shell->press('2');
                const int cap_eigen = ln->max_level();
                const bool ceiling_ok =
                    ln->level() == 0 && cap_eigen >= 100;
                const bool pass = up_ok && e_ok && down_ok && refuse_ok &&
                                  mix_ok && quench_ok && trip_ok &&
                                  fock_ok && ceiling_ok;
                std::fprintf(stderr,
                             "%s: up %d (E2 = %.4f Ha, ok %d), "
                             "down %d, ground-refuse %d, superposition %d, "
                             "quench %d, stable-trip20 %d, fock-mix %d "
                             "(band %d), eigen-ceiling %d (cap %d)  [%s]\n",
                             name, up_ok, e2, e_ok, down_ok, refuse_ok,
                             mix_ok, quench_ok, trip_ok, fock_ok, cap_mix,
                             ceiling_ok, cap_eigen, pass ? "PASS" : "FAIL");
                shell->request_exit(pass ? 0 : 1);
            });
        }},

        // 1D tunneling arc: same physics as the 3D arc on its textbook axis.
        // Assert a classically-forbidden T in a sane band.
        {"--selftest-tunnel1d", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::tn,
                           [shell, name](TunnelApi*) {
                shell->set_time_scale(kTimeScaleMax);
                const auto finish = [shell, name] {
                    const double t = shell->tn()->transmitted_max();
                    // 0.289 on this grid; V0 or the width doubled: 0.045.
                    const bool pass =
                        shell->director().sim_time() >= 110.0 && t > 0.2 &&
                        t < 0.36;
                    std::fprintf(stderr, "%s: max T = %.4f  [%s]\n", name,
                                 t, pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                };
                poll_until(
                    shell, 160, 60000,
                    [shell] {
                        return shell->director().sim_time() >= 110.0;
                    },
                    finish, finish);
            });
        }},

        // Double-well arc: psi_L starts left and, within ~1.5 transfer
        // periods, appears right with P_R > 0.8 -- the ammonia-inversion
        // oscillation.
        {"--selftest-dw1d", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::dw,
                           [shell, name](DoubleWellApi* dw) {
                const double de = dw->splitting();
                const bool band_ok = de > 3e-3 && de < 5e-2;
                const bool left_ok = dw->p_left() > 0.9;
                shell->set_time_scale(kTimeScaleMax);
                auto best = std::make_shared<double>(0.0);
                poll_until(
                    shell, 500, 30000,
                    [shell, best] {
                        *best = std::max(*best, shell->dw()->p_right());
                        return *best > 0.8;
                    },
                    // A transfer passes only with the splitting in band
                    // and a LEFT start: a right-well start reads P_R ~ 1
                    // on the first poll.
                    [shell, name, best, de, band_ok, left_ok] {
                        const bool pass = band_ok && left_ok;
                        std::fprintf(stderr,
                                     "%s: transferred, max P_R = %.3f, "
                                     "dE = %.2e (band %d), start left "
                                     "%d  [%s]\n",
                                     name, *best, de, band_ok, left_ok,
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    },
                    [shell, name, best, de, band_ok, left_ok] {
                        std::fprintf(stderr,
                                     "%s: dE = %.2e (band %d), start "
                                     "left %d, max P_R = %.3f  [FAIL]\n",
                                     name, de, band_ok, left_ok, *best);
                        shell->request_exit(1);
                    });
            });
        }},

        // Reflectionless arc: the sech^2 well shows max R below 5e-3 after
        // transit (~110 au); the equal square well (Key W) reflects visibly.
        {"--selftest-pt1d", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::rf,
                           [shell, name](ReflectApi*) {
                shell->set_time_scale(kTimeScaleMax);
                selftest_wait_sim_time(shell, 160.0, 0, [shell,
                                                         name](bool ok1) {
                    const double r_pt = shell->rf()->reflected_max();
                    const double t_mark = shell->director().sim_time();
                    shell->rf()->toggle_well();  // -> square, relaunch
                    selftest_wait_sim_time(shell, t_mark + 160.0, 0,
                                           [shell, name, ok1,
                                            r_pt](bool ok2) {
                        const double r_sq = shell->rf()->reflected_max();
                        const bool pass =
                            ok1 && ok2 && r_pt < 5e-3 && r_sq > 3e-2;
                        std::fprintf(stderr,
                                     "%s: R(sech^2) = %.4f, "
                                     "R(square) = %.4f (timely %d %d)  [%s]\n",
                                     name, r_pt, r_sq, ok1, ok2,
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    });
                });
            });
        }},

        // Morse arc: exactly 6 bound levels; the ladder climbs to the top and
        // refuses past it; the top gap < bottom gap (anharmonic signature).
        {"--selftest-morse1d", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::mo,
                           [shell, name](MorseApi* mo) {
                const int n = mo->bound_count();
                const bool count_ok = n == 6;
                // Climbs to the top level; a refusal below it (or more
                // than n rungs) fails here instead of spinning the arc.
                const auto climb_to_top = [mo, n] {
                    for (int k = 0; k < n && mo->level() + 1 < n; ++k) {
                        if (!mo->jump(Rung::Up)) {
                            return false;
                        }
                    }
                    return mo->level() + 1 == n;
                };
                const double e0 = mo->level_energy();
                mo->jump(Rung::Up);
                const double e1 = mo->level_energy();
                const bool climb_ok = climb_to_top();
                const double e_top = mo->level_energy();
                mo->jump(Rung::Down);
                const double e_below = mo->level_energy();
                // past the top: dissociation
                const bool refuse_ok = climb_to_top() && !mo->jump(Rung::Up);
                const double gap_bot = e1 - e0;
                const double gap_top = e_top - e_below;
                const bool anharm_ok = gap_top < 0.6 * gap_bot;
                const bool pass =
                    count_ok && climb_ok && refuse_ok && anharm_ok;
                std::fprintf(stderr,
                             "%s: bound %d, climb %d, "
                             "top-refuse %d, gaps %.4f -> %.4f (anharm %d)  "
                             "[%s]\n",
                             name, mo->bound_count(), climb_ok, refuse_ok,
                             gap_bot, gap_top, anharm_ok,
                             pass ? "PASS" : "FAIL");
                shell->request_exit(pass ? 0 : 1);
            });
        }},

        // 2D double-slit + AB arc: the screen integrates arrivals at Phi=0
        // (bright axis) and Phi=pi (Chambers shift: dark axis, first-dark
        // turns bright).
        {"--selftest-doubleslit2d", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::sl,
                           [shell, name](SlitApi* sl) {
                const double pi = std::numbers::pi;
                // First dark fringe: path difference lambda/2, y =
                // lambda L / (2 d). One electron per shot; geometry from
                // the scene API (k0 = 1: long wavelength); transit ~80 au
                // + tail.
                const double lam = 2.0 * pi / sl->k0();
                const double ell = sl->screen_distance();  // wall mid -> screen
                const double yd = lam * ell / (2.0 * sl->separation());
                const double t_run = 120.0;
                shell->set_time_scale(kTimeScaleMax);
                selftest_wait_sim_time(shell, t_run, 0, [shell, name, yd,
                                                         pi, t_run](
                                                            bool ok1) {
                    const double b0 = shell->sl()->screen_at(0.0);
                    const double d0 = shell->sl()->screen_at(yd);
                    // Second electron: the screen keeps the first shot and
                    // roughly doubles on axis.
                    shell->sl()->refire();
                    selftest_wait_sim_time(shell, 2.0 * t_run, 0,
                                           [shell, name, yd, pi, t_run,
                                            ok1, b0, d0](bool okr) {
                        const double b2 = shell->sl()->screen_at(0.0);
                        shell->sl()->set_flux(pi);  // full reset + refire
                        selftest_wait_sim_time(
                            shell, t_run, 0,
                            [shell, name, yd, ok1, okr, b0, d0,
                             b2](bool ok2) {
                                const double bpi =
                                    shell->sl()->screen_at(0.0);
                                const double dpi =
                                    shell->sl()->screen_at(yd);
                                const bool young_ok = d0 < 0.35 * b0;
                                const bool accum_ok =
                                    b2 > 1.6 * b0 && b2 < 2.4 * b0;
                                const bool ab_ok =
                                    bpi < 0.35 * b0 && dpi > 0.5 * d0 &&
                                    dpi > 0.35 * b0;
                                const bool pass =
                                    stepped_on_gpu(shell, name) && ok1 &&
                                    okr && ok2 && b0 > 0.0 && young_ok &&
                                    accum_ok && ab_ok;
                                std::fprintf(
                                    stderr,
                                    "%s: screen(axis/dark) "
                                    "Phi=0: %.3e/%.3e, shot2 x%.2f, "
                                    "Phi=pi: %.3e/%.3e  [%s]\n",
                                    name, b0, d0, b0 > 0.0 ? b2 / b0 : 0.0,
                                    bpi, dpi, pass ? "PASS" : "FAIL");
                                shell->request_exit(pass ? 0 : 1);
                            });
                    });
                });
            });
        }},

        // Landau arc: ride one cyclotron period -- antipode at T/2, home at T.
        {"--selftest-landau", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::la,
                           [shell, name](LandauApi* la) {
                const double pi = std::numbers::pi;
                const double r = la->radius_pred();
                const double period = 2.0 * pi / la->omega_c();
                shell->set_time_scale(kTimeScaleMax);
                // The director records antipode/closure distances at the
                // actual crossings; sim-time polls are far too coarse for
                // orbital phase.
                selftest_wait_sim_time(shell, 1.1 * period, 0,
                                       [shell, name, r](bool ok1) {
                    const double anti = shell->la()->antipode_dist();
                    const double home = shell->la()->closure_dist();
                    const bool pass = stepped_on_gpu(shell, name) && ok1 &&
                                      anti >= 0.0 && home >= 0.0 &&
                                      anti < 0.25 * r && home < 0.25 * r;
                    std::fprintf(stderr,
                                 "%s: r = %.2f, antipode "
                                 "miss %.2f, closure miss %.2f  [%s]\n",
                                 name, r, anti, home,
                                 pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                });
            });
        }},

        // Bloch arc: one Bloch period under the tilt -- the packet stays
        // BOUNDED and comes home, while a free particle would fall
        // F T_B^2 / 2 away.
        {"--selftest-bloch", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::bl,
                           [shell, name](BlochApi* bl) {
                const double x0 = bl->mean_x();
                const double t_b = bl->bloch_period();
                const double free_fall = 0.5 * bl->force() * t_b * t_b;
                shell->set_time_scale(kTimeScaleMax);
                selftest_wait_sim_time(shell, t_b, 0,
                                       [shell, name, x0, t_b,
                                        free_fall](bool ok1) {
                    const double dx =
                        std::abs(shell->bl()->mean_x() - x0);
                    const double exc = shell->bl()->excursion();
                    const bool moved_ok = exc > 0.3;
                    const bool bound_ok = exc < 0.15 * free_fall;
                    const bool home_ok = dx < 2.0;
                    const bool pass =
                        ok1 && moved_ok && bound_ok && home_ok;
                    std::fprintf(stderr,
                                 "%s: T_B = %.0f, excursion "
                                 "%.2f (free fall %.0f), |dx(T_B)| = %.2f  "
                                 "[%s]\n",
                                 name, t_b, exc, free_fall, dx,
                                 pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                });
            });
        }},

        // Anderson arc: the disordered wire insulates, the clean wire
        // conducts. Mirrors anderson1d_test.
        {"--selftest-anderson", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::an,
                           [shell, name](AndersonApi*) {
                const double t_run = 110.0;
                shell->set_time_scale(kTimeScaleMax);
                selftest_wait_sim_time(shell, t_run, 0, [shell, name,
                                                         t_run](bool ok1) {
                    const double t_dis = shell->an()->transmitted();
                    shell->an()->set_disorder(0.0);  // clean wire, refires
                    selftest_wait_sim_time(
                        shell, t_run, 0, [shell, name, ok1,
                                          t_dis](bool ok2) {
                            const double t_clean =
                                shell->an()->transmitted();
                            const bool pass = ok1 && ok2 &&
                                              t_clean > 0.7 &&
                                              t_dis < 0.3 * t_clean;
                            std::fprintf(
                                stderr,
                                "%s: transmitted disordered "
                                "%.3f, clean %.3f  [%s]\n",
                                name, t_dis, t_clean,
                                pass ? "PASS" : "FAIL");
                            shell->request_exit(pass ? 0 : 1);
                        });
                });
            });
        }},

        // Billiard arc: circle keeps the center dark (|L| conserved), the
        // stadium fills it (chaos). Mirrors billiard2d_test.
        {"--selftest-billiard", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::bd,
                           [shell, name](BilliardApi*) {
                const double t_run = 90.0;
                shell->set_time_scale(kTimeScaleMax);
                selftest_wait_sim_time(shell, t_run, 0, [shell, name,
                                                         t_run](bool ok1) {
                    const double f_circle =
                        shell->bd()->avg_center_fraction();
                    shell->bd()->toggle_shape();  // stadium, avg + clock reset
                    selftest_wait_sim_time(
                        shell, t_run, 0, [shell, name, ok1,
                                          f_circle](bool ok2) {
                            const double f_stad =
                                shell->bd()->avg_center_fraction();
                            const bool pass = stepped_on_gpu(shell, name) &&
                                              ok1 && ok2 && f_circle >= 0.0 &&
                                              f_circle < 0.30 &&
                                              f_stad > 2.0 * f_circle;
                            std::fprintf(
                                stderr,
                                "%s: center/interior circle "
                                "%.3f, stadium %.3f  [%s]\n",
                                name, f_circle, f_stad,
                                pass ? "PASS" : "FAIL");
                            shell->request_exit(pass ? 0 : 1);
                        });
                });
            });
        }},

        // Corral arc: the boot relax must capture the ground INSIDE the fence
        // with the J0-mode energy scale.
        {"--selftest-corral", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                auto* cr = require_api(shell, name, shell->cr());
                if (cr == nullptr) {
                    return;
                }
                // Boots inside its relax (sim time frozen): poll the
                // capture, not the sim time.
                shell->set_time_scale(kTimeScaleMax);
                poll_until(
                    shell, 160, 240000,
                    [shell] {
                        auto* c = shell->cr();
                        return !(c->relaxing() || c->captured() < 1);
                    },
                    [shell, name] {
                        auto* c = shell->cr();
                        const double conf = c->confinement();
                        const double e = c->energy(0);
                        const double r = c->radius();
                        const double e_hard =
                            2.405 * 2.405 / (2.0 * c->mass() * r * r);
                        const bool pass = stepped_on_gpu(shell, name) &&
                                          conf > 0.85 && e > 0.9 * e_hard &&
                                          e < 1.15 * e_hard;
                        std::fprintf(stderr,
                                     "%s: E0 = %.4f (J0 scale "
                                     "%.4f), P(inside) = %.2f  [%s]\n",
                                     name, e, e_hard, conf,
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    },
                    [shell, name] {
                        std::fprintf(stderr,
                                     "%s: relax never converged  [FAIL]\n",
                                     name);
                        shell->request_exit(1);
                    });
            });
        }},

        // Quantum-dot arc: the relaxed ground (w0, B) must land on the
        // Fock-Darwin Omega; then B=0 must land on w0.
        {"--selftest-qdot", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::qd, [shell, name](QdotApi*) {
                shell->set_time_scale(kTimeScaleMax);
                poll_until(
                    shell, 160, 60000,
                    [shell] { return !shell->qd()->relaxing(); },
                    [shell, name] {
                        auto* q = shell->qd();
                        const double e1 = q->energy_meas();
                        const double o1 = q->energy_pred();
                        q->set_field(0.0);  // re-relax at B = 0
                        poll_until(
                            shell, 160, 60000,
                            [shell] { return !shell->qd()->relaxing(); },
                            [shell, name, e1, o1] {
                                auto* q2 = shell->qd();
                                const double e2 = q2->energy_meas();
                                const double o2 = q2->energy_pred();
                                const bool pass =
                                    stepped_on_gpu(shell, name) &&
                                    std::abs(e1 - o1) < 0.03 * o1 &&
                                    std::abs(e2 - o2) < 0.03 * o2 &&
                                    o1 > o2;
                                std::fprintf(
                                    stderr,
                                    "%s: E(B) = %.4f vs Omega %.4f, "
                                    "E(0) = %.4f vs w0 %.4f  [%s]\n",
                                    name, e1, o1, e2, o2,
                                    pass ? "PASS" : "FAIL");
                                shell->request_exit(pass ? 0 : 1);
                            },
                            [shell, name] {
                                std::fprintf(
                                    stderr,
                                    "%s: B=0 relax TIMEOUT  [FAIL]\n",
                                    name);
                                shell->request_exit(1);
                            });
                    },
                    [shell, name] {
                        std::fprintf(stderr,
                                     "%s: boot relax TIMEOUT  [FAIL]\n",
                                     name);
                        shell->request_exit(1);
                    });
            });
        }},

        // H2+ arc: 1sigma_g then 1sigma_u* at the fixed atlas R = 1.875 -- assert
        // 1sigma_u* above 1sigma_g and E_total binds vs the H(1s)+p limit.
        // State prep is ITP over frames: poll prepared(k), never wall-clock.
        {"--selftest-h2p", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ml,
                           [shell, name](MoleculeApi* ml) {
                shell->set_time_scale(kTimeScaleMax);
                ml->prepare(1);  // atlas: 1sigma_g, then 1sigma_u*
                poll_until(
                    shell, 160, 60000,
                    [shell] { return shell->ml()->prepared(1); },
                    [shell, name] {
                        auto* m = shell->ml();
                        // -0.5 Ha = the H(1s)+p dissociation limit.
                        const double e_g = m->energy(0);
                        const double e_u = m->energy(1);
                        const double et = e_g + m->nuclear_repulsion();
                        // The SHOWN state (1sigma_u*) must be the grid's
                        // own: its <H_el> within 5 mHa of the atlas
                        // energy (raw sampling sits 30 mHa above; 145 for
                        // sigma_g).
                        const double e_grid = shell->ro()->electronic_energy();
                        const bool order_ok = e_u > e_g;
                        const bool bond_ok = et < -0.5;
                        const bool flushed = std::abs(e_grid - e_u) < 5e-3;
                        const bool pass = order_ok && bond_ok && flushed;
                        std::fprintf(stderr,
                                     "%s: E_g = %.4f, E_u = %.4f, "
                                     "E_tot = %.4f < -0.5 (bound)?  "
                                     "grid <H_el>(1su*) = %.4f  [%s]\n",
                                     name, e_g, e_u, et, e_grid,
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    },
                    [shell, name] {
                        std::fprintf(stderr,
                                     "%s: chain TIMEOUT  [FAIL]\n", name);
                        shell->request_exit(1);
                    });
            });
        }},

        // H2+ orbitals arc: the deflated chain climbs to 1pi_u (state 2); the
        // MO energies must order 1sigma_g < 1sigma_u* < 1pi_u.
        {"--selftest-h2p-orbitals", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ml,
                           [shell, name](MoleculeApi* ml) {
                shell->set_time_scale(kTimeScaleMax);
                ml->prepare(2);  // chain: sigma_g, sigma_u*, pi_u
                poll_until(
                    shell, 160, 300000,
                    [shell] { return shell->ml()->prepared(2); },
                    [shell, name] {
                        auto* m = shell->ml();
                        const double e0 = m->energy(0);
                        const double e1 = m->energy(1);
                        const double e2 = m->energy(2);
                        // psi is that state, not just the label.
                        const double e_grid = shell->ro()->electronic_energy();
                        const bool pass = e0 < e1 && e1 < e2 &&
                                          m->shown() == 2 &&
                                          std::abs(e_grid - e2) < 5e-3;
                        std::fprintf(stderr,
                                     "%s: E(1sg) = %.4f < "
                                     "E(1su*) = %.4f < E(1pu) = %.4f?  grid "
                                     "<H_el> = %.4f, state on screen %d  "
                                     "[%s]\n",
                                     name, e0, e1, e2, e_grid,
                                     m->shown() + 1, pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    },
                    [shell, name] {
                        std::fprintf(stderr,
                                     "%s: chain TIMEOUT  [FAIL]\n", name);
                        shell->request_exit(1);
                    });
            });
        }},

        // Benzene arc: C6H6^41+ first electron over bare nuclei. Selecting
        // core state 3 (+,-,+) relaxes it directly from its 1st-order LCAO seed
        // without climbing states 1 and 2; preparing 1 and 2 as well confirms
        // the deep quasi-degenerate carbon-core band and real-time containment.
        {"--selftest-benzene", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ml,
                           [shell, name](MoleculeApi* ml) {
                shell->set_time_scale(kTimeScaleMax);
                ml->prepare(2);
                benzene_wait_state(shell, name, 2, 300000, [shell, name] {
                    auto* m = shell->ml();
                    if (m->prepared(0) || m->prepared(1)) {
                        std::fprintf(stderr,
                                     "%s: direct prepare(3) climbed lower "
                                     "sectors (%d, %d)  [FAIL]\n",
                                     name, m->prepared(0) ? 1 : 0,
                                     m->prepared(1) ? 1 : 0);
                        shell->request_exit(1);
                        return;
                    }
                    m->prepare(0);
                    benzene_wait_state(
                        shell, name, 0, 300000, [shell, name] {
                            shell->ml()->prepare(1);
                            benzene_wait_state(
                                shell, name, 1, 300000, [shell, name] {
                                    auto* m1 = shell->ml();
                                    m1->prepare(2);  // cached: show at once
                                    const double e0 = m1->energy(0);
                                    const double e1 = m1->energy(1);
                                    const double e2 = m1->energy(2);
                                    const double lo =
                                        std::min(e0, std::min(e1, e2));
                                    const double hi =
                                        std::max(e0, std::max(e1, e2));
                                    const bool conv = m1->converged(0) &&
                                                      m1->converged(1) &&
                                                      m1->converged(2);
                                    const double near =
                                        m1->core_proximity(0.55);
                                    // [-27.440, -27.424] on this grid.
                                    const bool band_ok =
                                        lo > -28.0 && hi < -27.0 &&
                                        (hi - lo) < 0.03 && conv &&
                                        near > 0.9;
                                    std::fprintf(
                                        stderr,
                                        "%s: core band [%.3f, %.3f] "
                                        "Ha (width %.3f), converged %d, "
                                        "P(d_C < 0.55) = %.3f  [%s]\n",
                                        name, lo, hi, hi - lo, conv ? 1 : 0,
                                        near, band_ok ? "PASS" : "FAIL");
                                    if (!band_ok) {
                                        shell->request_exit(1);
                                        return;
                                    }
                                    shell->set_real_time();
                                    shell->set_time_scale(kTimeScaleMax);
                                    const double t0 =
                                        shell->director().sim_time();
                                    selftest_wait_sim_time(
                                        shell, t0 + 5.0, 0,
                                        [shell, name](bool ok_t) {
                                            auto* m2 = shell->ml();
                                            const double c =
                                                m2->containment(6.0);
                                            const bool held =
                                                m2->shown() == 2;
                                            const bool pass =
                                                ok_t && held && c > 0.9;
                                            std::fprintf(
                                                stderr,
                                                "%s: P(r<6) = %.3f after "
                                                "5 au real time, state on "
                                                "screen %d  [%s]\n",
                                                name, c, m2->shown() + 1,
                                                pass ? "PASS" : "FAIL");
                                            shell->request_exit(pass ? 0
                                                                     : 1);
                                        });
                                });
                        });
                });
            });
        }},

        // Ladder contract: Excite climbs the six cores and two ring states; Tab is
        // refused while a relax is in flight. Then the ring legs.
        {"--selftest-benzene-ring", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ml,
                           [shell, name](MoleculeApi* ml) {
                shell->set_time_scale(kTimeScaleMax);
                for (int i = 0; i <= kBenzeneRing; ++i) {
                    if (!ml->excite(Rung::Up)) {
                        std::fprintf(stderr,
                                     "%s: Excite refused at step %d  "
                                     "[FAIL]\n",
                                     name, i + 1);
                        shell->request_exit(1);
                        return;
                    }
                }
                shell->toggle_view_mode();  // Tab during the relax
                if (!shell->cloud_view()) {
                    std::fprintf(stderr,
                                 "%s: the view left Cloud during a relax  "
                                 "[FAIL]\n",
                                 name);
                    shell->request_exit(1);
                    return;
                }
                benzene_wait_state(shell, name, kBenzeneRing, 520000,
                                   [shell, name] {
                    benzene_ring_leg(shell, name);
                });
            });
        }},

        // Glass shell of the nucleus balls follows the opacity dial down to
        // nothing (render arc; CONTRACT for marker.frag + the shell stream).
        {"--selftest-benzene-shell", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ml,
                           [shell, name](MoleculeApi*) {
                shell->toggle_pause();
                shell->toggle_view_mode();
                if (shell->cloud_view()) {
                    std::fprintf(stderr, "%s: no Surface view  [FAIL]\n",
                                 name);
                    shell->request_exit(1);
                    return;
                }
                benzene_shell_step(shell, name, 0,
                                   std::make_shared<ShellFrames>());
            });
        }},

        // The z-odd chain: pi 3 (+,-,-) asked for first, relaxing directly from
        // its LCAO seed without touching pi 1 or pi 2; pi 1 and pi 2 then relax
        // directly in their own mirror sectors, and pi 1 holds under real time.
        {"--selftest-benzene-pi", +[](ShellT* shell, const char* name) {
            with_scene_api(shell, name, &ShellT::ml,
                           [shell, name](MoleculeApi* ml) {
                const int top = kBenzenePi + kBenzenePiRungs - 1;
                shell->set_time_scale(kTimeScaleMax);
                ml->prepare(top);
                if (ml->pi_count() != 6 || ml->pending() != top) {
                    std::fprintf(stderr,
                                 "%s: pi chain of %d rungs, pending %d "
                                 "(want 6, %d)  [FAIL]\n",
                                 name, ml->pi_count(), ml->pending() + 1,
                                 top + 1);
                    shell->request_exit(1);
                    return;
                }
                benzene_wait_state(shell, name, top, 900000, [shell, name] {
                    auto* m = shell->ml();
                    if (m->prepared(kBenzenePi) ||
                        m->prepared(kBenzenePi + 1)) {
                        std::fprintf(
                            stderr,
                            "%s: direct pi 3 climbed pi 1/2 (%d, %d)  "
                            "[FAIL]\n",
                            name, m->prepared(kBenzenePi) ? 1 : 0,
                            m->prepared(kBenzenePi + 1) ? 1 : 0);
                        shell->request_exit(1);
                        return;
                    }
                    m->prepare(kBenzenePi);
                    benzene_wait_state(
                        shell, name, kBenzenePi, 900000, [shell, name] {
                            shell->ml()->prepare(kBenzenePi + 1);
                            benzene_wait_state(
                                shell, name, kBenzenePi + 1, 900000,
                                [shell, name] {
                                    benzene_pi_leg(shell, name);
                                });
                        });
                });
            });
        }},

        // Probes fail closed: over a failed read-back (fault seam) the CPU-truth
        // probes of H2+ (containment, core_proximity, mirror_purity,
        // mirror_parity, <H_el>) and of hydrogen (<x>, <y>, <z>) give NaN, never
        // a value off the stale CPU copy; the next read-back works and the GPU
        // path stays.
        {"--selftest-probe-fault", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "h2plus", 0, [shell, name](
                                                                    bool runs) {
                    if (require_api(shell, name, shell->ml(), runs) == nullptr ||
                        require_api(shell, name, shell->ro()) == nullptr) {
                        return;
                    }
                    probe_fault_h2p_leg(shell, name);
                });
            });
        }},

        // A failed state projection (project seam) feeds no stale deposit to
        // physics: probes read NaN, measurements are cancelled, a decay trial is
        // skipped and its interval held; no device loss. One leg per path.
        {"--selftest-project-fault", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                auto* h = require_api(shell, name, shell->hy());
                if (h == nullptr) {
                    return;
                }
                h->set_decay(false);  // no trials, no jumps before the jump leg
                h->set_laser_axis(LaserAxis::Off);
                h->debug_prepare_superposition(kS2, kP2Z);
                shell->sched().after(800, [shell, name] {
                    project_fault_probe_leg(shell, name);
                });
            });
        }},

        // A lost GPU stops the scene: the clock and the last picture stand
        // still (no CPU steps), a scene switch is refused, and the status line
        // says why and asks for a restart.
        {"--selftest-gpu-loss", +[](ShellT* shell, const char* name) {
            selftest_scene_wait_running(shell, "tunnel", 0, [shell, name](
                                                                bool runs) {
                const int scene = shell->scene_index();
                shell->arm_gpu_loss();
                shell->measure_now();  // its read-back is the next submit
                const double t0 = shell->director().sim_time();
                shell->request_scene("spin");
                shell->sched().after(1000, [shell, name, runs, scene, t0] {
                    const double ran = shell->director().sim_time() - t0;
                    const bool lost = shell->halted();
                    const bool stayed = shell->scene_index() == scene;
                    const bool picture = shell->picture_shown();
                    const std::string& said = shell->status_text();
                    const bool told =
                        said.find("10 s") != std::string::npos &&
                        said.find("restart") != std::string::npos;
                    const bool pass = runs && lost && ran == 0.0 && stayed &&
                                      picture && told;
                    std::fprintf(stderr,
                                 "%s: lost %d, the clock ran %.3f au, scene "
                                 "kept %d, picture kept %d, told '%s'  [%s]\n",
                                 name, lost, ran, stayed, picture,
                                 said.c_str(), pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                });
            });
        }},

        // Rutherford arc: head-on packet turns around near the classical
        // closest approach r_min = 2Z/E (never reaching the core) and
        // backscatters. <r> of the spread packet stays above r_min: 1.36 of it
        // at the least.
        {"--selftest-rutherford", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                if (require_api(shell, name, shell->director().rutherford()) ==
                    nullptr) {
                    return;
                }
                shell->set_time_scale(kTimeScaleMax);
                const auto finish = [shell, name] {
                    auto* r = shell->director().rutherford();
                    const double rmin = r->turning_point();
                    const double closest = r->closest_approach();
                    const double back = r->backscattered_fraction();
                    const bool approached =
                        closest > 1.2 * rmin && closest < 2.0 * rmin;
                    const bool reflected = back > 0.1;
                    const bool pass = approached && reflected;
                    std::fprintf(stderr,
                                 "%s: r_min = %.1f, closest <r> "
                                 "= %.1f, backscatter = %.2f  [%s]\n",
                                 name, rmin, closest, back,
                                 pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                };
                poll_until(
                    shell, 320, 120000,
                    [shell] {
                        auto* r = shell->director().rutherford();
                        const double rmin = r->turning_point();
                        const double closest = r->closest_approach();
                        return closest > 1.2 * rmin && closest < 2.0 * rmin &&
                               r->backscattered_fraction() > 0.1;
                    },
                    finish, finish);
            });
        }},

        // Tunneling arc: packet at x=-30, v=0.5 reaches the slab at ~60 au;
        // the transmitted lobe is past well before ~150 au. Assert a
        // classically-forbidden transmitted fraction in a sane band.
        {"--selftest-tunnel", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                if (require_api(shell, name, shell->tn()) == nullptr) {
                    return;
                }
                shell->set_time_scale(kTimeScaleMax);
                const auto finish = [shell, name] {
                    const double t = shell->tn()->transmitted_max();
                    // 0.045 on this grid; V0 halved: 0.42.
                    const bool pass = shell->director().sim_time() >= 110.0 &&
                                      t > 0.03 && t < 0.07;
                    std::fprintf(stderr, "%s: max T = %.4f  [%s]\n", name, t,
                                 pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                };
                poll_until(
                    shell, 320, 180000,
                    [shell] {
                        return shell->director().sim_time() >= 110.0;
                    },
                    finish, finish);
            });
        }},
    };
    // One arc per process: the shell forces ONE arc's scene, and two arcs
    // would race on request_exit. ctest registers one per entry.
    const Arc* chosen = nullptr;
    int given = 0;
    for (const Arc& a : kArcs) {
        if (the_shell->has_arg(a.flag)) {
            ++given;
            if (chosen == nullptr) {
                chosen = &a;
            }
        }
    }
    if (given > 1) {
        std::fprintf(stderr,
                     "selftest: %d arc flags given -- run one arc per "
                     "process  [FAIL]\n",
                     given);
        the_shell->request_exit(2);
        return;
    }
    if (chosen != nullptr) {
        chosen->run(the_shell, chosen->flag + 2);  // skip "--"
    }
}

}  // namespace ses_shell
