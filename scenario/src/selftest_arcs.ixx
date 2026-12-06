module;
#include <numbers>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
export module ses.scenario.selftest_arcs;
export import ses.scenario.manifold_spec;
import ses.scenario;  // Rung / LaserAxis / kTimeScaleMax
import ses.scenario.kepler_seed;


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
    bool render;        // offscreen frame-dump arc (vs headless physics arc)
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
    {"selftest-pt1d", "ptwell1d", false},
    {"selftest-qdot", "qdot2d", false},
    {"selftest-qpc2d", "qpc2d", false},
    {"selftest-rabi", nullptr, false},
    {"selftest-rotate", nullptr, false},
    {"selftest-rutherford", "rutherford3d", false},
    {"selftest-scene", nullptr, false},
    {"selftest-spin", "spin", false},
    {"selftest-spins", "spins", false},
    {"selftest-trapdecay", "harmonic", false},
    {"selftest-tunnel", "tunnel", false},
    {"selftest-tunnel1d", "tunnel1d", false},
};

// Capped: a manifold that never arms (GPU init failure) must FAIL, not hang.
// 600 x 500 ms = 5 min, generous for the slowest supported GPU.
template <typename ShellT, typename F>
void run_when_manifold_ready(ShellT* shell, F fn, int polls = 0) {
    constexpr int kMaxPolls = 600;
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
    shell->sched().after(500, [shell, fn, polls] {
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

// Poll (300 ms) until the photon streak overlay shows; flips *seen once.
// The streak lives ~2 s, so the final checkpoint cannot observe it directly.
template <typename ShellT>
void selftest_watch_streak(ShellT* shell, int polls,
                           std::shared_ptr<bool> seen) {
    if (*seen || polls >= 100) {
        return;
    }
    if (shell->director().overlay_curve_count() > 0) {
        *seen = true;
        return;
    }
    shell->sched().after(300, [shell, polls, seen] {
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
    if (polls >= 120) {
        done(false);
        return;
    }
    shell->sched().after(1000, [shell, t_target, polls, done] {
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

// Bounded every()-poll: pred true -> on_ok once; else after timeout_ms ->
// on_timeout (0 = uncapped). every() re-arms relative to each poll, so the
// deadline can land between polls: it re-checks pred first, so on_timeout
// runs only if pred never held (a handler that trusted otherwise could
// return without request_exit and hang a headless run). One helper for the
// shared_ptr self-id dances.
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

// ---- --selftest-benzene-ring legs ------------------------------------------

constexpr int kBenzeneRing = 6;  // first valence state
constexpr int kBenzenePair = 7;  // a member of the first ring pair

// A chain that stopped (allocation, capture, a failed command) ends the
// wait: pending() goes idle short of state k.
template <typename ShellT, typename Next>
void benzene_wait_state(ShellT* shell, const char* name, int k,
                        std::uint64_t timeout_ms, Next next) {
    poll_until(
        shell, 2000, timeout_ms,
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
    const bool pass = conv && gap > 0.05 && gap < 1.0 && purity > 0.9999;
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
    int flagged = 0;  // rungs below the ring that missed their tolerance
    for (int k = 0; k < kBenzeneRing; ++k) {
        flagged += m->converged(k) ? 0 : 1;
    }
    const bool pass = conv && flagged == 0 && e_ring > e_core + 5.0 &&
                      e_ring < -10.0 && near < 0.3;
    std::fprintf(stderr,
                 "%s: E(core) = %.3f, E(state %d) = %.3f Ha, P(d_C < 0.55) = "
                 "%.3f, converged %d, flagged below %d  [%s]\n",
                 name, e_core, kBenzeneRing + 1, e_ring, near, conv ? 1 : 0,
                 flagged, pass ? "PASS" : "FAIL");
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
                    dump_and_exit(shell, name, "frame_dump_surface.bmp", true,
                                  false);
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

        // Live scene switching (the panel combo's path). Each hop must produce
        // a RUNNING scene. NOT manifold-gated on purpose: switching away mid-
        // atlas-build is part of the contract.
        {"--selftest-scene", +[](ShellT* shell, const char* name) {
            shell->sched().after(2000, [shell, name] {
                const bool hy_ok = shell->hy() != nullptr;
                shell->request_scene("harmonic");
                selftest_scene_wait_running(shell, "harmonic", 0, [shell, name,
                                                                   hy_ok](
                                                                      bool harm_runs) {
                    const bool harm_ok =
                        shell->hy() == nullptr && shell->tn() == nullptr;
                    // The oscillating coherent state must report radiated power (emit P).
                    const bool harm_emits =
                        shell->status_text().find("emit P") != std::string::npos;
                    std::fprintf(stderr, "%s: harmonic status: %s\n", name,
                                 shell->status_text().c_str());
                    shell->request_scene("tunnel");
                    selftest_scene_wait_running(
                        shell, "tunnel", 0,
                        [shell, name, hy_ok, harm_ok, harm_emits,
                         harm_runs](bool tn_runs) {
                            const bool tn_ok = shell->tn() != nullptr;
                            const bool leg3d = hy_ok && harm_ok && harm_emits &&
                                               harm_runs && tn_ok && tn_runs;
                            std::fprintf(
                                stderr,
                                "%s: hydrogen %d, harmonic %d "
                                "(runs %d, emits %d), tunnel %d (runs %d)\n",
                                name, hy_ok, harm_ok, harm_runs, harm_emits,
                                tn_ok, tn_runs);
                            // The 1D legs: GPU -> CPU -> CPU -> GPU, the
                            // renderer reinit-safety gauntlet.
                            shell->request_scene("harmonic1d");
                            selftest_scene_wait_running(shell, "harmonic1d", 0,
                                                        [shell, name, leg3d](
                                                            bool h1_runs) {
                                const bool h1_ok = shell->ln() != nullptr &&
                                                   shell->hy() == nullptr;
                                shell->request_scene("tunnel1d");
                                selftest_scene_wait_running(shell, "tunnel1d", 0,
                                                            [shell, name, leg3d,
                                                             h1_ok, h1_runs](
                                                                bool t1_runs) {
                                    const bool t1_ok = shell->tn() != nullptr &&
                                                       shell->ln() == nullptr;
                                    shell->request_scene("harmonic");
                                    selftest_scene_wait_running(
                                        shell, "harmonic-return", 0,
                                        [shell, name, leg3d, h1_ok, h1_runs,
                                         t1_ok, t1_runs](bool ret_runs) {
                                            const bool pass = leg3d && h1_ok &&
                                                              h1_runs && t1_ok &&
                                                              t1_runs && ret_runs;
                                            std::fprintf(
                                                stderr,
                                                "%s: harmonic1d %d "
                                                "(runs %d), tunnel1d %d (runs %d), "
                                                "gpu-return runs %d  [%s]\n",
                                                name, h1_ok, h1_runs, t1_ok,
                                                t1_runs, ret_runs,
                                                pass ? "PASS" : "FAIL");
                                            shell->request_exit(pass ? 0 : 1);
                                        });
                                });
                            });
                        });
                });
            });
        }},

        // Renderer survival across a scene switch (different grid -> full
        // SceneRenderer rebuild), verified headless. Condition-polled, not
        // wall-clocked: the swap defers compute init to the loop's init block,
        // which runs AFTER the poll -- a fixed-delay dump could read a
        // never-rendered target (latent race).
        {"--dump-frame-switch", +[](ShellT* shell, const char* name) {
            shell->sched().after(2000, [shell, name] {
                shell->request_scene("harmonic");
                selftest_scene_wait_running(shell, "switch-target", 0,
                                            [shell, name](bool runs) {
                    if (!runs) {
                        std::fprintf(stderr, "%s: scene STALLED  [FAIL]\n",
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

        // >= 1 photon expected (tau_display ~ 8 au vs the window). Contract:
        // tests/trap_ladder_test.cpp.
        {"--selftest-trapdecay", +[](ShellT* shell, const char* name) {
            shell->sched().after(2000, [shell, name] {
                shell->press('5');  // 1p_z: one rung above ground
                shell->sched().after(1000, [shell, name] {
                    const long long baseline = shell->director().photon_count();
                    shell->press('D');  // arm: the window starts now
                    auto streak = std::make_shared<bool>(false);
                    selftest_watch_streak(shell, 0, streak);
                    shell->sched().after(30000, [shell, name, baseline, streak] {
                        const long long fresh =
                            shell->director().photon_count() - baseline;
                        // The jump must also launch the photon streak overlay.
                        const bool pass = fresh >= 1 && *streak;
                        std::fprintf(
                            stderr, "%s: photons = %lld, streak %d  [%s]\n",
                            name, fresh, *streak ? 1 : 0,
                            pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    });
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
                shell->sched().after(13500, [shell, name] {
                    const long long baseline = shell->hy()->photon_count();
                    shell->set_real_time();
                    shell->hy()->set_decay(true);  // the window starts NOW
                    auto streak = std::make_shared<bool>(false);
                    selftest_watch_streak(shell, 0, streak);
                    shell->sched().after(30000, [shell, name, baseline, streak] {
                        const long long fresh =
                            shell->hy()->photon_count() - baseline;
                        // Spectrometer must record the 2p->1s line at
                        // Lyman-alpha 10.20 eV.
                        const int nl = shell->hy()->spectro_count();
                        const double ev =
                            nl > 0 ? shell->hy()->spectro_ev(nl - 1) : 0.0;
                        const bool line_ok =
                            fresh < 1 || std::abs(ev - 10.20) < 0.15;
                        // The jump must also launch the photon streak overlay.
                        const bool pass = fresh >= 1 && line_ok && *streak;
                        std::fprintf(stderr,
                                     "%s: photons = %lld, last line "
                                     "%.2f eV, streak %d  [%s]\n",
                                     name, fresh, ev, *streak ? 1 : 0,
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    });
                });
            });
        }},

        // Relax to 1s; a projective energy measurement must report the 1s
        // eigenstate.
        {"--selftest-energy", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // keep the relaxed state stationary
                shell->hy()->set_relaxing();    // cool to 1s
                // 20 s: the random n<=6 seed has ~1% weight in 1s; ITP needs
                // the margin.
                shell->sched().after(20000, [shell, name] {
                    shell->hy()->measure_energy_now();
                    shell->sched().after(1500, [shell, name] {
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
                });
            });
        }},

        // Relax to 1s (<z>~0), switch on a sub-ionization +z field, require
        // <z> to shift (Stark polarization).
        {"--selftest-efield", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // keep the state put
                shell->hy()->set_relaxing();    // cool to 1s
                shell->sched().after(20000, [shell, name] {
                    const double z0 = shell->hy()->mean_z();
                    shell->set_real_time();
                    shell->hy()->set_efield_e0(0.02);  // sub-ionization: clean polarization
                    shell->sched().after(15000, [shell, name, z0] {
                        const double z1 = shell->hy()->mean_z();
                        const bool pol = std::abs(z1 - z0) > 0.03;
                        // Field-dressed relax: cooling WITH E on must land on a
                        // POLARIZED ground (relax tables ride the effective V).
                        shell->hy()->set_relaxing();
                        shell->sched().after(15000, [shell, name, z0, z1, pol] {
                            const double z2 = shell->hy()->mean_z();
                            const bool relax_pol = std::abs(z2 - z0) > 0.03;
                            const bool pass = pol && relax_pol;
                            std::fprintf(stderr,
                                         "%s: <z> %.4f -> %.4f -> "
                                         "relaxed %.4f Bohr  [%s]\n",
                                         name, z0, z1, z2,
                                         pass ? "PASS" : "FAIL");
                            shell->request_exit(pass ? 0 : 1);
                        });
                    });
                });
            });
        }},

        // Relax to 1s, laser ON (Z), require peak P(2pz) >= 0.5; then decay
        // ON, require >= 2 photons (unpumped ground-start emits zero, so 2 is
        // unambiguous).
        {"--selftest-rabi", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // study the clean coherent flop
                shell->hy()->set_relaxing();    // cool to 1s
                shell->sched().after(20000, [shell, name] {
                    shell->set_real_time();
                    shell->set_time_scale(kTimeScaleMax);  // explicit dial (no hidden pump boost)
                    shell->hy()->set_laser_axis(LaserAxis::Z);  // cached: instant
                    // 256^3 lands ~3 au/s regardless of the dial; the half-flop
                    // (pi/Omega ~ 79 au) needs most of this window.
                    shell->sched().after(60000, [shell, name] {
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
                        shell->sched().after(180000, [shell, name, baseline] {
                            const long long fresh =
                                shell->hy()->photon_count() - baseline;
                            std::fprintf(stderr, "%s: photons = %lld  [%s]\n",
                                         name, fresh,
                                         fresh >= 2 ? "PASS" : "FAIL");
                            shell->request_exit(fresh >= 2 ? 0 : 1);
                        });
                    });
                });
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
        // scene): a J = j_max - 1 kick about x must carry the axis z-hat to
        // -y-hat after a quarter period (R_x(+): z -> -y) while the electron
        // follows adiabatically and J stays put (sigma_g exerts no torque).
        // Budgets: the band-limited Coulomb leaves a 0.27 mHa egg-box (point
        // sampling wobbled <H_el> 5..14 mHa per quarter turn and its slope was
        // a spurious torque) and per-kick V following removes the batch bias:
        // <H_el> drift < 2 mHa, J within 0.2%.
        {"--selftest-rotor", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "h2plus", 0,
                                            [shell, name](bool runs) {
                    auto* ro = require_api(shell, name, shell->ro(), runs);
                    if (ro == nullptr) {
                        return;
                    }
                    // The atlas makes prepared(0) immediate; the cap's E(R)
                    // scan (~10 s, background) must have landed too.
                    poll_until(
                        shell, 500, 300000,
                        [shell] {
                            return shell->ml()->prepared(0) &&
                                   shell->ro()->j_max() > 0;
                        },
                        [shell, name] {
                            auto* r = shell->ro();
                            const double e0 = r->electronic_energy();
                            // One below the cap: the egg-box torque may already
                            // hold a few 1e-2 hbar before the kick lands.
                            const int jm = r->j_max() - 1;
                            if (!r->kick(0, static_cast<double>(jm))) {
                                std::fprintf(stderr,
                                             "%s: kick(x, J_max - 1 = %d) refused  "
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
                                        "%s: J %d (cap - 1), axis after T/4 = (%.3f, "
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
            });
        }},

        // Excite 3d_z2, require >= 2 photons: 3d cannot reach 1s directly
        // (dl=2), so two photons prove 3d -> 2p -> 1s fired. Early-exits on
        // the 2nd; the 120 s window is the worst-case FAIL bound (throughput
        // is GPU-dependent).
        {"--selftest-cascade", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                const long long baseline = shell->hy()->photon_count();
                shell->hy()->excite_n3();  // first in the cycle: 3d_z2
                shell->set_time_scale(kTimeScaleMax);
                poll_until(
                    shell, 1000, 120000,
                    [shell, baseline] {
                        return shell->hy()->photon_count() - baseline >= 2;
                    },
                    [shell, name, baseline] {
                        std::fprintf(stderr, "%s: photons = %lld  [PASS]\n",
                                     name,
                                     shell->hy()->photon_count() - baseline);
                        shell->request_exit(0);
                    },
                    [shell, name, baseline] {
                        const long long fresh =
                            shell->hy()->photon_count() - baseline;
                        std::fprintf(stderr, "%s: photons = %lld  [%s]\n", name,
                                     fresh, fresh >= 2 ? "PASS" : "FAIL");
                        shell->request_exit(fresh >= 2 ? 0 : 1);
                    });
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
                const int probe = shell->sched().every(1500, [shell, ob, pi] {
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
                });
                shell->sched().after(90000, [shell, name, ob, probe] {
                    shell->sched().cancel(probe);
                    // The phase stops accumulating at the LAST probe: measure
                    // the time to there, not to this deadline (up to one
                    // 1.5 s probe period later -- the rate read 1-2 % low).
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
                });
            });
        }},

        // Magnetic arc: 2p_x, B along z, require P(2p_y) > 0.3 -- psi ITSELF
        // precesses. Probed periodically so the sin^2 phase cannot alias.
        {"--selftest-magnetic", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->hy()->set_decay(false);  // pure precession
                shell->hy()->debug_prepare_state(kP2X);
                // Modest field: large B diamagnetically deforms the state and
                // caps the overlap. Magnetic stepping is slow (~0.4 au/s),
                // hence the long window.
                shell->hy()->set_bfield_b(0.08);
                auto max_py = std::make_shared<double>(0.0);
                const int probe = shell->sched().every(1500, [shell, max_py] {
                    *max_py =
                        std::max(*max_py, shell->hy()->probe_population(kP2Y));
                });
                shell->sched().after(90000, [shell, name, max_py, probe] {
                    shell->sched().cancel(probe);
                    std::fprintf(stderr, "%s: max P(2p_y) = %.3f  [%s]\n", name,
                                 *max_py, *max_py > 0.3 ? "PASS" : "FAIL");
                    shell->request_exit(*max_py > 0.3 ? 0 : 1);
                });
            });
        }},

        // Deterministic channel-table checks, then an X-pol pump from 1s: its
        // photons can only flow through 2p_x, proving non-2p_z channels fire.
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
                shell->hy()->set_relaxing();  // cool to 1s for the X-pol pump
                shell->sched().after(20000, [shell, name] {
                    shell->set_real_time();
                    shell->set_time_scale(kTimeScaleMax);  // explicit dial (no hidden pump boost)
                    shell->hy()->set_laser_axis(LaserAxis::X);  // cached: no block
                    const long long baseline = shell->hy()->photon_count();
                    // Two X-pol photons need ~170 au (~2 half-flops +
                    // accelerated lifetimes); 180 s gives margin at the
                    // slowest throughput.
                    shell->sched().after(180000, [shell, name, baseline] {
                        const long long fresh =
                            shell->hy()->photon_count() - baseline;
                        std::fprintf(stderr,
                                     "%s: x-pol photons = %lld  [%s]\n", name,
                                     fresh, fresh >= 2 ? "PASS" : "FAIL");
                        shell->request_exit(fresh >= 2 ? 0 : 1);
                    });
                });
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
                        ps > 0.35 && ps < 0.65 && pz > 0.35 && pz < 0.65;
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
                                (m1 == 1 || m1 == -1) && px > 0.35 &&
                                px < 0.65 && py > 0.35 && py < 0.65;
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
                // The quarter turn is read at x1: catch-up ticks drop, so the
                // 1 s poll lags T/4 by at most ~1 au (<y> >= sin(pi/2 + 0.5)
                // = 0.88). At x16 the poll landed ~5 quarter turns late, at
                // an arbitrary phase.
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
                                    const bool larmor_ok = y_quarter > 0.8;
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
                sn->set_j(0.5);
                sn->seed_random();
                selftest_wait_sim_time(shell, 120.0, 0, [shell,
                                                         name](bool ok1) {
                    const double m_ferro = shell->sn()->magnetization();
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
                                    const bool pass =
                                        ok1 && ok2 && ok3 && m_ferro > 0.85 &&
                                        neel > 0.85 && m_res < 0.35 &&
                                        arrow0 > 0.95 && arrow1 < 0.9;
                                    std::fprintf(
                                        stderr,
                                        "%s: ferro |M| %.2f, "
                                        "Neel %.2f (|M| %.2f), exact arrows "
                                        "%.2f -> %.2f  [%s]\n",
                                        name, m_ferro, neel, m_res, arrow0,
                                        arrow1, pass ? "PASS" : "FAIL");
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
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "qpc2d", 0, [shell, name](
                                                                   bool runs) {
                    auto* qp = require_api(shell, name, shell->qp(), runs);
                    if (qp == nullptr) {
                        return;
                    }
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
                                const bool pass = ok1 && ok2 &&
                                                  t_open > 0.02 &&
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
            });
        }},

        // Carpet arc: full revival at T_rev = L^2/pi. Maxima tracked at row
        // cadence by the director (frame polling would miss the ~2 au peak).
        {"--selftest-carpet", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "carpet1d", 0, [shell, name](
                                                                      bool runs) {
                    auto* cp = require_api(shell, name, shell->cp(), runs);
                    if (cp == nullptr) {
                        return;
                    }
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
            });
        }},

        // Cat + photon-loss arc: the cat's <n> bleeds at kappa and photons
        // click (jumps fire). Parity-flip pinned in tests/mcwf1d_test.cpp.
        {"--selftest-cat", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "harmonic1d", 0,
                                            [shell, name](bool runs) {
                    auto* ln = require_api(shell, name, shell->ln(), runs);
                    if (ln == nullptr) {
                        return;
                    }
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
            });
        }},

        // 1D ladder arc: the Fock chain through the Ladder1dApi seam. Two
        // raises land n=2 with <H> = 2.5 w; two lowers return to ground; the
        // third lower is REFUSED by the operator (a|0> = 0), level untouched.
        {"--selftest-ladder1d", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "harmonic1d", 0,
                                            [shell, name](bool runs) {
                    auto* ln = require_api(shell, name, shell->ln(), runs);
                    if (ln == nullptr) {
                        return;
                    }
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
                    const bool mix_ok = ln->level() == -1 &&
                                        ln->ladder(Rung::Up) &&
                                        ln->level() == -1;
                    // Quench: stiffen the well under the kept psi; reset must
                    // land in the NEW well's ground E = w/2.
                    ln->set_omega(0.5);
                    shell->reset_simulation();
                    const double e_ground = 0.5 * ln->omega();  // new w/2
                    const bool quench_ok =
                        ln->omega() == 0.5 && ln->level() == 0 &&
                        std::abs(ln->level_energy() - e_ground) < 1e-3 &&
                        ln->max_level() > 10;  // stiffer well: higher clean cap
                    // Stable-rung round trip: 20 up + 20 down at w=0.5, far
                    // past the raw chain's cap (14) where raw operators
                    // disintegrate into high-k garbage on descent. Stable
                    // rungs must land exactly back on the ground.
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
                    // The quenched superposition ladders through the truncated
                    // Fock basis (exact coefficient action; the raw spectral
                    // chain is useless at this grid's k_max), with the band as
                    // its cap.
                    ln->set_omega(1.0);
                    const int cap_mix = ln->max_level();
                    const bool fock_ok = ln->level() == -1 && cap_mix >= 50 &&
                                         ln->ladder(Rung::Up);
                    // Back on an eigenstate the cap is the widened box's
                    // representability ceiling, far above the old raw chain's
                    // teens.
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
            });
        }},

        // 1D tunneling arc: same physics as the 3D arc on its textbook axis.
        // CPU steps are cheap (time_scale 8, ~40 au/s); assert a classically-
        // forbidden T in a sane band.
        {"--selftest-tunnel1d", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "tunnel1d", 0, [shell, name](
                                                                      bool runs) {
                    if (require_api(shell, name, shell->tn(), runs) ==
                        nullptr) {
                        return;
                    }
                    shell->set_time_scale(8);
                    shell->sched().after(20000, [shell, name] {
                        const double t = shell->tn()->transmitted_max();
                        const bool pass = t > 1e-3 && t < 0.5;
                        std::fprintf(stderr, "%s: max T = %.4f  [%s]\n", name,
                                     t, pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    });
                });
            });
        }},

        // Double-well arc: psi_L starts left and, within ~1.5 transfer
        // periods, appears right with P_R > 0.8 -- the ammonia-inversion
        // oscillation.
        {"--selftest-dw1d", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "doublewell1d", 0,
                                            [shell, name](bool runs) {
                    auto* dw = require_api(shell, name, shell->dw(), runs);
                    if (dw == nullptr) {
                        return;
                    }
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
            });
        }},

        // Reflectionless arc: the sech^2 well shows max R below 5e-3 after
        // transit; the equal square well (Key W) reflects visibly. Sim-time
        // polled: a 64k-point step costs real ms, so the ~110 au transit takes
        // what it takes.
        {"--selftest-pt1d", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "ptwell1d", 0, [shell, name](
                                                                      bool runs) {
                    if (require_api(shell, name, shell->rf(), runs) ==
                        nullptr) {
                        return;
                    }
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
            });
        }},

        // Morse arc: exactly 6 bound levels; the ladder climbs to the top and
        // refuses past it; the top gap < bottom gap (anharmonic signature).
        {"--selftest-morse1d", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "morse1d", 0, [shell, name](
                                                                     bool runs) {
                    auto* mo = require_api(shell, name, shell->mo(), runs);
                    if (mo == nullptr) {
                        return;
                    }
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
            });
        }},

        // 2D double-slit + AB arc: the screen integrates arrivals at Phi=0
        // (bright axis) and Phi=pi (Chambers shift: dark axis, first-dark
        // turns bright).
        {"--selftest-doubleslit2d", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "doubleslit2d", 0,
                                            [shell, name](bool runs) {
                    auto* sl = require_api(shell, name, shell->sl(), runs);
                    if (sl == nullptr) {
                        return;
                    }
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
                                    const bool pass = ok1 && okr && ok2 &&
                                                      b0 > 0.0 && young_ok &&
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
            });
        }},

        // Landau arc: ride one cyclotron period -- antipode at T/2, home at T.
        {"--selftest-landau", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "landau2d", 0, [shell, name](
                                                                      bool runs) {
                    auto* la = require_api(shell, name, shell->la(), runs);
                    if (la == nullptr) {
                        return;
                    }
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
                        const bool pass = ok1 && anti >= 0.0 && home >= 0.0 &&
                                          anti < 0.25 * r && home < 0.25 * r;
                        std::fprintf(stderr,
                                     "%s: r = %.2f, antipode "
                                     "miss %.2f, closure miss %.2f  [%s]\n",
                                     name, r, anti, home,
                                     pass ? "PASS" : "FAIL");
                        shell->request_exit(pass ? 0 : 1);
                    });
                });
            });
        }},

        // Bloch arc: one Bloch period under the tilt -- the packet stays
        // BOUNDED and comes home, while a free particle would fall
        // F T_B^2 / 2 away.
        {"--selftest-bloch", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "bloch1d", 0, [shell, name](
                                                                     bool runs) {
                    auto* bl = require_api(shell, name, shell->bl(), runs);
                    if (bl == nullptr) {
                        return;
                    }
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
            });
        }},

        // Anderson arc: the disordered wire insulates, the clean wire
        // conducts. Mirrors anderson1d_test.
        {"--selftest-anderson", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "anderson1d", 0,
                                            [shell, name](bool runs) {
                    auto* an = require_api(shell, name, shell->an(), runs);
                    if (an == nullptr) {
                        return;
                    }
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
            });
        }},

        // Billiard arc: circle keeps the center dark (|L| conserved), the
        // stadium fills it (chaos). Mirrors billiard2d_test.
        {"--selftest-billiard", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "billiard2d", 0,
                                            [shell, name](bool runs) {
                    auto* bd = require_api(shell, name, shell->bd(), runs);
                    if (bd == nullptr) {
                        return;
                    }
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
                                const bool pass = ok1 && ok2 &&
                                                  f_circle >= 0.0 &&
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
                // The corral BOOTS inside its relax (sim time frozen), so the
                // generic sim-time gate cannot apply: poll the capture
                // directly (bounded: 240 x 1 s).
                shell->set_time_scale(kTimeScaleMax);
                poll_until(
                    shell, 1000, 240000,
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
                        const bool pass = conf > 0.85 && e > 0.6 * e_hard &&
                                          e < 2.0 * e_hard;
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
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "qdot2d", 0, [shell, name](
                                                                    bool runs) {
                    auto* qd = require_api(shell, name, shell->qd(), runs);
                    if (qd == nullptr) {
                        return;
                    }
                    shell->set_time_scale(kTimeScaleMax);
                    poll_until(
                        shell, 1000, 0,
                        [shell] { return !shell->qd()->relaxing(); },
                        [shell, name] {
                            auto* q = shell->qd();
                            const double e1 = q->energy_meas();
                            const double o1 = q->energy_pred();
                            q->set_field(0.0);  // re-relax at B = 0
                            poll_until(
                                shell, 1000, 0,
                                [shell] { return !shell->qd()->relaxing(); },
                                [shell, name, e1, o1] {
                                    auto* q2 = shell->qd();
                                    const double e2 = q2->energy_meas();
                                    const double o2 = q2->energy_pred();
                                    const bool pass =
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
                                [] {});
                        },
                        [] {});
                });
            });
        }},

        // H2+ arc: 1sigma_g then 1sigma_u* at fixed equilibrium R -- assert
        // 1sigma_u* above 1sigma_g and E_total binds vs the H(1s)+p limit.
        // State prep is ITP over frames: poll prepared(k), never wall-clock.
        {"--selftest-h2p", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "h2plus", 0, [shell, name](
                                                                    bool runs) {
                    auto* ml = require_api(shell, name, shell->ml(), runs);
                    if (ml == nullptr) {
                        return;
                    }
                    shell->set_time_scale(kTimeScaleMax);
                    ml->prepare(1);  // atlas: 1sigma_g, then 1sigma_u*
                    poll_until(
                        shell, 2000, 60000,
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
                            if (!shell->ml()->prepared(1)) {
                                std::fprintf(stderr,
                                             "%s: chain TIMEOUT  [FAIL]\n",
                                             name);
                                shell->request_exit(1);
                            }
                        });
                });
            });
        }},

        // H2+ orbitals arc: the deflated chain climbs to 1pi_u (state 2); the
        // MO energies must order 1sigma_g < 1sigma_u* < 1pi_u.
        {"--selftest-h2p-orbitals", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "h2plus", 0, [shell, name](
                                                                    bool runs) {
                    auto* ml = require_api(shell, name, shell->ml(), runs);
                    if (ml == nullptr) {
                        return;
                    }
                    shell->set_time_scale(kTimeScaleMax);
                    ml->prepare(2);  // chain: sigma_g, sigma_u*, pi_u
                    poll_until(
                        shell, 2000, 300000,
                        [shell] { return shell->ml()->prepared(2); },
                        [shell, name] {
                            auto* m = shell->ml();
                            const double e0 = m->energy(0);
                            const double e1 = m->energy(1);
                            const double e2 = m->energy(2);
                            const bool order_ok = e0 < e1 && e1 < e2;
                            std::fprintf(stderr,
                                         "%s: E(1sg) = %.4f < "
                                         "E(1su*) = %.4f < E(1pu) = %.4f?  [%s]\n",
                                         name, e0, e1, e2,
                                         order_ok ? "PASS" : "FAIL");
                            shell->request_exit(order_ok ? 0 : 1);
                        },
                        [shell, name] {
                            if (!shell->ml()->prepared(2)) {
                                std::fprintf(stderr,
                                             "%s: chain TIMEOUT  [FAIL]\n",
                                             name);
                                shell->request_exit(1);
                            }
                        });
                });
            });
        }},

        // Benzene arc: C6H6^41+ first electron over bare nuclei. The three
        // prepared states must form a DEEP quasi-degenerate carbon-core band
        // (no ordering claims: the chain does not resolve the band's members).
        {"--selftest-benzene", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "benzene", 0, [shell, name](
                                                                     bool runs) {
                    auto* ml = require_api(shell, name, shell->ml(), runs);
                    if (ml == nullptr) {
                        return;
                    }
                    shell->set_time_scale(kTimeScaleMax);
                    ml->prepare(2);  // chain: three carbon-core band members
                    poll_until(
                        shell, 2000, 300000,
                        [shell] { return shell->ml()->prepared(2); },
                        [shell, name] {
                            auto* m = shell->ml();
                            const double e0 = m->energy(0);
                            const double e1 = m->energy(1);
                            const double e2 = m->energy(2);
                            const double lo = std::min(e0, std::min(e1, e2));
                            const double hi = std::max(e0, std::max(e1, e2));
                            const bool band_ok = hi < -8.0 && (hi - lo) < 1.0;
                            std::fprintf(stderr,
                                         "%s: core band [%.3f, %.3f] "
                                         "Ha (width %.3f)  [%s]\n",
                                         name, lo, hi, hi - lo,
                                         band_ok ? "PASS" : "FAIL");
                            if (!band_ok) {
                                shell->request_exit(1);
                                return;
                            }
                            // Real-time containment: a prepared CORE state
                            // must STAY on the ring under real-time stepping
                            // -- a dt too coarse for the Z=6 regularized well
                            // heats the state over the box.
                            shell->set_real_time();
                            shell->set_time_scale(kTimeScaleMax);
                            const double t0 = shell->director().sim_time();
                            selftest_wait_sim_time(shell, t0 + 5.0, 0,
                                                   [shell, name](bool ok_t) {
                                auto* m2 = shell->ml();
                                const double c = m2->containment(6.0);
                                const bool pass = ok_t && c > 0.9;
                                std::fprintf(stderr,
                                             "%s: P(r<6) = %.3f after "
                                             "5 au real time  [%s]\n",
                                             name, c, pass ? "PASS" : "FAIL");
                                shell->request_exit(pass ? 0 : 1);
                            });
                        },
                        [shell, name] {
                            if (!shell->ml()->prepared(2)) {
                                std::fprintf(stderr,
                                             "%s: chain TIMEOUT  [FAIL]\n",
                                             name);
                                shell->request_exit(1);
                            }
                        });
                });
            });
        }},

        // Ladder contract. Seven Excite steps from boot land on the first
        // state above the six carbon cores, every rung at its tolerance: a
        // valence orbital spread off the nuclei (the ring). One more lands on
        // the state above it: converged and in ONE mirror sector. A
        // landed state only turns its phase in real time, before and
        // after key 1, and takes Tab. A relax in flight keeps the Cloud
        // view: Tab is refused, one started from Surface takes the view back.
        // De-excite onto a cached state drops a relax in flight and puts that
        // state back in psi; M and key 1 drop one that has just started, with
        // no state left on screen. A cached state put back after that is what
        // psi still holds frames later. De-excite then walks back over the
        // cached states at once, and a position measurement leaves no state
        // of the ladder on screen.
        {"--selftest-benzene-ring", +[](ShellT* shell, const char* name) {
            shell->sched().after(1000, [shell, name] {
                selftest_scene_wait_running(shell, "benzene", 0, [shell, name](
                                                                     bool runs) {
                    auto* ml = require_api(shell, name, shell->ml(), runs);
                    if (ml == nullptr) {
                        return;
                    }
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
            });
        }},

        // Rutherford arc: head-on packet turns around near the classical
        // closest approach r_min = 2Z/E (never reaching the core) and
        // backscatters.
        {"--selftest-rutherford", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                if (require_api(shell, name, shell->director().rutherford()) ==
                    nullptr) {
                    return;
                }
                shell->set_time_scale(kTimeScaleMax);
                shell->sched().after(120000, [shell, name] {
                    auto* r = shell->director().rutherford();
                    const double rmin = r->turning_point();
                    const double closest = r->closest_approach();  // min <r> seen
                    const double back = r->backscattered_fraction();
                    const bool approached =
                        closest > 0.8 * rmin && closest < 28.0;
                    const bool reflected = back > 0.1;
                    const bool pass = approached && reflected;
                    std::fprintf(stderr,
                                 "%s: r_min = %.1f, closest <r> "
                                 "= %.1f, backscatter = %.2f  [%s]\n",
                                 name, rmin, closest, back,
                                 pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                });
            });
        }},

        // Tunneling arc: packet at x=-30, v=0.5 reaches the slab at ~60 au;
        // the transmitted lobe is past well before ~150 au. Assert a
        // classically-forbidden transmitted fraction in a sane band.
        {"--selftest-tunnel", +[](ShellT* shell, const char* name) {
            run_when_manifold_ready(shell, [shell, name] {
                shell->sched().after(180000, [shell, name] {
                    const double t = shell->tn()->transmitted_max();
                    const bool pass = t > 1e-3 && t < 0.9;
                    std::fprintf(stderr, "%s: max T = %.4f  [%s]\n", name, t,
                                 pass ? "PASS" : "FAIL");
                    shell->request_exit(pass ? 0 : 1);
                });
            });
        }},
    };
    // One arc per process: the shell forces ONE arc's scene, and two arcs
    // would race on request_exit (a hydrogen arc on another arc's forced
    // scene dereferenced a null hy()). ctest registers one per entry.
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
