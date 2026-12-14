module;
#include <volk.h>
#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <vector>
export module ses.scenario;
export import ses.vec;
export import ses.vk.device;
export import ses.grid;
export import ses.marching_cubes;
export import ses.colormap;
import ses.decay;


// One framework-neutral interface per demo; the shell owns one ScenarioDirector
// (--scene=) and drives it through this contract.
// volk.h: VK_* macros (macros never cross module boundaries) + inoculates the TU
// against ses.vk.device's GMF/textual std redefinitions.


export namespace ses_shell {

// Laser pump polarization; toggle_laser cycles Off -> Z -> X -> Off.
enum class LaserAxis { Off, Z, X };

// HydrogenApi::last_partial_outcome() sentinels, below every n, l and m.
inline constexpr int kPartialOutcomeNone = -99;
inline constexpr int kPartialOutcomeContinuum = -98;
static_assert(kPartialOutcomeNone < -5 && kPartialOutcomeContinuum < -5);

// Capability seams: the shell never down-casts; a scene returning non-null from
// the matching ScenarioDirector accessor exposes that control surface.
struct HydrogenApi {
    virtual ~HydrogenApi() = default;
    virtual void set_relaxing() = 0;
    virtual void relax_to_excited() = 0;
    virtual void relax_to_2s() = 0;
    virtual void excite_n3() = 0;
    virtual void toggle_decay() = 0;
    virtual void toggle_laser() = 0;
    // Absolute forms (arcs must not depend on boot defaults / cycle order).
    virtual void set_decay(bool on) = 0;
    virtual void set_laser_axis(LaserAxis a) = 0;
    virtual void measure_energy_now() = 0;
    virtual void measure_n_shell_now() = 0;
    virtual void measure_l_now() = 0;
    virtual void measure_m_now() = 0;
    virtual int last_partial_outcome() const = 0;
    // Static uniform fields: SIGNED magnitude (either direction is a real
    // field) + a coordinate axis each (0=x 1=y 2=z). Getters are director
    // truth so the panel syncs back after programmatic changes.
    virtual void set_efield_e0(double e0) = 0;
    virtual double efield_e0() const = 0;
    virtual void toggle_efield_axis() = 0;
    virtual int efield_axis() const = 0;
    virtual void set_bfield_b(double b) = 0;
    virtual double bfield_b() const = 0;
    virtual void toggle_bfield_axis() = 0;
    virtual int bfield_axis() const = 0;
    virtual double ionized_fraction() const = 0;
    virtual void set_mcwf_damping(bool on) = 0;
    virtual bool mcwf_damping() const = 0;
    virtual double channel_a(int from, int to) const = 0;
    virtual double state_energy(int idx) const = 0;
    virtual long long photon_count() const = 0;
    // Jump-photon energies (eV) since reset, emission order. spectro_max_ev =
    // strip full scale (ionization limit); 0 hides the strip.
    virtual int spectro_count() const { return 0; }
    virtual double spectro_ev(int /*i*/) const { return 0.0; }
    virtual double spectro_max_ev() const { return 0.0; }
    virtual int last_measured_index() const = 0;
    virtual void seed_kepler() = 0;  // circular-state Rydberg packet (K)
    // <z>, <x>, <y> of psi on the CPU truth; NaN = the readback failed.
    virtual double mean_z() = 0;
    virtual double mean_x() = 0;
    virtual double mean_y() = 0;
    virtual double peak_excited_population() const = 0;
    // Laser readouts of the last real-time title tick with the laser on:
    // P(1s), P(2pz); NaN = that tick had no projection.
    virtual double laser_ground_population() const = 0;
    virtual double laser_excited_population() const = 0;
    virtual void debug_prepare_state(int idx) = 0;
    // |<idx|psi>|^2 of the device psi (0 before the manifold is ready or for
    // an idx out of range); NaN = the projection failed.
    virtual double probe_population(int idx) = 0;
    virtual void debug_prepare_superposition(int a, int b) = 0;
    // One-shot physical rotation of the LIVE state about coordinate axis
    // (0=x 1=y 2=z) by theta rad, |theta| < pi (three-shear, norm-exact).
    virtual void rotate_state(int axis, double theta) = 0;
};

struct TunnelApi {
    virtual ~TunnelApi() = default;
    virtual double transmitted_max() const = 0;
};

// Ladder direction (bool-trap guard: call sites name the rung).
enum class Rung { Up, Down };

// Index guards for the API accessors below (callers pass UI indices): a
// setter ignores an index out of range and a getter reads 0.
constexpr bool api_axis_ok(int axis) noexcept { return axis >= 0 && axis < 3; }
// Lazy spectrum strip entry {E (Ha), weight}; {0, 0} outside [0, size).
inline std::pair<double, double> strip_entry(
    const std::vector<std::pair<double, double>>& strip, int i) noexcept {
    return i >= 0 && i < static_cast<int>(strip.size())
               ? strip[static_cast<std::size_t>(i)]
               : std::pair<double, double>{};
}

// 1D harmonic-oscillator ladder (the 1D trap scene).
struct Ladder1dApi {
    virtual ~Ladder1dApi() = default;
    // Fock level n; -1 = superposition (classified by Var(H)).
    virtual int level() const = 0;
    virtual double level_energy() const = 0;  // live <H> (Ha)
    // a-dag (Up) / a (Down); false = refused (a|0> = 0, or spectral-band cap).
    virtual bool ladder(Rung r) = 0;
    // Well stiffness omega (width ~ 1/sqrt(w)); setting it is a sudden QUENCH
    // (psi kept, breathes in the new well; reset target becomes the new ground).
    virtual void set_omega(double w) = 0;
    virtual double omega() const = 0;
    // Largest level reachable from the CURRENT state: eigenstate via the
    // oracle-rebuilt path (ses.ladder ho_level_cap); superposition in the
    // truncated Fock basis (ses.ladder ladder_fock band).
    virtual int max_level() const = 0;
    // Random coherent superposition over low Fock levels (PURE; a wavefunction
    // solver cannot hold a density-matrix mixture).
    virtual void random_superposition() = 0;
    // Schrodinger-cat lens: two-lobe cat |a> + |-a>, cavity photon-loss MCWF
    // (each lost photon flips the parity).
    virtual void cat() = 0;
    virtual void toggle_loss() = 0;
    virtual bool loss_on() const = 0;
    virtual long long jump_count() const = 0;
    // Linear-combination spectrum strip. Weights change only on mutations
    // (unitary evolution preserves |c_n|^2), so recompute is lazy.
    virtual int spectrum_count() = 0;
    virtual double spectrum_ev(int i) = 0;
    virtual double spectrum_weight(int i) = 0;
};

struct DoubleWellApi {
    virtual ~DoubleWellApi() = default;
    virtual double splitting() const = 0;  // dE = E1 - E0 (Ha)
    virtual double p_left() const = 0;
    virtual double p_right() const = 0;
    // Re-prepare psi_L in a well with the new barrier.
    virtual void set_barrier(double vb) = 0;
    virtual double barrier() const = 0;
};

// Reflectionless Poschl-Teller scattering scene.
struct ReflectApi {
    virtual ~ReflectApi() = default;
    // Largest negative-momentum fraction while most norm still in box (honest
    // R; absorbed flux must not inflate it).
    virtual double reflected_max() const = 0;
    virtual bool square_well() const = 0;
    virtual void toggle_well() = 0;  // sech^2 <-> equal square, relaunch
};

// One-electron fixed-nuclei molecules (Born-Oppenheimer): a chain of states,
// each prepared orthogonal to the ones under it (method per scene).
// prepare(k) is ASYNC (relax over frames); poll prepared(k).
struct MoleculeApi {
    virtual ~MoleculeApi() = default;
    virtual bool prepared(int k) const = 0;  // state k solved and cached
    virtual double energy(int k) const = 0;  // captured E_k (Ha); 0 = none
    virtual void prepare(int k) = 0;         // relax the chain up to k
    virtual double nuclear_repulsion() const = 0;  // sum_{i<j} Z_i Z_j / r_ij
    // P(|r| < radius): containment probe (arc contract -- a bound state must
    // STAY on the nuclei). NaN = the readback failed.
    virtual double containment(double radius) = 0;
    // Exposed orbitals: prepare(k) valid for k in [0, state_count) and the
    // pi_count() rungs after them; the label is scene-defined (H2+: term
    // symbol; benzene: rung name + verdict).
    virtual int state_count() const = 0;
    virtual const char* orbital_label(int k) const = 0;
    // Drop a random normalized superposition (benzene: GPU path only).
    virtual void seed_random() = 0;
    // Ladder walk: ladder state on screen (-1 none), top state requested while
    // a relax is in flight (-1 idle), one step up / down (false = refused).
    virtual int shown() const { return -1; }
    virtual int pending() const { return -1; }
    virtual bool excite(Rung /*dir*/) { return false; }
    // Nucleus-ball opacity in [0, 1]: 1 = opaque, 0 = no ball and no shell.
    virtual double marker_opacity() const { return 1.0; }
    virtual void set_marker_opacity(double /*a*/) {}
    // Arc probe: state k is cached and its own relax met its tolerance (the
    // default, for a scene without that verdict: prepared(k)). The label
    // (orbital_label) carries the verdict inherited from below.
    virtual bool converged(int k) const { return prepared(k); }
    // Arc probes: P(distance to the nearest heaviest nucleus < radius),
    // |<state on screen|psi>|^2 (stationarity under real time), and the min
    // over the three axes of |mirror parity| (1 = one symmetry sector). NaN
    // from the first and the last = the readback failed.
    virtual double core_proximity(double /*radius*/) { return 0.0; }
    virtual double shown_fidelity() { return 0.0; }
    virtual double mirror_purity() { return 0.0; }
    // Second chain, after the first: prepare(k) for k in [state_count(),
    // state_count() + pi_count()) (benzene: the z-odd pi band); 0 = none.
    virtual int pi_count() const { return 0; }
    // Arc probe: <P_axis> of psi, +1 even / -1 odd under u -> -u; NaN = the
    // readback failed.
    virtual double mirror_parity(int /*axis*/) { return 0.0; }
    // UI/test query: rung k is currently relaxing or queued as a prerequisite
    // of pending().
    virtual bool awaits_relax(int /*k*/) const { return false; }
    // <L_z> (hbar) on the CPU truth; NaN = the readback failed.
    virtual double mean_lz() { return 0.0; }
    // Live <L_z> (hbar) readout for UI/title (updated on GPU without volume
    // readback while evolving an active chiral superposition).
    virtual double live_lz() const { return 0.0; }
    // Degenerate pair base rung (7, 9, 13, 15) currently addressable by Chiral
    // +/- controls, or -1 when on a singlet / core / non-pair state.
    virtual int chiral_pair_base() const { return -1; }
    // Active chiral ring-current sign on screen (+1: <Lz> > 0, -1: <Lz> < 0,
    // 0: standing wave or other state) and pending chiral request during relax.
    virtual int chiral_sign() const { return 0; }
    virtual int pending_chiral_sign() const { return 0; }
    // Assemble or queue chiral superposition (psi_a +- i s psi_b)/sqrt(2) for
    // the degenerate pair containing rung k; false = refused.
    virtual bool prepare_chiral(int /*k*/, int /*chirality*/) { return false; }
    virtual bool set_chiral(int chirality) {
        const int base = chiral_pair_base();
        return base >= 0 && prepare_chiral(base, chirality);
    }
};

// Ehrenfest rigid rotor (H2+ rotor scene): classical nuclear axis driven by
// the electron's orientation torque; kicks add nuclear angular momentum in
// units of hbar, refused past the dissociation cap. CONTRACT: --selftest-rotor.
struct RotorApi {
    virtual ~RotorApi() = default;
    virtual bool kick(int axis, double dJ) = 0;  // lab axis 0=x 1=y 2=z
    virtual bool kick_refused() const = 0;       // the last one, since Reset
    // hbar per key or button kick; 1 .. j_max().
    virtual double kick_quantum() const = 0;
    virtual void set_kick_quantum(double dJ) = 0;
    virtual ses::Vec3d axis() const = 0;         // unit molecular axis n
    virtual double j() const = 0;                // |L| (hbar)
    virtual double omega() const = 0;            // |L| / I (au)
    virtual double period() const = 0;           // 2 pi I / |L| (au); inf = at rest
    // Ha to the nearest same-parity Lambda +- 1 orbital of the one on show;
    // NaN = none.
    virtual double coriolis_gap() const = 0;
    virtual int j_max() const = 0;               // bound-well cap
    // <H_el> now (Ha) on the CPU truth; NaN = the readback failed.
    virtual double electronic_energy() = 0;
};

// Morse anharmonic ladder (shrinking gaps).
struct MorseApi {
    virtual ~MorseApi() = default;
    virtual int level() const = 0;           // -1 = pair superposition
    virtual double level_energy() const = 0;
    virtual bool jump(Rung r) = 0;
    virtual int bound_count() const = 0;
};

// 2D double-slit + Aharonov-Bohm: sliders re-fire a fresh electron; flux is the
// solenoid buried mid-wall (exact Peierls link phases, B = 0 on every path).
struct SlitApi {
    virtual ~SlitApi() = default;
    virtual void set_separation(double d) = 0;
    virtual double separation() const = 0;
    virtual void set_width(double w) = 0;
    virtual double width() const = 0;
    virtual void set_flux(double phi) = 0;
    virtual double flux() const = 0;
    virtual void refire() = 0;
    virtual double transmitted_fraction() const = 0;
    // Accumulated screen density at the row nearest y (arcs probe fringes).
    virtual double screen_at(double y) const = 0;
    // Fringe geometry, single-sourced from the scene (arcs derive lambda and L).
    virtual double k0() const = 0;               // launch wavenumber
    virtual double screen_distance() const = 0;  // wall mid -> screen (Bohr)
};

// Landau / cyclotron scene: uniform B along z on the 2D lattice.
struct LandauApi {
    virtual ~LandauApi() = default;
    virtual void set_field(double b) = 0;
    virtual double field() const = 0;
    virtual void set_k0(double k0) = 0;
    virtual double k0() const = 0;
    virtual void refire() = 0;
    virtual double omega_c() const = 0;       // = B
    virtual double radius_pred() const = 0;   // k0 / B
    virtual double orbit_x() const = 0;       // live <x>
    virtual double orbit_y() const = 0;       // live <y>
    virtual double mean_n() const = 0;        // <E>/B - 1/2 (Landau index)
    // Recorded AT the crossings (arcs poll too coarsely): distance from the T/2
    // antipode and from the T = 2 pi / B start. -1 until reached.
    virtual double antipode_dist() const = 0;
    virtual double closure_dist() const = 0;
    // Landau-level ladder: a-dag / a, renormalized. One quantum on a level; on
    // a packet the change of <n> depends on the state. false = refused.
    virtual bool ladder(bool up) = 0;
    bool ladder(Rung r) { return ladder(r == Rung::Up); }
};

// 1D periodic-lattice (Bloch) scene: V0 sin^2(kL x) + tilt force F.
struct BlochApi {
    virtual ~BlochApi() = default;
    virtual void set_depth(double v0) = 0;
    virtual double depth() const = 0;
    virtual void set_force(double f) = 0;
    virtual double force() const = 0;
    virtual void refire() = 0;
    virtual double bloch_period() const = 0;  // G/F (0 = no tilt)
    virtual double quasimomentum() const = 0; // q(t) folded to the BZ
    virtual double mean_x() const = 0;        // live <x>
    virtual double excursion() const = 0;     // max |<x> - x0| since fire
};

// 1993 IBM quantum corral: adatoms on a ring, standing waves inside the fence.
// States capture ASYNC over frames (poll relaxing()); energies in Ha.
struct CorralApi {
    virtual ~CorralApi() = default;
    virtual void set_radius(double r) = 0;
    virtual double radius() const = 0;
    virtual double mass() const = 0;  // Cu(111) surface-state m* (a.u.)
    virtual void relax_next() = 0;  // capture the next (deflated) state
    virtual int captured() const = 0;
    virtual double energy(int k) const = 0;
    virtual double confinement() const = 0;  // probability inside the ring
    virtual bool relaxing() const = 0;
    virtual void fire_packet() = 0;  // scatter a packet off the fence
    // Standing wave at the Fermi energy (k_F R = j_{0,3}: a node on the fence).
    virtual void fermi_wave() = 0;
};

// 2D quantum dot: parabolic confinement + optional uniform B -- the
// Fock-Darwin problem. Ground relax is ASYNC (poll relaxing()).
struct QdotApi {
    virtual ~QdotApi() = default;
    virtual void set_omega0(double w0) = 0;
    virtual double omega0() const = 0;
    virtual void set_field(double b) = 0;
    virtual double field() const = 0;
    virtual void relax_ground() = 0;
    virtual bool relaxing() const = 0;
    virtual double energy_meas() const = 0;
    virtual double energy_pred() const = 0;  // Omega = sqrt(w0^2 + B^2/4)
    virtual void fire_displaced() = 0;  // coherent orbit / rosette
    // 2D-HO extensions: circular ladder (B = 0 only -- gauge), a random coherent
    // packet, and the pick-and-gather grab (time freezes while held).
    virtual bool ho_ladder(bool up) = 0;
    bool ho_ladder(Rung r) { return ho_ladder(r == Rung::Up); }
    virtual void random_packet() = 0;
    virtual void begin_grab(double x, double y) = 0;
    virtual void update_grab(double strength) = 0;
    virtual void end_grab() = 0;
    virtual bool grabbing() const = 0;
    // Fock-Darwin linear-combination spectrum, lazy.
    virtual int spectrum_count() = 0;
    virtual double spectrum_ev(int i) = 0;
    virtual double spectrum_weight(int i) = 0;
};

// Rotation pulse about x (bool-trap guard: call sites name the angle).
enum class Pulse { Half, Pi };  // pi/2, pi

// Pinned electron spin on the Bloch sphere (Pauli two-level stage).
struct SpinApi {
    virtual ~SpinApi() = default;
    virtual void set_b(int axis, double v) = 0;  // B free to point anywhere
    virtual double b(int axis) const = 0;
    virtual void set_e(int axis, double v) = 0;  // pinned spin: flux only
    virtual double e(int axis) const = 0;
    virtual void toggle_rf() = 0;  // co-rotating Rabi drive at omega_L
    virtual bool rf_on() const = 0;
    virtual void pulse(Pulse p) = 0;
    virtual void spin_echo() = 0;  // detuned-ensemble sequence
    virtual double echo_tau() const = 0;  // Hahn pulse spacing (au)
    virtual double echo_peak() const = 0;
    virtual double bloch_x() = 0;
    virtual double bloch_y() = 0;
    virtual double bloch_z() = 0;
    virtual int last_outcome() const = 0;
};

// Interacting spins: mean-field Heisenberg lattice of Bloch spheres.
struct SpinsApi {
    virtual ~SpinsApi() = default;
    virtual void set_j(double j) = 0;  // exchange: >0 ferro, <0 Neel
    virtual double j() const = 0;
    virtual void set_alpha(double a) = 0;  // Gilbert damping
    virtual double alpha() const = 0;
    virtual void set_b(int axis, double v) = 0;
    virtual double b(int axis) const = 0;
    virtual void seed_random() = 0;
    virtual void seed_ferro() = 0;
    virtual void seed_neel() = 0;
    virtual double magnetization() = 0;
    virtual double staggered() = 0;
    // Exact Heisenberg <-> mean-field product switch. In exact mode entanglement
    // is real, so per-site arrows SHRINK below 1; arrow_mean() = mean |<sigma_i>|.
    virtual void set_exact(bool on) = 0;
    virtual bool exact_mode() const = 0;
    virtual double arrow_mean() = 0;
};

// Quantum bouncer: gravity + mirror, the Airy ladder.
struct BouncerApi {
    virtual ~BouncerApi() = default;
    virtual void relax_ground() = 0;  // instant ITP anneal to Airy 1
    virtual void drop() = 0;          // packet from height: bounce/revive
    virtual double energy() const = 0;
    virtual double airy_e1() const = 0;  // ideal hard-floor E1
};

// Quantum point contact: conductance staircase in the gap width.
struct QpcApi {
    virtual ~QpcApi() = default;
    virtual void set_gap(double w) = 0;  // constriction width (refires)
    virtual double gap() const = 0;
    virtual void fire() = 0;
    virtual double transmitted() const = 0;  // right-cap flux tally
    // Even transverse modes below k0^2/2 (the y-even packet feeds no others).
    virtual int open_channels() const = 0;
};

// Quantum carpet: free ring, temporal Talbot weave.
struct CarpetApi {
    virtual ~CarpetApi() = default;
    virtual void refire() = 0;
    virtual double revival_time() const = 0;     // T_rev = L^2 / pi
    virtual double revival_overlap() const = 0;  // |<psi0|psi>|^2 live
    // Row-cadence maxima (frame polling would miss the ~2 au peak):
    virtual double mid_scramble_max() const = 0;  // max in (0.15, 0.6) T
    virtual double best_revival() const = 0;      // max past 0.6 T
};

// Anderson localization: 1D speckle wire, conductance framing.
struct AndersonApi {
    virtual ~AndersonApi() = default;
    virtual void set_disorder(double w) = 0;  // speckle strength (refires)
    virtual double disorder() const = 0;
    virtual void reroll() = 0;  // fresh landscape (new seed, refires)
    virtual void refire() = 0;
    virtual double transmitted() const = 0;  // right-cap flux tally
    virtual double survived() const = 0;     // on-stage norm
};

// Quantum billiard: circle (integrable) vs Bunimovich stadium (chaotic).
struct BilliardApi {
    virtual ~BilliardApi() = default;
    virtual void fire() = 0;          // relaunch the tangential packet
    virtual void toggle_shape() = 0;  // circle <-> stadium (refires)
    virtual bool stadium() const = 0;
    virtual void toggle_avg_view() = 0;  // live |psi|^2 <-> time average
    virtual bool avg_view() const = 0;
    // Caustic metric; -1 until a step was averaged.
    virtual double avg_center_fraction() const = 0;
};

// Rutherford scattering: Gaussian packet fired head-on at a REPULSIVE Coulomb
// center (3D Coulomb generator, flipped sign). Sliders set beam energy E and
// target charge Z (defaults: gold Z=79 vs alpha charge 2 -> V = +2Z/r);
// classical closest approach r_min = 2Z/E.
struct RutherfordApi {
    virtual ~RutherfordApi() = default;
    // Beam energy at infinity (Ha), clamped to [energy_min(), energy_max()];
    // refires. energy_min() depends on z().
    virtual void set_energy(double e) = 0;
    virtual double energy() const = 0;
    virtual double energy_min() const = 0;
    virtual double energy_max() const = 0;
    virtual void set_z(double z) = 0;  // target nuclear charge; refires
    virtual double z() const = 0;
    virtual void refire() = 0;
    virtual double turning_point() const = 0;      // classical r_min = 2Z/E
    virtual double closest_approach() const = 0;    // min <r> seen (arc)
    virtual double backscattered_fraction() const = 0;  // returned upstream
    // False once the fired packet was measured: the two tallies above are void.
    virtual bool tallies_live() const = 0;
};

// a.u. -> display units (CODATA).
inline constexpr double kHaToEv = 27.211386;
inline constexpr double kAuToFs = ses::kAuToSec * 1e15;
// Top of the state-spectrum strip: the scenes cut their spectra here.
inline constexpr double kStateSpectrumMaxEv = 200.0;

// Director title/readout formatter: std::format with a compile-time checked
// format string (no truncation, no varargs type holes).
template <class... Args>
inline std::string strf(std::format_string<Args...> fmt, Args&&... args) {
    return std::format(fmt, std::forward<Args>(args)...);
}

// Pacing invariants shared by every director (the sticky-x16 contract):
// the dial clamps to [1, kTimeScaleMax]; catch-up ticks DROP instead of
// bundling -- at most one tick's steps run per rendered frame. CONTRACT:
// tests/time_scale_realtime_test.cpp.
inline constexpr int kTimeScaleMax = 16;
inline constexpr int clamp_time_scale(int scale) noexcept {
    return std::clamp(scale, 1, kTimeScaleMax);
}
inline constexpr int pending_after_tick(int pending, int per_tick) noexcept {
    return std::min(pending + per_tick, per_tick);
}

// Display normalizer decay per frame: peaks snap up instantly, bleed down 2%
// (no flicker as a packet dilutes).
inline constexpr double kPeakDecay = 0.98;

// GPU-readback interleaved float pairs -> the CPU complex field (reads
// 2 * d.size() floats).
inline void unpack_interleaved(const float* s,
                               std::vector<std::complex<double>>& d) {
    for (std::size_t i = 0; i < d.size(); ++i) {
        d[i] = std::complex<double>{static_cast<double>(s[2 * i]),
                                    static_cast<double>(s[2 * i + 1])};
    }
}

// z = 0 plane -> interleaved float pairs, replicated nz-deep into the display
// slab (x-fastest flat layout: the plane IS the field's linear data). Serial:
// ~1 ms at 512^2.
inline void pack_plane_staging(const std::vector<std::complex<double>>& plane,
                               int nz, std::vector<float>& staging) {
    const std::size_t n = plane.size();
    staging.resize(n * static_cast<std::size_t>(nz) * 2);
    for (std::size_t i = 0; i < n; ++i) {
        staging[2 * i] = static_cast<float>(plane[i].real());
        staging[2 * i + 1] = static_cast<float>(plane[i].imag());
    }
    for (int k = 1; k < nz; ++k) {
        std::copy(staging.begin(),
                  staging.begin() + static_cast<std::ptrdiff_t>(n * 2),
                  staging.begin() + static_cast<std::ptrdiff_t>(n * 2) * k);
    }
}

// TRIANGLE_STRIP splice: repeat the last vertex + the next strip's head so
// disjoint strips share one buffer (the degenerate triangles are invisible).
// No-op on an empty buffer.
inline void strip_bridge(std::vector<float>& v, float x, float y, float z) {
    if (v.empty()) {
        return;
    }
    const std::size_t n = v.size();
    v.push_back(v[n - 3]);
    v.push_back(v[n - 2]);
    v.push_back(v[n - 1]);
    v.push_back(x);
    v.push_back(y);
    v.push_back(z);
}

// Axis-aligned z = 0 wall slab [x0,x1]x[y0,y1] as a bridged 4-vertex strip.
inline void strip_wall_quad(std::vector<float>& v, double x0, double x1,
                            double y0, double y1) {
    const float xa = static_cast<float>(x0);
    const float xb = static_cast<float>(x1);
    const float ya = static_cast<float>(y0);
    const float yb = static_cast<float>(y1);
    strip_bridge(v, xa, ya, 0.0f);
    const float quad[12] = {xa, ya, 0.0f, xb, ya, 0.0f,
                            xa, yb, 0.0f, xb, yb, 0.0f};
    v.insert(v.end(), quad, quad + 12);
}

// Dirty-flag block for the standalone 2D directors (doubleslit / landau --
// deliberately NOT rebased onto Lattice2DDirectorBase, two-track design).
struct DisplayFlags {
    bool display_changed = true;
    bool vol_dirty = true;
    bool staging_dirty = true;
    bool title_dirty = true;
    bool take_volume_written() { return std::exchange(display_changed, false); }
    bool take_volume_dirty() { return std::exchange(vol_dirty, false); }
    bool take_title_dirty() { return std::exchange(title_dirty, false); }
    void mark_display() {
        display_changed = true;
        vol_dirty = true;
    }
    void mark_all_dirty() {
        display_changed = true;
        vol_dirty = true;
        staging_dirty = true;
        title_dirty = true;
    }
};

// Overlay primitive: packed (x, y, z) world-space triples; LINE_STRIP,
// or with `fill` a TRIANGLE_STRIP sheet. `rgba` (premultiplied) REPLACES the
// constant color. Both pointers stay valid until the next run_frame() or the
// next mutating call (setters/handle_key may rebuild the curves).
struct OverlayCurve {
    const float* xyz = nullptr;
    int count = 0;
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float a = 1.0f;
    bool fill = false;
    const float* rgba = nullptr;  // per-vertex premultiplied color
};

// A potential slab [lo, hi) on x (display hint; physics never reads it).
struct Slab {
    double lo;
    double hi;
};

// A marker BALL (world space): e.g. proton / CPK atom / spin Bloch sphere.
// Cloud: raymarched sphere (opacity >= ses::kMarkerOpaque ends the ray, below
// it the cloud shows through) under a glass shell; Surface: the shell alone.
// The shell's alpha scales with opacity; opacity <= 0: nothing is drawn.
struct SceneMarker {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float radius = 0.35f;
    float r = 1.0f;
    float g = 1.0f;
    float b = 1.0f;
    float opacity = 1.0f;
};

// Arc probe of the scenes with projected measurements and decay (hydrogen,
// trap): measurements cancelled and decay trials skipped by a failed state
// projection; the decay clock -- accrued sim time a trial consumed, not yet
// consumed (held: the part of it a skipped trial left), and dropped (no
// trial will consume it); the scene RNG's next raw draw (unchanged =
// nothing drew); post-collapse flushes that ran.
struct ProjectionAudit {
    long long measures_cancelled = 0;
    long long trials_skipped = 0;
    double tried_time = 0.0;
    double pending_time = 0.0;
    double held_time = 0.0;
    double dropped_time = 0.0;
    std::uint64_t rng_next = 0;
    long long flushes = 0;
};

class ScenarioDirector {
public:
    virtual ~ScenarioDirector() = default;

    // Capability queries: non-null only for the scene that implements them.
    virtual HydrogenApi* hydrogen() { return nullptr; }
    virtual TunnelApi* tunnel() { return nullptr; }
    virtual Ladder1dApi* ladder1d() { return nullptr; }
    virtual DoubleWellApi* doublewell() { return nullptr; }
    virtual ReflectApi* reflect() { return nullptr; }
    virtual MorseApi* morse() { return nullptr; }
    virtual MoleculeApi* molecule() { return nullptr; }
    virtual RotorApi* rotor() { return nullptr; }
    virtual SlitApi* slit() { return nullptr; }
    virtual LandauApi* landau() { return nullptr; }
    virtual BlochApi* bloch() { return nullptr; }
    virtual CorralApi* corral() { return nullptr; }
    virtual QdotApi* qdot() { return nullptr; }
    virtual BilliardApi* billiard() { return nullptr; }
    virtual AndersonApi* anderson() { return nullptr; }
    virtual CarpetApi* carpet() { return nullptr; }
    virtual QpcApi* qpc() { return nullptr; }
    virtual BouncerApi* bouncer() { return nullptr; }
    virtual SpinApi* spin() { return nullptr; }
    virtual SpinsApi* spins() { return nullptr; }
    virtual RutherfordApi* rutherford() { return nullptr; }

    virtual int overlay_curve_count() const { return 0; }
    virtual OverlayCurve overlay_curve(int /*i*/) const { return {}; }

    // Photons from quantum jumps (0 if none); generic so arcs can probe every
    // jump-capable scene.
    virtual long long photon_count() const { return 0; }
    // Zeros outside BaseDirector (its override serves every scene derived
    // from it).
    virtual ProjectionAudit projection_audit() const { return {}; }

    // Scene-prop hints, display only (physics never reads them): nucleus marker
    // BALLS (default single origin sphere; molecules supply a CPK list; barrier
    // scenes return 0) and a potential slab on x (nullopt = none).
    virtual int marker_count() const { return 1; }
    virtual SceneMarker marker(int /*i*/) const {
        return {.radius = 0.35f, .r = 1.0f, .g = 0.45f, .b = 0.20f};
    }
    virtual std::optional<Slab> barrier_slab() const { return std::nullopt; }

    // Scene-chosen boot camera (shell owns it afterwards); generic 3/4 view,
    // tunneling wants the slab edge-on.
    virtual double default_camera_azimuth() const { return 0.6; }
    virtual double default_camera_elevation() const { return 0.4; }

    // ---- lifecycle ----
    virtual const ses::Grid3D& grid() const = 0;
    virtual void init_compute(ses_vk::DeviceContext& ctx, bool device_ok) = 0;
    virtual void release_gpu() = 0;
    virtual bool compute_attempted() const = 0;
    virtual bool gpu_ok() const = 0;
    // Does the device step psi? The 2D scenes draw on the CPU (gpu_ok() false).
    virtual bool steps_on_gpu() const { return gpu_ok(); }

    // ---- per-frame / per-tick ----
    virtual void run_frame() = 0;
    virtual void tick() = 0;
    // 16 ms wall ticks since the previous run_frame, paused or not (a stall
    // counts as one, as for tick()); the shell calls it right before run_frame.
    virtual void set_display_ticks(int /*ticks*/) {}

    // ---- controls every scenario supports ----
    // Real time = x1: routing back must also clear the time scale, or a raised
    // slider survives as a sticky speedup.
    void set_real_time() {
        do_set_real_time();
        set_time_scale(1);
    }
    virtual void reset_simulation() = 0;
    virtual void measure_now() = 0;
    virtual void toggle_view_mode() = 0;
    // Scenario-specific keys (upper-case letters / digits); true = handled.
    virtual bool handle_key(char key) = 0;

    // ---- state the shell gates on ----
    virtual bool solving() const = 0;      // startup solve owns the GPU state
    virtual bool scene_ready() const = 0;  // demo fully armed (selftest gate)

    // Camera start distance (Bohr): 150 frames +-62 at kStageFovy (n <= 6 body).
    virtual double default_camera_distance() const { return 150.0; }

    // Visualized time scale: multiply the steps SUPPLIED per tick, not dt --
    // more steps per frame, never larger ones, so accuracy is preserved (GPU
    // saturation just lowers fps).
    virtual void set_time_scale(int scale) {
        time_scale_ = clamp_time_scale(scale);
    }
    virtual int time_scale() const { return time_scale_; }

    // Total simulated time and integrator step (au); the perf readout derives
    // au/s from these.
    virtual double sim_time() const { return 0.0; }
    virtual double sim_dt() const { return 0.0; }
    // Integrator steps a x1 tick SUPPLIES; the honest baseline is ticks/s x dt x THIS.
    virtual int steps_per_tick_x1() const { return 1; }

    // ---- display accessors (FrameInput assembly + title) ----
    virtual bool cloud() const = 0;
    virtual double peak() const = 0;
    virtual VkImageView psi_volume_view() = 0;
    // Low-res Bohmian-velocity volume (fp32-computed, rgba16f) for streaklines
    // (null -> renderer skips flow; only GPU cloud scenes provide it).
    virtual VkImageView flow_velocity_view() { return VK_NULL_HANDLE; }
    // GPU surface mesh (non-null when extracted on-GPU); renderer draws these
    // and ignores mesh()/colors().
    virtual VkBuffer surface_vbuf() const { return VK_NULL_HANDLE; }
    virtual VkBuffer surface_indirect() const { return VK_NULL_HANDLE; }
    // GPU-surface triangle cap; overflow clamps to a clean prefix (engine warns once).
    static constexpr int kMcMaxTris = 1000000;
    virtual float next_flash_intensity() = 0;
    virtual bool take_volume_written() = 0;
    virtual bool take_volume_dirty() = 0;
    virtual bool take_mesh_dirty() = 0;
    virtual void mark_display_dirty() = 0;
    virtual bool take_title_dirty() = 0;
    virtual const std::vector<float>& psi_staging() const = 0;
    virtual const ses::Mesh& mesh() const = 0;
    virtual const std::vector<ses::Rgb>& colors() const = 0;
    virtual std::string title_text() = 0;

protected:
    virtual void do_set_real_time() = 0;

    int time_scale_ = 1;
};

}  // namespace ses_shell
