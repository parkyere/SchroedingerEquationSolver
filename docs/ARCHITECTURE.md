# Architecture

## Goal & scope

Solve and visualize the **single-electron** time-dependent Schrödinger equation
(TDSE) in atomic units:

```
i ∂ψ/∂t = H ψ,    H = ½(-i∇ - A)² + V(r, t)
```

The app renders `|ψ(r,t)|²` in real time — as a volume-raymarched **electron
cloud** for the 3D scenes, as a phasor curve + phase-hued shadow band for the
1D scenes, as a height-field relief (corral, dot, billiard, point contact,
carpet) or a thin raymarched slab (double slit, Landau) for the 2D lattice
scenes, and as Bloch spheres for the spin scenes. Twenty-three scenes (see [README](../README.md#scenes)) cover the
hydrogen atom, traps, tunneling, molecules, interference (double slit /
Aharonov–Bohm), solid-state physics (Landau levels, Bloch oscillations, the
quantum corral, a quantum dot, Anderson localization, a point contact),
spin dynamics, and scattering.

**Out of scope (by design):** multiple electrons, Hartree/HF/DFT, the many-body
wavefunction. The exact `N`-electron wavefunction lives in `3N` dimensions, so a
grid costs `M^(3N)` — at `M=50` that is ~250 GB for `N=2` and ~31 PB for `N=3`.
Direct FDM dies at ~2 electrons; "arbitrary electrons" would mean a different,
research-grade mean-field (DFT) project. We stay single-electron on purpose.

## The seams

```
                 +-------------------+
 tests/ -------->|   sesolver_core   |   pure physics: no GUI, no GPU,
 (gtest)         |   fully testable  |   fully unit-tested
                 +-------------------+
                           ^
                 +-------------------+
                 | solver/ ses_solver|   Schrodinger GPGPU library
                 | volk+VMA+Slang    |   (sesolver_vkcheck = windowless
                 +-------------------+    GPU oracle, runs inside ctest)
                    ^             ^
 +---------------------+   +----------------------+
 |    viz/ ses_viz     |   | scenario/ ses_scenario|
 | raw-Vulkan renderer |   | physics orchestration |
 | + swapchain present |   | (directors, arcs)     |
 +---------------------+   +----------------------+
            ^                     ^
 +--------------------------------------+
 |  app/ SDL3 shell + ImGui panel       |   pure presentation
 |  ("Humble Object")                   |
 +--------------------------------------+
```

- **`core` depends on nothing** (no GUI, no GPU, no windowing). Every behavior
  has an analytic or golden oracle and is unit-tested, test-first. Everything
  is C++20 named modules (`ses.*`); the only project headers are
  `solver/src/ses_vma.h` (the VMA configuration) and `tests/test_util.h`,
  `tests/absorber_probe.h` (shared test scaffolding).
- **`solver/`** (`ses_solver`, modules `ses.vk.device/compute/engine/...`) is
  the Schrodinger GPGPU library: framework-free Vulkan 1.3 on top of `core`
  plus vendored infrastructure only (volk, VMA, VkFFT, offline-baked Slang
  kernels). It links no windowing at all — proven by `sesolver_vkcheck`,
  which drives its kernels and engine paths against the CPU double core
  inside ctest, on machines with no SDL installed.
- **`viz/`** (`ses_viz`, `ses.vk.render/present/...`) is the raw-Vulkan scene
  renderer (volume raymarch, HDR post chain, overlays, marker spheres) and
  the swapchain presenter. It rides the solver's device and knows nothing
  about SDL or ImGui (the presenter takes an opaque UI-record callback).
- **`scenario/`** (`ses_scenario`, `ses.scenario.*`) is everything a demo IS:
  the `ScenarioDirector` seam, the atom model, all scene directors, and the
  headless selftest arcs. Physics orchestration only — no UI.
- **The shell is thin and replaceable**: SDL3 gives the window, input, and the
  Vulkan surface; the shell creates the device (the same
  `DeviceContext::create` path vkcheck exercises) and drives `ses.vk.present`
  (viz) for the swapchain + fullscreen present pass, with the Dear ImGui
  panel riding that pass. Only raw Khronos handles and CPU meshes cross the
  seams. The shell holds **no domain logic**; anything worth testing is
  pushed down into `core` as pure data/geometry first.
- Dependency direction points **inward**:
  `app → scenario/viz → solver → core`, `tests → core + scenario`. `core`
  never points outward.

## Scene architecture

The app owns exactly **one `ScenarioDirector`** (picked by `--scene=` or the
panel combo). Scene-specific controls are reached only through capability
accessors (`hydrogen()`, `tunnel()`, `slit()`, `landau()`, ...) that return
`nullptr` unless implemented — no down-casts anywhere. Scene keys funnel
through `handle_key(char)`.

Four director families implement the seam:

| Family | Scenes | Compute |
|---|---|---|
| `BaseDirector` | hydrogen, 3D trap, 3D tunnel, H₂⁺, benzene, Rutherford | GPU engine, 256³, CPU double truth + fp32 GPU mirror under one sync invariant (`cpu_is_truth_`) |
| `Line1DDirector` | eight 1D scenes (HO, tunnel, double well, Pöschl–Teller, Morse, Bloch, Anderson, bouncer) | CPU double, 64k-point grids (Bloch and Anderson 4096, bouncer 2048), overlay-polyline display |
| `Lattice2DDirectorBase` (+ two standalone directors) | corral, qdot, billiard, qpc, carpet (base); double slit, Landau (standalone) | Peierls lattice on one z-plane (CPU, or the 2D/3D GPU engines per scene); the base scenes draw \|ψ\|² as a CPU-built height-field mesh, the two standalone ones replicate the plane into a thin volume slab for the raymarcher |
| `SpinDirector` / `SpinsDirector` | spin, spins | Pauli two-level CPU stage; 2¹⁶ exact state vector vs mean field, both on GPU spin engines (CPU if the GPU fails) |

`Line1DDirector` and the two spin directors derive from `OverlayOnlyDirector`:
curves and markers only, no cloud, volume or mesh.

Contracts every family obeys:

- **Pacing:** `tick()` supplies at most ONE tick's worth of steps
  (`pending = min(pending + per_tick, per_tick)`) — catch-up ticks drop
  instead of bundling; `run_frame()` consumes all pending once per paint.
  For physical real-time evolution, the Time-scale dial multiplies steps per
  frame (`dt` untouched, clamp 1..16) and is the ONLY real-time pacing
  multiplier. Imaginary-time relaxation (an eigenstate solver procedure, not
  real-time dynamics) is decoupled from display `time_scale` and runs dedicated
  multi-step solver batches per frame.
- **Real time = x1:** `ScenarioDirector::set_real_time()` is a non-virtual
  NVI wrapper — `do_set_real_time()` then `set_time_scale(1)` — so the user's
  Real time command always clears the dial. An internal return (a relax that
  completes, a jump) keeps it.
- **Scene props are renderer-only hints** (marker spheres, overlay curves,
  boot camera); physics never reads them.
- **A lost GPU stops the scene** (driver loss or a 10 s fence timeout): the
  shell halts the clock and says why; nothing steps on the CPU for a picture
  that can no longer be drawn. A refused upload or allocation on a live device
  still moves the scene to its CPU path.

## Time dependence & gauge fields

Time-dependent and magnetic terms enter without disturbing the tested static
Strang tables:

- **Laser (dipole drive):** `ses.drive` wraps time-dependent half-kicks
  `exp(-i E₀ cos(ωt)(ε̂·r) dt/2)` AROUND the untouched split-operator
  tables — global O(dt²) survives. Carrier and amplitude come from the
  solver's own spectrum (grid resonance, target Rabi Ω over the computed
  dipole element), never textbook constants.
- **Uniform B (3D):** minimal coupling split exactly — the diamagnetic
  `(B²/8)ρ⊥²` term folds into the potential table; the paramagnetic
  `exp(-i(B/2)L_axis dt)` factor is an exact three-shear (Paeth) rotation,
  each shear applied per-line via the Fourier shift theorem (`ses.rotation`,
  norm-conserving, no interpolation). Laser and B are mutually exclusive
  (the driven step applies the diamagnetic fold but not the rotation).
- **Localized / lattice flux (2D):** FFT split-operator cannot Trotterize
  `(p−A)²/2` for a localized flux, so the 2D scenes use
  `ses.lattice2d::PeierlsLattice2D` — a finite-difference bond propagator
  whose kinetic term is 4 disjoint bond groups of exact 2×2 rotations in a
  Strang palindrome (unitary to round-off). Flux enters EXACTLY as Peierls
  link phases: a string-gauge solenoid is purely topological (B = 0 on every
  reachable plaquette — the Aharonov–Bohm setup), a uniform field uses the
  Landau gauge `A_x = +By` anchored at y = 0. The imaginary-time twin keeps
  the link phases, so grounds IN a field (Fock–Darwin) are reachable.
- **Bloch tilt (1D):** `ses.bloch` uses a comoving gauge `A(t) = -Ft`,
  rebuilding the kinetic table each step at the midpoint drift (exact for
  linear A); bands come from the sin² lattice's central equation solved by
  Sturm bisection in ratio form.

## The atom machinery

- **Radial reduction:** a central potential reduces exactly to 1D per angular
  momentum. `ses.radial` solves the symmetric tridiagonal FD Hamiltonian per
  `l` (Sturm bisection + shifted inverse iteration); `ses.spectrum1d` reuses
  the same engine as the bound-state oracle for the solvable 1D wells.
- **`AtomModel`** parameterizes the tracked-manifold machinery over ANY
  central potential (hydrogen: the full m-resolved n≤6 shell = 91 states;
  the 3D trap: the N≤3 Fock ladder). States are synthesized on the GPU
  on demand as `(u/r)·Y_lm`; the synthesis captures per-state grid norms
  that normalize every projection and MCWF term.
- **Orbital-free projection:** no resident orbital atlas. One grid pass
  deposits `g_lm` components binned by radius (the Slang deposit kernel
  mirrors `ses.harmonics::fill_orbital`'s linear interpolation in fp32 and is
  checked within tolerance against `ses::project_radial_angular`); each
  amplitude `<n|ψ>` is then a 1D radial dot.
  The startup "atlas" is a transient montage — one orbital resident at a
  time, shown, audited, freed.
- **Factorized E1 channel table:** decay rates are
  `(energy gap)³ × (constexpr tesseral angular factor) × (1D radial dipole
  integral)²` — built instantly on the CPU; selection rules are hard zeros
  of the angular factor. Δm physics *emerges* from the same table.
- **Decay is QED, not TDSE:** competing-channel Poisson quantum jumps over
  accumulated dt; a jump collapses onto a synthesized eigenstate followed by
  a fixed post-collapse imaginary-time flush (cusp-junk removal, contract
  in `tests/eigenstate_flush_test.cpp`). Between jumps, optional MCWF
  no-jump damping. One shared display-acceleration factor keeps relative
  lifetimes physical. The emission core lives in `BaseDirector`; the
  spectrometer strip is hydrogen-only.
- **The 3D trap loses quanta, not orbitals:** every gap is ω, so a photon
  (n̂, λ) applies the one collective operator ê*·a to the grid state itself
  (`ses.oscillator3d`), and no photon applies e^{−θN}, exact as three Gaussians
  around one FFT pair. Any state decays right, on the tracked ladder or not: a
  coherent packet keeps swinging with amplitude e^{−Γt/2}.

## Reuse boundary (purist reinvention)

The from-scratch mandate covers the **physics/numerics core** (the learning
target); infrastructure reaches for established libraries. The C++ standard
library is always fair game: `std::complex` (built with limited-range complex
arithmetic where supported), `std::vector`, `<cmath>`, `<random>` etc.

Hand-written (the learning lives here):
- vector/matrix/camera math (no GLM)
- FFT — 1D radix-2 → N-D on the CPU (the tested truth), plus hand-rolled
  compute-shader line-FFT kernels kept as a verified GPU alternative
- grid, complex field, finite-difference / spectral operators
- time propagation: split-operator Fourier (real + imaginary time), the
  Peierls bond propagator, the three-shear rotation, ladder operators,
  radial/tridiagonal eigen solvers
- potentials (harmonic, regularized bare Coulomb, lattices, molecules)
- visualization geometry/color math (marching cubes, transfer functions)
- all Vulkan rendering/compute logic: the raymarched volume renderer, the
  HDR post chain, the swapchain/present layer, every pipeline and barrier

Reused (plumbing, not the learning target):
- **SDL3** — window, input, Vulkan surface
- **Dear ImGui** (vendored submodule, `IMGUI_IMPL_VULKAN_USE_VOLK`)
- **GoogleTest**; **Boost.Program_options** (CLI parsing)
- **Vendored Vulkan infrastructure** — volk, VMA, VkFFT (production GPU FFT),
  glslang (VkFFT's runtime compiler); Slang (`slangc`) as the offline shader
  compiler

Explicitly *not* reused: GLM, Qt, FFTW, Eigen/BLAS/LAPACK, OpenMP.

## Numerical decisions

- **Atomic units** (ℏ = mₑ = e = 1) everywhere; eV/fs only at the display
  boundary.
- **CPU double is the truth; the GPU mirrors it.** Every shader transcribes
  unit-tested CPU math (the `ses.volume` "shader truth" pattern: raymarch
  math is pinned by CPU tests, the fragment shader transcribes it line by
  line; the phase colormap is baked to a LUT from the tested formula).
- **Determinism:** CPU parallelism is the project-owned `ses.parallel` pool —
  chunk boundaries depend only on `n` and reduction partials combine in fixed
  order, so results are bitwise identical for any worker count. Disjoint
  writes also equal the serial loop; a `parallel_sum` is its chunk-order sum. (OpenMP is gone: MSVC miscompiles `#pragma omp` inside exported
  module functions.)
- **MSVC modules footguns (load-bearing):** function-local statics must live
  in NON-inline module functions (the pool accessor, `ses.parallel` `pool()`):
  an inline one is duplicated per importing TU.
- **Grid contract:** uniform periodic grids (`xmax` aliases `xmin`), 3D flat
  layout x-fastest — FFT-contiguous lines and tight GPU 3D-texture uploads.
- **Never** `-ffast-math` / `/fp:fast`; FMA contraction stays off so the
  exact-value FP test oracles hold bitwise.
- **Nyquist band-limited bare Coulomb** rather than softening it: every
  cell takes `-Z·(2/π)·Si(πr/h)/r` per nucleus (`-2Z/h` at the nucleus), the
  bare `-Z/r` with everything above the grid's own band `K = π/h` removed —
  no free parameter, and the same formula on the GPU (`two_center.slang`).
  Its Gibbs tail `(2Zh/π²)·cos(πr/h)/r²` is exactly what a spacing-h lattice
  aliases, so the lattice sum is translation invariant: moving nuclei (the
  H2+ rotor) see a grid egg-box of 0.27 mHa at h = 0.31 (cube average 3.8,
  point sampling 15.8) and the relaxed `E(1s)` lands +1.8 mHa above -0.5 Ha
  at h = 0.31 (box-converged; cube average ~+10) and -1.2 mHa below it at
  h = 0.16 (non-variational). A SAMPLED cusp (atlas/radial synthesis) is not
  translation invariant under any diagonal V — its own aliasing egg-boxes
  ~12-16 mHa until the state is propagated. Radial solves feed bare
  `-Z/r` and reproduce the textbook spectrum. Softening instead would push
  `E(1s)` from -13.6 eV up to ~-9 eV. **No soft-Coulomb in any scene**
  (a standing project rule; vkcheck fixtures and the bench still use it).
- **VRAM policy:** every resident state is fp32.

## Validation strategy

Validation is the spine, not a phase. Each numerical layer ships with an
analytic oracle as its red test:
- FFT: linearity, `IFFT(FFT(x)) = x`, Parseval, known transforms.
- Free propagation: 1D Gaussian dispersion `σ(t) = σ₀·√(1 + (t/(2σ₀²))²)`,
  center at `k₀`, norm 1.
- Bound dynamics: coherent-state oscillation; imaginary-time stationary
  states match `E` and shape; the solvable wells (Morse, PT) match closed
  forms; the lattice propagator matches gauge-invariance and plaquette-flux
  contracts.
- Every discretization carries a **convergence-order** test (error ~ `h^p`).
- **GPU kernels:** `sesolver_vkcheck` (windowless, ctest label `gpu`)
  compares the `ses_solver` kernels and engine paths against the CPU double
  core with fp32 tolerances. Run with `SES_VK_VALIDATION=1` and the layer on
  the loader path (README, Build) it also fails on any validation-layer
  error or a missing layer; the ctest entry sets neither. A solver kernel
  lands together with its vkcheck comparison — the GPU analogue of red/green.
  Not covered yet: the `ses_viz` render kernels (accum, bloom, compose,
  occupancy, shadow, particles).
- **Scene behavior:** every scene regresses headlessly through the app's
  `--selftest-*` arcs (`--help` lists them). Arcs are condition-polled and
  scheduler-chained (manifold-ready probes, sim-time targets) rather than
  wall-clock-deadlined, so slower GPUs stretch runs instead of false-failing.
  `--dump-frame*` arcs exercise the render path end to end and write the
  frame for inspection (any image passes).

## Build topology

`CMakeLists.txt` (root) → `core/` (always) → [if `SES_BUILD_GPU`:
slangc/VkFFT CMake helpers → `solver/` → `viz/`] → `scenario/`
(`ses_scenario_core`, Vulkan-free, always; the director library
`ses_scenario` only with the GPU layers) → `tests/` (if `SES_BUILD_TESTS`;
core + scenario-core tests always, director-contract tests with the GPU
layers) → `bench/` (if `SES_BUILD_BENCH`) → `app/` (if `SES_BUILD_APP`
**and** SDL3 found). `-DSES_BUILD_GPU=OFF` is the core-only TDD loop: no
vcpkg, no Vulkan, no GUI toolchain. Shaders are
authored in Slang and offline-baked to SPIR-V headers by `slangc` at build
time.
