# Unit tests: core + scenario contracts. GoogleTest: prefer vcpkg package, else
# FetchContent fallback for non-vcpkg kit presets (both expose GTest::gtest_main).
# Test-first; see docs/TDD_RULES.md.
find_package(GTest CONFIG QUIET)
if(NOT TARGET GTest::gtest_main)
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        b514bdc898e2951020cbdca1304b75f5950d1f59  # v1.15.2
    )
    # Windows: let CMP0091 (CMAKE_MSVC_RUNTIME_LIBRARY, static in the
    # presets) pick gtest's CRT instead of gtest's own /MT surgery.
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

# Core tests: pure ses.* modules -- the core-only TDD loop (SES_BUILD_GPU=OFF)
# builds exactly these plus SES_SCENARIO_CORE_TESTS.
set(SES_CORE_TESTS
    bloch_test.cpp
    camera_test.cpp
    colormap_test.cpp
    corral2d_test.cpp
    cross_section_test.cpp
    decay_test.cpp
    deflation_test.cpp
    degenerate_guards_test.cpp
    dipole_angular_test.cpp
    drive_test.cpp
    dynamics3_test.cpp
    eigenstate_flush_test.cpp
    emission_test.cpp
    fft3_test.cpp
    fft_test.cpp
    field3_test.cpp
    field_test.cpp
    flow_test.cpp
    grid3_test.cpp
    grid_test.cpp
    harmonic_dynamics_test.cpp
    harmonics_test.cpp
    heightfield_test.cpp
    ho2d_test.cpp
    ho_spectrum_test.cpp
    hydrogen3_test.cpp
    imaginary_tables_test.cpp
    imaginary_time_test.cpp
    krylov_test.cpp
    ladder_test.cpp
    oscillator3d_test.cpp
    lattice2d_test.cpp
    magnetic_test.cpp
    marching_cubes_test.cpp
    mcwf1d_test.cpp
    mcwf_test.cpp
    measurement_test.cpp
    molecule_test.cpp
    multichannel_decay_test.cpp
    observables_test.cpp
    parallel_test.cpp
    phasor_test.cpp
    photon_display_test.cpp
    pick_test.cpp
    potential_test.cpp
    projection_test.cpp
    propagator_tables_test.cpp
    propagator_test.cpp
    radial_test.cpp
    regularized_coulomb_test.cpp
    relaxation_in_simulation_test.cpp
    rotation_test.cpp
    rotor_test.cpp
    sampling_test.cpp
    simulation_state_test.cpp
    simulation_test.cpp
    solvable_wells_test.cpp
    spectral_test.cpp
    sphere_test.cpp
    spheroidal_test.cpp
    spin_test.cpp
    spinexact_test.cpp
    spinlattice_test.cpp
    surface_pick_test.cpp
    trap_ladder_test.cpp
    view_state_test.cpp
    volume_test.cpp
    wavepacket3_test.cpp
    wavepacket_test.cpp
)
# Vulkan-free scenario modules (ses_scenario_core): always built.
set(SES_SCENARIO_CORE_TESTS
    field_control_test.cpp
    kepler_test.cpp
    lcao_test.cpp
    molecular_seed_test.cpp
    panel_model_test.cpp
    scheduler_test.cpp
    state_ladder_test.cpp
)
# Director-contract tests import director modules, which exist only when the
# GPU layers are configured (scenario/ gates ses_scenario on SES_BUILD_GPU).
set(SES_SCENARIO_TESTS
    anderson1d_test.cpp
    base_director_test.cpp
    benzene_director_test.cpp
    billiard2d_test.cpp
    bloch1d_director_test.cpp
    bouncer1d_test.cpp
    carpet1d_test.cpp
    corral2d_director_test.cpp
    doubleslit2d_director_test.cpp
    doublewell1d_director_test.cpp
    harmonic1d_director_test.cpp
    harmonic_director_test.cpp
    born_weights_test.cpp
    hydrogen_absorber_test.cpp
    hydrogen_director_test.cpp
    hydrogen_scene_test.cpp
    landau2d_director_test.cpp
    lattice2d_director_test.cpp
    line1d_director_test.cpp
    molecule_director_test.cpp
    nuclei_test.cpp
    planar_director_gpu_test.cpp
    ptwell1d_director_test.cpp
    qdot2d_director_test.cpp
    qpc2d_test.cpp
    rutherford3d_director_test.cpp
    rutherford_api_test.cpp
    spin_director_test.cpp
    time_scale_realtime_test.cpp
    tunneling_director_test.cpp
    tunneling1d_director_test.cpp
)
# The GPU layers below the directors (ses_viz and the solver under it: same
# gate).
set(SES_VIZ_TESTS
    device_loss_test.cpp
    dispatch_rows_test.cpp
    scene_renderer_test.cpp
)

add_executable(sesolver_tests ${SES_CORE_TESTS} ${SES_SCENARIO_CORE_TESTS})
target_link_libraries(sesolver_tests
    PRIVATE
        sesolver_core
        ses_scenario_core
        GTest::gtest_main
        ses_warnings
)
if(TARGET ses_scenario)
    target_sources(sesolver_tests PRIVATE ${SES_SCENARIO_TESTS})
    target_link_libraries(sesolver_tests PRIVATE ses_scenario)
else()
    message(STATUS "SES_BUILD_GPU=OFF - director-contract tests skipped (no ses_scenario).")
endif()
if(TARGET ses_viz)
    target_sources(sesolver_tests PRIVATE ${SES_VIZ_TESTS})
    target_link_libraries(sesolver_tests PRIVATE ses_viz)
endif()
target_compile_features(sesolver_tests PRIVATE cxx_std_20)
# _CRT_SECURE_NO_WARNINGS: MSVC std::getenv (the pool-width override check).
if(MSVC)
    target_compile_definitions(sesolver_tests PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

include(GoogleTest)
# A suite whose source file opens a Vulkan device takes the lock VkCheck and
# Arc.* take; read from the sources, so no name convention to forget.
get_target_property(_sources sesolver_tests SOURCES)
set(_gpu_suites "")
foreach(_src IN LISTS _sources)
    file(READ ${_src} _text)
    if(_text MATCHES "ses_vk::DeviceContext ctx")
        string(REGEX MATCHALL "\nTEST(_F)?\\([A-Za-z0-9_]+" _heads "${_text}")
        list(TRANSFORM _heads REPLACE "\nTEST(_F)?\\(([A-Za-z0-9_]+)" "\\2.*")
        list(APPEND _gpu_suites ${_heads})
    endif()
endforeach()
if(_gpu_suites)
    list(REMOVE_DUPLICATES _gpu_suites)
    list(JOIN _gpu_suites ":" _gpu_filter)
    gtest_discover_tests(sesolver_tests TEST_FILTER "-${_gpu_filter}")
    gtest_discover_tests(sesolver_tests TEST_FILTER "${_gpu_filter}"
        PROPERTIES LABELS "gpu" RESOURCE_LOCK gpu)
else()
    gtest_discover_tests(sesolver_tests)
endif()

# The pool's determinism contract (bitwise results independent of the worker
# count): rerun the pool-sensitive pinned-value suites at two other widths.
# ParallelWorkers.* (in Parallel*) asserts the width took effect. One entry per
# suite: an empty selection (a renamed suite) fails instead of passing vacuously.
foreach(_w IN ITEMS 1 3)
    foreach(_suite IN ITEMS Parallel* Fft3 PropagatorTables ImaginaryTables Fft Field3D)
        string(REPLACE "*" "" _name ${_suite})
        add_test(NAME sesolver_tests.workers${_w}.${_name}
                 COMMAND sesolver_tests --gtest_filter=${_suite}.*)
        set_tests_properties(sesolver_tests.workers${_w}.${_name} PROPERTIES
            ENVIRONMENT "SES_PARALLEL_WORKERS=${_w}"
            FAIL_REGULAR_EXPRESSION "Running 0 tests"
            LABELS "pool")
    endforeach()
endforeach()
