find_package(SDL3 CONFIG REQUIRED)
find_package(volk CONFIG REQUIRED)  # imported targets are directory-scoped
find_package(Boost REQUIRED COMPONENTS program_options)

# Vendored ImGui, NOT vcpkg port: its binding links vulkan-1 import lib,
# forbidden with volk (tools/cmake/ses_vkfft.cmake). USE_VOLK rides volk's loader.
set(SES_IMGUI_DIR "${CMAKE_SOURCE_DIR}/external/imgui")
if(NOT EXISTS "${SES_IMGUI_DIR}/imgui.cpp")
    message(FATAL_ERROR "external/imgui submodule missing -- run "
        "'git submodule update --init external/imgui'.")
endif()
add_library(ses_imgui STATIC
    "${SES_IMGUI_DIR}/imgui.cpp"
    "${SES_IMGUI_DIR}/imgui_draw.cpp"
    "${SES_IMGUI_DIR}/imgui_tables.cpp"
    "${SES_IMGUI_DIR}/imgui_widgets.cpp"
    "${SES_IMGUI_DIR}/backends/imgui_impl_sdl3.cpp"
    "${SES_IMGUI_DIR}/backends/imgui_impl_vulkan.cpp")
target_include_directories(ses_imgui SYSTEM PUBLIC
    "${SES_IMGUI_DIR}" "${SES_IMGUI_DIR}/backends")
target_compile_definitions(ses_imgui PUBLIC IMGUI_IMPL_VULKAN_USE_VOLK)
target_link_libraries(ses_imgui PUBLIC volk::volk SDL3::SDL3 PRIVATE ses_arch)
target_compile_features(ses_imgui PRIVATE cxx_std_20)

add_executable(sesolver_app
    src/main.cpp
)
target_sources(sesolver_app
    PRIVATE FILE_SET CXX_MODULES FILES
        src/imgui_ui.ixx)
# WIN32 subsystem (optimized builds) drops the console; Debug keeps it. SDL_main.h = WinMain.
set_target_properties(sesolver_app PROPERTIES
    WIN32_EXECUTABLE "$<CONFIG:Release,RelWithDebInfo,MinSizeRel>"
)
target_link_libraries(sesolver_app
    PRIVATE
        ses_scenario
        ses_viz
        SDL3::SDL3
        ses_imgui
        ses_warnings
        Boost::program_options
)
target_compile_features(sesolver_app PRIVATE cxx_std_20)
# _CRT_SECURE_NO_WARNINGS: MSVC flags std::getenv; SES_VK_VALIDATION read once at boot, race-free.
if(MSVC)
    target_compile_definitions(sesolver_app PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

# A mistyped command line exits non-zero before the GPU is touched, never boots
# another scene. --dump-frame: headless, so no message box blocks ctest.
if(SES_BUILD_TESTS)
    # WILL_FAIL alone also accepts a crash or a machine without Vulkan; the
    # .message run pins the refusal itself.
    function(ses_add_cli_refusal _name _message)
        add_test(NAME Cli.${_name} COMMAND sesolver_app ${ARGN})
        add_test(NAME Cli.${_name}.message COMMAND sesolver_app ${ARGN})
        set_tests_properties(Cli.${_name} PROPERTIES WILL_FAIL TRUE TIMEOUT 120)
        set_tests_properties(Cli.${_name}.message PROPERTIES
            PASS_REGULAR_EXPRESSION "${_message}" TIMEOUT 120)
    endfunction()
    ses_add_cli_refusal(unknown-scene "arguments: unknown scene 'benzen'"
                        --dump-frame --scene=benzen)
    ses_add_cli_refusal(stray-word "arguments: too many positional options"
                        --dump-frame benzene)
    ses_add_cli_refusal(scene-eats-flag "arguments: unknown scene '--dump-frame'"
                        --scene --dump-frame)
endif()

# Opt-in: a full arc sweep is a multi-minute GPU battery, too heavy for the red/green loop.
option(SES_ARC_TESTS "Register the --selftest-* arcs as ctest entries (slow, GPU)" OFF)
if(SES_ARC_TESTS)
    if(NOT SES_BUILD_TESTS)
        message(FATAL_ERROR "SES_ARC_TESTS needs SES_BUILD_TESTS=ON: ctest registers nothing without it.")
    endif()
    # kArcSpecs is the list: every {"selftest-*", ...} row becomes one entry.
    set(_arc_table "${CMAKE_SOURCE_DIR}/scenario/src/selftest_arcs.ixx")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_arc_table}")
    file(STRINGS "${_arc_table}" _arc_rows REGEX "{\"selftest-[a-z0-9-]+\",")
    if(NOT _arc_rows)
        message(FATAL_ERROR "No {\"selftest-*\", ...} row in ${_arc_table}.")
    endif()
    foreach(_row IN LISTS _arc_rows)
        string(REGEX REPLACE "^.*{\"selftest-([a-z0-9-]+)\",.*$" "\\1" _arc "${_row}")
        add_test(NAME Arc.${_arc}
                 COMMAND sesolver_app --selftest-${_arc})
        set_tests_properties(Arc.${_arc} PROPERTIES
            LABELS "gpu;arc"
            RESOURCE_LOCK gpu
            TIMEOUT 600)
    endforeach()
    # Eight relaxes back to back: its own deadlines add up past the default.
    set_tests_properties(Arc.benzene-ring PROPERTIES TIMEOUT 1200)
    # Three z-odd 256^3 relaxations with GPU mirror projection per block.
    set_tests_properties(Arc.benzene-pi PROPERTIES TIMEOUT 1200)
    message(STATUS "Selftest arcs registered as ctest entries (ctest -L arc).")
endif()
