# Slang AOT bake (solver/ + viz/): slangc = prebuilt FetchContent tool, no
# runtime/vcpkg dep. Column-major matches host std140 mat4 upload contract.
include(FetchContent)
set(SES_SLANG_VERSION "2026.13.1")  # both URL hashes below follow it
if(WIN32)
    set(_ses_slang_asset "slang-${SES_SLANG_VERSION}-windows-x86_64.zip")
    set(_ses_slang_sha256 fa1c9bcab2cdcd3626f7a1e250dd35d606c1b84745b64627f1dd63fca3746a70)
else()
    set(_ses_slang_asset "slang-${SES_SLANG_VERSION}-linux-x86_64.zip")
    set(_ses_slang_sha256 be60aa1883faf47965b6b22b272dc82086f85f6c65a55ede553fc937021b97a0)
endif()
FetchContent_Declare(ses_slang
    URL "https://github.com/shader-slang/slang/releases/download/v${SES_SLANG_VERSION}/${_ses_slang_asset}"
    URL_HASH "SHA256=${_ses_slang_sha256}")
FetchContent_MakeAvailable(ses_slang)
find_program(SES_SLANGC slangc
    HINTS "${ses_slang_SOURCE_DIR}/bin"
    NO_DEFAULT_PATH REQUIRED)
message(STATUS "Slang AOT compiler: ${SES_SLANGC}")
# Rebake only when SES_SLANG_VERSION changes: the shaders depend on this stamp,
# not on slangc's mtime.
set(SES_SLANG_STAMP "${CMAKE_BINARY_DIR}/ses_slang_version.stamp")
file(CONFIGURE OUTPUT "${SES_SLANG_STAMP}" CONTENT "${SES_SLANG_VERSION}\n")

# Shared import-only modules (-I); as bake DEPENDS so an edit rebakes consumers.
set(SES_SLANG_MODULE_DIR "${CMAKE_SOURCE_DIR}/solver/shaders")
file(GLOB SES_SLANG_MODULES CONFIGURE_DEPENDS "${SES_SLANG_MODULE_DIR}/*.slang")
list(FILTER SES_SLANG_MODULES EXCLUDE REGEX "\\.(comp|vert|frag)\\.slang$")

# Stage extension in the srcfile name is a human hint; slangc uses -stage.
# Extra args after _x (e.g. -DFFT_N=256) go to slangc verbatim: one source can
# bake N variants.
function(ses_bake_shader hdrs_var srcdir spvdir _srcfile _stage _x)
    set(_slang "${srcdir}/${_srcfile}.slang")
    set(_spv "${spvdir}/${_x}.spv")
    set(_hdr "${spvdir}/${_x}_spv.h")
    add_custom_command(
        OUTPUT "${_hdr}"
        BYPRODUCTS "${_spv}"
        COMMAND "${SES_SLANGC}" "${_slang}"
                -I "${SES_SLANG_MODULE_DIR}"
                -target spirv -entry main -stage ${_stage}
                -matrix-layout-column-major ${ARGN} -o "${_spv}"
        COMMAND "${CMAKE_COMMAND}" "-DIN=${_spv}" "-DOUT=${_hdr}"
                "-DNAME=k_${_x}_spv"
                -P "${CMAKE_SOURCE_DIR}/tools/cmake/bin2h.cmake"
        DEPENDS "${_slang}" ${SES_SLANG_MODULES} "${SES_SLANG_STAMP}"
                "${CMAKE_SOURCE_DIR}/tools/cmake/bin2h.cmake"
        COMMENT "slangc: ${_srcfile}.slang -> ${_x}_spv.h"
        VERBATIM)
    set(_hdrs "${${hdrs_var}}")
    list(APPEND _hdrs "${_hdr}")
    set(${hdrs_var} "${_hdrs}" PARENT_SCOPE)
endfunction()
