# ses_viz: raw-Vulkan renderer + swapchain presenter. Rides the solver's
# device (PUBLIC ses_solver); UI-agnostic -- presenter takes an opaque
# UI-record callback, so it links no SDL/ImGui.
set(_ses_viz_spv_dir "${CMAKE_CURRENT_BINARY_DIR}/spv")
file(MAKE_DIRECTORY "${_ses_viz_spv_dir}")
set(_ses_viz_hdrs "")
# CPU/GPU shared constants: -D to slangc here, compile definitions to the host.
set(_ses_viz_max_markers 64)
set(_ses_viz_accum_cap 512)
# Bake DEPENDS of every viz shader: an edit rebakes the importers.
list(APPEND SES_SLANG_MODULES "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mesh_ubo.slang")
foreach(_k IN ITEMS bloom_down bloom_up compose particles occ_dilate)
    ses_bake_shader(_ses_viz_hdrs "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                    "${_ses_viz_spv_dir}" "${_k}.comp" compute "${_k}")
endforeach()
foreach(_k IN ITEMS occupancy shadow)
    ses_bake_shader(_ses_viz_hdrs "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                    "${_ses_viz_spv_dir}" "${_k}.comp" compute "${_k}"
                    "-DSES_MAX_MARKERS=${_ses_viz_max_markers}")
endforeach()
ses_bake_shader(_ses_viz_hdrs "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                "${_ses_viz_spv_dir}" "accum.comp" compute accum
                "-DSES_ACCUM_CAP=${_ses_viz_accum_cap}")
foreach(_k IN ITEMS mesh.vert mesh.frag marker.vert marker.frag
        flow.frag overlay.vert blit.vert blit.frag)
    string(REPLACE "." "_" _x "${_k}")
    if(_k MATCHES "\\.vert$")
        set(_stage vertex)
    else()
        set(_stage fragment)
    endif()
    ses_bake_shader(_ses_viz_hdrs "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                    "${_ses_viz_spv_dir}" "${_k}" "${_stage}" "${_x}")
endforeach()
foreach(_k IN ITEMS volume.vert volume.frag slice.vert slice.frag flow.vert)
    string(REPLACE "." "_" _x "${_k}")
    if(_k MATCHES "\\.vert$")
        set(_stage vertex)
    else()
        set(_stage fragment)
    endif()
    ses_bake_shader(_ses_viz_hdrs "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                    "${_ses_viz_spv_dir}" "${_k}" "${_stage}" "${_x}"
                    "-DSES_MAX_MARKERS=${_ses_viz_max_markers}")
endforeach()
# overlay.frag == flow.frag passthrough: one source, two pipeline blobs.
ses_bake_shader(_ses_viz_hdrs "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
                "${_ses_viz_spv_dir}" "flow.frag" fragment overlay_frag)
add_custom_target(ses_viz_spv DEPENDS ${_ses_viz_hdrs})

# Module interface units compile to real objects -- no placeholder TU needed.
add_library(ses_viz STATIC)
target_sources(ses_viz
    PUBLIC FILE_SET CXX_MODULES FILES
        src/vk_render.ixx
        src/vk_present.ixx
        src/render_blobs.ixx)
target_compile_features(ses_viz PUBLIC cxx_std_20)
add_dependencies(ses_viz ses_viz_spv)
# PUBLIC: shell's swapchain pass textually includes blit_{vert,frag}_spv.h.
target_include_directories(ses_viz PUBLIC "${_ses_viz_spv_dir}")
target_compile_definitions(ses_viz PRIVATE
    SES_MAX_MARKERS=${_ses_viz_max_markers}
    SES_ACCUM_CAP=${_ses_viz_accum_cap})
# PRIVATE: ses_vma.h, the single VMA configuration every ses_vk TU shares.
target_include_directories(ses_viz PRIVATE "${CMAKE_SOURCE_DIR}/solver/src")
target_link_libraries(ses_viz
    PUBLIC
        ses_solver
    PRIVATE
        ses_warnings)
