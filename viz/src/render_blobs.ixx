module;
#include <mesh_vert_spv.h>
#include <mesh_frag_spv.h>
#include <marker_vert_spv.h>
#include <marker_frag_spv.h>
#include <volume_vert_spv.h>
#include <volume_frag_spv.h>
#include <slice_vert_spv.h>
#include <slice_frag_spv.h>
#include <accum_spv.h>
#include <bloom_down_spv.h>
#include <bloom_up_spv.h>
#include <compose_spv.h>
#include <particles_spv.h>
#include <occupancy_spv.h>
#include <occ_dilate_spv.h>
#include <shadow_spv.h>
#include <flow_vert_spv.h>
#include <flow_frag_spv.h>
#include <overlay_vert_spv.h>
#include <overlay_frag_spv.h>
#include <span>
export module ses.vk.render_blobs;
export import ses.vk.render;


// Baked offline from viz/shaders/.


export namespace ses_vk {

RenderKernels render_blobs() {
    return {
        .mesh_vert = k_mesh_vert_spv,
        .mesh_frag = k_mesh_frag_spv,
        .marker_vert = k_marker_vert_spv,
        .marker_frag = k_marker_frag_spv,
        .volume_vert = k_volume_vert_spv,
        .volume_frag = k_volume_frag_spv,
        .slice_vert = k_slice_vert_spv,
        .slice_frag = k_slice_frag_spv,
        .accum = k_accum_spv,
        .bloom_down = k_bloom_down_spv,
        .bloom_up = k_bloom_up_spv,
        .compose = k_compose_spv,
        .particles = k_particles_spv,
        .occupancy = k_occupancy_spv,
        .occ_dilate = k_occ_dilate_spv,
        .shadow = k_shadow_spv,
        .flow_vert = k_flow_vert_spv,
        .flow_frag = k_flow_frag_spv,
        .overlay_vert = k_overlay_vert_spv,
        .overlay_frag = k_overlay_frag_spv,
    };
}

}  // namespace ses_vk
