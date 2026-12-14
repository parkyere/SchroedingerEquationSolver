module;
#include <half_mul_spv.h>
#include <kin_mul_spv.h>
#include <relax_kin_mul_spv.h>
#include <damp_mul_spv.h>
#include <phase_damp_mul_spv.h>
#include <mcwf_axpy_spv.h>
#include <mc_density_spv.h>
#include <mc_classify_spv.h>
#include <mc_scan_spv.h>
#include <mc_emit_spv.h>
#include <conj_scale_spv.h>
#include <norm_peak_spv.h>
#include <norm_finalize_spv.h>
#include <scale_spv.h>
#include <scale_buf_spv.h>
#include <dipole_kick_spv.h>
#include <shear_spv.h>
#include <inner_product_spv.h>
#include <axpy_spv.h>
#include <copy_state_spv.h>
#include <synth_spv.h>
#include <mean_force_spv.h>
#include <nuclear_force_spv.h>
#include <oscillator_mul_spv.h>
#include <oscillator_sum_spv.h>
#include <two_center_potential_spv.h>
#include <two_center_force_spv.h>
#include <dipole_spv.h>
#include <project_deposit_spv.h>
#include <bridge_store_spv.h>
#include <bridge_load_spv.h>
#include <flow_velocity_spv.h>
#include <mirror_project_spv.h>
#include <weighted_norm_spv.h>
#include <fft_line8_spv.h>
#include <fft_line64_spv.h>
#include <fft_line128_spv.h>
#include <fft_line256_spv.h>
#include <fft_line512_spv.h>
#include <cstdio>
export module ses.vk.engine_blobs;
export import ses.vk.engine;


// SPIR-V kernels baked offline from solver/shaders/; the engine has no resource
// system, so callers supply this table. n = transform-axis length (cubic side,
// or shared x-y side of an n x n x 1 grid).


export namespace ses_vk {

// fft left empty for unbaked n -> Kernel::create rejects empty SPIR-V cleanly.
inline EngineKernels engine_blobs(int n) {
    EngineKernels b{
        .half_mul = k_half_mul_spv,
        .kin_mul = k_kin_mul_spv,
        .relax_kin_mul = k_relax_kin_mul_spv,
        .damp = k_damp_mul_spv,
        .pd = k_phase_damp_mul_spv,
        .mcwf = k_mcwf_axpy_spv,
        .mc_density = k_mc_density_spv,
        .mc_classify = k_mc_classify_spv,
        .mc_scan = k_mc_scan_spv,
        .mc_emit = k_mc_emit_spv,
        .conj = k_conj_scale_spv,
        .norm = k_norm_peak_spv,
        .scale = k_scale_spv,
        .norm_finalize = k_norm_finalize_spv,
        .scale_buf = k_scale_buf_spv,
        .kick = k_dipole_kick_spv,
        .shear = k_shear_spv,
        .inner = k_inner_product_spv,
        .axpy = k_axpy_spv,
        .copy = k_copy_state_spv,
        .synth = k_synth_spv,
        .force = k_mean_force_spv,
        .nuclear_force = k_nuclear_force_spv,
        .oscillator_mul = k_oscillator_mul_spv,
        .oscillator_sum = k_oscillator_sum_spv,
        .two_center = k_two_center_potential_spv,
        .two_center_force = k_two_center_force_spv,
        .dipole = k_dipole_spv,
        .project = k_project_deposit_spv,
        .bridge_store = k_bridge_store_spv,
        .bridge_load = k_bridge_load_spv,
        .flow_velocity = k_flow_velocity_spv,
        .mirror_project = k_mirror_project_spv,
        .weighted_norm = k_weighted_norm_spv,
    };
    switch (n) {
        case 8:
            b.fft = k_fft_line8_spv;
            break;
        case 64:
            b.fft = k_fft_line64_spv;
            break;
        case 256:
            b.fft = k_fft_line256_spv;
            break;
        case 128:
            b.fft = k_fft_line128_spv;
            break;
        case 512:
            b.fft = k_fft_line512_spv;
            break;
        default:
            std::fprintf(stderr, "engine_blobs: no fft_line%d kernel baked\n", n);
            break;
    }
    return b;
}

}  // namespace ses_vk
