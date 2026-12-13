module;
#include <volk.h>
#include "ses_vma.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <source_location>
#include <vector>
#ifdef SES_HAVE_VKFFT
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4702)  // unreachable code inside vkFFT.h at /O2
#endif
#include <VkFFT/vkFFT.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#endif
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
export module ses.vk.engine;
export import ses.vk.compute;
import ses.mc.tables;
export import ses.grid;
import ses.spectral;
import ses.potential;
export import ses.vec;
export import ses.drive;
export import ses.decay;
import ses.parallel;


// ses_vk::Engine: split-operator Strang step + imaginary-time relaxation on
// raw Vulkan (ses.vk.compute). SPIR-V blobs and the DeviceContext are
// injected, so one engine serves headless (vkcheck) and the GUI shell.
// Sync contract: compute-to-compute barrier before every psi-aliasing
// dispatch, transfer barriers around uploads/readbacks, a fence wait per
// blocking submit; step_async overlaps ONE batch with rendering and every
// psi-touching entry point drains wait_async() first.
// GMF macro pre-claim (C++20 modules): volk.h supplies the VK_* macros (macros
// don't cross module boundaries) and vk_mem_alloc.h keeps vma* calls compiling;
// volk's VK_NO_PROTOTYPES lets header-only VkFFT link against volk dispatch.


export namespace ses_vk {

// SPIR-V blobs; caller owns the storage (the baked headers, via engine_blobs).
struct EngineKernels {
    const unsigned char* mul = nullptr;    // phase_multiply.comp
    const unsigned char* half_mul = nullptr;  // half_mul.comp
    std::size_t half_mul_size = 0;
    const unsigned char* kin_mul = nullptr;   // kin_mul.comp
    std::size_t kin_mul_size = 0;
    const unsigned char* relax_kin_mul = nullptr;  // relax_kin_mul.comp
    std::size_t relax_kin_mul_size = 0;
    const unsigned char* damp = nullptr;      // damp_mul.comp
    std::size_t damp_size = 0;
    const unsigned char* pd = nullptr;  // phase_damp_mul.comp; fused V+mask,
    std::size_t pd_size = 0;            // optional (else separate passes)
    const unsigned char* mcwf = nullptr;  // mcwf_axpy.comp; multi-state axpy,
    std::size_t mcwf_size = 0;            // optional (else per-state chain)
    const unsigned char* mc_density = nullptr;  // GPU marching cubes: all four
    std::size_t mc_density_size = 0;            // present or the path is off
    const unsigned char* mc_classify = nullptr;
    std::size_t mc_classify_size = 0;
    const unsigned char* mc_scan = nullptr;
    std::size_t mc_scan_size = 0;
    const unsigned char* mc_emit = nullptr;
    std::size_t mc_emit_size = 0;
    std::size_t mul_size = 0;
    const unsigned char* conj = nullptr;   // conj_scale.comp
    std::size_t conj_size = 0;
    const unsigned char* fft = nullptr;    // fft_line<n>.comp
    std::size_t fft_size = 0;
    const unsigned char* norm = nullptr;   // norm_peak.comp
    std::size_t norm_size = 0;
    const unsigned char* scale = nullptr;  // scale.comp
    std::size_t scale_size = 0;
    const unsigned char* norm_finalize = nullptr;  // norm_finalize.comp
    std::size_t norm_finalize_size = 0;             // optional (else 2-submit relax)
    const unsigned char* scale_buf = nullptr;       // scale_buf.comp
    std::size_t scale_buf_size = 0;
    const unsigned char* kick = nullptr;   // dipole_kick.comp
    std::size_t kick_size = 0;
    const unsigned char* shear = nullptr;  // shear.comp
    std::size_t shear_size = 0;
    const unsigned char* inner = nullptr;  // inner_product.comp
    std::size_t inner_size = 0;
    const unsigned char* axpy = nullptr;   // axpy.comp
    std::size_t axpy_size = 0;
    const unsigned char* copy = nullptr;   // copy_state.comp
    std::size_t copy_size = 0;
    const unsigned char* synth = nullptr;  // synth.comp
    std::size_t synth_size = 0;
    const unsigned char* force = nullptr;  // mean_force.comp
    std::size_t force_size = 0;
    const unsigned char* two_center = nullptr;  // two_center_potential.comp
    std::size_t two_center_size = 0;
    const unsigned char* two_center_force = nullptr;  // two_center_force.comp
    std::size_t two_center_force_size = 0;
    const unsigned char* dipole = nullptr;   // dipole.comp
    std::size_t dipole_size = 0;
    const unsigned char* project = nullptr;  // project_deposit.comp
    std::size_t project_size = 0;
    const unsigned char* bridge_store = nullptr;  // bridge_store.comp
    std::size_t bridge_store_size = 0;
    const unsigned char* bridge_load = nullptr;   // bridge_load.comp
    std::size_t bridge_load_size = 0;
    const unsigned char* flow_velocity = nullptr;  // flow_velocity.comp; fp32
    std::size_t flow_velocity_size = 0;            // Bohmian v, optional
    const unsigned char* pack = nullptr;    // pack_half.comp
    std::size_t pack_size = 0;
    const unsigned char* unpack = nullptr;  // unpack_half.comp
    std::size_t unpack_size = 0;
    const unsigned char* mirror_project = nullptr;  // mirror_project.comp
    std::size_t mirror_project_size = 0;
    const unsigned char* weighted_norm = nullptr;   // weighted_norm.comp
    std::size_t weighted_norm_size = 0;
};

struct HalfMulParams {
    std::uint32_t n;
    float coef;  // -dt/2
    float pad0;
    float pad1;
};
// Fused-MCWF state slots; mcwf_axpy.comp mirrors this count in its arrays.
inline constexpr int kMcwfSlots = 8;

// std140 mirror of mcwf_axpy.comp's Params (16-byte array strides).
struct alignas(16) McwfParams {
    std::uint32_t n;
    std::int32_t nx;
    std::int32_t ny;
    std::int32_t n_states;
    float box_min[4];
    float cell_h[4];
    std::int32_t n_radial;
    float h_radial;
    float rmax;
    float pad0;
    std::int32_t lm[kMcwfSlots][4];  // [s] = {l, m, 0, 0}
    float coef[kMcwfSlots][4];       // [s] = {cre, cim, inv_norm, 0}
};
struct KinMulParams {
    std::uint32_t n;
    std::int32_t nx;
    std::int32_t ny;
    float coef;  // -dt/2
};

// Batch step options (Engine::StepFlags): absorb damps psi by the absorbing
// mask after EVERY step; bridge records the psi -> display-volume store into
// the SAME submission (no extra fences). Namespace scope, not nested: a
// nested class's default member initializers cannot be used by the enclosing
// class's own default arguments (`StepFlags flags = {}`; Clang and GCC reject
// it, MSVC accepts).
struct StepFlags {
    bool absorb = false;
    bool bridge = false;
};

class Engine {
public:
    // Free-energy estimate + normalized peak, from the per-step renorm.
    struct RelaxStats {
        double energy = 0.0;
        double peak = 0.0;
    };
    // GPU-reduced norm (sum |psi|^2 dV) and raw peak density.
    struct NormPeak {
        double sum = 0.0;
        double peak = 0.0;
        bool ok = false;  // the reduction completed (normalize_buffer: norm AND scale)
    };
    using StepFlags = ses_vk::StepFlags;
    // Synthesized-state report: handle < 0 = failure; peak = normalized peak
    // |psi|^2; norm2 = PRE-normalization grid norm (projection normalizer).
    struct SynthResult {
        int handle = -1;
        double peak = 0.0;
        double norm2 = 0.0;
    };

    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    ~Engine() { destroy(); }

    // Grids: cubic n^3 or planar n x n x 1 -- ONE baked fft_line<n> serves
    // every transformed axis (x/y share n, z is n or 1; a length-1 axis is
    // skipped, its DFT the identity). Phases are computed in-shader from the
    // R32 potential + three 1D k^2 tables, so no complex phase tables.
    [[nodiscard]] bool initialize(DeviceContext& ctx, const ses::Grid3D& grid,
                    const EngineKernels& blobs,
                    const std::vector<double>& potential, double dt,
                    const std::vector<std::complex<double>>& psi0,
                    double mass = 1.0) {
        const int side = grid.x.n;
        if (side <= 0 || (side & (side - 1)) != 0 || grid.y.n != side ||
            (grid.z.n != side && grid.z.n != 1) ||
            !(std::isfinite(mass) && mass > 0.0)) {
            std::fprintf(stderr,
                         "ses_vk::Engine: requires power-of-two cubic or "
                         "n x n x 1 planar grid and positive finite mass\n");
            return false;
        }
        inv_mass_ = 1.0 / mass;  // real-time kinetic k^2/(2m): scale the k^2 table
        ctx_ = &ctx;
        grid_ = grid;
        n_ = side;
        cells_ = static_cast<std::size_t>(grid.size());
        cell_volume_ = grid.cell_volume();
        mul_groups_ = group_count(cells_);
        field_bytes_ = 2 * cells_ * sizeof(float);

        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(ctx.phys_dev, &props);
        // 256^3 needs 65536 groups; Vulkan guarantees 65535.
        if (mul_groups_ > props.limits.maxComputeWorkGroupCount[0]) {
            std::fprintf(stderr,
                         "ses_vk::Engine: %u workgroups exceed this device's "
                         "limit of %u: results are undefined\n",
                         mul_groups_, props.limits.maxComputeWorkGroupCount[0]);
        }
        // Dynamic-UBO slot stride (kick AND two-center schedules share it):
        // device min offset alignment, grown to hold the larger record. A
        // KickParams-only stride overlapped TwoCenterParams slots wherever the
        // alignment is <= 64 (AMD/Intel/lavapipe).
        ubo_slot_stride_ = static_cast<std::uint32_t>(
            props.limits.minUniformBufferOffsetAlignment);
        if (ubo_slot_stride_ == 0) {
            ubo_slot_stride_ = 256;
        }
        constexpr std::size_t kSlotBytes =
            std::max(sizeof(KickParams), sizeof(TwoCenterParams));
        while (ubo_slot_stride_ < kSlotBytes) {
            ubo_slot_stride_ *= 2;
        }

        if (!mul_.create(ctx, blobs.mul, blobs.mul_size,
                         {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                          {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                          {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !half_mul_.create(ctx, blobs.half_mul, blobs.half_mul_size,
                              {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                               {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                               {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !kin_mul_.create(ctx, blobs.kin_mul, blobs.kin_mul_size,
                             {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                              {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                              {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                              {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                              {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !damp_.create(ctx, blobs.damp, blobs.damp_size,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !conj_.create(ctx, blobs.conj, blobs.conj_size,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !fft_.create(ctx, blobs.fft, blobs.fft_size,
                         {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                          {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !norm_.create(ctx, blobs.norm, blobs.norm_size,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                           {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !scale_.create(ctx, blobs.scale, blobs.scale_size,
                           {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !kick_.create(ctx, blobs.kick, blobs.kick_size,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC}}) ||
            !shear_.create(ctx, blobs.shear, blobs.shear_size,
                           {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !inner_.create(ctx, blobs.inner, blobs.inner_size,
                           {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !axpy_.create(ctx, blobs.axpy, blobs.axpy_size,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                           {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !copy_.create(ctx, blobs.copy, blobs.copy_size,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                           {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !synth_.create(ctx, blobs.synth, blobs.synth_size,
                           {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !force_.create(ctx, blobs.force, blobs.force_size,
                           {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !two_center_k_.create(ctx, blobs.two_center, blobs.two_center_size,
                                  {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                   {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC}}) ||
            !tc_force_k_.create(ctx, blobs.two_center_force,
                                blobs.two_center_force_size,
                                {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                 {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                                 {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !dipole_.create(ctx, blobs.dipole, blobs.dipole_size,
                            {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                             {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                             {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                             {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !project_.create(ctx, blobs.project, blobs.project_size,
                             {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                              {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                              {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                              {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                              {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !bridge_store_.create(ctx, blobs.bridge_store,
                                  blobs.bridge_store_size,
                                  {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                   {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                   {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !bridge_load_.create(ctx, blobs.bridge_load, blobs.bridge_load_size,
                                 {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                  {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                  {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}}) ||
            !pack_.create(ctx, blobs.pack, blobs.pack_size,
                          {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                           {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                           {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
            !unpack_.create(ctx, blobs.unpack, blobs.unpack_size,
                            {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                             {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                             {6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}})) {
            return false;
        }

        const VkDeviceSize staging_floor =
            std::max(field_bytes_, kMaxPartialsBytes);
        if (!ctx.create_device_buffer(field_bytes_, &psi_) ||
            !ctx.create_device_buffer(cells_ * sizeof(float), &v_buf_) ||
            !ctx.create_device_buffer(static_cast<VkDeviceSize>(n_) *
                                          sizeof(float),
                                      &kx2_buf_) ||
            !ctx.create_device_buffer(static_cast<VkDeviceSize>(n_) *
                                          sizeof(float),
                                      &ky2_buf_) ||
            !ctx.create_device_buffer(static_cast<VkDeviceSize>(n_) *
                                          sizeof(float),
                                      &kz2_buf_) ||
            !ctx.create_device_buffer(2 * kGroups * sizeof(float), &partials_) ||
            !ctx.create_device_buffer(4 * sizeof(float), &renorm_) ||  // inv
            !ctx.create_host_buffer(staging_floor,
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    &staging_)) {
            return false;
        }
        staging_bytes_ = staging_floor;

        // Optional fused V+mask: absent blob => step() uses separate half-kick + damp.
        if (blobs.pd != nullptr) {
            if (!phase_damp_.create(ctx, blobs.pd, blobs.pd_size,
                                    {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                     {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                     {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                     {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}})) {
                return false;
            }
            pd_kernel_ok_ = true;
        }
        // Optional fused multi-state axpy (the MCWF damping fast path).
        if (blobs.mcwf != nullptr) {
            if (!mcwf_.create(ctx, blobs.mcwf, blobs.mcwf_size,
                              {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                               {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                               {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}})) {
                return false;
            }
            mcwf_kernel_ok_ = true;
        }
        // Optional fused relax renorm: both blobs => GPU finishes norm
        // (partials -> inv) and rescales in one submit; absent => 2-submit.
        if (blobs.norm_finalize != nullptr && blobs.scale_buf != nullptr) {
            if (!finalize_.create(ctx, blobs.norm_finalize,
                                  blobs.norm_finalize_size,
                                  {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                   {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                                   {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}}) ||
                !scale_buf_.create(ctx, blobs.scale_buf, blobs.scale_buf_size,
                                   {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                    {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER},
                                    {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}})) {
                return false;
            }
            fused_relax_ok_ = true;
        }
        // Optional fp32 Bohmian-velocity kernel (streakline flow). Planar grids
        // skip it: the z-gradient needs depth.
        if (blobs.flow_velocity != nullptr && grid.z.n > 1) {
            if (!flow_vel_k_.create(ctx, blobs.flow_velocity,
                                    blobs.flow_velocity_size,
                                    {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                     {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE},
                                     {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}})) {
                return false;
            }
            flow_vel_ok_ = true;
        }
        // Optional GPU marching cubes (Surface-mode isosurface extraction);
        // buffers are transient (mc_prepare/release_mc), kernels bake here.
        if (blobs.mc_density != nullptr && blobs.mc_classify != nullptr &&
            blobs.mc_scan != nullptr && blobs.mc_emit != nullptr) {
            const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            if (!mc_density_.create(ctx, blobs.mc_density,
                                    blobs.mc_density_size,
                                    {{0, storage}, {1, storage}, {2, uniform}}) ||
                !mc_classify_.create(
                    ctx, blobs.mc_classify, blobs.mc_classify_size,
                    {{0, storage}, {1, storage}, {2, storage}, {3, uniform}}) ||
                !mc_scan_.create(
                    ctx, blobs.mc_scan, blobs.mc_scan_size,
                    {{0, storage}, {1, storage}, {2, storage}, {3, uniform}}) ||
                !mc_emit_.create(ctx, blobs.mc_emit, blobs.mc_emit_size,
                                 {{0, storage},
                                  {1, storage},
                                  {2, storage},
                                  {3, storage},
                                  {4, storage},
                                  {5, uniform},
                                  {6, storage}})) {
                return false;
            }
            mc_kernel_ok_ = true;
        }
        // Optional D2h mirror-sector / axis-parity projector.
        if (blobs.mirror_project != nullptr) {
            if (!mirror_project_.create(
                    ctx, blobs.mirror_project, blobs.mirror_project_size,
                    {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                     {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}})) {
                return false;
            }
            mirror_kernel_ok_ = true;
        }
        // Optional 1D separable imaginary-time kinetic weight kernel.
        if (blobs.relax_kin_mul != nullptr) {
            const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            if (!relax_kin_mul_.create(
                    ctx, blobs.relax_kin_mul, blobs.relax_kin_mul_size,
                    {{0, storage},
                     {1, storage},
                     {2, storage},
                     {3, storage},
                     {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}})) {
                return false;
            }
            relax_kin_ok_ = true;
        }
        // Optional weighted-norm reduction kernel (batched CAP tally).
        if (blobs.weighted_norm != nullptr) {
            const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            if (!weighted_norm_.create(
                    ctx, blobs.weighted_norm, blobs.weighted_norm_size,
                    {{0, storage},
                     {1, storage},
                     {2, storage},
                     {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER}})) {
                return false;
            }
            weighted_norm_ok_ = true;
        }

        // std140 parameter blocks in host-mapped UBOs. The ones rewritten after
        // creation (scale, shear, kick, synth, axpy, mcwf, mc, dipole, proj,
        // two-center) change only after the previous submission's fence
        // (wait_async drains an in-flight batch first): no in-flight aliasing.
        const MulParams muln{static_cast<std::uint32_t>(cells_), 0, 0, 0};
        const HalfMulParams halfp{static_cast<std::uint32_t>(cells_),
                                  static_cast<float>(-0.5 * dt), 0.0f, 0.0f};
        // Full kick -dt: batch-interior half-kick pairs merged (see step()).
        const HalfMulParams fullp{static_cast<std::uint32_t>(cells_),
                                  static_cast<float>(-dt), 0.0f, 0.0f};
        const KinMulParams kinp{static_cast<std::uint32_t>(cells_), grid.x.n,
                                grid.y.n, static_cast<float>(-0.5 * dt)};
        const ConjParams conj1{static_cast<std::uint32_t>(cells_), 1.0f, 0.0f,
                               0.0f};
        const ConjParams conjN{static_cast<std::uint32_t>(cells_),
                               1.0f / static_cast<float>(cells_), 0.0f, 0.0f};
        // Per-axis line enumeration (base = (l % mod_a)*mul_b + (l / mod_a)*mul_c,
        // step = stride); n_lines is the dispatch count, ZERO for a length-1 axis
        // (fft3/record_shear skip it: identity). Cubic grids reproduce the tables
        // bitwise.
        const std::int32_t nx = grid.x.n;
        const std::int32_t ny = grid.y.n;
        const std::int32_t nz = grid.z.n;
        const FftParams fftp[3] = {
            {ny * nz, nx, 0, 1, ny * nz, 0, 0, 0},       // x-lines (contiguous)
            {nx, 1, nx * ny, nx, nx * nz, 0, 0, 0},      // y-lines
            {nx * ny, 1, 0, nx * ny, nx * ny, 0, 0, 0},  // z-lines
        };
        for (int a = 0; a < 3; ++a) {
            const std::int32_t len = a == 0 ? nx : a == 1 ? ny : nz;
            fft_lines_[a] =
                len > 1 ? static_cast<std::uint32_t>(fftp[a].n_lines) : 0;
        }
        // conjA: per-axis inverse-FFT scale 1/n (single transformed axis; shear).
        const ConjParams conjA{static_cast<std::uint32_t>(cells_),
                               1.0f / static_cast<float>(n_), 0.0f, 0.0f};
        // finalize params: ConjParams reused as {ngroups, cell_volume}; GPU
        // turns sum(partials)*dV into inv = 1/sqrt(norm_sq).
        const ConjParams renormp{kGroups,
                                 static_cast<float>(grid.cell_volume()), 0.0f,
                                 0.0f};
        const ShearParams shear_zero{};
        if (!write_ubo(&halfp_ubo_, &halfp, sizeof(halfp)) ||
            !write_ubo(&fullp_ubo_, &fullp, sizeof(fullp)) ||
            !write_ubo(&kinp_ubo_, &kinp, sizeof(kinp)) ||
            !write_ubo(&muln_ubo_, &muln, sizeof(muln)) ||
            !write_ubo(&conj1_ubo_, &conj1, sizeof(conj1)) ||
            !write_ubo(&conjN_ubo_, &conjN, sizeof(conjN)) ||
            !write_ubo(&fft_ubo_[0], &fftp[0], sizeof(FftParams)) ||
            !write_ubo(&fft_ubo_[1], &fftp[1], sizeof(FftParams)) ||
            !write_ubo(&fft_ubo_[2], &fftp[2], sizeof(FftParams)) ||
            !write_ubo(&scale_ubo_, &conj1, sizeof(conj1)) ||
            !write_ubo(&conjA_ubo_, &conjA, sizeof(conjA)) ||
            !write_ubo(&renorm_ubo_, &renormp, sizeof(renormp)) ||
            !write_ubo(&shear_ubo_[0], &shear_zero, sizeof(shear_zero)) ||
            !write_ubo(&shear_ubo_[1], &shear_zero, sizeof(shear_zero))) {
            return false;
        }
        if (!ctx.create_host_buffer(2 * ubo_slot_stride_,
                                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                    &kick_ubo_)) {
            return false;
        }
        kick_slots_ = 2;

        // Zeroed seeds: the axpy UBO is rewritten per projection, synth per synth.
        const AxpyParams axpy0{static_cast<std::uint32_t>(cells_), 0, 0.0f,
                               0.0f};
        const SynthParams synth0{};
        if (!write_ubo(&axpy_ubo_, &axpy0, sizeof(axpy0)) ||
            !write_ubo(&synth_ubo_, &synth0, sizeof(synth0))) {
            return false;
        }

        // Descriptor pool shape: base sets + any-target sets + relax sets +
        // per-resident-state sets; the arena chains more pools of the same
        // shape when one runs dry. 96 sets / 192 storage / 96 uniform /
        // 2 dynamic-uniform / 4 storage-image: ~2x the eager wiring, headroom
        // for resident states.
        if (!arena_.create(ctx, 96, 192, 96, 2, 4)) {
            return false;
        }
        halfv_set_ = arena_.allocate(*ctx_, half_mul_.set_layout());
        if (halfv_set_ != VK_NULL_HANDLE) {
            arena_.write_buffer(*ctx_, halfv_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
            arena_.write_buffer(*ctx_, halfv_set_, 1,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, v_buf_.buf);
            arena_.write_buffer(*ctx_, halfv_set_, 2,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                halfp_ubo_.buf, sizeof(HalfMulParams));
        }
        fullv_set_ = arena_.allocate(*ctx_, half_mul_.set_layout());
        if (fullv_set_ != VK_NULL_HANDLE) {
            arena_.write_buffer(*ctx_, fullv_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
            arena_.write_buffer(*ctx_, fullv_set_, 1,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, v_buf_.buf);
            arena_.write_buffer(*ctx_, fullv_set_, 2,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                fullp_ubo_.buf, sizeof(HalfMulParams));
        }
        kin3_set_ = arena_.allocate(*ctx_, kin_mul_.set_layout());
        if (kin3_set_ != VK_NULL_HANDLE) {
            arena_.write_buffer(*ctx_, kin3_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
            arena_.write_buffer(*ctx_, kin3_set_, 1,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kx2_buf_.buf);
            arena_.write_buffer(*ctx_, kin3_set_, 2,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ky2_buf_.buf);
            arena_.write_buffer(*ctx_, kin3_set_, 3,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kz2_buf_.buf);
            arena_.write_buffer(*ctx_, kin3_set_, 4,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                kinp_ubo_.buf, sizeof(KinMulParams));
        }
        conj1_set_ = make_unary_set(conj_, conj1_ubo_, sizeof(ConjParams));
        conjN_set_ = make_unary_set(conj_, conjN_ubo_, sizeof(ConjParams));
        for (int a = 0; a < 3; ++a) {
            fft_set_[a] = make_unary_set(fft_, fft_ubo_[a], sizeof(FftParams));
        }
        scale_set_ = make_unary_set(scale_, scale_ubo_, sizeof(ConjParams));
        conjA_set_ = make_unary_set(conj_, conjA_ubo_, sizeof(ConjParams));
        shear_set_[0] = make_unary_set(shear_, shear_ubo_[0], sizeof(ShearParams));
        shear_set_[1] = make_unary_set(shear_, shear_ubo_[1], sizeof(ShearParams));
        kick_set_ = arena_.allocate(*ctx_, kick_.set_layout());
        if (kick_set_ != VK_NULL_HANDLE) {
            arena_.write_buffer(*ctx_, kick_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
            arena_.write_buffer(*ctx_, kick_set_, 1,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                                kick_ubo_.buf, sizeof(KickParams));
        }
        norm_set_ = arena_.allocate(*ctx_, norm_.set_layout());
        if (norm_set_ != VK_NULL_HANDLE) {
            arena_.write_buffer(*ctx_, norm_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
            arena_.write_buffer(*ctx_, norm_set_, 1,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, muln_ubo_.buf,
                                sizeof(MulParams));
            arena_.write_buffer(*ctx_, norm_set_, 2,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                partials_.buf);
        }
        if (fused_relax_ok_) {  // partials -> inv -> psi *= inv, one submit
            const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            const auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            finalize_set_ = arena_.allocate(*ctx_, finalize_.set_layout());
            if (finalize_set_ != VK_NULL_HANDLE) {
                arena_.write_buffer(*ctx_, finalize_set_, 0, storage,
                                    partials_.buf);
                arena_.write_buffer(*ctx_, finalize_set_, 1, uniform,
                                    renorm_ubo_.buf, sizeof(ConjParams));
                arena_.write_buffer(*ctx_, finalize_set_, 2, storage,
                                    renorm_.buf);
            }
            scale_buf_set_ = arena_.allocate(*ctx_, scale_buf_.set_layout());
            if (scale_buf_set_ != VK_NULL_HANDLE) {
                arena_.write_buffer(*ctx_, scale_buf_set_, 0, storage, psi_.buf);
                arena_.write_buffer(*ctx_, scale_buf_set_, 1, uniform,
                                    scale_ubo_.buf, sizeof(ConjParams));
                arena_.write_buffer(*ctx_, scale_buf_set_, 2, storage,
                                    renorm_.buf);
            }
            fused_relax_ok_ =
                finalize_set_ != VK_NULL_HANDLE && scale_buf_set_ != VK_NULL_HANDLE;
        }
        synth_any_set_ = arena_.allocate(*ctx_, synth_.set_layout());
        norm_any_set_ = arena_.allocate(*ctx_, norm_.set_layout());
        scale_any_set_ = arena_.allocate(*ctx_, scale_.set_layout());
        if (halfv_set_ == VK_NULL_HANDLE || fullv_set_ == VK_NULL_HANDLE ||
            kin3_set_ == VK_NULL_HANDLE ||
            conj1_set_ == VK_NULL_HANDLE || conjN_set_ == VK_NULL_HANDLE ||
            fft_set_[0] == VK_NULL_HANDLE || fft_set_[1] == VK_NULL_HANDLE ||
            fft_set_[2] == VK_NULL_HANDLE || scale_set_ == VK_NULL_HANDLE ||
            norm_set_ == VK_NULL_HANDLE || conjA_set_ == VK_NULL_HANDLE ||
            shear_set_[0] == VK_NULL_HANDLE || shear_set_[1] == VK_NULL_HANDLE ||
            kick_set_ == VK_NULL_HANDLE || synth_any_set_ == VK_NULL_HANDLE ||
            norm_any_set_ == VK_NULL_HANDLE ||
            scale_any_set_ == VK_NULL_HANDLE) {
            return false;
        }

        if (!upload_potential(potential) || !upload_k2_tables(grid) ||
            !upload_field(psi_, psi0)) {
            return false;
        }
        // Plan VkFFT on psi_'s VkBuffer (plan creation compiles shaders via
        // glslang); failure leaves the engine on the hand-rolled line FFT.
        ensure_vkfft();
        return true;
    }

    // Force the hand-rolled line-FFT path (A/B coverage); no-op without a plan.
    void set_use_vkfft(bool on) { use_vkfft_ = on; }
    bool vkfft_active() const {
#ifdef SES_HAVE_VKFFT
        return use_vkfft_ && vkfft_ready_;
#else
        return false;
#endif
    }

    // psi <- (halfV . IFFT . kin . FFT . halfV)^nsteps psi. One submission;
    // a compute-to-compute barrier precedes every psi-aliasing dispatch.
    // flags.absorb keeps the absorption rate independent of batch length;
    // flags.bridge rides the same submission (see StepFlags).
    void step(int nsteps, StepFlags flags = {}) {
        wait_async();
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return;
        }
        const bool bridged = record_step_batch(shot.cb(), nsteps, flags);
        const bool ran = shot.submit_and_wait(*ctx_);
        if (bridged && ran) {  // a failed batch wrote no volume: keep the display
            flip_volume();
        }
    }

private:
    // step()'s body into an arbitrary cb. Returns whether the bridge tail
    // recorded.
    bool record_step_batch(VkCommandBuffer cb, int nsteps, StepFlags flags) {
        Recorder r{cb, true};
        // Two-center schedule (consumed here): V rebuilt from slot s before
        // the kick that closes step s, so every kick sees V(n(t)).
        const int sched = tc_sched_count_;
        tc_sched_count_ = 0;
        if (sched != 0 && sched != nsteps) {
            std::fprintf(stderr,
                         "ses_vk::Engine: two-center schedule of %d axes on a "
                         "%d-step batch (following only the first %d)\n",
                         sched, nsteps, sched < nsteps ? sched : nsteps);
        }
        record_strang_batch(r, nsteps, flags.absorb, [&](int s) {
            if (s < sched) {
                r.dispatch_dyn(two_center_k_, tc_sched_set_, mul_groups_,
                               static_cast<std::uint32_t>(s) * ubo_slot_stride_);
            }
        });
        return record_bridge_tail(cb, flags.bridge);
    }

public:
    // Submit a step batch WITHOUT waiting: it runs on the compute queue
    // while the graphics queue renders the previous display volume
    // (ping-pong: the batch writes the OTHER image). Same-queue submission
    // order is NO dependency: every psi/V entry point calls wait_async() first
    // or opens with a compute barrier (see norm_and_peak); wait_async()
    // reclaims the cb and flips the display at a host-observed completion
    // point. Falls back to the blocking step() if the dedicated cb cannot be
    // created.
    void step_async(int nsteps, StepFlags flags = {}) {
        wait_async();
        if (ctx_->device_lost) {
            async_bridged_ = false;
            return;  // device lost: skip (the director drops to the CPU path)
        }
        if (!ensure_async()) {
            step(nsteps, flags);
            return;
        }
        // Reset/begin failures fall back to the blocking step(): the batch
        // still runs, just without the render overlap.
        if (vkResetCommandPool(ctx_->device, async_pool_, 0) != VK_SUCCESS) {
            step(nsteps, flags);
            return;
        }
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (ctx_->fault.take(ctx_->fault.async_begin) ||
            vkBeginCommandBuffer(async_cb_, &cbbi) != VK_SUCCESS) {
            step(nsteps, flags);
            return;
        }
        async_bridged_ = record_step_batch(async_cb_, nsteps, flags);
        if (ctx_->fault.take(ctx_->fault.async_end) ||
            vkEndCommandBuffer(async_cb_) != VK_SUCCESS) {
            ctx_->device_lost = true;  // cb state unknown: poison the GPU path
            async_bridged_ = false;
            return;
        }
        if (ctx_->device_lost) {
            // record_vkfft aborted the batch mid-record: drop it unsubmitted
            // (psi untouched).
            async_bridged_ = false;
            return;
        }
        // A fence left signaled would let wait_async return before the batch
        // ran: a failed reset poisons the path, as in OneShot::submit_and_wait.
        if (vkResetFences(ctx_->device, 1, &async_fence_) != VK_SUCCESS) {
            std::fprintf(stderr, "ses_vk::Engine: async fence reset failed\n");
            ctx_->device_lost = true;
            async_bridged_ = false;
            return;
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &async_cb_;
        const VkResult asr = vkQueueSubmit(ctx_->compute_queue, 1, &si,
                                           async_fence_);
        if (asr != VK_SUCCESS) {
            std::fprintf(stderr, "ses_vk::Engine: async step-batch submit %s\n",
                         vk_result_str(asr));
            ctx_->device_lost = true;
            async_bridged_ = false;
            return;
        }
        async_pending_ = true;
    }

    // Wait for an in-flight async batch (no-op when none). Must run before
    // the async cb is re-recorded and before the display flip.
    void wait_async() {
        if (!async_pending_) {
            return;
        }
        const VkResult awr = vkWaitForFences(ctx_->device, 1, &async_fence_,
                                             VK_TRUE, kFenceTimeoutNs);
        if (awr != VK_SUCCESS) {
            std::fprintf(stderr,
                         "ses_vk::Engine: async step-batch fence wait %s\n",
                         vk_result_str(awr));
            ctx_->device_lost = true;  // async batch hung/faulted: device is gone
            async_bridged_ = false;    // its bridge store never completed: no flip
        }
        async_pending_ = false;
        if (async_bridged_) {
            flip_volume();
            async_bridged_ = false;
        }
    }

    // Per-stage GPU timing of ONE representative propagation step on the VkFFT
    // hot path -- kick, forward FFT, kinetic multiply, inverse FFT -- via a
    // timestamp query pool. Only meaningful when vkfft_active(); returns
    // {valid=false} otherwise. Records its OWN one-shot command buffer, so the
    // normal step path is untouched.
    struct StepProfile {
        double kick_ms = 0.0;
        double fwd_fft_ms = 0.0;
        double kin_mul_ms = 0.0;
        double inv_fft_ms = 0.0;
        double total_ms = 0.0;
        bool valid = false;
    };
    StepProfile profile_step() {
        wait_async();
        StepProfile p{};
#ifdef SES_HAVE_VKFFT
        if (!vkfft_active() || !ensure_profile_pool()) {
            return p;
        }
        Buffer saved{};
        if (!ctx_->create_device_buffer(field_bytes_, &saved)) {
            return p;
        }
        // Host-side reset (requires feat_host_query_reset, checked in
        // ensure_profile_pool) -- no in-flight queries here.
        vkResetQueryPool(ctx_->device, profile_pool_, 0, kProfileStamps);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            ctx_->destroy_buffer(&saved);
            return p;
        }
        VkCommandBuffer cb = shot.cb();
        const VkBufferCopy full{0, 0, field_bytes_};
        vkCmdCopyBuffer(cb, psi_.buf, saved.buf, 1, &full);
        barrier_transfer_to_compute(cb);
        Recorder r{cb, true};
        // Stage boundaries: the RAW barriers between dispatches serialize the
        // stages, so BOTTOM_OF_PIPE stamps bracket each one cleanly.
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                             profile_pool_, 0);
        if (pd_full_set_ != VK_NULL_HANDLE) {
            r.dispatch(phase_damp_, pd_full_set_, mul_groups_);
        } else {
            r.dispatch(half_mul_, fullv_set_, mul_groups_);
        }
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                             profile_pool_, 1);
        record_vkfft(r, -1);  // forward
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                             profile_pool_, 2);
        r.dispatch(kin_mul_, kin3_set_, mul_groups_);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                             profile_pool_, 3);
        record_vkfft(r, 1);  // inverse (1/N by the plan)
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                             profile_pool_, 4);
        record_psi_restore(cb, saved);
        const bool ok = shot.submit_and_wait(*ctx_);
        ctx_->destroy_buffer(&saved);
        if (!ok) {
            return p;
        }

        std::uint64_t ts[kProfileStamps] = {};
        if (vkGetQueryPoolResults(
                ctx_->device, profile_pool_, 0, kProfileStamps, sizeof(ts), ts,
                sizeof(std::uint64_t),
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) !=
            VK_SUCCESS) {
            return p;
        }
        p.kick_ms = timestamp_ms(ts[0], ts[1]);
        p.fwd_fft_ms = timestamp_ms(ts[1], ts[2]);
        p.kin_mul_ms = timestamp_ms(ts[2], ts[3]);
        p.inv_fft_ms = timestamp_ms(ts[3], ts[4]);
        p.total_ms = timestamp_ms(ts[0], ts[4]);
        p.valid = true;
#endif  // SES_HAVE_VKFFT
        return p;
    }

    // Per-stage GPU timing of ONE imaginary-time relax iteration -- the Strang
    // step body vs the norm+peak reduction that follows it every step. Needs
    // relax tables; records its own one-shot buffer, so relax_step() is
    // untouched.
    struct RelaxProfile {
        double step_body_ms = 0.0;
        double norm_reduce_ms = 0.0;
        double total_ms = 0.0;
        bool valid = false;
    };
    RelaxProfile profile_relax() {
        wait_async();
        RelaxProfile p{};
        if (!relax_tables_ready() || !ensure_profile_pool()) {
            return p;
        }
        Buffer saved{};
        if (!ctx_->create_device_buffer(field_bytes_, &saved)) {
            return p;
        }
        vkResetQueryPool(ctx_->device, profile_pool_, 0, kProfileStamps);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            ctx_->destroy_buffer(&saved);
            return p;
        }
        VkCommandBuffer cb = shot.cb();
        const VkBufferCopy full{0, 0, field_bytes_};
        vkCmdCopyBuffer(cb, psi_.buf, saved.buf, 1, &full);
        barrier_transfer_to_compute(cb);
        Recorder r{cb, true};
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                             profile_pool_, 0);
        const Kernel& rk = relax_kin_ok_ ? relax_kin_mul_ : damp_;
        const VkDescriptorSet rks =
            relax_kin_ok_ ? relax_kin_1d_set_ : relax_kin_set_;
        run_step_body(r, damp_, relax_half_set_, rk, rks);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                             profile_pool_, 1);
        barrier_compute_to_compute(cb);  // step body writes psi; reduction reads
        norm_.bind(cb, norm_set_);
        vkCmdDispatch(cb, kGroups, 1, 1);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                             profile_pool_, 2);
        record_psi_restore(cb, saved);
        const bool ok = shot.submit_and_wait(*ctx_);
        ctx_->destroy_buffer(&saved);
        if (!ok) {
            return p;
        }

        std::uint64_t ts[3] = {};
        if (vkGetQueryPoolResults(ctx_->device, profile_pool_, 0, 3, sizeof(ts),
                                  ts, sizeof(std::uint64_t),
                                  VK_QUERY_RESULT_64_BIT |
                                      VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
            return p;
        }
        p.step_body_ms = timestamp_ms(ts[0], ts[1]);
        p.norm_reduce_ms = timestamp_ms(ts[1], ts[2]);
        p.total_ms = timestamp_ms(ts[0], ts[2]);
        p.valid = true;
        return p;
    }

    // Driven Strang steps: kick(t) . step . kick(t+dt), theta = amplitude
    // cos(omega t) dt/2; the two kicks meeting at an interior t are one of
    // twice the angle. Per-kick thetas differ within the batch, so the kick
    // parameters live in dynamic-offset slots of ONE host-mapped UBO and the
    // whole batch records as a single submission.
    void driven_step(const ses::DipoleDrive& d, double t0, double dt,
                     int nsteps, StepFlags flags = {}) {
        wait_async();
        const int kicks = nsteps > 0 ? nsteps + 1 : 0;
        if (!ensure_kick_capacity(kicks)) {
            return;
        }
        char* slots = static_cast<char*>(kick_ubo_.mapped);
        for (int s = 0; s < kicks; ++s) {
            const double span = (s == 0 || s == nsteps) ? 0.5 * dt : dt;
            const KickParams kp = make_kick_params(
                d.axis, d.amplitude * std::cos(d.omega * (t0 + s * dt)) * span);
            std::memcpy(slots + static_cast<std::size_t>(s) * ubo_slot_stride_,
                        &kp, sizeof(kp));
        }
        vmaFlushAllocation(ctx_->allocator, kick_ubo_.alloc, 0, VK_WHOLE_SIZE);

        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return;
        }
        Recorder r{shot.cb(), true};
        const auto kick = [&](int slot) {
            r.dispatch_dyn(kick_, kick_set_, mul_groups_,
                           static_cast<std::uint32_t>(slot) * ubo_slot_stride_);
        };
        if (kicks > 0) {
            kick(0);
        }
        record_strang_batch(r, nsteps, flags.absorb,
                            [&](int s) { kick(s + 1); });
        const bool bridged = record_bridge_tail(shot.cb(), flags.bridge);
        const bool ran = shot.submit_and_wait(*ctx_);
        if (bridged && ran) {  // a failed batch wrote no volume: keep the display
            flip_volume();
        }
    }

    // Swap the scalar potential (e.g. the field-augmented one before a
    // magnetic/Stark run); the half-kick phase is computed in-shader.
    bool set_potential(const std::vector<double>& v) {
        return upload_potential(v);
    }

    // The absorbing-boundary mask as a REAL R32 buffer (engine-owned);
    // batches damp with it when their absorb flag is set.
    bool set_absorber(const std::vector<double>& mask) {
        if (mask.size() != cells_) {
            return false;
        }
        if (damp_buf_.buf == VK_NULL_HANDLE &&
            !ctx_->create_device_buffer(cells_ * sizeof(float), &damp_buf_)) {
            return false;
        }
        if (!upload_f64_as_f32(damp_buf_, mask)) {
            return false;
        }
        if (damp_set_ == VK_NULL_HANDLE) {
            damp_set_ = arena_.allocate(*ctx_, damp_.set_layout());
            if (damp_set_ == VK_NULL_HANDLE) {
                return false;
            }
            arena_.write_buffer(*ctx_, damp_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
            arena_.write_buffer(*ctx_, damp_set_, 1,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                damp_buf_.buf);
            arena_.write_buffer(*ctx_, damp_set_, 2,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                muln_ubo_.buf, sizeof(MulParams));
        }
        // Fused V+mask sets (step()'s fast path): full kick for interior
        // steps, half kick for the batch tail.
        if (pd_kernel_ok_ && pd_full_set_ == VK_NULL_HANDLE) {
            pd_full_set_ = arena_.allocate(*ctx_, phase_damp_.set_layout());
            pd_half_set_ = arena_.allocate(*ctx_, phase_damp_.set_layout());
            if (pd_full_set_ == VK_NULL_HANDLE ||
                pd_half_set_ == VK_NULL_HANDLE) {
                pd_full_set_ = VK_NULL_HANDLE;
                pd_half_set_ = VK_NULL_HANDLE;  // fallback path stays valid
                return true;
            }
            const auto wire = [this](VkDescriptorSet set, const Buffer& ubo) {
                arena_.write_buffer(*ctx_, set, 0,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    psi_.buf);
                arena_.write_buffer(*ctx_, set, 1,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    v_buf_.buf);
                arena_.write_buffer(*ctx_, set, 2,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    damp_buf_.buf);
                arena_.write_buffer(*ctx_, set, 3,
                                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, ubo.buf,
                                    sizeof(HalfMulParams));
            };
            wire(pd_full_set_, fullp_ubo_);
            wire(pd_half_set_, halfp_ubo_);
        }
        return true;
    }

    // Upload per-cell real R32 weights for batched pre-absorber flux tallies
    // (e.g. QPC right-of-wall CAP transmission: w_c = (1 - m_c^2) * dV).
    [[nodiscard]] bool set_tally_weights(const std::vector<double>& weights) {
        tally_ready_ = false;
        if (!weighted_norm_ok_ || weights.size() != cells_) {
            return false;
        }
        if (tally_w_buf_.buf == VK_NULL_HANDLE &&
            !ctx_->create_device_buffer(cells_ * sizeof(float), &tally_w_buf_)) {
            return false;
        }
        if (tally_partials_.buf == VK_NULL_HANDLE &&
            !ctx_->create_device_buffer(kGroups * sizeof(float),
                                        &tally_partials_)) {
            return false;
        }
        if (!upload_f64_as_f32(tally_w_buf_, weights)) {
            return false;
        }
        if (tally_set_ == VK_NULL_HANDLE) {
            tally_set_ = arena_.allocate(*ctx_, weighted_norm_.set_layout());
            if (tally_set_ == VK_NULL_HANDLE) {
                return false;
            }
            const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            arena_.write_buffer(*ctx_, tally_set_, 0, storage, psi_.buf);
            arena_.write_buffer(*ctx_, tally_set_, 1, storage,
                                tally_w_buf_.buf);
            arena_.write_buffer(*ctx_, tally_set_, 2, storage,
                                tally_partials_.buf);
            arena_.write_buffer(*ctx_, tally_set_, 3,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                muln_ubo_.buf, sizeof(MulParams));
        }
        tally_ready_ = true;
        return true;
    }

    // Run `nsteps` Strang steps in one batched submission while accumulating
    // sum_{s, c} |psi_s[c]|^2 * tally_weight[c] BEFORE each step's absorber
    // damping (matching CPU step-by-step CAP tallying without PCIe roundtrips).
    [[nodiscard]] bool step_and_tally(int nsteps, StepFlags flags,
                                      double* out_tally) {
        if (out_tally != nullptr) {
            *out_tally = 0.0;
        }
        wait_async();
        if (ctx_ == nullptr || ctx_->device_lost || !tally_ready_) {
            return false;
        }
        if (nsteps <= 0) {
            return true;
        }
        constexpr VkDeviceSize kTallyBytes = kGroups * sizeof(float);
        const int cap =
            std::max(1, static_cast<int>(staging_bytes_ / kTallyBytes));
        if (!ensure_staging(static_cast<VkDeviceSize>(std::min(nsteps, cap)) *
                            kTallyBytes)) {
            return false;
        }
        double total = 0.0;
        int done = 0;
        while (done < nsteps) {
            const int m = std::min(nsteps - done, cap);
            OneShot shot;
            if (!shot.begin_compute(*ctx_)) {
                return false;
            }
            VkCommandBuffer cb = shot.cb();
            Recorder r{cb, true};
            for (int s = 0; s < m; ++s) {
                // One-step batches: psi must not depend on how the caller or
                // the staging capacity splits nsteps (CONTRACT: vkcheck
                // engine_weighted_tally, bitwise).
                record_strang_batch(r, 1, flags.absorb, [&](int) {
                    r.dispatch(weighted_norm_, tally_set_, kGroups);
                    barrier_compute_to_transfer(cb);
                    const VkBufferCopy cp{0,
                                          static_cast<VkDeviceSize>(s) *
                                              kTallyBytes,
                                          kTallyBytes};
                    vkCmdCopyBuffer(cb, tally_partials_.buf, staging_.buf, 1,
                                    &cp);
                    barrier_transfer_to_compute(cb);
                    r.mark_barrier_emitted();
                });
            }
            const bool last_chunk = (done + m == nsteps);
            const bool bridged =
                last_chunk && record_bridge_tail(cb, flags.bridge);
            barrier_transfer_to_host(cb);
            if (!shot.submit_and_wait(*ctx_)) {
                return false;
            }
            if (bridged) {
                flip_volume();
            }
            vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                    static_cast<VkDeviceSize>(m) * kTallyBytes);
            const float* p = static_cast<const float*>(staging_.mapped);
            for (int s = 0; s < m; ++s) {
                const float* row =
                    p + static_cast<std::size_t>(s) * kGroups;
                double step_sum = 0.0;
                for (std::uint32_t g = 0; g < kGroups; ++g) {
                    step_sum += row[g];
                }
                total += step_sum;
            }
            done += m;
        }
        if (out_tally != nullptr) {
            *out_tally = total;
        }
        return true;
    }

    // Exact three-shear rotation of psi about coordinate `axis` by theta --
    // the GPU transcription of ses.rotation rotate_axis. One submission.
    void rotate_axis_shear(int axis, double theta) {
        wait_async();
        if (planar_off_z(axis)) {
            return;
        }
        const int b = (axis + 1) % 3;  // in-plane axes (b x c = axis)
        const int c = (axis + 2) % 3;
        stage_rotation_ubos(b, c, theta);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return;
        }
        Recorder r{shot.cb(), true};
        record_rotation(r, b, c);
        shot.submit_and_wait(*ctx_);
    }
    void rotate_z_shear(double theta) { rotate_axis_shear(2, theta); }
    // A planar (n x n x 1) engine has no z extent to rotate into: a rotation
    // about x or y would only translate the plane. Refused (the cubic scenes
    // and vkcheck are the only rotating callers).
    bool planar_off_z(int axis) const { return grid_.z.n == 1 && axis != 2; }

    // Magnetic Strang step: R(a) . real-step . R(a), a = (B/2)(dt/2), about the
    // field axis; the potential must be the diamagnetic-augmented one. Same
    // half-angle every rotation, so the two shear UBOs stage once and the whole
    // batch is one submission.
    void magnetic_step(int axis, double half_angle, int nsteps,
                       StepFlags flags = {}) {
        wait_async();
        if (planar_off_z(axis)) {
            return;
        }
        const int b = (axis + 1) % 3;
        const int c = (axis + 2) % 3;
        stage_rotation_ubos(b, c, half_angle);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return;
        }
        Recorder r{shot.cb(), true};
        for (int s = 0; s < nsteps; ++s) {
            record_rotation(r, b, c);
            run_step_body(r, half_mul_, halfv_set_, kin_mul_, kin3_set_);
            record_rotation(r, b, c);
            record_absorb(r, flags.absorb);
        }
        const bool bridged = record_bridge_tail(shot.cb(), flags.bridge);
        const bool ran = shot.submit_and_wait(*ctx_);
        if (bridged && ran) {  // a failed batch wrote no volume: keep the display
            flip_volume();
        }
    }

    // Imaginary-time real R32 half-potential table + 1D separable kinetic
    // weights exp(-0.5 * dtau * k^2 / m) (avoids 3D kinetic table allocation).
    // cell_volume is ignored: dV is the grid's, baked into the fused renorm.
    bool set_relax_tables(const std::vector<double>& half_w, double dtau,
                          double cell_volume) {
        if (half_w.size() != cells_) {
            return false;
        }
        const auto axis_wd = [this, dtau](const ses::Grid1D& ax) {
            const std::vector<double> k = ses::wavenumbers(ax);
            std::vector<double> w(k.size());
            for (std::size_t i = 0; i < k.size(); ++i) {
                w[i] = std::exp(-0.5 * dtau * k[i] * k[i] * inv_mass_);
            }
            return w;
        };
        const std::vector<double> wx = axis_wd(grid_.x);
        const std::vector<double> wy = axis_wd(grid_.y);
        const std::vector<double> wz = axis_wd(grid_.z);
        if (relax_kin_ok_) {
            return set_relax_tables_1d(half_w, to_f32(wx), to_f32(wy),
                                       to_f32(wz), dtau);
        }
        std::vector<double> kin_w(cells_);
        for (int k = 0; k < grid_.z.n; ++k) {
            for (int j = 0; j < grid_.y.n; ++j) {
                const double wyz =
                    wy[static_cast<std::size_t>(j)] *
                    wz[static_cast<std::size_t>(k)];
                for (int i = 0; i < grid_.x.n; ++i) {
                    kin_w[static_cast<std::size_t>(grid_.flat(i, j, k))] =
                        wx[static_cast<std::size_t>(i)] * wyz;
                }
            }
        }
        return set_relax_tables(half_w, kin_w, dtau, cell_volume);
    }

    // Imaginary-time real R32 weight tables + dtau (cell_volume ignored, above).
    // Prefers 1D separable kinetic tables (relax_kx_/ky_/kz_) when
    // relax_kin_mul_ is wired, falling back to 3D relax_kin_ otherwise.
    // Re-entrant: tables are transient (uploaded on relax entry, released on
    // relax exit); descriptor sets are allocated once and re-pointed.
    // False = also a kin_w the 1D tables cannot represent.
    bool set_relax_tables(const std::vector<double>& half_w,
                          const std::vector<double>& kin_w, double dtau,
                          double /*cell_volume*/) {
        relax_ready_ = false;  // set again only once every piece is in place
        if (half_w.size() != cells_ || kin_w.size() != cells_) {
            return false;
        }
        if (relax_kin_ok_) {
            // wx carries the uniform factor kin_w(0,0,0); wy, wz are ratios.
            const auto at = [&](int i, int j, int k) {
                return kin_w[static_cast<std::size_t>(grid_.flat(i, j, k))];
            };
            const double w0 = at(0, 0, 0);
            std::vector<double> wx(static_cast<std::size_t>(grid_.x.n));
            std::vector<double> wy(static_cast<std::size_t>(grid_.y.n));
            std::vector<double> wz(static_cast<std::size_t>(grid_.z.n));
            for (int i = 0; i < grid_.x.n; ++i) {
                wx[static_cast<std::size_t>(i)] = at(i, 0, 0);
            }
            for (int j = 0; j < grid_.y.n; ++j) {
                wy[static_cast<std::size_t>(j)] = at(0, j, 0) / w0;
            }
            for (int k = 0; k < grid_.z.n; ++k) {
                wz[static_cast<std::size_t>(k)] = at(0, 0, k) / w0;
            }
            if (!is_separable(kin_w, wx, wy, wz)) {
                return false;
            }
            return set_relax_tables_1d(half_w, to_f32(wx), to_f32(wy),
                                       to_f32(wz), dtau);
        }
        dtau_ = dtau;
        const VkDeviceSize rbytes = cells_ * sizeof(float);
        const std::vector<float> hf = to_f32(half_w);
        const std::vector<float> kf = to_f32(kin_w);
        if (relax_half_.buf == VK_NULL_HANDLE ||
            relax_kin_.buf == VK_NULL_HANDLE) {
            release_relax_tables();  // a half-made pair from a failed call
            if (!ctx_->create_device_buffer(rbytes, &relax_half_) ||
                !ctx_->create_device_buffer(rbytes, &relax_kin_)) {
                release_relax_tables();
                return false;
            }
        }
        if (!upload_raw(relax_half_, hf.data(), rbytes) ||
            !upload_raw(relax_kin_, kf.data(), rbytes)) {
            return false;
        }
        // Each set is allocated once, then re-pointed at the fresh buffer
        // (legal: every submission fence-waits).
        const auto point = [this](VkDescriptorSet& set, VkBuffer table) {
            if (set == VK_NULL_HANDLE) {
                set = make_damp_set(table);
            } else {
                arena_.write_buffer(*ctx_, set, 1,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, table);
            }
            return set != VK_NULL_HANDLE;
        };
        relax_ready_ = point(relax_half_set_, relax_half_.buf) &&
                       point(relax_kin_set_, relax_kin_.buf);
        return relax_ready_;
    }

    // Free the transient imaginary-time tables (the sets stay, re-pointed by
    // the next set_relax_tables).
    void release_relax_tables() {
        relax_ready_ = false;
        if (relax_half_.buf == VK_NULL_HANDLE &&
            relax_kin_.buf == VK_NULL_HANDLE &&
            relax_kx_.buf == VK_NULL_HANDLE &&
            relax_ky_.buf == VK_NULL_HANDLE &&
            relax_kz_.buf == VK_NULL_HANDLE) {
            return;
        }
        wait_async();
        vkDeviceWaitIdle(ctx_->device);
        ctx_->destroy_buffer(&relax_half_);
        ctx_->destroy_buffer(&relax_kin_);
        ctx_->destroy_buffer(&relax_kx_);
        ctx_->destroy_buffer(&relax_ky_);
        ctx_->destroy_buffer(&relax_kz_);
    }
    // Half-potential and kinetic relax tables uploaded and descriptor sets wired.
    bool relax_tables_ready() const { return relax_ready_; }

    // e^{-H dtau} Strang steps with per-step renormalization. With fused
    // renorm kernels wired, batches multiple steps into one submission and
    // copies each step's partials into staging_ so the host folds exact
    // double energy/peak stats and optional log_gain = sum(-E_s * dtau).
    RelaxStats relax_step(int nsteps, double* out_log_gain = nullptr) {
        if (out_log_gain != nullptr) {
            *out_log_gain = 0.0;
        }
        wait_async();
        RelaxStats stats;
        if (!relax_tables_ready() || nsteps <= 0) {
            return stats;
        }
        const Kernel& rk = relax_kin_ok_ ? relax_kin_mul_ : damp_;
        const VkDescriptorSet rks =
            relax_kin_ok_ ? relax_kin_1d_set_ : relax_kin_set_;
        constexpr VkDeviceSize kPartialsBytes = 2 * kGroups * sizeof(float);
        const int cap = static_cast<int>(staging_bytes_ / kPartialsBytes);
        if (fused_relax_ok_ && nsteps > 1 && cap > 1) {
            int done = 0;
            while (done < nsteps) {
                const int m = std::min(nsteps - done, cap);
                OneShot shot;
                if (!shot.begin_compute(*ctx_)) {
                    if (out_log_gain != nullptr) {
                        *out_log_gain = std::numeric_limits<double>::quiet_NaN();
                    }
                    return {};
                }
                VkCommandBuffer cb = shot.cb();
                Recorder r{cb, true};
                for (int s = 0; s < m; ++s) {
                    run_step_body(r, damp_, relax_half_set_, rk, rks);
                    barrier_compute_to_compute(cb);
                    norm_.bind(cb, norm_set_);
                    vkCmdDispatch(cb, kGroups, 1, 1);
                    barrier_compute_to_compute(cb);
                    finalize_.bind(cb, finalize_set_);
                    vkCmdDispatch(cb, 1, 1, 1);
                    barrier_compute_to_compute(cb);
                    scale_buf_.bind(cb, scale_buf_set_);
                    vkCmdDispatch(cb, mul_groups_, 1, 1);
                    barrier_compute_to_transfer(cb);
                    const VkBufferCopy down{
                        0, static_cast<VkDeviceSize>(s) * kPartialsBytes,
                        kPartialsBytes};
                    vkCmdCopyBuffer(cb, partials_.buf, staging_.buf, 1, &down);
                    if (s + 1 < m) {
                        memory_barrier(
                            cb,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_SHADER_WRITE_BIT |
                                VK_ACCESS_2_TRANSFER_READ_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_READ_BIT |
                                VK_ACCESS_2_SHADER_WRITE_BIT);
                        r.mark_barrier_emitted();
                    } else {
                        barrier_transfer_to_host(cb);
                    }
                }
                if (!shot.submit_and_wait(*ctx_)) {
                    if (out_log_gain != nullptr) {
                        *out_log_gain = std::numeric_limits<double>::quiet_NaN();
                    }
                    return {};
                }
                vmaInvalidateAllocation(
                    ctx_->allocator, staging_.alloc, 0,
                    static_cast<VkDeviceSize>(m) * kPartialsBytes);
                const float* base =
                    static_cast<const float*>(staging_.mapped);
                for (int s = 0; s < m; ++s) {
                    const float* p =
                        base + static_cast<std::size_t>(s) * (2 * kGroups);
                    NormPeak raw;
                    for (std::uint32_t g = 0; g < kGroups; ++g) {
                        raw.sum += p[2 * g];
                        raw.peak = std::max(
                            raw.peak, static_cast<double>(p[2 * g + 1]));
                    }
                    stats = compute_relax_stats(raw);
                    if (out_log_gain != nullptr) {
                        if (!(stats.peak > 0.0)) {
                            *out_log_gain =
                                std::numeric_limits<double>::quiet_NaN();
                            return stats;
                        }
                        *out_log_gain -= stats.energy * dtau_;
                    }
                }
                done += m;
            }
            return stats;
        }
        for (int s = 0; s < nsteps; ++s) {
            OneShot shot;
            if (!shot.begin_compute(*ctx_)) {
                if (out_log_gain != nullptr) {
                    *out_log_gain = std::numeric_limits<double>::quiet_NaN();
                }
                return {};
            }
            Recorder r{shot.cb(), true};
            run_step_body(r, damp_, relax_half_set_, rk, rks);
            barrier_compute_to_compute(shot.cb());
            norm_.bind(shot.cb(), norm_set_);
            vkCmdDispatch(shot.cb(), kGroups, 1, 1);
            if (fused_relax_ok_) {
                // The GPU finishes the renorm (partials -> inv) and rescales in
                // this same submit; the host reads the partials afterward only
                // for the double-precision energy/peak stat.
                barrier_compute_to_compute(shot.cb());
                finalize_.bind(shot.cb(), finalize_set_);
                vkCmdDispatch(shot.cb(), 1, 1, 1);
                barrier_compute_to_compute(shot.cb());
                scale_buf_.bind(shot.cb(), scale_buf_set_);
                vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
            }
            record_partials_readback(shot.cb());
            const bool ok = shot.submit_and_wait(*ctx_);
            if (!ok) {
                if (out_log_gain != nullptr) {
                    *out_log_gain = std::numeric_limits<double>::quiet_NaN();
                }
                return {};  // stale partials would fake energy/peak
            }
            stats = fused_relax_ok_ ? finish_renorm_stats_only()
                                    : finish_renorm_from_staging();
            if (out_log_gain != nullptr) {
                if (!(stats.peak > 0.0)) {
                    *out_log_gain = std::numeric_limits<double>::quiet_NaN();
                    return stats;
                }
                *out_log_gain -= stats.energy * dtau_;
            }
        }
        return stats;
    }

    bool mirror_project_ready() const { return mirror_kernel_ok_; }

    // In-place D2h mirror-sector / axis-parity projection on psi; sx,sy,sz in {-1,0,+1}.
    bool project_mirror(int sx, int sy, int sz) {
        if (!mirror_kernel_ok_ || sx < -1 || sx > 1 || sy < -1 || sy > 1 ||
            sz < -1 || sz > 1) {
            return false;
        }
        wait_async();
        if (ctx_->device_lost) {
            return false;
        }
        if (sx == 0 && sy == 0 && sz == 0) {
            return true;
        }
        const MirrorParams mp{static_cast<std::uint32_t>(cells_),
                              grid_.x.n,
                              grid_.y.n,
                              grid_.z.n,
                              sx,
                              sy,
                              sz,
                              0};
        if (mirror_ubo_.buf == VK_NULL_HANDLE) {
            if (!write_ubo(&mirror_ubo_, &mp, sizeof(mp))) {
                return false;
            }
        } else {
            std::memcpy(mirror_ubo_.mapped, &mp, sizeof(mp));
            vmaFlushAllocation(ctx_->allocator, mirror_ubo_.alloc, 0,
                               VK_WHOLE_SIZE);
        }
        if (mirror_set_ == VK_NULL_HANDLE) {
            mirror_set_ = make_unary_set(mirror_project_, mirror_ubo_,
                                         sizeof(MirrorParams));
            if (mirror_set_ == VK_NULL_HANDLE) {
                return false;
            }
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        barrier_compute_to_compute(shot.cb());
        mirror_project_.bind(shot.cb(), mirror_set_);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        return shot.submit_and_wait(*ctx_);
    }

    // Copy psi into a resident fp32 state buffer and grid-normalize on device.
    // Reuses `reuse_handle` in place when it names a live fp32 state; on
    // failure releases `reuse_handle` (if valid) and returns -1.
    int capture_psi_to_state(int reuse_handle = -1) {
        wait_async();
        if (ctx_->device_lost) {
            if (state_at(reuse_handle) != nullptr) {
                release_state(reuse_handle);
            }
            return -1;
        }
        State* st = state_at(reuse_handle);
        if (st != nullptr && st->is_half) {
            release_state(reuse_handle);
            st = nullptr;
        }
        if (st == nullptr) {
            reuse_handle = create_state_buffer_uninit();
            if (reuse_handle < 0) {
                return -1;
            }
            st = state_at(reuse_handle);
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            release_state(reuse_handle);
            return -1;
        }
        barrier_compute_to_transfer(shot.cb());
        const VkBufferCopy full{0, 0, field_bytes_};
        vkCmdCopyBuffer(shot.cb(), psi_.buf, st->buf.buf, 1, &full);
        barrier_transfer_to_compute(shot.cb());
        if (!shot.submit_and_wait(*ctx_)) {
            release_state(reuse_handle);
            return -1;
        }
        const NormPeak np = normalize_buffer(st->buf);
        if (!np.ok) {
            release_state(reuse_handle);
            return -1;
        }
        return reuse_handle;
    }

    // Reset psi from a host field.
    bool upload_state(const std::vector<std::complex<double>>& psi) {
        return upload_field(psi_, psi);
    }

    // ---- resident states (one int handle space) ---------------------------

    // Upload a CPU state into its own resident fp32 buffer; returns a handle
    // usable with every per-state op, or -1 on failure.
    int create_state_buffer(const std::vector<std::complex<double>>& state) {
        const int handle = create_state_buffer_uninit();
        if (handle < 0) {
            return -1;
        }
        State* st = state_at(handle);
        if (!upload_field(st->buf, state)) {
            release_state(handle);  // recycles the slot and its three sets
            return -1;
        }
        return handle;
    }

    // Free a resident state's buffer. The slot and its (expensive) descriptor
    // sets are RETAINED and the index recycled via free_full_states_ so a
    // synth/release churn doesn't leak them. Contract: the handle is dead
    // after this -- a reused slot may alias a later state (use-after-release
    // is a caller bug).
    void release_state(int handle) {
        State* st = state_at(handle);
        if (st == nullptr) {
            return;
        }
        wait_async();
        vkDeviceWaitIdle(ctx_->device);
        const bool full = !st->is_half && st->inner_set != VK_NULL_HANDLE;
        ctx_->destroy_buffer(&st->buf);  // nulls st->buf -> state_at() == dead
        if (full) {
            free_full_states_.push_back(handle);
        }
    }

    // <state|psi> = sum conj(state)*psi * dV (fp16 states decode to scratch).
    // 0 on failure too: a caller that must tell them apart takes the overload.
    std::complex<double> inner_with_psi(int handle) {
        std::complex<double> c{};
        return inner_with_psi(handle, c) ? c : std::complex<double>{};
    }
    [[nodiscard]] bool inner_with_psi(int handle, std::complex<double>& out) {
        wait_async();  // reads psi: never mid-batch
        State* st = state_at(handle);
        if (st == nullptr) {
            return false;
        }
        VkDescriptorSet set = st->inner_set;
        if (st->is_half) {
            const VkBuffer sbuf = decode(st, 0);
            if (sbuf == VK_NULL_HANDLE) {
                return false;
            }
            const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            arena_.write_buffer(*ctx_, inner_any_set_, 0, storage, psi_.buf);
            arena_.write_buffer(*ctx_, inner_any_set_, 1,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                muln_ubo_.buf, sizeof(MulParams));
            arena_.write_buffer(*ctx_, inner_any_set_, 2, storage,
                                partials_.buf);
            arena_.write_buffer(*ctx_, inner_any_set_, 3, storage, sbuf);
            set = inner_any_set_;
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        inner_.bind(shot.cb(), set);
        vkCmdDispatch(shot.cb(), kGroups, 1, 1);
        record_partials_readback(shot.cb());
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return false;
        }
        double ri[2];
        sum_partials(2, 2, ri);
        out = {ri[0] * cell_volume_, ri[1] * cell_volume_};
        return true;
    }

    // Deflated imaginary-time relax: imaginary Strang body, Gram-Schmidt
    // project-out of every `lower` state (psi -= <phi|psi> phi), renorm.
    // Any failed stage stops the batch and reports no stats.
    RelaxStats relax_deflated_step(const std::vector<int>& lower, int nsteps) {
        wait_async();
        RelaxStats stats;
        if (!relax_tables_ready()) {
            return stats;
        }
        const Kernel& rk = relax_kin_ok_ ? relax_kin_mul_ : damp_;
        const VkDescriptorSet rks =
            relax_kin_ok_ ? relax_kin_1d_set_ : relax_kin_set_;
        for (int s = 0; s < nsteps; ++s) {
            OneShot shot;
            if (!shot.begin_compute(*ctx_)) {
                return {};
            }
            Recorder r{shot.cb(), true};
            run_step_body(r, damp_, relax_half_set_, rk, rks);
            if (!shot.submit_and_wait(*ctx_)) {
                return {};
            }
            for (int h : lower) {
                std::complex<double> c{};
                if (!inner_with_psi(h, c) ||
                    !subtract_projection(h, c.real(), c.imag())) {
                    return {};
                }
            }
            stats = renormalize_and_estimate();
            if (!(stats.peak > 0.0)) {
                return {};
            }
        }
        return stats;
    }

    // psi += (cre + i cim) * state: superposition seeding. fp32 states only.
    // False = psi untouched.
    bool add_state_into_psi(int handle, double cre, double cim) {
        return subtract_projection(handle, -cre, -cim);
    }

    // Persistent scratch state (uninitialized fp32): callers that
    // re-synthesize repeatedly (the MCWF damping path) reuse ONE buffer
    // instead of per-call create + release (release_state device-idles).
    int create_scratch_state() { return create_state_buffer_uninit(); }

    struct McwfTerm {
        const std::vector<double>* u;  // radial table (n_radial entries)
        int l;
        int m;
        double cre;
        double cim;
        double inv_norm;  // 1 / sqrt(cached grid norm2 of the raw synth)
    };

    // psi += sum_s (cre + i cim)_s * (normalized eigenstate s), evaluated
    // fused in ONE dispatch. Same math as the per-state synth/normalize/axpy
    // chain; fp32 rounding differs only by in-register order. inv_norm comes
    // from the caller's cache (the grid norm of a fixed radial table is a
    // constant). False = kernel absent / slot overflow / setup failure: caller
    // falls back to the per-state chain.
    bool mcwf_axpy(const std::vector<McwfTerm>& terms, double h_radial,
                   double rmax, int n_radial) {
        if (!mcwf_kernel_ok_ || terms.empty() ||
            static_cast<int>(terms.size()) > kMcwfSlots || n_radial <= 0) {
            return false;
        }
        wait_async();
        const std::size_t slot = static_cast<std::size_t>(n_radial);
        const VkDeviceSize rbytes =
            static_cast<VkDeviceSize>(kMcwfSlots) * slot * sizeof(float);
        if (mcwf_radial_.buf == VK_NULL_HANDLE ||
            mcwf_radial_bytes_ != rbytes) {
            Buffer next_radial{};
            if (!ctx_->create_device_buffer(rbytes, &next_radial)) {
                return false;
            }
            vkDeviceWaitIdle(ctx_->device);
            ctx_->destroy_buffer(&mcwf_radial_);
            mcwf_radial_ = next_radial;
            mcwf_radial_bytes_ = rbytes;
            if (mcwf_set_ != VK_NULL_HANDLE) {
                arena_.write_buffer(*ctx_, mcwf_set_, 5,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    mcwf_radial_.buf);
            }
        }
        McwfParams mp{};
        mp.n = static_cast<std::uint32_t>(cells_);
        mp.nx = grid_.x.n;
        mp.ny = grid_.y.n;
        mp.n_states = static_cast<std::int32_t>(terms.size());
        mp.box_min[0] = static_cast<float>(grid_.x.xmin);
        mp.box_min[1] = static_cast<float>(grid_.y.xmin);
        mp.box_min[2] = static_cast<float>(grid_.z.xmin);
        mp.cell_h[0] = static_cast<float>(grid_.x.spacing());
        mp.cell_h[1] = static_cast<float>(grid_.y.spacing());
        mp.cell_h[2] = static_cast<float>(grid_.z.spacing());
        mp.n_radial = n_radial;
        mp.h_radial = static_cast<float>(h_radial);
        mp.rmax = static_cast<float>(rmax);
        std::vector<float> slots(static_cast<std::size_t>(kMcwfSlots) * slot,
                                 0.0f);
        for (std::size_t s = 0; s < terms.size(); ++s) {
            const McwfTerm& t = terms[s];
            if (t.u == nullptr || t.inv_norm <= 0.0) {
                return false;
            }
            const std::size_t nsrc = std::min(t.u->size(), slot);
            for (std::size_t j = 0; j < nsrc; ++j) {
                slots[s * slot + j] = static_cast<float>((*t.u)[j]);
            }
            mp.lm[s][0] = t.l;
            mp.lm[s][1] = t.m;
            mp.coef[s][0] = static_cast<float>(t.cre);
            mp.coef[s][1] = static_cast<float>(t.cim);
            mp.coef[s][2] = static_cast<float>(t.inv_norm);
        }
        if (mcwf_ubo_.buf == VK_NULL_HANDLE) {
            if (!write_ubo(&mcwf_ubo_, &mp, sizeof(mp))) {
                return false;
            }
        } else {
            std::memcpy(mcwf_ubo_.mapped, &mp, sizeof(mp));
            vmaFlushAllocation(ctx_->allocator, mcwf_ubo_.alloc, 0,
                               VK_WHOLE_SIZE);
        }
        if (mcwf_set_ == VK_NULL_HANDLE) {
            mcwf_set_ = arena_.allocate(*ctx_, mcwf_.set_layout());
            if (mcwf_set_ == VK_NULL_HANDLE) {
                return false;
            }
            arena_.write_buffer(*ctx_, mcwf_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
            arena_.write_buffer(*ctx_, mcwf_set_, 1,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                mcwf_ubo_.buf, sizeof(McwfParams));
            arena_.write_buffer(*ctx_, mcwf_set_, 5,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                mcwf_radial_.buf);
        }
        if (!ensure_staging(rbytes)) {
            return false;
        }
        std::memcpy(staging_.mapped, slots.data(),
                    static_cast<std::size_t>(rbytes));
        vmaFlushAllocation(ctx_->allocator, staging_.alloc, 0, VK_WHOLE_SIZE);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        const VkBufferCopy up{0, 0, rbytes};
        vkCmdCopyBuffer(shot.cb(), staging_.buf, mcwf_radial_.buf, 1, &up);
        barrier_transfer_to_compute(shot.cb());
        barrier_compute_to_compute(shot.cb());  // psi vs earlier submissions
        mcwf_.bind(shot.cb(), mcwf_set_);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        const bool ok = shot.submit_and_wait(*ctx_);
        return ok;
    }

    // ---- GPU marching cubes (Surface mode) --------------------------------
    // Buffers are TRANSIENT like the relax tables: directors mc_prepare() on
    // Surface entry, release_mc() on exit. Determinism: every emit slot is
    // an integer function of the field (block scan), never of dispatch
    // order -- output is block-major cell-ordered; the vkcheck oracle
    // canonicalizes both sides by triangle centroid.

    bool mc_ready() const { return mc_buffers_ok_; }
    VkBuffer mc_vertex_buffer() const { return mc_vbuf_.buf; }
    VkBuffer mc_indirect_buffer() const { return mc_indirect_.buf; }

    bool mc_prepare(int max_tris) {
        if (!mc_kernel_ok_ || max_tris <= 0) {
            return false;
        }
        if (mc_buffers_ok_ && mc_max_tris_ == max_tris) {
            return true;
        }
        release_mc();
        // One workgroup per 8^3-cell block, dispatched 1D.
        const int nbx = (grid_.x.n - 1 + 7) / 8;
        const int nby = (grid_.y.n - 1 + 7) / 8;
        const int nbz = (grid_.z.n - 1 + 7) / 8;
        mc_nblocks_ = static_cast<std::uint32_t>(nbx * nby * nbz);
        if (mc_nblocks_ == 0 || mc_nblocks_ > 65535) {
            std::fprintf(stderr, "ses_vk: mc block count %u out of range\n",
                         mc_nblocks_);
            return false;
        }
        // Tables SSBO, uploaded from ses.mc.tables (single source of
        // truth with the CPU oracle). Layout contract: see kMcEdgeOff etc.
        std::vector<std::int32_t> tab(kMcTableInts, 0);
        for (int c = 0; c < kMcCases; ++c) {
            tab[static_cast<std::size_t>(kMcEdgeOff + c)] =
                ses::mc::kEdgeTable[c];
            int count = 0;
            for (int t = 0; t < kMcTriStride; ++t) {
                tab[static_cast<std::size_t>(kMcTriOff + c * kMcTriStride +
                                             t)] = ses::mc::kTriTable[c][t];
                if (ses::mc::kTriTable[c][t] != -1 && t % 3 == 0) {
                    ++count;
                }
            }
            tab[static_cast<std::size_t>(kMcCountOff + c)] = count;
        }
        const VkDeviceSize den_bytes = cells_ * sizeof(float);
        const VkDeviceSize blk_bytes = mc_nblocks_ * sizeof(std::uint32_t);
        const VkDeviceSize vb_bytes =
            static_cast<VkDeviceSize>(max_tris) * 27u * sizeof(float);
        if (!ctx_->create_device_buffer(den_bytes, &mc_den_) ||
            !ctx_->create_device_buffer(tab.size() * sizeof(std::int32_t),
                                        &mc_tables_) ||
            !ctx_->create_device_buffer(blk_bytes, &mc_block_sums_) ||
            !ctx_->create_device_buffer(blk_bytes, &mc_block_offsets_) ||
            // vbuf + indirect are written on the compute queue (mc_emit) and
            // read on the graphics queue (vertex / draw-indirect): CONCURRENT
            // so no queue-family ownership transfer is needed.
            !ctx_->create_device_buffer(vb_bytes, &mc_vbuf_,
                                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                        /*share_across_queues=*/true) ||
            !ctx_->create_device_buffer(6 * sizeof(std::uint32_t),
                                        &mc_indirect_,
                                        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                        /*share_across_queues=*/true)) {
            release_mc();
            return false;
        }
        if (!upload_raw(mc_tables_, tab.data(),
                        tab.size() * sizeof(std::int32_t))) {
            release_mc();
            return false;
        }
        McParams mp{};
        mp.npts[0] = grid_.x.n;
        mp.npts[1] = grid_.y.n;
        mp.npts[2] = grid_.z.n;
        mp.nblk[0] = nbx;
        mp.nblk[1] = nby;
        mp.nblk[2] = nbz;
        mp.box_min[0] = static_cast<float>(grid_.x.xmin);
        mp.box_min[1] = static_cast<float>(grid_.y.xmin);
        mp.box_min[2] = static_cast<float>(grid_.z.xmin);
        mp.cell_h[0] = static_cast<float>(grid_.x.spacing());
        mp.cell_h[1] = static_cast<float>(grid_.y.spacing());
        mp.cell_h[2] = static_cast<float>(grid_.z.spacing());
        mp.iso = 0.0f;  // rewritten by every mc_extract
        mp.max_tris = max_tris;
        const McScanParams sp{static_cast<std::int32_t>(mc_nblocks_),
                              max_tris, 0, 0};
        if ((mc_ubo_.buf == VK_NULL_HANDLE &&
             !write_ubo(&mc_ubo_, &mp, sizeof(mp))) ||
            (mc_scan_ubo_.buf == VK_NULL_HANDLE &&
             !write_ubo(&mc_scan_ubo_, &sp, sizeof(sp)))) {
            release_mc();
            return false;
        }
        std::memcpy(mc_ubo_.mapped, &mp, sizeof(mp));
        std::memcpy(mc_scan_ubo_.mapped, &sp, sizeof(sp));
        vmaFlushAllocation(ctx_->allocator, mc_ubo_.alloc, 0, VK_WHOLE_SIZE);
        vmaFlushAllocation(ctx_->allocator, mc_scan_ubo_.alloc, 0,
                           VK_WHOLE_SIZE);
        // Sets are allocated once and re-pointed on re-prepare (arena sets
        // are never freed individually -- the relax-table pattern).
        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (mc_den_set_ == VK_NULL_HANDLE) {
            mc_den_set_ = arena_.allocate(*ctx_, mc_density_.set_layout());
            mc_classify_set_ =
                arena_.allocate(*ctx_, mc_classify_.set_layout());
            mc_scan_set_ = arena_.allocate(*ctx_, mc_scan_.set_layout());
            mc_emit_set_ = arena_.allocate(*ctx_, mc_emit_.set_layout());
            if (mc_den_set_ == VK_NULL_HANDLE ||
                mc_classify_set_ == VK_NULL_HANDLE ||
                mc_scan_set_ == VK_NULL_HANDLE ||
                mc_emit_set_ == VK_NULL_HANDLE) {
                mc_den_set_ = VK_NULL_HANDLE;
                mc_classify_set_ = VK_NULL_HANDLE;
                mc_scan_set_ = VK_NULL_HANDLE;
                mc_emit_set_ = VK_NULL_HANDLE;
                release_mc();
                return false;
            }
        }
        arena_.write_buffer(*ctx_, mc_den_set_, 0, storage, psi_.buf);
        arena_.write_buffer(*ctx_, mc_den_set_, 1, storage, mc_den_.buf);
        arena_.write_buffer(*ctx_, mc_den_set_, 2, uniform, muln_ubo_.buf,
                            sizeof(MulParams));
        arena_.write_buffer(*ctx_, mc_classify_set_, 0, storage, mc_den_.buf);
        arena_.write_buffer(*ctx_, mc_classify_set_, 1, storage,
                            mc_tables_.buf);
        arena_.write_buffer(*ctx_, mc_classify_set_, 2, storage,
                            mc_block_sums_.buf);
        arena_.write_buffer(*ctx_, mc_classify_set_, 3, uniform, mc_ubo_.buf,
                            sizeof(McParams));
        arena_.write_buffer(*ctx_, mc_scan_set_, 0, storage,
                            mc_block_sums_.buf);
        arena_.write_buffer(*ctx_, mc_scan_set_, 1, storage,
                            mc_block_offsets_.buf);
        arena_.write_buffer(*ctx_, mc_scan_set_, 2, storage,
                            mc_indirect_.buf);
        arena_.write_buffer(*ctx_, mc_scan_set_, 3, uniform,
                            mc_scan_ubo_.buf, sizeof(McScanParams));
        arena_.write_buffer(*ctx_, mc_emit_set_, 0, storage, mc_den_.buf);
        arena_.write_buffer(*ctx_, mc_emit_set_, 1, storage, mc_tables_.buf);
        arena_.write_buffer(*ctx_, mc_emit_set_, 2, storage,
                            mc_block_offsets_.buf);
        arena_.write_buffer(*ctx_, mc_emit_set_, 3, storage, mc_vbuf_.buf);
        arena_.write_buffer(*ctx_, mc_emit_set_, 4, storage, psi_.buf);
        arena_.write_buffer(*ctx_, mc_emit_set_, 5, uniform, mc_ubo_.buf,
                            sizeof(McParams));
        arena_.write_buffer(*ctx_, mc_emit_set_, 6, storage,
                            mc_block_sums_.buf);
        mc_max_tris_ = max_tris;
        mc_buffers_ok_ = true;
        return true;
    }

    void release_mc() {
        if (mc_den_.buf == VK_NULL_HANDLE && mc_vbuf_.buf == VK_NULL_HANDLE) {
            return;
        }
        wait_async();
        vkDeviceWaitIdle(ctx_->device);  // the render may still read mc_vbuf_
        ctx_->destroy_buffer(&mc_den_);
        ctx_->destroy_buffer(&mc_tables_);
        ctx_->destroy_buffer(&mc_block_sums_);
        ctx_->destroy_buffer(&mc_block_offsets_);
        ctx_->destroy_buffer(&mc_vbuf_);
        ctx_->destroy_buffer(&mc_indirect_);
        mc_buffers_ok_ = false;
        mc_max_tris_ = 0;
    }

    // Extract the |psi|^2 isosurface at `iso` into the vertex buffer; one
    // fenced submission (waits any async physics batch first -- reads psi).
    // Returns the clamped triangle count, < 0 on failure.
    int mc_extract(double iso) {
        if (!mc_buffers_ok_) {
            return -1;
        }
        wait_async();
        // Per-call iso: rewrite the UBO between fenced submissions (the
        // scale-UBO precedent).
        McParams* mp = static_cast<McParams*>(mc_ubo_.mapped);
        mp->iso = static_cast<float>(iso);
        vmaFlushAllocation(ctx_->allocator, mc_ubo_.alloc, 0, VK_WHOLE_SIZE);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return -1;
        }
        Recorder r{shot.cb(), true};
        barrier_compute_to_compute(shot.cb());  // psi vs earlier submissions
        r.dispatch(mc_density_, mc_den_set_, mul_groups_);
        r.dispatch(mc_classify_, mc_classify_set_, mc_nblocks_);
        r.dispatch(mc_scan_, mc_scan_set_, 1);
        r.dispatch(mc_emit_, mc_emit_set_, mc_nblocks_);
        // Make the mc writes available: mc_vbuf_ (vertex fetch) and mc_indirect_
        // (draw-indirect + the readback below) are read on the GRAPHICS queue
        // later. A compute-queue barrier cannot name graphics stages
        // (VERTEX_ATTRIBUTE_INPUT is invalid here), so make the writes broadly
        // available (ALL_COMMANDS + MEMORY_READ) and let the fence + CONCURRENT
        // sharing carry cross-queue visibility.
        VkBufferMemoryBarrier2 bmb[2]{};
        const VkBuffer bufs[2] = {mc_vbuf_.buf, mc_indirect_.buf};
        for (int i = 0; i < 2; ++i) {
            bmb[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            bmb[i].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bmb[i].srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
            bmb[i].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            bmb[i].dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
            bmb[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmb[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmb[i].buffer = bufs[i];
            bmb[i].size = VK_WHOLE_SIZE;
        }
        VkDependencyInfo dep{};
        dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.bufferMemoryBarrierCount = 2;
        dep.pBufferMemoryBarriers = bmb;
        vkCmdPipelineBarrier2(shot.cb(), &dep);
        record_buffer_readback(shot.cb(), mc_indirect_,
                               6 * sizeof(std::uint32_t));
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return -1;
        }
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const std::uint32_t* draw =
            static_cast<const std::uint32_t*>(staging_.mapped);
        if (draw[kMcRawIdx] > draw[kMcClampedIdx] && !mc_overflow_warned_) {
            mc_overflow_warned_ = true;
            std::fprintf(stderr,
                         "ses_vk: mc surface clamped (%u > %u tris)\n",
                         draw[kMcRawIdx], draw[kMcClampedIdx]);
        }
        return static_cast<int>(draw[kMcClampedIdx]);
    }

    // vkcheck readback: the first tri_count triangles as interleaved floats
    // (pos3 normal3 color3 per vertex).
    bool mc_read_vertices(std::vector<float>& out, int tri_count) {
        if (!mc_buffers_ok_ || tri_count < 0) {
            return false;
        }
        wait_async();
        const VkDeviceSize bytes =
            static_cast<VkDeviceSize>(tri_count) * 27u * sizeof(float);
        if (bytes == 0) {
            out.clear();
            return true;
        }
        if (!ensure_staging(bytes)) {
            return false;
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        record_buffer_readback(shot.cb(), mc_vbuf_, bytes);
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return false;
        }
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const float* p = static_cast<const float*>(staging_.mapped);
        out.assign(p, p + static_cast<std::size_t>(tri_count) * 27u);
        return true;
    }

    // Re-synthesize into an existing fp32 state buffer (see scratch note).
    // Result handle: the SAME handle on success, -1 on failure.
    SynthResult synthesize_state_over(int handle,
                                      const std::vector<double>& u, int l,
                                      int m, double h_radial, double rmax,
                                      int n_radial) {
        SynthResult res;
        State* st = state_at(handle);
        if (st == nullptr || st->is_half) {
            return res;
        }
        if (!synthesize_into_buffer(st->buf, u, l, m, h_radial, rmax,
                                    n_radial, &res.peak, &res.norm2)) {
            return res;
        }
        res.handle = handle;
        return res;
    }

    // psi <- src (bitwise; the quantum-jump collapse path). fp32 states only.
    void copy_into_psi(int handle) {
        wait_async();
        State* st = state_at(handle);
        if (st == nullptr || st->is_half) {
            return;
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return;
        }
        copy_.bind(shot.cb(), st->copy_set);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        shot.submit_and_wait(*ctx_);
    }

private:
    // Forward declaration must match the definition's access (clang enforces
    // [class.access.spec]; the definition lives in the private section).
    struct Recorder;

    // psi <- psi * mask: the absorbing-boundary damp, recorded once PER STEP
    // so the absorption rate cannot depend on how steps are batched.
    void record_absorb(Recorder& r, bool absorb) {
        if (absorb && damp_set_ != VK_NULL_HANDLE) {
            r.dispatch(damp_, damp_set_, mul_groups_);
        }
    }

    // Strang batch, interior FULL kicks:
    // e^{-iVdt/2} (kin e^{-iVdt})^{n-1} kin e^{-iVdt/2} -- product identical to
    // per-step half-kick pairs, one pass fewer per step. With absorb the mask
    // rides each trailing kick (diagonal factors commute; rate unchanged);
    // else separate passes. after_kin(s) records between step s's kinetic body
    // and its closing kick: position-diagonal factors and |psi|^2 reads only.
    template <class AfterKin>
    void record_strang_batch(Recorder& r, int nsteps, bool absorb,
                             const AfterKin& after_kin) {
        if (nsteps <= 0) {
            return;
        }
        const bool fuse = absorb && pd_half_set_ != VK_NULL_HANDLE;
        r.dispatch(half_mul_, halfv_set_, mul_groups_);
        for (int s = 0; s < nsteps; ++s) {
            record_kin_body(r);
            after_kin(s);
            const bool last = s + 1 == nsteps;
            if (fuse) {
                r.dispatch(phase_damp_, last ? pd_half_set_ : pd_full_set_,
                           mul_groups_);
            } else {
                r.dispatch(half_mul_, last ? halfv_set_ : fullv_set_,
                           mul_groups_);
                record_absorb(r, absorb);
            }
        }
    }

    // Record the real-time batch tail: the psi -> volume bridge into an
    // ALREADY-recording command buffer. Returns whether it recorded (the
    // caller flips the ping-pong at its host-observed completion point).
    bool record_bridge_tail(VkCommandBuffer cb, bool bridge) {
        // volume_ready_ (not ensure_volume): lazy creation submits its own
        // OneShot, which must never run while THIS cb is recording (the
        // shared OneShot pool would be reset under it). The first bridge
        // always goes through write_psi_to_volume, which creates the volume
        // outside any recording.
        if (bridge && volume_ready_) {
            barrier_compute_to_compute(cb);
            transition_volume(cb, vol_write_, VK_IMAGE_LAYOUT_GENERAL);
            bridge_store_.bind(cb, store_set_[vol_write_]);
            vkCmdDispatch(cb, mul_groups_, 1, 1);
            transition_volume(cb, vol_write_,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            record_flow_velocity(cb);  // fp32 v from the same psi snapshot
            return true;
        }
        return false;
    }

public:
    NormPeak norm_and_peak() {
        wait_async();
        NormPeak out;
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return out;
        }
        barrier_compute_to_compute(shot.cb());
        norm_.bind(shot.cb(), norm_set_);
        vkCmdDispatch(shot.cb(), kGroups, 1, 1);
        record_partials_readback(shot.cb());
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return out;
        }
        out = sum_norm_partials();
        out.sum *= cell_volume_;
        out.ok = true;
        return out;
    }

    // ---- SSBO -> 3D volume texture bridge (the renderer feed) -----------
    // The RG16F display volume (re, im): the last COMPLETED bridge write.
    // NULL until the first write (the renderer falls back).
    VkImage volume_image() {
        return vol_display_ >= 0 ? volume_[vol_display_].img : VK_NULL_HANDLE;
    }
    VkImageView volume_view() {
        return vol_display_ >= 0 ? volume_[vol_display_].view : VK_NULL_HANDLE;
    }
    // The low-res fp32-computed Bohmian velocity field (last completed bridge).
    VkImageView flow_velocity_view() {
        return (flow_vel_ok_ && vol_display_ >= 0) ? flow_vel_[vol_display_].view
                                                   : VK_NULL_HANDLE;
    }

    // Uniform B (a.u.) of the flow read-out; 0 until set. The caller keeps it
    // equal to the field magnetic_step propagates; the next bridge sees it.
    void set_flow_magnetic_field(const ses::Vec3d& b) {
        wait_async();  // the batch's bridge tail may still read the UBO
        flow_b_ = b;
        if (flow_vel_ubo_.buf == VK_NULL_HANDLE) {
            return;  // ensure_volume stages it
        }
        const FlowVelParams fvp = flow_vel_params();
        std::memcpy(flow_vel_ubo_.mapped, &fvp, sizeof(fvp));
        vmaFlushAllocation(ctx_->allocator, flow_vel_ubo_.alloc, 0,
                           VK_WHOLE_SIZE);
    }

    // Raw rgba16f texels of the displayed velocity volume (check only).
    bool readback_flow_velocity(std::vector<std::uint16_t>& out) {
        wait_async();
        if (!flow_vel_ok_ || vol_display_ < 0) {
            return false;
        }
        const std::uint32_t m = static_cast<std::uint32_t>(flow_vel_m_);
        const std::size_t halves = std::size_t{4} * m * m * m;
        if (!ensure_staging(halves * sizeof(std::uint16_t))) {
            return false;
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        const VkImage img = flow_vel_[vol_display_].img;
        const VkImageLayout resting = flow_vel_layout_[vol_display_];
        image_layout_barrier(shot.cb(), img, resting,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy down{};
        down.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        down.imageExtent = {m, m, m};
        vkCmdCopyImageToBuffer(shot.cb(), img,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               staging_.buf, 1, &down);
        image_layout_barrier(shot.cb(), img,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, resting,
                             VK_PIPELINE_STAGE_2_TRANSFER_BIT, 0,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_READ_BIT);
        barrier_transfer_to_host(shot.cb());
        if (!shot.submit_and_wait(*ctx_)) {
            return false;
        }
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const std::uint16_t* p =
            static_cast<const std::uint16_t*>(staging_.mapped);
        out.assign(p, p + halves);
        return true;
    }

    // Copy psi into the write volume (imageStore, one texel per cell). The
    // engine OWNS the layout round-trip: the store runs in GENERAL, then the
    // image is handed to SHADER_READ_ONLY_OPTIMAL -- the layout the
    // renderer's sampled-image descriptors declare for it. Nobody else may
    // transition these images.
    bool write_psi_to_volume() {
        // Immediate flip below: drain any in-flight async batch first, or a
        // caller inside the async-pending window (Key-R reseed) double-flips
        // and the renderer samples the stale pre-reset cloud for a frame.
        wait_async();
        if (!ensure_volume()) {
            return false;
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        barrier_compute_to_compute(shot.cb());  // psi vs prior compute
        transition_volume(shot.cb(), vol_write_, VK_IMAGE_LAYOUT_GENERAL);
        bridge_store_.bind(shot.cb(), store_set_[vol_write_]);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        transition_volume(shot.cb(), vol_write_,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        record_flow_velocity(shot.cb());
        if (!shot.submit_and_wait(*ctx_)) {
            return false;  // nothing written: keep the display volume
        }
        flip_volume();
        return true;
    }

    // psi -> volume -> scratch SSBO -> host; the RG16F texel quantizes, so
    // the check compares against CPU-side fp16 round-to-nearest (check only).
    bool bridge_roundtrip(std::vector<float>& out) {
        if (!write_psi_to_volume()) {
            return false;
        }
        if (scratch_bridge_.buf == VK_NULL_HANDLE) {
            if (!ctx_->create_device_buffer(field_bytes_, &scratch_bridge_)) {
                return false;
            }
            for (int i = 0; i < 2; ++i) {
                load_set_[i] = arena_.allocate(*ctx_, bridge_load_.set_layout());
                if (load_set_[i] == VK_NULL_HANDLE) {
                    return false;
                }
                arena_.write_buffer(*ctx_, load_set_[i], 0,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    scratch_bridge_.buf);
                arena_.write_image(*ctx_, load_set_[i], 1, volume_[i].view);
                arena_.write_buffer(*ctx_, load_set_[i], 2,
                                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                    bridge_ubo_.buf, sizeof(BridgeParams));
            }
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        barrier_compute_to_compute(shot.cb());  // image written by the store
        transition_volume(shot.cb(), vol_display_,
                          VK_IMAGE_LAYOUT_GENERAL);  // imageLoad
        bridge_load_.bind(shot.cb(), load_set_[vol_display_]);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        record_buffer_readback(shot.cb(), scratch_bridge_, field_bytes_);
        transition_volume(shot.cb(), vol_display_,
                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return false;
        }
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const float* p = static_cast<const float*>(staging_.mapped);
        out.assign(p, p + 2 * cells_);
        return true;
    }

    // ---- semiclassical radiation (Ehrenfest mean force) -----------------
    // Arm mean_force. The kernel takes periodic central differences of the
    // LIVE propagation potential v_buf_ in-shader -- no gradient field and no
    // second copy of V: set_potential, the two-center rebuild and its per-kick
    // schedule are all seen by the next read (a copy went stale as soon as
    // the H2+ nuclei turned). Idempotent.
    bool enable_mean_force() {
        if (force_set_ == VK_NULL_HANDLE) {
            struct alignas(16) ForceParams {
                std::uint32_t n, nx, ny, nz;
                float inv_2h[4];
            };
            const ForceParams fp{
                static_cast<std::uint32_t>(cells_),
                static_cast<std::uint32_t>(grid_.x.n),
                static_cast<std::uint32_t>(grid_.y.n),
                static_cast<std::uint32_t>(grid_.z.n),
                {static_cast<float>(1.0 / (2.0 * grid_.x.spacing())),
                 static_cast<float>(1.0 / (2.0 * grid_.y.spacing())),
                 static_cast<float>(1.0 / (2.0 * grid_.z.spacing())), 0.0f}};
            // Each piece is created once, so a retry after a partial failure
            // neither leaks nor reports ready without a descriptor set.
            if ((force_partials_.buf == VK_NULL_HANDLE &&
                 !ctx_->create_device_buffer(4 * kGroups * sizeof(float),
                                             &force_partials_)) ||
                (force_ubo_.buf == VK_NULL_HANDLE &&
                 !write_ubo(&force_ubo_, &fp, sizeof(fp)))) {
                return false;
            }
            const VkDescriptorSet set = arena_.allocate(*ctx_, force_.set_layout());
            if (set == VK_NULL_HANDLE) {
                return false;
            }
            force_set_ = set;
            const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            arena_.write_buffer(*ctx_, force_set_, 0, storage, psi_.buf);
            arena_.write_buffer(*ctx_, force_set_, 1,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                force_ubo_.buf, sizeof(ForceParams));
            arena_.write_buffer(*ctx_, force_set_, 2, storage,
                                force_partials_.buf);
            arena_.write_buffer(*ctx_, force_set_, 4, storage, v_buf_.buf);
        }
        return true;
    }

    // <grad V> = sum |psi|^2 grad V * dV over v_buf_; zero until
    // enable_mean_force(). Equals the dipole acceleration only at B = 0 with no
    // laser: the <v> x B and E(t) terms never enter v_buf_.
    ses::Vec3d mean_force() {
        wait_async();  // reads psi: never mid-batch
        if (force_set_ == VK_NULL_HANDLE) {
            return ses::Vec3d{};
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return ses::Vec3d{};
        }
        force_.bind(shot.cb(), force_set_);
        vkCmdDispatch(shot.cb(), kGroups, 1, 1);
        record_buffer_readback(shot.cb(), force_partials_,
                               4 * kGroups * sizeof(float));
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return ses::Vec3d{};
        }
        double g3[3];
        sum_partials(4, 3, g3);
        return ses::Vec3d{g3[0] * cell_volume_, g3[1] * cell_volume_,
                          g3[2] * cell_volume_};
    }

    // ---- Ehrenfest rigid rotor (H2+ rotor scene) -------------------------
    // CONTRACT: vkcheck engine_two_center_potential / engine_two_center_forces
    // (CPU oracle: ses::regularized_coulomb_potential, ses::rotor_torque).

    // Rebuild the R32 potential IN PLACE as the two-center regularized
    // Coulomb of unit charges at +-(R/2) n, sampled exactly like the CPU
    // builder; half_mul reads V live, so nothing else follows. One submission.
    bool set_two_center_potential(double R, ses::Vec3d n) {
        wait_async();  // the batch's half_mul reads V live
        if (!ensure_two_center()) {
            return false;
        }
        stage_two_center(R, n);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        two_center_k_.bind(shot.cb(), tc_pot_set_, 0);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        barrier_compute_to_compute(shot.cb());
        const bool ok = shot.submit_and_wait(*ctx_);
        return ok;
    }

    // Arm the NEXT step batch to rebuild V at every kick from these axes
    // (axes[s] closes step s; the batch length must match). Inside a batch the
    // nuclei keep turning; a frozen V biases J by ~+0.2 hbar per quarter turn
    // at 16 steps (RotorEhrenfest contract). CONTRACT: vkcheck
    // engine_two_center_rotating_batch.
    bool set_two_center_schedule(double R, const std::vector<ses::Vec3d>& axes) {
        wait_async();  // the slot UBO may still feed an in-flight batch
        tc_sched_count_ = 0;
        if (axes.empty()) {
            return true;
        }
        const int n = static_cast<int>(axes.size());
        if (!ensure_two_center() || !ensure_two_center_slots(n)) {
            return false;
        }
        char* slots = static_cast<char*>(tc_sched_ubo_.mapped);
        for (int s = 0; s < n; ++s) {
            const TwoCenterParams p =
                two_center_params(R, axes[static_cast<std::size_t>(s)]);
            std::memcpy(slots + static_cast<std::size_t>(s) * ubo_slot_stride_, &p,
                        sizeof(p));
        }
        vmaFlushAllocation(ctx_->allocator, tc_sched_ubo_.alloc, 0,
                           VK_WHOLE_SIZE);
        tc_sched_count_ = n;
        return true;
    }

    // Per-nucleus Ehrenfest forces F_k = <psi| grad V_k |psi> with the analytic
    // band-limited gradient (ses::coulomb_mean_force, CPU-identical): the exact
    // -dE/dc; the orientation torque is (R/2) n x (F1 - F2). ok = false on any
    // failure.
    struct NuclearForces {
        ses::Vec3d f1;
        ses::Vec3d f2;
        bool ok = false;
    };
    NuclearForces two_center_forces(double R, ses::Vec3d n) {
        wait_async();  // the forces read psi
        NuclearForces out;
        if (!ensure_two_center()) {
            return out;
        }
        stage_two_center(R, n);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return out;
        }
        tc_force_k_.bind(shot.cb(), tc_force_set_);
        vkCmdDispatch(shot.cb(), kGroups, 1, 1);
        record_buffer_readback(shot.cb(), tc_partials_,
                               8 * kGroups * sizeof(float));
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return out;
        }
        double p[7];
        sum_partials(8, 7, p);  // {F1.xyz, pad, F2.xyz}
        out.f1 = cell_volume_ * ses::Vec3d{p[0], p[1], p[2]};
        out.f2 = cell_volume_ * ses::Vec3d{p[4], p[5], p[6]};
        out.ok = true;
        return out;
    }

    // ---- orbital synthesis ----------------------------------------------
    // psi <- normalized (u(|r|)/|r|) Y_lm, synthesized on the GPU from the
    // radial table u_nl(r). h_radial = rmax/(n_radial+1).
    bool synthesize_into_psi(const std::vector<double>& u, int l, int m,
                             double h_radial, double rmax, int n_radial) {
        wait_async();
        return synthesize_into_buffer(psi_, u, l, m, h_radial, rmax, n_radial);
    }

    // Synthesize a normalized fp32 eigenstate into its OWN resident state
    // buffer (the atlas path; psi is untouched); the result carries the
    // handle plus the peak/norm2 report.
    SynthResult synthesize_state(const std::vector<double>& u, int l, int m,
                                 double h_radial, double rmax, int n_radial) {
        SynthResult res;
        const int handle = create_state_buffer_uninit();
        if (handle < 0) {
            return res;
        }
        State* st = state_at(handle);
        if (!synthesize_into_buffer(st->buf, u, l, m, h_radial, rmax,
                                    n_radial, &res.peak, &res.norm2)) {
            release_state(handle);  // recycles the slot and its three sets
            return res;
        }
        res.handle = handle;
        return res;
    }

    // Synthesize + normalize in fp32 (the tested path), then pack to fp16
    // storage (cells uints, half the footprint); the result handle is fp16.
    // Consumers unpack fp16 to scratch on demand (decode-on-use).
    SynthResult synthesize_state_half(const std::vector<double>& u, int l,
                                      int m, double h_radial, double rmax,
                                      int n_radial) {
        SynthResult res;
        if (!ensure_fp16()) {
            return res;
        }
        struct ScopedBuffer {
            DeviceContext* ctx;
            Buffer* buf;
            ~ScopedBuffer() {
                if (buf != nullptr) {
                    ctx->destroy_buffer(buf);
                }
            }
            void release() noexcept { buf = nullptr; }
        };
        Buffer tmp{};
        if (!ctx_->create_device_buffer(field_bytes_, &tmp)) {
            return res;
        }
        ScopedBuffer tmp_guard{ctx_, &tmp};
        if (!synthesize_into_buffer(tmp, u, l, m, h_radial, rmax, n_radial,
                                    &res.peak, &res.norm2)) {
            return res;
        }
        State st;
        st.is_half = true;
        if (!ctx_->create_device_buffer(cells_ * sizeof(std::uint32_t),
                                        &st.buf)) {
            return res;
        }
        ScopedBuffer st_guard{ctx_, &st.buf};
        // pack tmp(fp32, binding 0) -> st.buf(fp16, binding 6).
        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        arena_.write_buffer(*ctx_, pack_set_, 0, storage, tmp.buf);
        arena_.write_buffer(*ctx_, pack_set_, 6, storage, st.buf.buf);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return res;
        }
        barrier_compute_to_compute(shot.cb());
        pack_.bind(shot.cb(), pack_set_);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        const bool packed = shot.submit_and_wait(*ctx_);
        ctx_->destroy_buffer(&tmp);
        tmp_guard.release();
        if (!packed) {
            return res;
        }
        states_.push_back(st);
        st_guard.release();
        res.handle = static_cast<int>(states_.size()) - 1;
        return res;
    }

    // <to| r |from> = sum conj(to)*(x,y,z)*from * dV from two resident
    // states (fp32, or fp16 decoded to scratch), component-wise complex.
    ses::DipoleMatrixElement dipole_between(int to_h, int from_h) {
        wait_async();
        State* to = state_at(to_h);
        State* from = state_at(from_h);
        if (to == nullptr || from == nullptr || !ensure_dipole()) {
            return {};
        }
        VkBuffer to_buf = decode(to, 0);
        VkBuffer from_buf = decode(from, 1);
        if (to_buf == VK_NULL_HANDLE || from_buf == VK_NULL_HANDLE) {
            return {};
        }
        DipoleParams dp{};
        dp.n = static_cast<std::uint32_t>(cells_);
        dp.nx = grid_.x.n;
        dp.ny = grid_.y.n;
        dp.box_min[0] = static_cast<float>(grid_.x.xmin);
        dp.box_min[1] = static_cast<float>(grid_.y.xmin);
        dp.box_min[2] = static_cast<float>(grid_.z.xmin);
        dp.cell_h[0] = static_cast<float>(grid_.x.spacing());
        dp.cell_h[1] = static_cast<float>(grid_.y.spacing());
        dp.cell_h[2] = static_cast<float>(grid_.z.spacing());
        std::memcpy(dipole_ubo_.mapped, &dp, sizeof(dp));
        vmaFlushAllocation(ctx_->allocator, dipole_ubo_.alloc, 0,
                           VK_WHOLE_SIZE);
        // The shared set is re-pointed per call (all submissions fence-wait,
        // so the set is never in flight when rewritten).
        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        arena_.write_buffer(*ctx_, dipole_set_, 0, storage, to_buf);
        arena_.write_buffer(*ctx_, dipole_set_, 3, storage, from_buf);

        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return {};
        }
        dipole_.bind(shot.cb(), dipole_set_);
        vkCmdDispatch(shot.cb(), kGroups, 1, 1);
        record_buffer_readback(shot.cb(), dipole_partials_,
                               6 * kGroups * sizeof(float));
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return {};
        }
        double d6[6];
        sum_partials(6, 6, d6);
        return ses::DipoleMatrixElement{
            std::complex<double>{d6[0] * cell_volume_, d6[1] * cell_volume_},
            std::complex<double>{d6[2] * cell_volume_, d6[3] * cell_volume_},
            std::complex<double>{d6[4] * cell_volume_, d6[5] * cell_volume_}};
    }

    // ---- orbital-free angular projection --------------------------------
    // Upload the static counting-sort geometry (ses::build_radial_bin_index)
    // and allocate g_lm[ncomp*nr]. Re-entrant (the relax-table pattern): a
    // re-call drops the previous buffers and re-points the once-allocated set.
    bool set_projection_index(const std::vector<std::uint32_t>& sorted_cell,
                              const std::vector<std::uint32_t>& bin_off,
                              int n_radial, double h_radial, int l_max) {
        // project_deposit.comp writes ALL kDepositComps (l = 0..5) components
        // per bin whatever l_max the caller wants to read back, so the buffer
        // is sized for the kernel, not the request (l_max = 3 on the trap
        // scene would otherwise overflow it by 20 components x nr on device).
        constexpr int kDepositComps = 36;
        if (l_max < 0 || (l_max + 1) * (l_max + 1) > kDepositComps ||
            n_radial <= 0 || !(h_radial > 0.0) || sorted_cell.empty() ||
            bin_off.size() < static_cast<std::size_t>(n_radial) + 1u) {
            return false;
        }
        // project_deposit.comp indexes sorted_cell and psi unchecked.
        const auto bins_end = bin_off.begin() + n_radial + 1;
        if (bin_off.front() != 0 || !std::is_sorted(bin_off.begin(), bins_end) ||
            *(bins_end - 1) > sorted_cell.size() ||
            *std::max_element(sorted_cell.begin(), sorted_cell.end()) >=
                cells_) {
            return false;
        }
        wait_async();
        proj_ok_ = false;  // a failed re-call must not leave the set on freed buffers
        proj_valid_ = false;  // the last deposit belongs to the old index
        proj_nr_ = n_radial;
        proj_ncomp_ = (l_max + 1) * (l_max + 1);
        proj_h_radial_ = h_radial;
        const VkDeviceSize glm_bytes =
            2ull * kDepositComps * proj_nr_ * sizeof(float);
        const ProjectParams pp0{};
        Buffer next_sorted{};
        Buffer next_binoff{};
        Buffer next_glm{};
        if (!ctx_->create_device_buffer(
                sorted_cell.size() * sizeof(std::uint32_t), &next_sorted) ||
            !ctx_->create_device_buffer(bin_off.size() * sizeof(std::uint32_t),
                                        &next_binoff) ||
            !ctx_->create_device_buffer(glm_bytes, &next_glm) ||
            (proj_ubo_.buf == VK_NULL_HANDLE &&
             !write_ubo(&proj_ubo_, &pp0, sizeof(pp0)))) {
            ctx_->destroy_buffer(&next_sorted);
            ctx_->destroy_buffer(&next_binoff);
            ctx_->destroy_buffer(&next_glm);
            return false;
        }
        if (proj_sorted_buf_.buf != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(ctx_->device);
            ctx_->destroy_buffer(&proj_sorted_buf_);
            ctx_->destroy_buffer(&proj_binoff_buf_);
            ctx_->destroy_buffer(&glm_buf_);
        }
        proj_sorted_buf_ = next_sorted;
        proj_binoff_buf_ = next_binoff;
        glm_buf_ = next_glm;
        if (!upload_raw(proj_sorted_buf_, sorted_cell.data(),
                        sorted_cell.size() * sizeof(std::uint32_t)) ||
            !upload_raw(proj_binoff_buf_, bin_off.data(),
                        bin_off.size() * sizeof(std::uint32_t))) {
            return false;
        }
        if (proj_set_ == VK_NULL_HANDLE) {
            proj_set_ = arena_.allocate(*ctx_, project_.set_layout());
            if (proj_set_ == VK_NULL_HANDLE) {
                return false;
            }
        }
        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        arena_.write_buffer(*ctx_, proj_set_, 0, storage, psi_.buf);
        arena_.write_buffer(*ctx_, proj_set_, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, proj_ubo_.buf,
                            sizeof(ProjectParams));
        arena_.write_buffer(*ctx_, proj_set_, 6, storage, proj_sorted_buf_.buf);
        arena_.write_buffer(*ctx_, proj_set_, 7, storage, proj_binoff_buf_.buf);
        arena_.write_buffer(*ctx_, proj_set_, 8, storage, glm_buf_.buf);
        proj_ok_ = true;
        return true;
    }

    // Deposit psi -> g_lm (ONE grid pass, independent of state count), read
    // back to glm_host_ as double. Then call project_amplitude per state.
    // False = no deposit (no index, staging, begin, submit): every amplitude
    // reads NaN until the next deposit succeeds, never the previous one's.
    [[nodiscard]] bool project_psi() {
        proj_valid_ = false;
        if (!proj_ok_) {
            return false;  // set_projection_index failed/absent
        }
        wait_async();
        ProjectParams pp{};
        pp.nx = grid_.x.n;
        pp.ny = grid_.y.n;
        pp.nr = proj_nr_;
        pp.h_radial = static_cast<float>(proj_h_radial_);
        pp.box_min[0] = static_cast<float>(grid_.x.xmin);
        pp.box_min[1] = static_cast<float>(grid_.y.xmin);
        pp.box_min[2] = static_cast<float>(grid_.z.xmin);
        pp.cell_h[0] = static_cast<float>(grid_.x.spacing());
        pp.cell_h[1] = static_cast<float>(grid_.y.spacing());
        pp.cell_h[2] = static_cast<float>(grid_.z.spacing());
        pp.dv = static_cast<float>(cell_volume_);
        std::memcpy(proj_ubo_.mapped, &pp, sizeof(pp));
        vmaFlushAllocation(ctx_->allocator, proj_ubo_.alloc, 0, VK_WHOLE_SIZE);

        const VkDeviceSize glm_bytes =
            2ull * proj_ncomp_ * proj_nr_ * sizeof(float);
        if (!ensure_staging(glm_bytes)) {
            return false;
        }
        // Seam: the deposit's own begin takes the injected failure.
        if (ctx_->fault.take(ctx_->fault.project)) {
            ctx_->fault.begin = true;
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        barrier_compute_to_compute(shot.cb());  // see norm_and_peak
        project_.bind(shot.cb(), proj_set_);
        vkCmdDispatch(shot.cb(), static_cast<std::uint32_t>(proj_nr_), 1, 1);
        record_buffer_readback(shot.cb(), glm_buf_, glm_bytes);
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return false;
        }
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const float* raw = static_cast<const float*>(staging_.mapped);
        // Shape once, reuse thereafter (every element is overwritten below);
        // avoids re-allocating the ncomp vectors per projection.
        if (glm_host_.size() != static_cast<std::size_t>(proj_ncomp_) ||
            glm_host_.front().size() != static_cast<std::size_t>(proj_nr_)) {
            glm_host_.assign(static_cast<std::size_t>(proj_ncomp_),
                             std::vector<std::complex<double>>(
                                 static_cast<std::size_t>(proj_nr_)));
        }
        for (int c = 0; c < proj_ncomp_; ++c) {
            for (int j = 0; j < proj_nr_; ++j) {
                const std::size_t o =
                    2 * (static_cast<std::size_t>(c) * proj_nr_ +
                         static_cast<std::size_t>(j));
                glm_host_[static_cast<std::size_t>(c)]
                         [static_cast<std::size_t>(j)] =
                             std::complex<double>{raw[o], raw[o + 1]};
            }
        }
        proj_valid_ = true;
        return true;
    }

    // <n|psi> raw amplitude = sum_j u_nl[j] g_lm[lm(l,m)][j] (double CPU
    // finish) of the last project_psi(); NaN unless that one succeeded on the
    // current index.
    std::complex<double> project_amplitude(const std::vector<double>& u, int l,
                                           int m) const {
        if (!proj_valid_) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            return {nan, nan};
        }
        const std::size_t comp = static_cast<std::size_t>(l * l + (l + m));
        if (comp >= glm_host_.size()) {
            return {};
        }
        const std::vector<std::complex<double>>& gc = glm_host_[comp];
        std::complex<double> raw{};
        const int n = std::min(static_cast<int>(u.size()), proj_nr_);
        for (int j = 0; j < n; ++j) {
            raw += u[static_cast<std::size_t>(j)] * gc[static_cast<std::size_t>(j)];
        }
        return raw;
    }

    // psi <- s * psi (fp32 drift renormalization). False = psi untouched.
    bool scale(float s) {
        wait_async();
        const ConjParams sp{static_cast<std::uint32_t>(cells_), s, 0.0f, 0.0f};
        std::memcpy(scale_ubo_.mapped, &sp, sizeof(sp));
        vmaFlushAllocation(ctx_->allocator, scale_ubo_.alloc, 0, VK_WHOLE_SIZE);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        barrier_compute_to_compute(shot.cb());  // see norm_and_peak
        scale_.bind(shot.cb(), scale_set_);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        return shot.submit_and_wait(*ctx_);
    }

    // Interleaved RG floats, 2 per cell.
    bool readback(std::vector<float>& out) {
        wait_async();  // reads psi: never mid-batch
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        record_buffer_readback(shot.cb(), psi_, field_bytes_);
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return false;
        }
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const float* p = static_cast<const float*>(staging_.mapped);
        out.assign(p, p + 2 * cells_);
        return true;
    }

    // The resident R32 potential (CONTRACT: vkcheck two-center potential values).
    bool readback_potential(std::vector<float>& out) {
        wait_async();
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        record_buffer_readback(shot.cb(), v_buf_, cells_ * sizeof(float));
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return false;
        }
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const float* p = static_cast<const float*>(staging_.mapped);
        out.assign(p, p + cells_);
        return true;
    }

    // True once a submit/fence has failed (VK_ERROR_DEVICE_LOST or a 10 s hang):
    // the GPU path is dead; the director should fall back to the CPU.
    bool device_lost() const { return ctx_->device_lost; }

    void destroy() {
        if (ctx_ == nullptr) {
            return;
        }
        if (ctx_->device != VK_NULL_HANDLE) {
            wait_async();
            vkDeviceWaitIdle(ctx_->device);
        }
        if (async_fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(ctx_->device, async_fence_, nullptr);
            async_fence_ = VK_NULL_HANDLE;
        }
        if (async_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(ctx_->device, async_pool_, nullptr);
            async_pool_ = VK_NULL_HANDLE;
            async_cb_ = VK_NULL_HANDLE;
        }
        if (profile_pool_ != VK_NULL_HANDLE) {
            vkDestroyQueryPool(ctx_->device, profile_pool_, nullptr);
            profile_pool_ = VK_NULL_HANDLE;
        }
        release_vkfft();
        for (State& st : states_) {
            ctx_->destroy_buffer(&st.buf);
        }
        states_.clear();
        free_full_states_.clear();
        arena_.destroy(*ctx_);
        weighted_norm_.destroy(*ctx_);
        mirror_project_.destroy(*ctx_);
        unpack_.destroy(*ctx_);
        pack_.destroy(*ctx_);
        bridge_load_.destroy(*ctx_);
        bridge_store_.destroy(*ctx_);
        flow_vel_k_.destroy(*ctx_);
        project_.destroy(*ctx_);
        dipole_.destroy(*ctx_);
        force_.destroy(*ctx_);
        two_center_k_.destroy(*ctx_);
        tc_force_k_.destroy(*ctx_);
        ctx_->destroy_buffer(&tc_ubo_);
        ctx_->destroy_buffer(&tc_sched_ubo_);
        ctx_->destroy_buffer(&tc_partials_);
        synth_.destroy(*ctx_);
        copy_.destroy(*ctx_);
        axpy_.destroy(*ctx_);
        inner_.destroy(*ctx_);
        shear_.destroy(*ctx_);
        kick_.destroy(*ctx_);
        scale_.destroy(*ctx_);
        scale_buf_.destroy(*ctx_);
        finalize_.destroy(*ctx_);
        norm_.destroy(*ctx_);
        fft_.destroy(*ctx_);
        conj_.destroy(*ctx_);
        mul_.destroy(*ctx_);
        half_mul_.destroy(*ctx_);
        kin_mul_.destroy(*ctx_);
        relax_kin_mul_.destroy(*ctx_);
        damp_.destroy(*ctx_);
        phase_damp_.destroy(*ctx_);
        mcwf_.destroy(*ctx_);
        release_mc();
        mc_density_.destroy(*ctx_);
        mc_classify_.destroy(*ctx_);
        mc_scan_.destroy(*ctx_);
        mc_emit_.destroy(*ctx_);
        ctx_->destroy_buffer(&mc_ubo_);
        ctx_->destroy_buffer(&mc_scan_ubo_);
        ctx_->destroy_buffer(&mcwf_radial_);
        ctx_->destroy_buffer(&mcwf_ubo_);
        ctx_->destroy_buffer(&mirror_ubo_);
        ctx_->destroy_buffer(&tally_partials_);
        ctx_->destroy_buffer(&tally_w_buf_);
        ctx_->destroy_buffer(&relax_kz_);
        ctx_->destroy_buffer(&relax_ky_);
        ctx_->destroy_buffer(&relax_kx_);
        ctx_->destroy_buffer(&relax_kin_);
        ctx_->destroy_buffer(&relax_half_);
        ctx_->destroy_buffer(&decode_scratch_[1]);
        ctx_->destroy_buffer(&decode_scratch_[0]);
        ctx_->destroy_buffer(&scratch_bridge_);
        ctx_->destroy_buffer(&bridge_ubo_);
        ctx_->destroy_image(&volume_[1]);
        ctx_->destroy_image(&volume_[0]);
        ctx_->destroy_buffer(&flow_vel_ubo_);
        ctx_->destroy_image(&flow_vel_[1]);
        ctx_->destroy_image(&flow_vel_[0]);
        ctx_->destroy_buffer(&proj_ubo_);
        ctx_->destroy_buffer(&glm_buf_);
        ctx_->destroy_buffer(&proj_binoff_buf_);
        ctx_->destroy_buffer(&proj_sorted_buf_);
        ctx_->destroy_buffer(&dipole_partials_);
        ctx_->destroy_buffer(&dipole_ubo_);
        ctx_->destroy_buffer(&force_partials_);
        ctx_->destroy_buffer(&force_ubo_);
        ctx_->destroy_buffer(&radial_buf_);
        ctx_->destroy_buffer(&synth_ubo_);
        ctx_->destroy_buffer(&axpy_ubo_);
        ctx_->destroy_buffer(&kick_ubo_);
        ctx_->destroy_buffer(&shear_ubo_[1]);
        ctx_->destroy_buffer(&shear_ubo_[0]);
        ctx_->destroy_buffer(&conjA_ubo_);
        ctx_->destroy_buffer(&scale_ubo_);
        ctx_->destroy_buffer(&renorm_);
        ctx_->destroy_buffer(&renorm_ubo_);
        for (int a = 0; a < 3; ++a) {
            ctx_->destroy_buffer(&fft_ubo_[a]);
        }
        ctx_->destroy_buffer(&conjN_ubo_);
        ctx_->destroy_buffer(&conj1_ubo_);
        ctx_->destroy_buffer(&muln_ubo_);
        ctx_->destroy_buffer(&staging_);
        ctx_->destroy_buffer(&partials_);
        ctx_->destroy_buffer(&v_buf_);
        ctx_->destroy_buffer(&kx2_buf_);
        ctx_->destroy_buffer(&ky2_buf_);
        ctx_->destroy_buffer(&kz2_buf_);
        ctx_->destroy_buffer(&halfp_ubo_);
        ctx_->destroy_buffer(&fullp_ubo_);
        ctx_->destroy_buffer(&kinp_ubo_);
        ctx_->destroy_buffer(&damp_buf_);
        ctx_->destroy_buffer(&psi_);
        reset_lazy_state();  // a second initialize() re-creates from scratch
        ctx_ = nullptr;
    }

private:
    static constexpr std::uint32_t kGroups = 256;
    // Largest fixed-size reduction readback (two_center_forces, 8 floats per
    // group): staging_ never shrinks below it, so partials need no regrow.
    static constexpr VkDeviceSize kMaxPartialsBytes =
        8 * kGroups * sizeof(float);
    static_assert(kGroups <= 256,
                  "norm_finalize.comp folds the partials in ONE 256-lane workgroup");

    // Null the lazily-created descriptor-set handles + the *_ok_ / cache-size
    // memos after destroy(): the arena that owned the sets is gone, so a
    // second initialize() on this object must re-allocate and re-wire them
    // (the `if (set != NULL) return` lazy guards would otherwise bind freed
    // sets). Eager sets are re-assigned by initialize() regardless; nulling
    // them too is harmless and keeps this exhaustive.
    void reset_lazy_state() {
        for (VkDescriptorSet* s :
             {&halfv_set_, &fullv_set_, &kin3_set_, &damp_set_, &pd_full_set_,
              &pd_half_set_, &mcwf_set_, &mc_den_set_, &mc_classify_set_,
              &mc_scan_set_, &mc_emit_set_, &conj1_set_, &conjN_set_,
              &norm_set_, &scale_set_, &finalize_set_, &scale_buf_set_,
              &conjA_set_, &kick_set_,
              &relax_half_set_, &relax_kin_set_, &relax_kin_1d_set_,
              &mirror_set_, &tally_set_, &force_set_,
              &dipole_set_,
              &proj_set_, &pack_set_, &unpack_set_, &inner_any_set_,
              &synth_any_set_, &norm_any_set_, &scale_any_set_, &load_set_[0],
              &load_set_[1], &store_set_[0], &store_set_[1],
              &flow_vel_set_[0], &flow_vel_set_[1], &fft_set_[0],
              &fft_set_[1], &fft_set_[2], &shear_set_[0], &shear_set_[1],
              &tc_pot_set_, &tc_force_set_, &tc_sched_set_}) {
            *s = VK_NULL_HANDLE;
        }
        tc_slots_ = 0;
        tc_sched_count_ = 0;
        kick_slots_ = 0;
        pd_kernel_ok_ = false;
        fused_relax_ok_ = false;
        relax_ready_ = false;
        proj_ok_ = false;
        proj_valid_ = false;
        flow_vel_ok_ = false;
        mcwf_kernel_ok_ = false;
        mc_kernel_ok_ = false;
        mirror_kernel_ok_ = false;
        relax_kin_ok_ = false;
        weighted_norm_ok_ = false;
        tally_ready_ = false;
        mc_buffers_ok_ = false;
        mc_overflow_warned_ = false;
        async_pending_ = false;
        async_bridged_ = false;
#ifdef SES_HAVE_VKFFT
        vkfft_failed_ = false;
#endif
        mcwf_radial_bytes_ = 0;
        radial_bytes_ = 0;
        staging_bytes_ = 0;
        mc_max_tris_ = 0;
        mc_nblocks_ = 0;
        volume_ready_ = false;
        vol_write_ = 0;
        vol_display_ = -1;
        volume_layout_[0] = VK_IMAGE_LAYOUT_UNDEFINED;
        volume_layout_[1] = VK_IMAGE_LAYOUT_UNDEFINED;
        flow_vel_layout_[0] = VK_IMAGE_LAYOUT_UNDEFINED;
        flow_vel_layout_[1] = VK_IMAGE_LAYOUT_UNDEFINED;
        flow_vel_m_ = 0;
        flow_b_ = {};
        use_vkfft_ = true;
        dtau_ = 0.0;
        proj_nr_ = 0;
        proj_ncomp_ = 0;
        proj_h_radial_ = 0.0;
        glm_host_.clear();
    }

    struct alignas(16) MulParams {
        std::uint32_t n, p0, p1, p2;
    };
    struct alignas(16) ConjParams {
        std::uint32_t n;
        float scale;
        float p0, p1;
    };
    struct alignas(16) FftParams {
        std::int32_t mod_a, mul_b, mul_c, stride, n_lines, p0, p1, p2;
    };
    // std140 {uint n; vec2 c}: c aligns to offset 8 (uint + 4 bytes pad).
    struct alignas(16) AxpyParams {
        std::uint32_t n, pad;
        float cx, cy;
    };
    struct alignas(16) KickParams {
        std::uint32_t n;
        std::int32_t nx, ny;
        float theta;
        float box_min[4];
        float cell_h[4];
        float axis[4];
    };
    // std140: n@0, nx@4, ny@8, pad@12, box_min@16, cell_h@32 (dipole.comp).
    struct alignas(16) DipoleParams {
        std::uint32_t n;
        std::int32_t nx, ny, pad0;
        float box_min[4];
        float cell_h[4];
    };
    // std140: nx@0, ny@4, nr@8, h_radial@12, box_min@16, cell_h@32, dv@48.
    struct alignas(16) ProjectParams {
        std::int32_t nx, ny, nr;
        float h_radial;
        float box_min[4];
        float cell_h[4];
        float dv, pad0, pad1, pad2;
    };
    // std140: vec4-padded box_min/cell_h at 16/32, matches synth.comp order.
    struct alignas(16) SynthParams {
        std::uint32_t n;
        std::int32_t nx, ny, l;
        float box_min[4];
        float cell_h[4];
        std::int32_t m, n_radial;
        float h_radial, rmax;
    };
    struct alignas(16) BridgeParams {
        std::int32_t nx, ny, nz, pad;
    };
    struct alignas(16) FlowVelParams {  // flow_velocity.comp std140
        std::int32_t nx, ny, nz, m;
        float hx, hy, hz, vmax;
        float box_min[3];
        float inv_mass;
        float half_b[3];
        float pad0;
    };
    // std140 all-scalar block (tight 4-byte packing), matches shear.comp;
    // the trailing pad makes the 16-byte alignment explicit (dodges C4324).
    struct alignas(16) ShearParams {
        std::uint32_t n;
        std::int32_t nx, ny, nz;
        std::int32_t freq_axis, coord_axis, nf;
        float kscale, cmin, ch, coeff;
        float pad0;
    };
    struct alignas(16) MirrorParams {
        std::uint32_t n;
        std::int32_t nx, ny, nz;
        std::int32_t sx, sy, sz, pad0;
    };

    // Emits the compute-to-compute hazard edge before every dispatch except
    // the first of a command buffer (prior submissions are fence-complete).
    struct Recorder {
        VkCommandBuffer cb;
        bool first;
        // `first` doubles as "the next dispatch needs no hazard barrier";
        // name both directions so call sites read as intent, not state pokes.
        void mark_barrier_emitted() { first = true; }
        void require_barrier() { first = false; }
        void dispatch(const Kernel& k, VkDescriptorSet set,
                      std::uint32_t groups) {
            if (!first) {
                barrier_compute_to_compute(cb);
            }
            first = false;
            k.bind(cb, set);
            vkCmdDispatch(cb, groups, 1, 1);
        }
        void dispatch_dyn(const Kernel& k, VkDescriptorSet set,
                          std::uint32_t groups, std::uint32_t offset) {
            if (!first) {
                barrier_compute_to_compute(cb);
            }
            first = false;
            k.bind(cb, set, offset);
            vkCmdDispatch(cb, groups, 1, 1);
        }
    };

    static std::vector<float> to_rg32f(
        const std::vector<std::complex<double>>& src) {
        std::vector<float> out(2 * src.size());
        if (src.size() >= 4096 &&
            src.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            ses::parallel_for(static_cast<int>(src.size()), [&](int i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                out[2 * idx] = static_cast<float>(src[idx].real());
                out[2 * idx + 1] = static_cast<float>(src[idx].imag());
            });
            return out;
        }
        for (std::size_t i = 0; i < src.size(); ++i) {
            out[2 * i] = static_cast<float>(src[i].real());
            out[2 * i + 1] = static_cast<float>(src[i].imag());
        }
        return out;
    }

    static std::vector<float> to_f32(const std::vector<double>& src) {
        std::vector<float> out(src.size());
        if (src.size() >= 4096 &&
            src.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            ses::parallel_for(static_cast<int>(src.size()), [&](int i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                out[idx] = static_cast<float>(src[idx]);
            });
            return out;
        }
        for (std::size_t i = 0; i < src.size(); ++i) {
            out[i] = static_cast<float>(src[i]);
        }
        return out;
    }

    bool write_ubo(Buffer* ubo, const void* data, std::size_t size) {
        Buffer next{};
        if (!ctx_->create_host_buffer(size, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                      &next)) {
            return false;
        }
        std::memcpy(next.mapped, data, size);
        vmaFlushAllocation(ctx_->allocator, next.alloc, 0, VK_WHOLE_SIZE);
        ctx_->destroy_buffer(ubo);
        *ubo = next;
        return true;
    }

    VkDescriptorSet make_damp_set(VkBuffer table) {
        VkDescriptorSet set = arena_.allocate(*ctx_, damp_.set_layout());
        if (set == VK_NULL_HANDLE) {
            return set;
        }
        arena_.write_buffer(*ctx_, set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            psi_.buf);
        arena_.write_buffer(*ctx_, set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            table);
        arena_.write_buffer(*ctx_, set, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                            muln_ubo_.buf, sizeof(MulParams));
        return set;
    }

    VkDescriptorSet make_unary_set(const Kernel& k, const Buffer& ubo,
                                   std::size_t ubo_size) {
        VkDescriptorSet set = arena_.allocate(*ctx_, k.set_layout());
        if (set == VK_NULL_HANDLE) {
            return set;
        }
        arena_.write_buffer(*ctx_, set, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            psi_.buf);
        arena_.write_buffer(*ctx_, set, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                            ubo.buf, ubo_size);
        return set;
    }

    template <typename Pack>
    bool upload_staged(Buffer& dst, VkDeviceSize bytes, Pack&& pack) {
        wait_async();  // the batch may still read/write dst
        if (!ensure_staging(bytes)) {
            return false;
        }
        pack(static_cast<float*>(staging_.mapped));
        vmaFlushAllocation(ctx_->allocator, staging_.alloc, 0, VK_WHOLE_SIZE);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        const VkBufferCopy up{0, 0, bytes};
        vkCmdCopyBuffer(shot.cb(), staging_.buf, dst.buf, 1, &up);
        barrier_transfer_to_compute(shot.cb());
        return shot.submit_and_wait(*ctx_);
    }

    bool upload_field(Buffer& dst,
                      const std::vector<std::complex<double>>& src) {
        if (src.size() != cells_) {
            return false;  // a larger src would copy past dst
        }
        return upload_staged(
            dst, field_bytes_, [&src](float* out) {
                if (src.size() >= 4096 &&
                    src.size() <=
                        static_cast<std::size_t>(
                            std::numeric_limits<int>::max())) {
                    ses::parallel_for(static_cast<int>(src.size()), [&](int i) {
                        const std::size_t idx = static_cast<std::size_t>(i);
                        out[2 * idx] = static_cast<float>(src[idx].real());
                        out[2 * idx + 1] = static_cast<float>(src[idx].imag());
                    });
                    return;
                }
                for (std::size_t i = 0; i < src.size(); ++i) {
                    out[2 * i] = static_cast<float>(src[i].real());
                    out[2 * i + 1] = static_cast<float>(src[i].imag());
                }
            });
    }

    bool upload_f64_as_f32(Buffer& dst, const std::vector<double>& src) {
        return upload_staged(
            dst, src.size() * sizeof(float), [&src](float* out) {
                if (src.size() >= 4096 &&
                    src.size() <=
                        static_cast<std::size_t>(
                            std::numeric_limits<int>::max())) {
                    ses::parallel_for(static_cast<int>(src.size()), [&](int i) {
                        const std::size_t idx = static_cast<std::size_t>(i);
                        out[idx] = static_cast<float>(src[idx]);
                    });
                    return;
                }
                for (std::size_t i = 0; i < src.size(); ++i) {
                    out[i] = static_cast<float>(src[i]);
                }
            });
    }

    bool upload_raw(Buffer& dst, const void* data, VkDeviceSize bytes) {
        return upload_staged(dst, bytes, [data, bytes](float* out) {
            std::memcpy(out, data, static_cast<std::size_t>(bytes));
        });
    }

    // A resident state: its buffer (fp32, or fp16-packed at half footprint)
    // + the three per-op descriptor sets (fp32 states only; fp16 consumers
    // decode to scratch and go through the shared any-target sets).
    struct State {
        bool is_half = false;
        Buffer buf{};
        VkDescriptorSet inner_set = VK_NULL_HANDLE;
        VkDescriptorSet axpy_set = VK_NULL_HANDLE;
        VkDescriptorSet copy_set = VK_NULL_HANDLE;
    };

    State* state_at(int handle) {
        if (handle < 0 || handle >= static_cast<int>(states_.size())) {
            return nullptr;
        }
        State* st = &states_[static_cast<std::size_t>(handle)];
        return (st->buf.buf == VK_NULL_HANDLE) ? nullptr : st;
    }

    // psi <- saved after compute wrote psi: READ exposes the earlier copy into
    // saved, WRITE orders the overwrite of psi.
    void record_psi_restore(VkCommandBuffer cb, const Buffer& saved) {
        memory_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_TRANSFER_READ_BIT |
                           VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkBufferCopy full{0, 0, field_bytes_};
        vkCmdCopyBuffer(cb, saved.buf, psi_.buf, 1, &full);
        barrier_transfer_to_compute(cb);
    }

    // Record: compute -> transfer edge, src -> staging copy, host edge.
    void record_buffer_readback(VkCommandBuffer cb, const Buffer& src,
                                VkDeviceSize bytes) {
        barrier_compute_to_transfer(cb);
        const VkBufferCopy down{0, 0, bytes};
        vkCmdCopyBuffer(cb, src.buf, staging_.buf, 1, &down);
        barrier_transfer_to_host(cb);
    }
    void record_partials_readback(VkCommandBuffer cb) {
        record_buffer_readback(cb, partials_, 2 * kGroups * sizeof(float));
    }

    // ---- two-center (rotor) plumbing ----
    struct alignas(16) TwoCenterParams {
        std::uint32_t n, nx, ny, nz;
        float box_min[4];
        float cell_h[4];  // xyz, w = h
        float c1[4];      // xyz, w = Z
        float c2[4];      // xyz, w unused
        float misc[4];    // unused (layout kept)
    };

    // Lazy: UBO + partials + the two sets; only rotor scenes pay.
    bool ensure_two_center() {
        if (tc_pot_set_ != VK_NULL_HANDLE) {
            return true;
        }
        // Each piece is created once (a retry after a partial failure must not
        // re-create, i.e. leak, what already succeeded); tc_pot_set_ is the
        // ready flag, so it comes last.
        const TwoCenterParams zero{};
        if ((tc_ubo_.buf == VK_NULL_HANDLE &&
             !write_ubo(&tc_ubo_, &zero, sizeof(zero))) ||
            (tc_partials_.buf == VK_NULL_HANDLE &&
             !ctx_->create_device_buffer(8 * kGroups * sizeof(float),
                                         &tc_partials_))) {
            return false;
        }
        if (tc_force_set_ == VK_NULL_HANDLE) {
            tc_force_set_ = arena_.allocate(*ctx_, tc_force_k_.set_layout());
            if (tc_force_set_ == VK_NULL_HANDLE) {
                return false;
            }
        }
        tc_pot_set_ = arena_.allocate(*ctx_, two_center_k_.set_layout());
        if (tc_pot_set_ == VK_NULL_HANDLE) {
            return false;
        }
        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        const auto dynamic = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        arena_.write_buffer(*ctx_, tc_pot_set_, 0, storage, v_buf_.buf);
        arena_.write_buffer(*ctx_, tc_pot_set_, 1, dynamic, tc_ubo_.buf,
                            sizeof(TwoCenterParams));
        arena_.write_buffer(*ctx_, tc_force_set_, 0, storage, psi_.buf);
        arena_.write_buffer(*ctx_, tc_force_set_, 1, uniform, tc_ubo_.buf,
                            sizeof(TwoCenterParams));
        arena_.write_buffer(*ctx_, tc_force_set_, 2, storage,
                            tc_partials_.buf);
        return true;
    }

    // Grow the dynamic-offset schedule UBO to `n` slots (ubo_slot_stride_ each;
    // initialize() sizes it for TwoCenterParams) and (re)point its set.
    // Ready = the buffer holds n slots AND the set exists: a set allocation
    // that failed after the buffer was made must not read as ready on the
    // next call (record_step_batch would bind a null set).
    bool ensure_two_center_slots(int n) {
        const bool have_slots =
            tc_sched_ubo_.buf != VK_NULL_HANDLE && tc_slots_ >= n;
        if (have_slots && tc_sched_set_ != VK_NULL_HANDLE) {
            return true;
        }
        if (!have_slots) {
            Buffer next_ubo{};
            if (!ctx_->create_host_buffer(
                    static_cast<VkDeviceSize>(ubo_slot_stride_) * n,
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &next_ubo)) {
                return false;
            }
            ctx_->destroy_buffer(&tc_sched_ubo_);
            tc_sched_ubo_ = next_ubo;
            tc_slots_ = n;
        }
        if (tc_sched_set_ == VK_NULL_HANDLE) {
            tc_sched_set_ = arena_.allocate(*ctx_, two_center_k_.set_layout());
            if (tc_sched_set_ == VK_NULL_HANDLE) {
                return false;
            }
            arena_.write_buffer(*ctx_, tc_sched_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, v_buf_.buf);
        }
        arena_.write_buffer(*ctx_, tc_sched_set_, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                            tc_sched_ubo_.buf, sizeof(TwoCenterParams));
        return true;
    }

    // Nuclei at +-(R/2) n, unit charges; CPU band-limited constants verbatim
    // (ses::regularized_coulomb_potential: h = x spacing).
    void stage_two_center(double R, ses::Vec3d n) {
        const TwoCenterParams p = two_center_params(R, n);
        std::memcpy(tc_ubo_.mapped, &p, sizeof(p));
        vmaFlushAllocation(ctx_->allocator, tc_ubo_.alloc, 0, VK_WHOLE_SIZE);
    }

    TwoCenterParams two_center_params(double R, ses::Vec3d n) const {
        const double h = grid_.x.spacing();
        const ses::Vec3d c1 = (0.5 * R) * n;
        const ses::Vec3d c2 = (-0.5 * R) * n;
        TwoCenterParams p{};
        p.n = static_cast<std::uint32_t>(cells_);
        p.nx = static_cast<std::uint32_t>(grid_.x.n);
        p.ny = static_cast<std::uint32_t>(grid_.y.n);
        p.nz = static_cast<std::uint32_t>(grid_.z.n);
        const float bm[4] = {static_cast<float>(grid_.x.xmin),
                             static_cast<float>(grid_.y.xmin),
                             static_cast<float>(grid_.z.xmin), 0.0f};
        const float ch[4] = {static_cast<float>(grid_.x.spacing()),
                             static_cast<float>(grid_.y.spacing()),
                             static_cast<float>(grid_.z.spacing()),
                             static_cast<float>(h)};
        const float k1[4] = {static_cast<float>(c1.x), static_cast<float>(c1.y),
                             static_cast<float>(c1.z), 1.0f};
        const float k2[4] = {static_cast<float>(c2.x), static_cast<float>(c2.y),
                             static_cast<float>(c2.z), 0.0f};
        const float ms[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // layout kept, unread
        std::memcpy(p.box_min, bm, sizeof(bm));
        std::memcpy(p.cell_h, ch, sizeof(ch));
        std::memcpy(p.c1, k1, sizeof(k1));
        std::memcpy(p.c2, k2, sizeof(k2));
        std::memcpy(p.misc, ms, sizeof(ms));
        return p;
    }

    // Host finish over partial records already read back into staging_:
    // out[c] = sum_g staging[stride*g + c], c < ncomp. Fixed g-ascending
    // order per accumulator (bitwise deterministic).
    void sum_partials(std::uint32_t stride, std::uint32_t ncomp, double* out) {
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const float* p = static_cast<const float*>(staging_.mapped);
        for (std::uint32_t c = 0; c < ncomp; ++c) {
            out[c] = 0.0;
        }
        for (std::uint32_t g = 0; g < kGroups; ++g) {
            for (std::uint32_t c = 0; c < ncomp; ++c) {
                out[c] += p[stride * g + c];
            }
        }
    }

    // Norm-reduction finish: {sum of p[2g], max of p[2g+1]}. RAW -- no dV.
    NormPeak sum_norm_partials() {
        vmaInvalidateAllocation(ctx_->allocator, staging_.alloc, 0,
                                VK_WHOLE_SIZE);
        const float* p = static_cast<const float*>(staging_.mapped);
        NormPeak np;
        for (std::uint32_t g = 0; g < kGroups; ++g) {
            np.sum += p[2 * g];
            np.peak = std::max(np.peak, static_cast<double>(p[2 * g + 1]));
        }
        return np;
    }

    // Timestamp delta -> milliseconds, wrap-masked to the queue's valid bits.
    double timestamp_ms(std::uint64_t a, std::uint64_t b) const {
        const std::uint32_t vb = ctx_->timestamp_valid_bits;
        const std::uint64_t mask =
            vb >= 64 ? ~0ull : ((std::uint64_t{1} << vb) - 1ull);
        return static_cast<double>((b - a) & mask) *
               static_cast<double>(ctx_->timestamp_period) * 1e-6;
    }

    // (Re)point a full state's three descriptor sets: only the st.buf bindings
    // vary; psi_/ubos/partials_ are stable but re-written idempotently so the
    // same call serves a fresh alloc and a free-list reuse.
    void wire_full_state_sets(State& st) {
        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        arena_.write_buffer(*ctx_, st.inner_set, 0, storage, psi_.buf);
        arena_.write_buffer(*ctx_, st.inner_set, 1, uniform, muln_ubo_.buf,
                            sizeof(MulParams));
        arena_.write_buffer(*ctx_, st.inner_set, 2, storage, partials_.buf);
        arena_.write_buffer(*ctx_, st.inner_set, 3, storage, st.buf.buf);
        arena_.write_buffer(*ctx_, st.axpy_set, 0, storage, psi_.buf);
        arena_.write_buffer(*ctx_, st.axpy_set, 1, uniform, axpy_ubo_.buf,
                            sizeof(AxpyParams));
        arena_.write_buffer(*ctx_, st.axpy_set, 3, storage, st.buf.buf);
        arena_.write_buffer(*ctx_, st.copy_set, 0, storage, psi_.buf);
        arena_.write_buffer(*ctx_, st.copy_set, 1, uniform, muln_ubo_.buf,
                            sizeof(MulParams));
        arena_.write_buffer(*ctx_, st.copy_set, 3, storage, st.buf.buf);
    }

    // Allocate a full state's buffer + descriptor sets without uploading
    // content. A released full-state slot (free_full_states_) is REUSED --
    // its three sets are re-pointed at the new buffer -- so a synth/release
    // churn (Key-R reseed, partial measurement) does not leak sets or slots.
    int create_state_buffer_uninit() {
        if (!free_full_states_.empty()) {
            const int idx = free_full_states_.back();
            free_full_states_.pop_back();
            State& st = states_[static_cast<std::size_t>(idx)];
            if (!ctx_->create_device_buffer(field_bytes_, &st.buf)) {
                free_full_states_.push_back(idx);  // still free; try again later
                return -1;
            }
            st.is_half = false;
            wire_full_state_sets(st);
            return idx;
        }
        State st;
        if (!ctx_->create_device_buffer(field_bytes_, &st.buf)) {
            return -1;
        }
        st.inner_set = arena_.allocate(*ctx_, inner_.set_layout());
        st.axpy_set = arena_.allocate(*ctx_, axpy_.set_layout());
        st.copy_set = arena_.allocate(*ctx_, copy_.set_layout());
        if (st.inner_set == VK_NULL_HANDLE || st.axpy_set == VK_NULL_HANDLE ||
            st.copy_set == VK_NULL_HANDLE) {
            ctx_->destroy_buffer(&st.buf);
            return -1;
        }
        wire_full_state_sets(st);
        states_.push_back(st);
        return static_cast<int>(states_.size()) - 1;
    }

    // Synthesize (u/r)Ylm into `out` via the shared any-target sets (re-
    // pointed per call; every submission fence-waits so never in flight),
    // then grid-normalize it. Reports pre-norm grid norm + normalized peak.
    bool synthesize_into_buffer(Buffer& out, const std::vector<double>& u,
                                int l, int m, double h_radial, double rmax,
                                int n_radial, double* out_peak = nullptr,
                                double* out_norm2 = nullptr) {
        if (n_radial <= 0 || u.size() < static_cast<std::size_t>(n_radial)) {
            return false;  // synth.comp reads u[0, n_radial) unchecked
        }
        wait_async();
        const std::vector<float> uf = to_f32(u);
        const VkDeviceSize rbytes = uf.size() * sizeof(float);
        if (radial_buf_.buf == VK_NULL_HANDLE || radial_bytes_ != rbytes) {
            Buffer next_radial{};
            if (!ctx_->create_device_buffer(rbytes, &next_radial)) {
                return false;
            }
            vkDeviceWaitIdle(ctx_->device);
            ctx_->destroy_buffer(&radial_buf_);
            radial_buf_ = next_radial;
            radial_bytes_ = rbytes;
        }
        if (!upload_raw(radial_buf_, uf.data(), rbytes)) {
            return false;
        }

        SynthParams sp{};
        sp.n = static_cast<std::uint32_t>(cells_);
        sp.nx = grid_.x.n;
        sp.ny = grid_.y.n;
        sp.l = l;
        sp.m = m;
        sp.n_radial = n_radial;
        sp.h_radial = static_cast<float>(h_radial);
        sp.rmax = static_cast<float>(rmax);
        sp.box_min[0] = static_cast<float>(grid_.x.xmin);
        sp.box_min[1] = static_cast<float>(grid_.y.xmin);
        sp.box_min[2] = static_cast<float>(grid_.z.xmin);
        sp.cell_h[0] = static_cast<float>(grid_.x.spacing());
        sp.cell_h[1] = static_cast<float>(grid_.y.spacing());
        sp.cell_h[2] = static_cast<float>(grid_.z.spacing());
        std::memcpy(synth_ubo_.mapped, &sp, sizeof(sp));
        vmaFlushAllocation(ctx_->allocator, synth_ubo_.alloc, 0, VK_WHOLE_SIZE);

        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        arena_.write_buffer(*ctx_, synth_any_set_, 0, storage, out.buf);
        arena_.write_buffer(*ctx_, synth_any_set_, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, synth_ubo_.buf,
                            sizeof(SynthParams));
        arena_.write_buffer(*ctx_, synth_any_set_, 5, storage, radial_buf_.buf);

        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        synth_.bind(shot.cb(), synth_any_set_);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return false;  // unsynthesized buffer: do not report fake stats
        }

        const NormPeak np = normalize_buffer(out);
        if (!np.ok) {
            return false;  // unnormalized buffer: no state, no stats
        }
        if (out_norm2 != nullptr) {
            *out_norm2 = np.sum;
        }
        if (out_peak != nullptr) {
            *out_peak = np.peak / np.sum;
        }
        return true;
    }

    // Grid normalization of `buf` via the re-pointed any-target norm/scale
    // sets. Returns {pre-normalization grid norm (x dV), raw peak density,
    // ok}. Each submit opens with a compute barrier, the norm_and_peak idiom:
    // an explicit dependency on the earlier synth / norm submissions (their
    // fence wait + this vkQueueSubmit already order and expose them, so it is
    // belt-and-braces). Host reads of the partials go through
    // record_partials_readback's host barrier + invalidate.
    NormPeak normalize_buffer(Buffer& buf) {
        NormPeak np;
        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        arena_.write_buffer(*ctx_, norm_any_set_, 0, storage, buf.buf);
        arena_.write_buffer(*ctx_, norm_any_set_, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, muln_ubo_.buf,
                            sizeof(MulParams));
        arena_.write_buffer(*ctx_, norm_any_set_, 2, storage, partials_.buf);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return np;
        }
        barrier_compute_to_compute(shot.cb());  // synth write -> norm read
        norm_.bind(shot.cb(), norm_any_set_);
        vkCmdDispatch(shot.cb(), kGroups, 1, 1);
        record_partials_readback(shot.cb());
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return np;
        }
        np = sum_norm_partials();
        np.sum *= cell_volume_;
        if (!(np.sum > 0.0) || !std::isfinite(np.sum)) {
            return np;  // nothing to normalize
        }

        const ConjParams sp{static_cast<std::uint32_t>(cells_),
                            static_cast<float>(1.0 / std::sqrt(np.sum)), 0.0f,
                            0.0f};
        std::memcpy(scale_ubo_.mapped, &sp, sizeof(sp));
        vmaFlushAllocation(ctx_->allocator, scale_ubo_.alloc, 0, VK_WHOLE_SIZE);
        arena_.write_buffer(*ctx_, scale_any_set_, 0, storage, buf.buf);
        arena_.write_buffer(*ctx_, scale_any_set_, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, scale_ubo_.buf,
                            sizeof(ConjParams));
        OneShot s2;
        if (!s2.begin_compute(*ctx_)) {
            return np;
        }
        barrier_compute_to_compute(s2.cb());  // norm read -> scale write
        scale_.bind(s2.cb(), scale_any_set_);
        vkCmdDispatch(s2.cb(), mul_groups_, 1, 1);
        np.ok = s2.submit_and_wait(*ctx_);
        return np;
    }

    // Flow-velocity volume contract with the renderer's sampler: side capped
    // at kFlowVelMaxDim (low-res field, bandwidth), speeds clamped to
    // kFlowVelVmax a.u. by flow_velocity.comp (streakline stability).
    static constexpr int kFlowVelMaxDim = 128;
    static constexpr float kFlowVelVmax = 3.0f;

    FlowVelParams flow_vel_params() const {
        return {grid_.x.n,
                grid_.y.n,
                grid_.z.n,
                flow_vel_m_,
                static_cast<float>(grid_.x.spacing()),
                static_cast<float>(grid_.y.spacing()),
                static_cast<float>(grid_.z.spacing()),
                kFlowVelVmax,
                {static_cast<float>(grid_.x.xmin),
                 static_cast<float>(grid_.y.xmin),
                 static_cast<float>(grid_.z.xmin)},
                static_cast<float>(inv_mass_),
                {static_cast<float>(0.5 * flow_b_.x),
                 static_cast<float>(0.5 * flow_b_.y),
                 static_cast<float>(0.5 * flow_b_.z)},
                0.0f};
    }

    // Partial-failure unwind: destroy whatever ensure_volume created, so a
    // re-call rebuilds from scratch. The sets stay (the arena cannot free
    // one) and are re-pointed by the rebuild.
    bool fail_volume() {
        ctx_->destroy_buffer(&bridge_ubo_);
        ctx_->destroy_buffer(&flow_vel_ubo_);
        for (int i = 0; i < 2; ++i) {
            ctx_->destroy_image(&volume_[i]);
            ctx_->destroy_image(&flow_vel_[i]);
            volume_layout_[i] = VK_IMAGE_LAYOUT_UNDEFINED;
            flow_vel_layout_[i] = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        flow_vel_m_ = 0;
        return false;
    }

    // Lazily create the RG16F volume + the store side of the bridge: one
    // submission transitions UNDEFINED -> GENERAL for the compute stores
    // (write_psi_to_volume owns the GENERAL <-> SHADER_READ_ONLY round-trip
    // from then on). fp16 is DISPLAY-ONLY: physics stays in the fp32 psi
    // SSBO; the texture units convert fp16 texels to fp32 on sample, so
    // half the raymarch/occupancy/shadow traffic costs no shader math.
    bool ensure_volume() {
        if (volume_ready_) {
            return true;
        }
        const auto has_set = [this](VkDescriptorSet& set, const Kernel& k) {
            if (set == VK_NULL_HANDLE) {
                set = arena_.allocate(*ctx_, k.set_layout());
            }
            return set != VK_NULL_HANDLE;
        };
        const BridgeParams bp{grid_.x.n, grid_.y.n, grid_.z.n, 0};
        if (!write_ubo(&bridge_ubo_, &bp, sizeof(bp))) {
            return fail_volume();
        }
        for (int i = 0; i < 2; ++i) {
            if (!ctx_->create_storage_image_3d(
                    static_cast<std::uint32_t>(grid_.x.n),
                    static_cast<std::uint32_t>(grid_.y.n),
                    static_cast<std::uint32_t>(grid_.z.n),
                    VK_FORMAT_R16G16_SFLOAT,
                    &volume_[i], /*share_across_queues=*/true)) {
                return fail_volume();
            }
            if (!has_set(store_set_[i], bridge_store_)) {
                return fail_volume();
            }
            arena_.write_buffer(*ctx_, store_set_[i], 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
            arena_.write_image(*ctx_, store_set_[i], 1, volume_[i].view);
            arena_.write_buffer(*ctx_, store_set_[i], 2,
                                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                bridge_ubo_.buf, sizeof(BridgeParams));
        }
        // Companion low-res velocity volume (double-buffered with the display).
        if (flow_vel_ok_) {
            flow_vel_m_ = std::min(kFlowVelMaxDim, n_);
            const FlowVelParams fvp = flow_vel_params();
            if (!write_ubo(&flow_vel_ubo_, &fvp, sizeof(fvp))) {
                return fail_volume();
            }
            for (int i = 0; i < 2; ++i) {
                if (!ctx_->create_storage_image_3d(
                        static_cast<std::uint32_t>(flow_vel_m_),
                        static_cast<std::uint32_t>(flow_vel_m_),
                        static_cast<std::uint32_t>(flow_vel_m_),
                        VK_FORMAT_R16G16B16A16_SFLOAT, &flow_vel_[i],
                        /*share_across_queues=*/true,
                        VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
                    return fail_volume();
                }
                if (!has_set(flow_vel_set_[i], flow_vel_k_)) {
                    return fail_volume();
                }
                arena_.write_buffer(*ctx_, flow_vel_set_[i], 0,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, psi_.buf);
                arena_.write_image(*ctx_, flow_vel_set_[i], 1,
                                   flow_vel_[i].view);
                arena_.write_buffer(*ctx_, flow_vel_set_[i], 2,
                                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                    flow_vel_ubo_.buf, sizeof(FlowVelParams));
            }
        }
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return fail_volume();
        }
        for (int i = 0; i < 2; ++i) {
            image_layout_barrier(shot.cb(), volume_[i].img,
                                 VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_ACCESS_SHADER_READ_BIT |
                                     VK_ACCESS_SHADER_WRITE_BIT);
            if (flow_vel_ok_) {
                image_layout_barrier(
                    shot.cb(), flow_vel_[i].img, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                    0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                flow_vel_layout_[i] = VK_IMAGE_LAYOUT_GENERAL;
            }
        }
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return fail_volume();  // device is lost anyway; leave no memo
        }
        volume_layout_[0] = VK_IMAGE_LAYOUT_GENERAL;
        volume_layout_[1] = VK_IMAGE_LAYOUT_GENERAL;
        volume_ready_ = true;
        return true;
    }

    // Transition volume image `idx` if not already in `to`. COMPUTE stages
    // only: the engine may run on a compute-only queue, and the graphics
    // queue's fragment reads are ordered by the host fence that observes
    // the write before the render is submitted (ping-pong guarantees an
    // in-flight batch writes the OTHER image).
    void transition_volume(VkCommandBuffer cb, int idx, VkImageLayout to) {
        if (volume_layout_[idx] == to) {
            return;
        }
        const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        const VkAccessFlags access =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        image_layout_barrier(cb, volume_[idx].img, volume_layout_[idx], to,
                             stages, access, stages, access);
        volume_layout_[idx] = to;
    }
    void transition_flow_vel(VkCommandBuffer cb, int idx, VkImageLayout to) {
        if (flow_vel_layout_[idx] == to) {
            return;
        }
        const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        const VkAccessFlags access =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        image_layout_barrier(cb, flow_vel_[idx].img, flow_vel_layout_[idx], to,
                             stages, access, stages, access);
        flow_vel_layout_[idx] = to;
    }
    // Record the velocity field (from fp32 psi, stored rgba16f) into
    // flow_vel_[vol_write_] alongside the display bridge (same psi snapshot).
    // GENERAL for the store, then SHADER_READ for the renderer's flow sampler.
    void record_flow_velocity(VkCommandBuffer cb) {
        if (!flow_vel_ok_ || !volume_ready_) {
            return;
        }
        transition_flow_vel(cb, vol_write_, VK_IMAGE_LAYOUT_GENERAL);
        flow_vel_k_.bind(cb, flow_vel_set_[vol_write_]);
        const std::uint32_t g =
            (static_cast<std::uint32_t>(flow_vel_m_) + 3u) / 4u;
        vkCmdDispatch(cb, g, g, g);
        transition_flow_vel(cb, vol_write_,
                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    // Lazily create the async batch's pool/cb/fence (compute family). The
    // memo is the LAST resource (fence): a partial failure unwinds fully, so
    // no retry ever passes the guard with a null fence or leaks a pool.
    bool ensure_async() {
        if (async_fence_ != VK_NULL_HANDLE) {
            return true;
        }
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = ctx_->compute_family;
        if (vkCreateCommandPool(ctx_->device, &cpci, nullptr, &async_pool_) !=
            VK_SUCCESS) {
            async_pool_ = VK_NULL_HANDLE;
            return false;
        }
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = async_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkAllocateCommandBuffers(ctx_->device, &cbai, &async_cb_) !=
                VK_SUCCESS ||
            vkCreateFence(ctx_->device, &fci, nullptr, &async_fence_) !=
                VK_SUCCESS) {
            vkDestroyCommandPool(ctx_->device, async_pool_, nullptr);
            async_pool_ = VK_NULL_HANDLE;
            async_cb_ = VK_NULL_HANDLE;
            async_fence_ = VK_NULL_HANDLE;
            return false;
        }
        return true;
    }

    // Called at a HOST-OBSERVED completion point of a bridge write: the
    // written image becomes the display image, the other becomes writable.
    void flip_volume() {
        vol_display_ = vol_write_;
        vol_write_ = 1 - vol_write_;
    }

    // Lazily build the fp16 codec resources: two decode scratch buffers (a
    // 2-fp16-operand dipole needs both) + the shared re-pointed sets.
    // Partial failure unwinds fully (no memo stands), so a retry cannot leak
    // scratch buffers or duplicate arena sets.
    bool ensure_fp16() {
        if (pack_set_ != VK_NULL_HANDLE) {
            return true;
        }
        if (!ctx_->create_device_buffer(field_bytes_, &decode_scratch_[0]) ||
            !ctx_->create_device_buffer(field_bytes_, &decode_scratch_[1])) {
            ctx_->destroy_buffer(&decode_scratch_[0]);
            ctx_->destroy_buffer(&decode_scratch_[1]);
            return false;
        }
        pack_set_ = arena_.allocate(*ctx_, pack_.set_layout());
        unpack_set_ = arena_.allocate(*ctx_, unpack_.set_layout());
        inner_any_set_ = arena_.allocate(*ctx_, inner_.set_layout());
        if (pack_set_ == VK_NULL_HANDLE || unpack_set_ == VK_NULL_HANDLE ||
            inner_any_set_ == VK_NULL_HANDLE) {
            ctx_->destroy_buffer(&decode_scratch_[0]);
            ctx_->destroy_buffer(&decode_scratch_[1]);
            pack_set_ = VK_NULL_HANDLE;
            unpack_set_ = VK_NULL_HANDLE;
            inner_any_set_ = VK_NULL_HANDLE;
            return false;
        }
        const auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        arena_.write_buffer(*ctx_, pack_set_, 1, uniform, muln_ubo_.buf,
                            sizeof(MulParams));
        arena_.write_buffer(*ctx_, unpack_set_, 1, uniform, muln_ubo_.buf,
                            sizeof(MulParams));
        return true;
    }

    // A readable fp32 buffer for `st`: its own buffer if fp32, else the fp16
    // content unpacked into decode_scratch_[slot] (0 or 1).
    VkBuffer decode(State* st, int slot) {
        if (!st->is_half) {
            return st->buf.buf;
        }
        if (!ensure_fp16()) {
            return VK_NULL_HANDLE;
        }
        const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        arena_.write_buffer(*ctx_, unpack_set_, 0, storage,
                            decode_scratch_[slot].buf);
        arena_.write_buffer(*ctx_, unpack_set_, 6, storage, st->buf.buf);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return VK_NULL_HANDLE;
        }
        barrier_compute_to_compute(shot.cb());
        unpack_.bind(shot.cb(), unpack_set_);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return VK_NULL_HANDLE;  // scratch holds stale content
        }
        return decode_scratch_[slot].buf;
    }

    // Lazily build the dipole reduction resources (shared re-pointed set).
    bool ensure_dipole() {
        if (dipole_set_ != VK_NULL_HANDLE) {
            return true;
        }
        const DipoleParams dp0{};
        if ((dipole_partials_.buf == VK_NULL_HANDLE &&
             !ctx_->create_device_buffer(6 * kGroups * sizeof(float),
                                         &dipole_partials_)) ||
            (dipole_ubo_.buf == VK_NULL_HANDLE &&
             !write_ubo(&dipole_ubo_, &dp0, sizeof(dp0)))) {
            return false;  // a retry re-creates only what is still missing
        }
        dipole_set_ = arena_.allocate(*ctx_, dipole_.set_layout());
        if (dipole_set_ == VK_NULL_HANDLE) {
            return false;
        }
        arena_.write_buffer(*ctx_, dipole_set_, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, dipole_ubo_.buf,
                            sizeof(DipoleParams));
        arena_.write_buffer(*ctx_, dipole_set_, 2,
                            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            dipole_partials_.buf);
        return true;
    }

    // Grow-only staging capacity (large glm/radial transfers).
    bool ensure_staging(VkDeviceSize bytes) {
        if (bytes <= staging_bytes_) {
            return true;
        }
        Buffer next{};
        if (!ctx_->create_host_buffer(bytes,
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      &next)) {
            return false;
        }
        vkDeviceWaitIdle(ctx_->device);
        ctx_->destroy_buffer(&staging_);
        staging_ = next;
        staging_bytes_ = bytes;
        return true;
    }

    // psi -= (cre + i cim) * state (Gram-Schmidt subtract). fp32 states only.
    [[nodiscard]] bool subtract_projection(int handle, double cre, double cim) {
        wait_async();
        State* st = state_at(handle);
        if (st == nullptr || st->is_half) {
            return false;
        }
        const AxpyParams ap{static_cast<std::uint32_t>(cells_), 0,
                            static_cast<float>(cre), static_cast<float>(cim)};
        std::memcpy(axpy_ubo_.mapped, &ap, sizeof(ap));
        vmaFlushAllocation(ctx_->allocator, axpy_ubo_.alloc, 0, VK_WHOLE_SIZE);
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return false;
        }
        axpy_.bind(shot.cb(), st->axpy_set);
        vkCmdDispatch(shot.cb(), mul_groups_, 1, 1);
        return shot.submit_and_wait(*ctx_);
    }

    // Norm reduction + readback -> host finish -> 1/sqrt(norm) scale.
    RelaxStats renormalize_and_estimate() {
        OneShot shot;
        if (!shot.begin_compute(*ctx_)) {
            return {};
        }
        norm_.bind(shot.cb(), norm_set_);
        vkCmdDispatch(shot.cb(), kGroups, 1, 1);
        record_partials_readback(shot.cb());
        const bool ok = shot.submit_and_wait(*ctx_);
        if (!ok) {
            return {};
        }
        return finish_renorm_from_staging();
    }

    // ONE relax-stat formula for the fused and non-fused paths: free energy
    // E = -ln(norm)/2dtau from the pre-renorm decay + normalized peak.
    RelaxStats compute_relax_stats(const NormPeak& raw) const {
        RelaxStats stats;
        const double norm_sq = raw.sum * cell_volume_;
        stats.energy = (norm_sq > 0.0 && dtau_ > 0.0)
                           ? -std::log(norm_sq) / (2.0 * dtau_)
                           : 0.0;
        stats.peak = (norm_sq > 0.0) ? raw.peak / norm_sq : 0.0;
        return stats;
    }

    // Host finish over partials ALREADY copied into staging_ (relax_step
    // records the reduction inside the step submission), then the
    // 1/sqrt(norm) scale. No stats for a psi left unnormalized.
    RelaxStats finish_renorm_from_staging() {
        const NormPeak raw = sum_norm_partials();
        const RelaxStats stats = compute_relax_stats(raw);
        const double norm_sq = raw.sum * cell_volume_;
        const double inv = (norm_sq > 0.0) ? 1.0 / std::sqrt(norm_sq) : 0.0;
        return scale(static_cast<float>(inv)) ? stats : RelaxStats{};
    }

    // Fused-path stat finish: the GPU already computed inv and rescaled
    // psi, so this only distills the double-precision energy/peak diagnostic
    // from the (pre-scale) partials in staging -- no host scale submit.
    RelaxStats finish_renorm_stats_only() {
        return compute_relax_stats(sum_norm_partials());
    }

    KickParams make_kick_params(const ses::Vec3d& axis, double theta) const {
        KickParams kp{};
        kp.n = static_cast<std::uint32_t>(cells_);
        kp.nx = grid_.x.n;
        kp.ny = grid_.y.n;
        kp.theta = static_cast<float>(theta);
        kp.box_min[0] = static_cast<float>(grid_.x.xmin);
        kp.box_min[1] = static_cast<float>(grid_.y.xmin);
        kp.box_min[2] = static_cast<float>(grid_.z.xmin);
        kp.cell_h[0] = static_cast<float>(grid_.x.spacing());
        kp.cell_h[1] = static_cast<float>(grid_.y.spacing());
        kp.cell_h[2] = static_cast<float>(grid_.z.spacing());
        kp.axis[0] = static_cast<float>(axis.x);
        kp.axis[1] = static_cast<float>(axis.y);
        kp.axis[2] = static_cast<float>(axis.z);
        return kp;
    }

    // Grow the dynamic-offset kick UBO to `kicks` slots and re-point the
    // descriptor set at the new buffer (rewriting a fence-idle set is legal).
    bool ensure_kick_capacity(int kicks) {
        const VkDeviceSize need =
            static_cast<VkDeviceSize>(ubo_slot_stride_) * kicks;
        if (kick_ubo_.buf != VK_NULL_HANDLE && kick_slots_ >= kicks) {
            return true;
        }
        Buffer next_ubo{};
        if (!ctx_->create_host_buffer(
                need, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &next_ubo)) {
            return false;
        }
        ctx_->destroy_buffer(&kick_ubo_);
        kick_ubo_ = next_ubo;
        kick_slots_ = kicks;
        arena_.write_buffer(*ctx_, kick_set_, 1,
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
                            kick_ubo_.buf, sizeof(KickParams));
        return true;
    }

    const ses::Grid1D& axis_grid(int a) const {
        return a == 0 ? grid_.x : (a == 1 ? grid_.y : grid_.z);
    }

    // FFT-space lines along freq_axis, shifted by coeff * their coord_axis
    // coordinate.
    ShearParams make_shear_params(int freq_axis, int coord_axis,
                                  double coeff) const {
        const ses::Grid1D& fa = axis_grid(freq_axis);
        const ses::Grid1D& ca = axis_grid(coord_axis);
        const double two_pi = 2.0 * std::numbers::pi_v<double>;
        ShearParams sp{};
        sp.n = static_cast<std::uint32_t>(cells_);
        sp.nx = grid_.x.n;
        sp.ny = grid_.y.n;
        sp.nz = grid_.z.n;
        sp.freq_axis = freq_axis;
        sp.coord_axis = coord_axis;
        sp.nf = fa.n;
        sp.kscale = static_cast<float>(two_pi / (fa.xmax - fa.xmin));
        sp.cmin = static_cast<float>(ca.xmin);
        sp.ch = static_cast<float>(ca.spacing());
        sp.coeff = static_cast<float>(coeff);
        return sp;
    }

    // Stage the two shear UBOs a three-shear rotation about the axis
    // perpendicular to (b, c) needs: set0 = (b, c, -tan(theta/2)) used twice,
    // set1 = (c, b, sin(theta)).
    void stage_rotation_ubos(int b, int c, double theta) {
        const double t = std::tan(0.5 * theta);
        const double sn = std::sin(theta);
        const ShearParams s0 = make_shear_params(b, c, -t);
        const ShearParams s1 = make_shear_params(c, b, sn);
        std::memcpy(shear_ubo_[0].mapped, &s0, sizeof(s0));
        std::memcpy(shear_ubo_[1].mapped, &s1, sizeof(s1));
        vmaFlushAllocation(ctx_->allocator, shear_ubo_[0].alloc, 0,
                           VK_WHOLE_SIZE);
        vmaFlushAllocation(ctx_->allocator, shear_ubo_[1].alloc, 0,
                           VK_WHOLE_SIZE);
    }

    // One staged shear: FFT along freq_axis, phase-shift (shear_set_[which]),
    // then the inverse FFT along that axis (conj -> FFT -> conj/n).
    void record_shear(Recorder& r, int which, int freq_axis) {
        const std::uint32_t nn = fft_lines_[freq_axis];
        if (nn == 0) {
            return;  // length-1 axis: k = 0 only, the shear is the identity
        }
        r.dispatch(fft_, fft_set_[freq_axis], nn);
        r.dispatch(shear_, shear_set_[which], mul_groups_);
        r.dispatch(conj_, conj1_set_, mul_groups_);
        r.dispatch(fft_, fft_set_[freq_axis], nn);
        r.dispatch(conj_, conjA_set_, mul_groups_);
    }

    // One full three-shear rotation (set0 on b, set1 on c, set0 on b).
    void record_rotation(Recorder& r, int b, int c) {
        record_shear(r, 0, b);
        record_shear(r, 1, c);
        record_shear(r, 0, b);
    }

    // FFT . kin . IFFT -- the kinetic body of one Strang step; the potential
    // kicks around it are recorded by the caller (step()'s fused batching).
    void record_kin_body(Recorder& r) {
#ifdef SES_HAVE_VKFFT
        if (vkfft_active()) {
            record_vkfft(r, -1);  // forward
            r.dispatch(kin_mul_, kin3_set_, mul_groups_);
            record_vkfft(r, 1);   // inverse, normalized 1/N by the plan
            return;
        }
#endif
        fft3(r);
        r.dispatch(kin_mul_, kin3_set_, mul_groups_);
        r.dispatch(conj_, conj1_set_, mul_groups_);
        fft3(r);
        r.dispatch(conj_, conjN_set_, mul_groups_);
    }

    // halfV . IFFT . kin . FFT . halfV. With VkFFT active the two whole-3D
    // transforms are single VkFFTAppend blocks (coalesced transposes; the
    // inverse carries the 1/N normalize), replacing six line-FFT dispatches
    // and both conj-scale dispatches. Else the hand-rolled chain (the
    // inverse FFT = conj . FFT . conj/N), barriers explicit either way.
    void run_step_body(Recorder& r, const Kernel& half_k,
                       VkDescriptorSet half_set, const Kernel& kin_k,
                       VkDescriptorSet kin_set) {
#ifdef SES_HAVE_VKFFT
        if (vkfft_active()) {
            r.dispatch(half_k, half_set, mul_groups_);
            record_vkfft(r, -1);  // forward
            r.dispatch(kin_k, kin_set, mul_groups_);
            record_vkfft(r, 1);   // inverse, normalized 1/N by the plan
            r.dispatch(half_k, half_set, mul_groups_);
            return;
        }
#endif
        r.dispatch(half_k, half_set, mul_groups_);
        fft3(r);
        r.dispatch(kin_k, kin_set, mul_groups_);
        r.dispatch(conj_, conj1_set_, mul_groups_);
        fft3(r);
        r.dispatch(conj_, conjN_set_, mul_groups_);
        r.dispatch(half_k, half_set, mul_groups_);
    }

    // Upload helpers for the in-shader phase inputs.
    bool upload_potential(const std::vector<double>& v) {
        if (v.size() != cells_) {
            return false;  // cells_ floats are read below
        }
        return upload_f64_as_f32(v_buf_, v);
    }
    bool upload_k2_tables(const ses::Grid3D& grid) {
        // Per-axis lengths: a planar z axis has ONE bin (DC = 0); looping to
        // n_ would read past its 1-element wavenumbers vector.
        const auto fill = [this](Buffer& buf, const ses::Grid1D& axis) {
            const std::vector<double> k = ses::wavenumbers(axis);
            std::vector<float> t(k.size());
            for (std::size_t i = 0; i < k.size(); ++i) {
                t[i] = static_cast<float>(k[i] * k[i] * inv_mass_);
            }
            return upload_raw(buf, t.data(), t.size() * sizeof(float));
        };
        return fill(kx2_buf_, grid.x) && fill(ky2_buf_, grid.y) &&
               fill(kz2_buf_, grid.z);
    }

#ifdef SES_HAVE_VKFFT
    // Plan a 3D C2C fp32 transform IN PLACE on psi_'s VkBuffer. The
    // configuration stores POINTERS; the pointees are members (or live in
    // the outliving DeviceContext) so VkFFTAppend can dereference per call.
    bool ensure_vkfft() {
        if (vkfft_ready_ || vkfft_failed_) {
            return vkfft_ready_;
        }
        vkfft_failed_ = true;
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool_info.queueFamilyIndex = ctx_->compute_family;
        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateCommandPool(ctx_->device, &pool_info, nullptr,
                                &vkfft_pool_) != VK_SUCCESS ||
            vkCreateFence(ctx_->device, &fence_info, nullptr, &vkfft_fence_) !=
                VK_SUCCESS) {
            release_vkfft();
            return false;
        }
        vkfft_psi_buf_ = psi_.buf;
        vkfft_buf_size_ = static_cast<std::uint64_t>(field_bytes_);
        VkFFTConfiguration conf{};
        // Planar nz == 1: the degenerate axis is no transform -- plan a 2D
        // FFT (normalize=1 then divides by nx*ny = cells_, matching conjN).
        conf.FFTdim = grid_.z.n == 1 ? 2 : 3;
        conf.size[0] = static_cast<std::uint64_t>(grid_.x.n);
        conf.size[1] = static_cast<std::uint64_t>(grid_.y.n);
        conf.size[2] = static_cast<std::uint64_t>(grid_.z.n);
        conf.physicalDevice = &ctx_->phys_dev;
        conf.device = &ctx_->device;
        conf.queue = &ctx_->compute_queue;  // the engine's queue
        conf.commandPool = &vkfft_pool_;
        conf.fence = &vkfft_fence_;
        conf.buffer = &vkfft_psi_buf_;
        conf.bufferSize = &vkfft_buf_size_;
        conf.normalize = 1;  // inverse divides by N (replaces the conj/N pass)
        const VkFFTResult res = initializeVkFFT(&vkfft_app_, conf);
        if (res != VKFFT_SUCCESS) {
            std::fprintf(stderr,
                         "ses_vk::Engine: initializeVkFFT = %d -- staying on "
                         "the hand-rolled FFT\n",
                         static_cast<int>(res));
            release_vkfft();
            return false;
        }
        std::fprintf(stderr, "ses_vk::Engine: VkFFT %dD plan active (%dx%dx%d)\n",
                     static_cast<int>(conf.FFTdim), grid_.x.n, grid_.y.n,
                     grid_.z.n);
        vkfft_ready_ = true;
        vkfft_failed_ = false;
        return true;
    }

    void release_vkfft() {
        if (vkfft_ready_) {
            deleteVkFFT(&vkfft_app_);
            vkfft_ready_ = false;
        }
        if (vkfft_fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(ctx_->device, vkfft_fence_, nullptr);
            vkfft_fence_ = VK_NULL_HANDLE;
        }
        if (vkfft_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(ctx_->device, vkfft_pool_, nullptr);
            vkfft_pool_ = VK_NULL_HANDLE;
        }
    }

    // One whole-3D transform straight into the current primary command
    // buffer, hazard-fenced on both sides (VkFFT records plain dispatches).
    // direction: -1 forward, 1 inverse (1/N). After the block the recorder
    // is told a barrier was just emitted, so the next dispatch skips its own.
    void record_vkfft(Recorder& r, int direction) {
        if (!r.first) {
            barrier_compute_to_compute(r.cb);
        }
        VkCommandBuffer cb = r.cb;
        VkFFTLaunchParams lp{};
        lp.buffer = &vkfft_psi_buf_;
        lp.commandBuffer = &cb;
        // Seam: an injected failure records NO FFT (like a failed append).
        const bool injected = ctx_->fault.take(ctx_->fault.vkfft);
        const VkFFTResult res =
            injected ? VKFFT_ERROR_FAILED_TO_ALLOCATE
                     : VkFFTAppend(&vkfft_app_, direction, &lp);
        if (res != VKFFT_SUCCESS) {
            std::fprintf(stderr, "ses_vk::Engine: VkFFTAppend = %d%s\n",
                         static_cast<int>(res), injected ? " (INJECTED)" : "");
            // Physics-first: a batch missing an FFT must never touch psi.
            // Latching device_lost makes submit_and_wait refuse this batch
            // (step_async gates on it too); the director falls back to CPU.
            ctx_->device_lost = true;
        }
        barrier_compute_to_compute(r.cb);
        r.mark_barrier_emitted();  // trailing barrier covers the next dispatch
    }
#else
    bool ensure_vkfft() { return false; }
    void release_vkfft() {}
#endif  // SES_HAVE_VKFFT

    void fft3(Recorder& r) {
        for (int a = 0; a < 3; ++a) {
            if (fft_lines_[a] == 0) {
                continue;  // length-1 axis: DFT = identity
            }
            r.dispatch(fft_, fft_set_[a], fft_lines_[a]);
        }
    }

    // Lazy timestamp query pool for profile_step() and profile_relax().
    // Created only on first profile, so the normal step path never touches it.
    // Fails closed when the compute queue lacks HW timestamps or hostQueryReset.
    static constexpr std::uint32_t kProfileStamps = 5;
    bool ensure_profile_pool() {
        if (profile_pool_ != VK_NULL_HANDLE) {
            return true;
        }
        if (ctx_->timestamp_valid_bits == 0 || !ctx_->feat_host_query_reset) {
            return false;
        }
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = kProfileStamps;
        return vkCreateQueryPool(ctx_->device, &qpci, nullptr, &profile_pool_) ==
               VK_SUCCESS;
    }
    VkQueryPool profile_pool_ = VK_NULL_HANDLE;

    DeviceContext* ctx_ = nullptr;
    ses::Grid3D grid_{};
    int n_ = 0;
    std::size_t cells_ = 0;
    std::uint32_t mul_groups_ = 0;
    VkDeviceSize field_bytes_ = 0;
    double cell_volume_ = 1.0;
    double dtau_ = 0.0;
    // Dynamic-UBO slot stride shared by the kick AND two-center schedule UBOs
    // (sized in initialize()); a kick-only name once let them overlap.
    std::uint32_t ubo_slot_stride_ = 256;
    int kick_slots_ = 0;

    Kernel mul_;
    // w(i,j,k) == wx wy wz to fp32 resolution; NaN factors (w(0,0,0) = 0) fail.
    bool is_separable(const std::vector<double>& w,
                      const std::vector<double>& wx,
                      const std::vector<double>& wy,
                      const std::vector<double>& wz) const {
        const double tol = 1e-7 * std::abs(wx[0]);
        for (int k = 0; k < grid_.z.n; ++k) {
            for (int j = 0; j < grid_.y.n; ++j) {
                const double wyz = wy[static_cast<std::size_t>(j)] *
                                   wz[static_cast<std::size_t>(k)];
                for (int i = 0; i < grid_.x.n; ++i) {
                    const double err =
                        w[static_cast<std::size_t>(grid_.flat(i, j, k))] -
                        wx[static_cast<std::size_t>(i)] * wyz;
                    if (!(std::abs(err) <= tol)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    bool set_relax_tables_1d(const std::vector<double>& half_w,
                             const std::vector<float>& wx,
                             const std::vector<float>& wy,
                             const std::vector<float>& wz, double dtau) {
        relax_ready_ = false;
        if (!relax_kin_ok_ || half_w.size() != cells_ ||
            wx.size() != static_cast<std::size_t>(grid_.x.n) ||
            wy.size() != static_cast<std::size_t>(grid_.y.n) ||
            wz.size() != static_cast<std::size_t>(grid_.z.n)) {
            return false;
        }
        dtau_ = dtau;
        const VkDeviceSize hbytes = cells_ * sizeof(float);
        const VkDeviceSize xbytes = wx.size() * sizeof(float);
        const VkDeviceSize ybytes = wy.size() * sizeof(float);
        const VkDeviceSize zbytes = wz.size() * sizeof(float);
        const std::vector<float> hf = to_f32(half_w);
        if (relax_half_.buf == VK_NULL_HANDLE ||
            relax_kx_.buf == VK_NULL_HANDLE ||
            relax_ky_.buf == VK_NULL_HANDLE ||
            relax_kz_.buf == VK_NULL_HANDLE) {
            release_relax_tables();
            if (!ctx_->create_device_buffer(hbytes, &relax_half_) ||
                !ctx_->create_device_buffer(xbytes, &relax_kx_) ||
                !ctx_->create_device_buffer(ybytes, &relax_ky_) ||
                !ctx_->create_device_buffer(zbytes, &relax_kz_)) {
                release_relax_tables();
                return false;
            }
        }
        if (!upload_raw(relax_half_, hf.data(), hbytes) ||
            !upload_raw(relax_kx_, wx.data(), xbytes) ||
            !upload_raw(relax_ky_, wy.data(), ybytes) ||
            !upload_raw(relax_kz_, wz.data(), zbytes)) {
            return false;
        }
        if (relax_half_set_ == VK_NULL_HANDLE) {
            relax_half_set_ = make_damp_set(relax_half_.buf);
        } else {
            arena_.write_buffer(*ctx_, relax_half_set_, 1,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                relax_half_.buf);
        }
        if (relax_kin_1d_set_ == VK_NULL_HANDLE) {
            relax_kin_1d_set_ =
                arena_.allocate(*ctx_, relax_kin_mul_.set_layout());
            if (relax_kin_1d_set_ != VK_NULL_HANDLE) {
                arena_.write_buffer(*ctx_, relax_kin_1d_set_, 0,
                                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                    psi_.buf);
                arena_.write_buffer(*ctx_, relax_kin_1d_set_, 4,
                                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                    kinp_ubo_.buf, sizeof(KinMulParams));
            }
        }
        if (relax_kin_1d_set_ != VK_NULL_HANDLE) {
            const auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            arena_.write_buffer(*ctx_, relax_kin_1d_set_, 1, storage,
                                relax_kx_.buf);
            arena_.write_buffer(*ctx_, relax_kin_1d_set_, 2, storage,
                                relax_ky_.buf);
            arena_.write_buffer(*ctx_, relax_kin_1d_set_, 3, storage,
                                relax_kz_.buf);
        }
        relax_ready_ = relax_half_set_ != VK_NULL_HANDLE &&
                       relax_kin_1d_set_ != VK_NULL_HANDLE;
        return relax_ready_;
    }

    Kernel half_mul_;
    Kernel kin_mul_;
    Kernel relax_kin_mul_;
    Kernel damp_;
    Kernel phase_damp_;  // fused V+mask (optional; pd_kernel_ok_)
    Kernel mcwf_;        // fused multi-state axpy (optional; mcwf_kernel_ok_)
    Kernel mc_density_;  // GPU marching cubes (optional; mc_kernel_ok_)
    Kernel mc_classify_;
    Kernel mc_scan_;
    Kernel mc_emit_;
    Kernel conj_;
    Kernel fft_;
    Kernel norm_;
    Kernel scale_;
    Kernel finalize_;   // GPU norm finish (partials -> inv), fused relax
    Kernel scale_buf_;  // psi *= renorm[0], factor read from the SSBO
    Kernel kick_;
    Kernel shear_;
    Kernel inner_;
    Kernel axpy_;
    Kernel copy_;
    Kernel synth_;
    Kernel force_;
    Kernel two_center_k_;  // two_center_potential.comp
    Kernel tc_force_k_;    // two_center_force.comp
    Kernel dipole_;
    Kernel project_;
    Kernel bridge_store_;
    Kernel bridge_load_;
    Kernel pack_;
    Kernel unpack_;
    Kernel mirror_project_;
    Kernel weighted_norm_;
    DescriptorArena arena_;
    // Dedicated async-batch objects (compute family): step_async records
    // here so the shared OneShot cb is never in flight unwaited.
    VkCommandPool async_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer async_cb_ = VK_NULL_HANDLE;
    VkFence async_fence_ = VK_NULL_HANDLE;
    bool async_pending_ = false;
    bool async_bridged_ = false;

    // Ping-pong display volumes: bridges write volume_[vol_write_]; the
    // renderer samples volume_[vol_display_] (the last HOST-OBSERVED
    // completed write, so an in-flight async batch never races the render).
    DeviceContext::Image volume_[2]{};
    VkImageLayout volume_layout_[2] = {VK_IMAGE_LAYOUT_UNDEFINED,
                                       VK_IMAGE_LAYOUT_UNDEFINED};
    int vol_write_ = 0;
    int vol_display_ = -1;  // -1: nothing written yet (renderer falls back)
    // Flow velocity field (fp32 Bohmian v -> low-res rgba16f), double-buffered
    // with the display volume (same psi snapshot, same vol_write_/vol_display_).
    Kernel flow_vel_k_;
    DeviceContext::Image flow_vel_[2]{};
    VkImageLayout flow_vel_layout_[2] = {VK_IMAGE_LAYOUT_UNDEFINED,
                                         VK_IMAGE_LAYOUT_UNDEFINED};
    VkDescriptorSet flow_vel_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    Buffer flow_vel_ubo_{};
    int flow_vel_m_ = 0;  // velocity-volume side (0 = not created)
    ses::Vec3d flow_b_{};
    Buffer decode_scratch_[2]{};
    std::vector<State> states_;
    std::vector<int> free_full_states_;  // released full-state slots
    VkDeviceSize staging_bytes_ = 0;
    VkDeviceSize radial_bytes_ = 0;
    int proj_nr_ = 0;
    int proj_ncomp_ = 0;
    double proj_h_radial_ = 0.0;
    std::vector<std::vector<std::complex<double>>> glm_host_;
    bool proj_ok_ = false;  // the last set_projection_index fully succeeded
    bool proj_valid_ = false;  // the last project_psi succeeded on this index

    Buffer psi_{};
    Buffer v_buf_{};    // scalar potential, R32
    Buffer kx2_buf_{};  // per-axis k^2, R32 x n
    Buffer ky2_buf_{};
    Buffer kz2_buf_{};
    Buffer halfp_ubo_{};
    Buffer fullp_ubo_{};  // coef = -dt (interior full kick)
    Buffer kinp_ubo_{};
    Buffer damp_buf_{};  // real absorber mask, R32
    double inv_mass_ = 1.0;  // 1/m for the real-time kinetic (k^2 table scale)
    Buffer partials_{};
    Buffer staging_{};
    Buffer muln_ubo_{};
    Buffer conj1_ubo_{};
    Buffer conjN_ubo_{};
    Buffer fft_ubo_[3]{};
    // Per-axis fallback-FFT dispatch counts (= FftParams.n_lines); 0 marks
    // a length-1 axis whose pass is skipped (planar grids).
    std::uint32_t fft_lines_[3] = {};
    Buffer scale_ubo_{};
    Buffer renorm_{};      // SSBO holding the GPU-computed inv (4 floats, std140)
    Buffer renorm_ubo_{};  // finalize params {ngroups, cell_volume}
    Buffer conjA_ubo_{};
    Buffer shear_ubo_[2]{};
    Buffer kick_ubo_{};
    Buffer axpy_ubo_{};
    Buffer synth_ubo_{};
    Buffer radial_buf_{};
    Buffer force_ubo_{};
    Buffer force_partials_{};
    Buffer dipole_ubo_{};
    Buffer dipole_partials_{};
    Buffer proj_sorted_buf_{};
    Buffer proj_binoff_buf_{};
    Buffer glm_buf_{};
    Buffer proj_ubo_{};
    Buffer bridge_ubo_{};
    Buffer scratch_bridge_{};
    Buffer relax_half_{};
    Buffer relax_kin_{};
    Buffer relax_kx_{};
    Buffer relax_ky_{};
    Buffer relax_kz_{};
    Buffer mirror_ubo_{};
    Buffer tally_w_buf_{};
    Buffer tally_partials_{};

    VkDescriptorSet halfv_set_ = VK_NULL_HANDLE;
    VkDescriptorSet fullv_set_ = VK_NULL_HANDLE;
    VkDescriptorSet kin3_set_ = VK_NULL_HANDLE;
    VkDescriptorSet damp_set_ = VK_NULL_HANDLE;
    VkDescriptorSet pd_full_set_ = VK_NULL_HANDLE;  // fused V+mask, coef -dt
    VkDescriptorSet pd_half_set_ = VK_NULL_HANDLE;  // fused V+mask, coef -dt/2
    bool pd_kernel_ok_ = false;
    bool fused_relax_ok_ = false;  // finalize_ + scale_buf_ wired
    bool relax_ready_ = false;     // relax tables + both sets (see set_relax_tables)
    bool flow_vel_ok_ = false;     // flow_velocity kernel wired
    Buffer mcwf_radial_{};  // kMcwfSlots x n_radial floats (slotted tables)
    VkDeviceSize mcwf_radial_bytes_ = 0;
    Buffer mcwf_ubo_{};
    VkDescriptorSet mcwf_set_ = VK_NULL_HANDLE;
    bool mcwf_kernel_ok_ = false;

    // GPU marching cubes: std140 param mirrors + transient buffers.
    // Tables-SSBO layout, mirrored VERBATIM by mc_classify/mc_emit shaders
    // (int32 indices; the numbers ARE the contract -- do not change them):
    // [0,256) edge table, [256,4352) tri table 256x16, [4352,4608) counts.
    static constexpr int kMcCases = 256;
    static constexpr int kMcTriStride = 16;
    static constexpr int kMcEdgeOff = 0;
    static constexpr int kMcTriOff = kMcCases;  // 256
    static constexpr int kMcCountOff =
        kMcTriOff + kMcCases * kMcTriStride;  // 4352
    static constexpr int kMcTableInts = kMcCountOff + kMcCases;  // 4608
    // mc_indirect_ uint32 layout: VkDrawIndirectCommand, then [4] = raw
    // triangle total, [5] = clamped total (mc_scan.comp writes both).
    static constexpr int kMcRawIdx = 4;
    static constexpr int kMcClampedIdx = 5;
    struct McParams {
        std::int32_t npts[4];
        std::int32_t nblk[4];
        float box_min[4];
        float cell_h[4];
        float iso;
        std::int32_t max_tris;
        float pad0;
        float pad1;
    };
    struct McScanParams {
        std::int32_t nblocks;
        std::int32_t max_tris;
        std::int32_t pad0;
        std::int32_t pad1;
    };
    Buffer mc_den_{};        // |psi|^2 scalar field (R32, cells_)
    Buffer mc_tables_{};     // edge/tri/count tables (ses.mc.tables verbatim)
    Buffer mc_block_sums_{};
    Buffer mc_block_offsets_{};
    Buffer mc_vbuf_{};       // interleaved pos3 normal3 color3 (+VERTEX)
    Buffer mc_indirect_{};   // VkDrawIndirectCommand + raw/clamped totals
    Buffer mc_ubo_{};
    Buffer mc_scan_ubo_{};
    VkDescriptorSet mc_den_set_ = VK_NULL_HANDLE;
    VkDescriptorSet mc_classify_set_ = VK_NULL_HANDLE;
    VkDescriptorSet mc_scan_set_ = VK_NULL_HANDLE;
    VkDescriptorSet mc_emit_set_ = VK_NULL_HANDLE;
    bool mc_kernel_ok_ = false;
    bool mc_buffers_ok_ = false;
    bool mc_overflow_warned_ = false;
    int mc_max_tris_ = 0;

    std::uint32_t mc_nblocks_ = 0;
    VkDescriptorSet conj1_set_ = VK_NULL_HANDLE;
    VkDescriptorSet conjN_set_ = VK_NULL_HANDLE;
    VkDescriptorSet fft_set_[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE,
                                   VK_NULL_HANDLE};
    VkDescriptorSet norm_set_ = VK_NULL_HANDLE;
    VkDescriptorSet scale_set_ = VK_NULL_HANDLE;
    VkDescriptorSet finalize_set_ = VK_NULL_HANDLE;
    VkDescriptorSet scale_buf_set_ = VK_NULL_HANDLE;
    VkDescriptorSet conjA_set_ = VK_NULL_HANDLE;
    VkDescriptorSet shear_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet kick_set_ = VK_NULL_HANDLE;
    VkDescriptorSet relax_half_set_ = VK_NULL_HANDLE;
    VkDescriptorSet relax_kin_set_ = VK_NULL_HANDLE;
    VkDescriptorSet relax_kin_1d_set_ = VK_NULL_HANDLE;
    VkDescriptorSet mirror_set_ = VK_NULL_HANDLE;
    VkDescriptorSet tally_set_ = VK_NULL_HANDLE;
    bool mirror_kernel_ok_ = false;
    bool relax_kin_ok_ = false;
    bool weighted_norm_ok_ = false;
    bool tally_ready_ = false;
    VkDescriptorSet force_set_ = VK_NULL_HANDLE;
    Buffer tc_ubo_;                                    // TwoCenterParams (host-visible)
    Buffer tc_sched_ubo_;                              // per-step slots (ubo_slot_stride_)
    Buffer tc_partials_;                               // {F1, F2} per group
    VkDescriptorSet tc_pot_set_ = VK_NULL_HANDLE;
    VkDescriptorSet tc_sched_set_ = VK_NULL_HANDLE;
    VkDescriptorSet tc_force_set_ = VK_NULL_HANDLE;
    int tc_slots_ = 0;
    int tc_sched_count_ = 0;  // armed for the next batch; consumed there
    VkDescriptorSet dipole_set_ = VK_NULL_HANDLE;
    VkDescriptorSet proj_set_ = VK_NULL_HANDLE;
    VkDescriptorSet store_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    bool volume_ready_ = false;  // ensure_volume fully succeeded
    VkDescriptorSet load_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet pack_set_ = VK_NULL_HANDLE;
    VkDescriptorSet unpack_set_ = VK_NULL_HANDLE;
    VkDescriptorSet inner_any_set_ = VK_NULL_HANDLE;
    VkDescriptorSet synth_any_set_ = VK_NULL_HANDLE;
    VkDescriptorSet norm_any_set_ = VK_NULL_HANDLE;
    VkDescriptorSet scale_any_set_ = VK_NULL_HANDLE;

    bool use_vkfft_ = true;
#ifdef SES_HAVE_VKFFT
    // VkFFT plan on psi_'s VkBuffer; pointees of the configuration.
    bool vkfft_ready_ = false;
    bool vkfft_failed_ = false;
    VkFFTApplication vkfft_app_{};
    VkBuffer vkfft_psi_buf_ = VK_NULL_HANDLE;
    std::uint64_t vkfft_buf_size_ = 0;
    VkCommandPool vkfft_pool_ = VK_NULL_HANDLE;
    VkFence vkfft_fence_ = VK_NULL_HANDLE;
#endif
};

}  // namespace ses_vk
