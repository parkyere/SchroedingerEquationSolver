module;
#include <numbers>
#include <volk.h>
#include "ses_vma.h"  // the one VMA configuration, shared with ses_solver
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <source_location>
#include <span>
#include <vector>
export module ses.vk.render;
export import ses.vk.compute;
export import ses.grid;
export import ses.vec;
export import ses.marching_cubes;
export import ses.sphere;
export import ses.camera;
export import ses.colormap;
export import ses.volume;
export import ses.view_state;


// SceneRenderer draws the whole scene with raw Vulkan into an offscreen color
// image. Presentation contract: feed render() the per-frame inputs, then draw
// color_image()/color_view() as one textured quad -- the shell's ENTIRE
// rendering responsibility.
// GMF pre-claim: volk.h + vk_mem_alloc.h included textually (macros never cross
// module boundaries) so vk*/vma* calls bind to the module GMFs.


export namespace ses_vk {

constexpr int kPhaseLutSize = 256;

// Scene base clear color; the presenter's letterbox clear must match.
constexpr float kSceneClearColor[3] = {0.04f, 0.05f, 0.09f};

// One offline-baked SPIR-V blob (caller owns the bytes).
using Blob = std::span<const unsigned char>;

// SPIR-V blobs for the pipelines + post chain (offline-baked; caller owns).
struct RenderKernels {
    Blob mesh_vert;
    Blob mesh_frag;
    Blob marker_vert;
    Blob marker_frag;
    Blob volume_vert;
    Blob volume_frag;
    Blob slice_vert;    // cross-section sheet
    Blob slice_frag;
    Blob accum;
    Blob bloom_down;
    Blob bloom_up;
    Blob compose;       // tonemap + bloom + dither
    Blob particles;     // probability-flow advection
    Blob occupancy;     // block-max density
    Blob occ_dilate;    // conservative 3^3 dilation
    Blob shadow;        // key-light transmittance
    Blob flow_vert;     // streakline vertices
    Blob flow_frag;
    Blob overlay_vert;  // scene overlay polylines and triangle strips
    Blob overlay_frag;
};

class SceneRenderer {
public:
    // A scene overlay primitive drawn in world space: a LINE_STRIP, or a
    // TRIANGLE_STRIP with `fill`. A non-null `rgba` (per-vertex, premultiplied)
    // overrides the constant r/g/b/a color.
    struct OverlayCurve {
        const float* xyz = nullptr;  // 3 * count floats, valid through render()
        int count = 0;
        float r = 1.0f;
        float g = 1.0f;
        float b = 1.0f;
        float a = 1.0f;              // coverage; rgb premultiplied at draw
        bool fill = false;           // triangle strip instead of line strip
        const float* rgba = nullptr;  // 4 * count floats, premultiplied
    };
    // 3 curves (2 rings + arrow) per spin site; the 4x4 spin lattice needs 48.
    static constexpr int kMaxOverlayCurves = 64;

    // A marker ball (world space): glass-shell mesh in both views,
    // plus the raymarched ball in Cloud (opacity 1 ends the ray march). The
    // shell's alpha scales with the opacity; 0 = neither is drawn.
    struct Marker {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float radius = 0.0f;
        float r = 1.0f;
        float g = 1.0f;
        float b = 1.0f;
        float opacity = 1.0f;  // ball: uniform; shell: vertex attribute
    };
    // viz_ubo.slang's array size; the 48-adatom corral fits.
    static constexpr int kMaxMarkers = SES_MAX_MARKERS;

    // Per-frame inputs computed by the shell. Non-null mesh/volume_staging
    // pointers request a (re)upload before the pass records.
    struct FrameInput {
        bool cloud = true;  // Cloud (volume) vs Surface (isosurface) view
        double azimuth = 0.0;
        double elevation = 0.0;
        double distance = 0.0;
        double peak = 0.0;        // |psi|^2 brightness normalizer
        double absorbance = 0.0;  // Beer-Lambert opacity
        float flash = 0.0f;       // photon-flash background weight, 0..1
        bool accumulate = false;  // scene static: keep temporal averaging
        float frame_index = 0.0f;  // temporal jitter/dither rotation
        bool flow = false;          // draw the probability-flow particles
        bool flow_animate = false;  // advance the advection (false = paused)
        // au/frame, shell-computed ses::flow_advect_dt (crawl x pacing dial).
        float flow_dt = static_cast<float>(ses::kFlowCrawlDt);
        bool volume_changed = false;  // psi/absorbance changed: rebuild aux
        // Nucleus marker balls, and a potential slab [lo, hi) on x (the
        // barrier) raymarch-composited with the cloud.
        Marker markers[kMaxMarkers]{};
        int marker_count = 0;
        bool barrier_on = false;
        float barrier_lo = 0.0f;
        float barrier_hi = 0.0f;
        VkImageView psi_volume = VK_NULL_HANDLE;  // engine bridge; null -> CPU fallback
        VkImageView flow_velocity = VK_NULL_HANDLE;  // Bohmian v, rgba16f (streaklines)
        const ses::Mesh* mesh = nullptr;          // non-null: upload isosurface
        const std::vector<ses::Rgb>* mesh_colors = nullptr;
        const std::vector<float>* volume_staging = nullptr;  // RG staging
        // GPU-extracted isosurface: drawn indirect, same pos3/normal3/color3
        // layout as the host mesh.
        VkBuffer gpu_mesh_vbuf = VK_NULL_HANDLE;
        VkBuffer gpu_mesh_indirect = VK_NULL_HANDLE;
        ses::CrossSection section;
        // Scene overlay polylines and triangle strips; count 0 = none.
        OverlayCurve overlay[kMaxOverlayCurves]{};
        int overlay_count = 0;

        // Whether this frame joins the temporal average: an upload is a new
        // picture, so it restarts the window.
        bool averaged() const {
            return accumulate && mesh == nullptr && volume_staging == nullptr;
        }
    };

    // Far clip distance from the eye, which orbits the origin at in.distance:
    // holds the box and every overlay vertex (photon streaks leave the box).
    static double far_plane(const ses::Grid3D& grid, const FrameInput& in) {
        const double bx = std::max(std::abs(grid.x.xmin), std::abs(grid.x.xmax));
        const double by = std::max(std::abs(grid.y.xmin), std::abs(grid.y.xmax));
        const double bz = std::max(std::abs(grid.z.xmin), std::abs(grid.z.xmax));
        const double box_reach = std::sqrt(bx * bx + by * by + bz * bz);
        double overlay_reach_sq = 0.0;
        for (int c = 0; c < std::min(in.overlay_count, kMaxOverlayCurves); ++c) {
            const OverlayCurve& cv = in.overlay[c];
            for (int i = 0; cv.xyz != nullptr && i < cv.count; ++i) {
                const double x = cv.xyz[3 * i + 0];
                const double y = cv.xyz[3 * i + 1];
                const double z = cv.xyz[3 * i + 2];
                overlay_reach_sq =
                    std::max(overlay_reach_sq, x * x + y * y + z * z);
            }
        }
        return in.distance + std::max(box_reach, std::sqrt(overlay_reach_sq)) +
               1.0;
    }

    // Size of the new buffer when `need` no longer fits in `have` bytes;
    // geometric, for a trail grows every frame and each regrow idles the device.
    static constexpr VkDeviceSize grown_bytes(VkDeviceSize have,
                                              VkDeviceSize need) {
        return std::max(need, 2 * have);
    }

    // The corner gizmo's camera: the scene's direction, its own distance.
    struct GizmoCamera {
        ses::Vec3d eye;
        ses::Mat4 view;
        ses::Mat4 mvp;
    };
    static GizmoCamera gizmo_camera(double azimuth, double elevation) {
        // Holds the "z" glyph's far edge (1.18 + 0.12) seen from any side.
        const double d_g = 3.4;
        const ses::Vec3d eye =
            ses::orbit_eye(azimuth, elevation, d_g, ses::Vec3d{});
        const ses::Mat4 proj =
            ses::perspective(45.0 * std::numbers::pi / 180.0, 1.0, 0.1, 50.0);
        const ses::Mat4 view =
            ses::look_at(eye, ses::Vec3d{}, ses::Vec3d{0.0, 1.0, 0.0});
        return {eye, view, proj * view};
    }

    static constexpr std::size_t kMeshVertexFloats = 9;  // pos3 normal3 rgb3
    // Billboarded "z" glyph just past the +Z arrow tip.
    // 18 verts = 3 quads; buffer size, draw count, and builder share it.
    static constexpr std::uint32_t kZLabelVerts = 18;
    using ZLabelVerts = std::array<float, kZLabelVerts * kMeshVertexFloats>;
    static ZLabelVerts build_z_label_verts(const ses::Mat4& view,
                                           const ses::Vec3d& eye) {
        const ses::Vec3d right{view.m[0], view.m[4], view.m[8]};
        const ses::Vec3d up{view.m[1], view.m[5], view.m[9]};
        const ses::Vec3d center{0.0, 0.0, 1.18};
        const double s = 0.24;
        const ses::Vec3d nrm = normalized(eye - center);

        std::array<std::array<double, 2>, kZLabelVerts> pts;
        auto next_pt = pts.begin();
        auto quad = [&](std::array<double, 2> a, std::array<double, 2> b,
                        std::array<double, 2> c, std::array<double, 2> d) {
            for (const std::array<double, 2>& p : {a, b, c, a, c, d}) {
                *next_pt++ = p;
            }
        };
        quad({-0.4, 0.5}, {0.4, 0.5}, {0.4, 0.34}, {-0.4, 0.34});
        quad({-0.4, -0.34}, {0.4, -0.34}, {0.4, -0.5}, {-0.4, -0.5});
        const double ax = 0.4, ay = 0.40, bx = -0.4, by = -0.40, ht = 0.11;
        const double dx = bx - ax, dy = by - ay;
        const double dl = std::sqrt(dx * dx + dy * dy);
        const double px = -dy / dl * ht, py = dx / dl * ht;
        quad({ax + px, ay + py}, {ax - px, ay - py}, {bx - px, by - py},
             {bx + px, by + py});

        ZLabelVerts verts;
        float* row = verts.data();
        for (const std::array<double, 2>& p : pts) {
            const ses::Vec3d w = center + (p[0] * s) * right + (p[1] * s) * up;
            row = put_vertex(row, w, nrm, 0.75f, 0.85f, 1.0f);
        }
        return verts;
    }

    SceneRenderer() = default;
    SceneRenderer(const SceneRenderer&) = delete;
    SceneRenderer& operator=(const SceneRenderer&) = delete;
    ~SceneRenderer() { destroy(); }

    [[nodiscard]] bool initialize(DeviceContext& ctx, const ses::Grid3D& grid,
                                  const RenderKernels& blobs) {
        ctx_ = &ctx;
        grid_ = grid;
        // Per-pool descriptor counts; the arena chains more pools on demand.
        constexpr std::uint32_t kArenaMaxSets = 32;
        constexpr std::uint32_t kArenaStorageBufs = 32;
        constexpr std::uint32_t kArenaUniformBufs = 24;
        constexpr std::uint32_t kArenaDynamicUniforms = 0;
        constexpr std::uint32_t kArenaStorageImages = 32;
        constexpr std::uint32_t kArenaSamplers = 24;
        if (!arena_.create(ctx, kArenaMaxSets, kArenaStorageBufs,
                           kArenaUniformBufs, kArenaDynamicUniforms,
                           kArenaStorageImages, kArenaSamplers)) {
            return false;
        }
        if (!create_samplers() || !create_ubos() ||
            !create_pipelines(blobs) || !create_static_geometry() ||
            !create_phase_lut() || !create_post_kernels(blobs) ||
            !create_volume_aux(blobs) ||  // occ_b_ seeds create_flow's set
            !create_flow(blobs) || !create_overlay(blobs)) {
            return false;
        }
        scene_set_ = arena_.allocate(*ctx_, mesh_dsl_holder_.set);
        gizmo_set_ = arena_.allocate(*ctx_, mesh_dsl_holder_.set);
        volume_set_ = arena_.allocate(*ctx_, vol_dsl_holder_.set);
        if (scene_set_ == VK_NULL_HANDLE || gizmo_set_ == VK_NULL_HANDLE ||
            volume_set_ == VK_NULL_HANDLE) {
            return false;
        }
        const auto uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        arena_.write_buffer(*ctx_, scene_set_, 0, uniform, scene_ubuf_.buf,
                            sizeof(MeshUbo));
        arena_.write_buffer(*ctx_, gizmo_set_, 0, uniform, gizmo_ubuf_.buf,
                            sizeof(MeshUbo));
        arena_.write_buffer(*ctx_, volume_set_, 0, uniform, volume_ubuf_.buf,
                            sizeof(VolumeUbo));
        arena_.write_sampled(*ctx_, volume_set_, 2, phase_tex_.view, samp_1d_);
        // Binding 1 (the psi volume) is pointed per frame; seed it with a
        // valid 3D view so the Sampler3D descriptor is type-valid from boot.
        arena_.write_sampled(*ctx_, volume_set_, 1, occ_b_.view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        // Occupancy (NEAREST: conservative block tests) + shadow volumes.
        arena_.write_sampled(*ctx_, volume_set_, 3, occ_b_.view, samp_nearest_,
                             VK_IMAGE_LAYOUT_GENERAL);
        arena_.write_sampled(*ctx_, volume_set_, 4, shadow_vol_.view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        return true;
    }

    // (Re)create the offscreen target at the given pixel size.
    [[nodiscard]] bool resize(std::uint32_t w, std::uint32_t h) {
        if (w == 0 || h == 0) {
            return false;
        }
        if (w == width_ && h == height_ && targets_ready_) {
            return true;
        }
        // The new targets' layout transition would be refused: keep the old.
        if (ctx_->device_lost) {
            return false;
        }
        vkDeviceWaitIdle(ctx_->device);
        destroy_target();
        width_ = w;
        height_ = h;
        accum_frames_ = 0;  // fresh targets: the early-out must not hold
        if (!create_target()) {
            destroy_target();
            width_ = 0;
            height_ = 0;
            return false;
        }
        return true;
    }

    std::uint32_t width() const { return width_; }
    std::uint32_t height() const { return height_; }
    // What the shell samples: the tonemapped RGBA8 composite, handed over in
    // SHADER_READ_ONLY after every frame.
    VkImage color_image() const { return present_.img; }
    VkImageView color_view() const { return present_.view; }

    // Record + submit the whole scene into the offscreen color image; on
    // return the image is in SHADER_READ_ONLY_OPTIMAL for the shell's blit.
    [[nodiscard]] bool render(const FrameInput& in) {
        // Latched before anything can fail: a lost frame keeps the request.
        if (in.volume_changed) {
            aux_valid_ = false;
        }
        if (!targets_ready_) {
            return false;
        }
        // Nothing can be submitted once the device is lost (OneShot::begin
        // refuses below), and the uploads ahead of it would still run: a
        // director that fell back to the CPU hands over a fresh volume every
        // tick, and each would allocate a 3D image, copy the field into the
        // staging buffer, fail to submit and destroy the image again.
        if (ctx_->device_lost) {
            return false;
        }
        // Converged early-out: once accumulation saturates (accum.comp caps the
        // window at kAccumCap) later frames only move a static scene by the
        // rotating jitter/dither residual -- visually converged, so skip the
        // submission; the blit keeps sampling the finished present image.
        if (in.averaged() && accum_frames_ >= kAccumCap) {
            return true;
        }
        // Counted only once submitted: a frame lost on the way restarts the
        // window, for accum_ never saw it.
        const int window = in.averaged() ? accum_frames_ + 1 : 0;
        accum_frames_ = 0;
        update_ubos(in);
        if (in.volume_staging != nullptr) {
            if (!reported("volume",
                          upload_fallback_volume(*in.volume_staging))) {
                return false;
            }
        }
        if (in.mesh != nullptr && in.mesh_colors != nullptr) {
            if (!reported("mesh", upload_mesh(*in.mesh, *in.mesh_colors))) {
                return false;
            }
        }
        if (in.cloud) {
            point_volume_binding(in.psi_volume);
        }
        if (in.overlay_count > 0 && !upload_overlay(in)) {
            return false;
        }
        if (!ensure_marker_vbuf(in)) {
            return false;
        }

        OneShot shot;
        if (!shot.begin(*ctx_)) {
            return false;
        }
        VkCommandBuffer cb = shot.cb();

        // Rebuild occupancy + shadow volumes on field/absorbance change; the
        // fragment reads see them through the compute-to-fragment barrier below.
        if (in.cloud && !aux_valid_ && volume_bound_view_ != VK_NULL_HANDLE) {
            occ_k_.bind(cb, occ_set_);
            // One 8^3-thread workgroup reduces one occ cell.
            vkCmdDispatch(cb, kOccSize, kOccSize, kOccSize);
            barrier_compute_to_compute(cb);
            dilate_k_.bind(cb, dilate_set_);
            vkCmdDispatch(cb, group_count(kOccSize, kDilateGroup),
                          group_count(kOccSize, kDilateGroup),
                          group_count(kOccSize, kDilateGroup));
            barrier_compute_to_compute(cb);
            shadow_k_.bind(cb, shadow_set_);
            vkCmdDispatch(cb, group_count(kShadowSize, kShadowGroup),
                          group_count(kShadowSize, kShadowGroup),
                          group_count(kShadowSize, kShadowGroup));
            memory_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                           VK_ACCESS_SHADER_READ_BIT);
            aux_valid_ = true;
        }

        // Advect streaklines BEFORE the pass (their trail SSBO is vertex-pulled
        // by the line draw inside it). Dispatch only on the enable-edge (a reset
        // to fresh seeds; paused, each trail is traced whole) and on animated
        // frames; a paused frame leaves the frozen trail as-is.
        // A null velocity view leaves the occupancy seed in binding 3 (2D cloud
        // scenes, CPU fallback): no velocity volume, no flow.
        const bool flow_active = in.flow && in.cloud &&
                                 in.flow_velocity != VK_NULL_HANDLE &&
                                 volume_bound_view_ != VK_NULL_HANDLE;
        if (flow_active) {
            const bool enabling = !flow_was_on_;
            const bool advancing = in.flow_animate && !enabling;
            if (enabling) {
                flow_frame_ = 0;
            } else if (advancing) {
                ++flow_frame_;
            }
            if (enabling || advancing) {
                FlowParams fp{};
                fp.box_min[0] = static_cast<float>(grid_.x.xmin);
                fp.box_min[1] = static_cast<float>(grid_.y.xmin);
                fp.box_min[2] = static_cast<float>(grid_.z.xmin);
                fp.box_max[0] = static_cast<float>(grid_.x.xmax);
                fp.box_max[1] = static_cast<float>(grid_.y.xmax);
                fp.box_max[2] = static_cast<float>(grid_.z.xmax);
                fp.dt = in.flow_dt;
                fp.inv_peak =
                    static_cast<float>(in.peak > 0.0 ? 1.0 / in.peak : 0.0);
                fp.lifetime = kStreakLifetime;
                fp.frame = static_cast<float>(flow_frame_);
                fp.n_streaks = static_cast<std::int32_t>(kFlowStreaks);
                fp.trail_len = static_cast<std::int32_t>(kFlowTrail);
                fp.animate = in.flow_animate ? 1 : 0;
                fp.reset = enabling ? 1 : 0;
                write_ubo(*ctx_, flow_ubo_, fp);
                point_flow_velocity_binding(in.flow_velocity);
                particles_k_.bind(cb, particles_set_);
                vkCmdDispatch(cb, group_count(kFlowStreaks), 1, 1);
                memory_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_ACCESS_SHADER_WRITE_BIT,
                               VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                               VK_ACCESS_SHADER_READ_BIT);
            }
        }
        flow_was_on_ = flow_active;

        const float w = in.flash;
        // Dynamic rendering: transition attachments explicitly (no render pass).
        // loadOp=CLEAR discards the old color, so UNDEFINED old-layout is fine,
        // but last frame's post-chain readers (accum/compose imageLoads, bloom-
        // down sample) must finish first.
        ses_vk::image_layout_barrier(
            cb, color_.img, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        ses_vk::image_layout_barrier(
            cb, depth_.img, VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
            VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT);
        VkRenderingAttachmentInfo color_att{};
        color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        color_att.imageView = color_.view;
        color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color_att.clearValue.color = {{kSceneClearColor[0] + kFlashTint[0] * w,
                                       kSceneClearColor[1] + kFlashTint[1] * w,
                                       kSceneClearColor[2] + kFlashTint[2] * w,
                                       1.0f}};
        VkRenderingAttachmentInfo depth_att{};
        depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        depth_att.imageView = depth_.view;
        depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth_att.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth_att.clearValue.depthStencil = {1.0f, 0};
        VkRenderingInfo rinfo{};
        rinfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        rinfo.renderArea = {{0, 0}, {width_, height_}};
        rinfo.layerCount = 1;
        rinfo.colorAttachmentCount = 1;
        rinfo.pColorAttachments = &color_att;
        rinfo.pDepthAttachment = &depth_att;
        vkCmdBeginRendering(cb, &rinfo);

        set_viewport_scissor(cb, 0, 0, width_, height_, 0.0f, 1.0f);
        const VkDeviceSize zero_off = 0;

        if (in.cloud) {
            if (volume_bound_view_ != VK_NULL_HANDLE) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  volume_pipe_);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        vol_pl_, 0, 1, &volume_set_, 0,
                                        nullptr);
                vkCmdBindVertexBuffers(cb, 0, 1, &cube_vbuf_.buf, &zero_off);
                vkCmdDraw(cb, kCubeVerts, 1, 0, 0);
            }
            // Cross-section sheet: reuses the volume descriptor set, drawn
            // after the volume so it composites on top.
            if (in.section.slice_on && volume_bound_view_ != VK_NULL_HANDLE) {
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  slice_pipe_);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        vol_pl_, 0, 1, &volume_set_, 0,
                                        nullptr);
                vkCmdDraw(cb, kSliceVerts, 1, 0, 0);
            }
            if (flow_active) {  // streaklines over the cloud (one strip per streak)
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  flow_pipe_);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        flow_pl_, 0, 1, &flow_set_, 0,
                                        nullptr);
                const std::int32_t tl = static_cast<std::int32_t>(kFlowTrail);
                vkCmdPushConstants(cb, flow_pl_, VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(tl), &tl);
                vkCmdDraw(cb, kFlowTrail, kFlowStreaks, 0, 0);
            }
        } else {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipe_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    mesh_pl_, 0, 1, &scene_set_, 0, nullptr);
            if (in.gpu_mesh_vbuf != VK_NULL_HANDLE &&
                in.gpu_mesh_indirect != VK_NULL_HANDLE) {
                // GPU-extracted mesh: vertex count lives on the GPU (indirect
                // command written by the scan pass).
                vkCmdBindVertexBuffers(cb, 0, 1, &in.gpu_mesh_vbuf,
                                       &zero_off);
                vkCmdDrawIndirect(cb, in.gpu_mesh_indirect, 0, 1,
                                  sizeof(VkDrawIndirectCommand));
            } else if (mesh_vbuf_.buf != VK_NULL_HANDLE &&
                       mesh_vertex_count_ > 0) {
                vkCmdBindVertexBuffers(cb, 0, 1, &mesh_vbuf_.buf, &zero_off);
                vkCmdDraw(cb, static_cast<std::uint32_t>(mesh_vertex_count_),
                          1, 0, 0);
            }
        }

        // Scene overlay polylines and triangle strips on top of either view:
        // one LINE_STRIP / TRIANGLE_STRIP per curve from the shared packed SSBO.
        // Push constants carry the constant premultiplied color, the
        // per-vertex-color switch (params.x), and the color-region offset
        // (params.y, float-index; may be negative after folding out the
        // position base).
        if (in.overlay_count > 0 && overlay_pipe_ != VK_NULL_HANDLE) {
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    overlay_pl_, 0, 1, &overlay_set_, 0,
                                    nullptr);
            const int nc = std::min(in.overlay_count, kMaxOverlayCurves);
            for (int c = 0; c < nc; ++c) {
                const OverlayCurve& cv = in.overlay[c];
                if (cv.xyz == nullptr || cv.count < (cv.fill ? 3 : 2)) {
                    continue;
                }
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                  cv.fill ? overlay_fill_pipe_
                                          : overlay_pipe_);
                // upload_overlay saw this same FrameInput: a non-null rgba means
                // overlay_col_off_[c] holds its base.
                const bool per_vertex = cv.rgba != nullptr;
                const float push[8] = {
                    cv.r * cv.a,
                    cv.g * cv.a,
                    cv.b * cv.a,
                    cv.a,
                    per_vertex ? 1.0f : 0.0f,
                    per_vertex ? static_cast<float>(overlay_col_off_[c])
                               : 0.0f,
                    0.0f,
                    0.0f,
                };
                vkCmdPushConstants(cb, overlay_pl_,
                                   VK_SHADER_STAGE_VERTEX_BIT, 0,
                                   sizeof(push), push);
                vkCmdDraw(cb, static_cast<std::uint32_t>(cv.count), 1,
                          static_cast<std::uint32_t>(overlay_first_[c]), 0);
            }
        }

        // Glassy marker balls: depth-test on, depth-write off, drawn after the
        // overlays as instanced unit spheres.
        if (marker_instance_count_ > 0 && marker_vertex_count_ > 0 &&
            marker_pipe_ != VK_NULL_HANDLE) {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              marker_pipe_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    mesh_pl_, 0, 1, &scene_set_, 0,
                                    nullptr);
            const VkBuffer vbs[2] = {marker_vbuf_.buf, marker_inst_vbuf_.buf};
            const VkDeviceSize offs[2] = {0, 0};
            vkCmdBindVertexBuffers(cb, 0, 2, vbs, offs);
            vkCmdDraw(cb, static_cast<std::uint32_t>(marker_vertex_count_),
                      static_cast<std::uint32_t>(marker_instance_count_), 0, 0);
        }

        // XYZ gizmo, bottom-left corner, over both views. Its viewport depth
        // range [0, 0.01] keeps it in front of the scene with self-occlusion
        // intact. y converts from GL bottom-left to Vulkan top-left origin.
        if (gizmo_vertex_count_ > 0) {
            const int side = std::clamp(
                static_cast<int>(std::min(width_, height_)) / 6, 96, 180);
            const int margin = side / 8;
            // Scissor offsets must be >= 0: below ~108 px of height the
            // corner gizmo is pinned to the top edge instead.
            const int vk_y =
                std::max(0, static_cast<int>(height_) - margin - side);
            set_viewport_scissor(cb, margin, vk_y, side, side, 0.0f, 0.01f);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipe_);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    mesh_pl_, 0, 1, &gizmo_set_, 0, nullptr);
            vkCmdBindVertexBuffers(cb, 0, 1, &gizmo_vbuf_.buf, &zero_off);
            vkCmdDraw(cb, static_cast<std::uint32_t>(gizmo_vertex_count_), 1,
                      0, 0);
            vkCmdBindVertexBuffers(cb, 0, 1, &zlabel_vbuf_.buf, &zero_off);
            vkCmdDraw(cb, kZLabelVerts, 1, 0, 0);
        }

        vkCmdEndRendering(cb);
        // Move color to GENERAL for the post-chain compute imageLoads.
        ses_vk::image_layout_barrier(
            cb, color_.img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);

        // Per-frame post parameters, then the post chain in the same cb.
        // Interactive frames SKIP the accumulation pass (it degenerates to a
        // copy) and feed bloom + composite from the scene color; accum_ goes
        // stale, so the first accumulating frame (window == 1) runs the pass in
        // reset mode.
        const bool use_accum = in.averaged() && !force_accum_reset_;
        const AccumParams ap{.accumulate = (use_accum && window > 1) ? 1 : 0};
        force_accum_reset_ = false;
        write_ubo(*ctx_, accum_ubo_, ap);
        const ComposeParams cp{.bloom_strength = kBloomStrength,
                               .exposure = kExposure,
                               .frame = in.frame_index};
        write_ubo(*ctx_, compose_ubo_, cp);
        record_post(cb, use_accum);

        if (!shot.submit_and_wait(*ctx_)) {
            return false;
        }
        accum_frames_ = use_accum ? window : 0;
        return true;
    }

    void destroy() {
        if (ctx_ == nullptr) {
            return;
        }
        if (ctx_->device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(ctx_->device);
        }
        destroy_target();
        arena_.destroy(*ctx_);
        destroy_pipe(flow_pipe_);
        destroy_layout(flow_pl_);
        flow_dsl_holder_.destroy(*ctx_);
        particles_k_.destroy(*ctx_);
        ctx_->destroy_buffer(&flow_ubo_);
        ctx_->destroy_buffer(&flow_buf_);
        destroy_pipe(overlay_pipe_);
        destroy_pipe(overlay_fill_pipe_);
        destroy_layout(overlay_pl_);
        overlay_dsl_holder_.destroy(*ctx_);
        ctx_->destroy_buffer(&overlay_buf_);
        compose_k_.destroy(*ctx_);
        up_k_.destroy(*ctx_);
        down_k_.destroy(*ctx_);
        accum_k_.destroy(*ctx_);
        ctx_->destroy_buffer(&compose_ubo_);
        for (int i = 0; i < 3; ++i) {
            ctx_->destroy_buffer(&down_ubo_[i]);
        }
        ctx_->destroy_buffer(&accum_ubo_);
        destroy_pipe(mesh_pipe_);
        destroy_pipe(volume_pipe_);
        destroy_pipe(slice_pipe_);
        destroy_pipe(marker_pipe_);
        destroy_layout(mesh_pl_);
        destroy_layout(vol_pl_);
        mesh_dsl_holder_.destroy(*ctx_);
        vol_dsl_holder_.destroy(*ctx_);
        if (samp_3d_ != VK_NULL_HANDLE) {
            vkDestroySampler(ctx_->device, samp_3d_, nullptr);
            samp_3d_ = VK_NULL_HANDLE;
        }
        if (samp_1d_ != VK_NULL_HANDLE) {
            vkDestroySampler(ctx_->device, samp_1d_, nullptr);
            samp_1d_ = VK_NULL_HANDLE;
        }
        if (samp_nearest_ != VK_NULL_HANDLE) {
            vkDestroySampler(ctx_->device, samp_nearest_, nullptr);
            samp_nearest_ = VK_NULL_HANDLE;
        }
        shadow_k_.destroy(*ctx_);
        dilate_k_.destroy(*ctx_);
        occ_k_.destroy(*ctx_);
        ctx_->destroy_image(&occ_a_);
        ctx_->destroy_image(&occ_b_);
        ctx_->destroy_image(&shadow_vol_);
        ctx_->destroy_image(&phase_tex_);
        ctx_->destroy_image(&fallback_tex_);
        ctx_->destroy_buffer(&scene_ubuf_);
        ctx_->destroy_buffer(&gizmo_ubuf_);
        ctx_->destroy_buffer(&volume_ubuf_);
        ctx_->destroy_buffer(&marker_inst_vbuf_);
        ctx_->destroy_buffer(&marker_vbuf_);
        ctx_->destroy_buffer(&gizmo_vbuf_);
        ctx_->destroy_buffer(&cube_vbuf_);
        ctx_->destroy_buffer(&zlabel_vbuf_);
        ctx_->destroy_buffer(&mesh_vbuf_);
        ctx_->destroy_buffer(&staging_);
        // Reset every cached memo with its destroyed resource so a re-initialize
        // (live scene switch) starts clean: a stale staging_bytes_ would skip
        // the staging create and memcpy into a null map; a stale bound-view
        // handle could alias a recycled handle and skip the re-bind.
        staging_bytes_ = 0;
        mesh_vbuf_bytes_ = 0;
        mesh_vertex_count_ = 0;
        overlay_buf_bytes_ = 0;
        volume_bound_view_ = VK_NULL_HANDLE;
        flow_vel_bound_view_ = VK_NULL_HANDLE;
        aux_valid_ = false;
        accum_frames_ = 0;
        flow_frame_ = 0;
        flow_was_on_ = false;
        // Every descriptor set died with the arena's pools: null the handles
        // too, or the allocate-once memos (create_post_chain's accum_set_
        // guard) would skip re-allocation and write to freed sets.
        scene_set_ = VK_NULL_HANDLE;
        gizmo_set_ = VK_NULL_HANDLE;
        volume_set_ = VK_NULL_HANDLE;
        accum_set_ = VK_NULL_HANDLE;
        for (int i = 0; i < 3; ++i) {
            down_set_[i] = VK_NULL_HANDLE;
        }
        up_set_[0] = VK_NULL_HANDLE;
        up_set_[1] = VK_NULL_HANDLE;
        compose_set_ = VK_NULL_HANDLE;
        down0_color_set_ = VK_NULL_HANDLE;
        compose_color_set_ = VK_NULL_HANDLE;
        occ_set_ = VK_NULL_HANDLE;
        dilate_set_ = VK_NULL_HANDLE;
        shadow_set_ = VK_NULL_HANDLE;
        particles_set_ = VK_NULL_HANDLE;
        flow_set_ = VK_NULL_HANDLE;
        overlay_set_ = VK_NULL_HANDLE;
        marker_vertex_count_ = 0;
        marker_instance_count_ = 0;
        ctx_ = nullptr;
    }

private:
    // std140-compatible per-pass uniform blocks (match the .vert/.frag).
    struct MeshUbo {
        float mvp[16];
        float eye[4];
    };
    struct alignas(16) AccumParams {
        std::int32_t accumulate = 0;
        std::int32_t pad[3] = {};
    };
    struct alignas(16) DownParams {
        std::int32_t bright = 0;
        float threshold = 0.0f;
        float pad[2] = {};
    };
    struct alignas(16) ComposeParams {
        float bloom_strength = 0.0f;
        float exposure = 0.0f;
        float frame = 0.0f;
        float pad = 0.0f;
    };

    // Display tuning.
    static constexpr float kBloomStrength = 0.35f;
    static constexpr float kBloomThreshold = 0.6f;
    static constexpr float kExposure = 1.0f;
    static constexpr float kStreakLifetime = 600.0f;  // frames
    static constexpr float kFlashTint[3] = {0.55f, 0.42f, 0.18f};
    // A perpendicular 2-Bohr slab crossing reads ~50% opaque (1 - e^{-2k}).
    static constexpr float kBarrierFogDensity = 0.35f;

    struct VolumeUbo {
        float mvp[16];
        float eye[4];
        float box_min[4];
        float box_max[4];
        // proton_*: dead (the old proton sphere, superseded by marker_*); no
        // stage reads them. viz_ubo.slang mirrors them: delete both together,
        // keeping std140 packing.
        float proton_center[4];
        float proton_color[4];
        float inv_peak = 0.0f;
        float absorbance = 0.0f;
        float proton_radius = 0.0f;
        float jitter_frame = 0.0f;  // temporal raymarch jitter rotation
        float clip[4] = {0, 2, 1, 0};   // enable, axis, sign, offset
        float slice[4] = {0, 2, 0, 0};  // enable, axis, offset, map mode
        float barrier[4] = {0, 0, 0, 0};  // enable, x_lo, x_hi, fog density
        // Marker balls (volume.frag): xyz+radius / rgb+opacity per ball,
        // count in marker_meta[0]; float4-aligned for std140.
        float marker_cr[kMaxMarkers][4] = {};
        float marker_col[kMaxMarkers][4] = {};
        float marker_meta[4] = {0, 0, 0, 0};  // count
    };

    struct DslHolder {
        VkDescriptorSetLayout set = VK_NULL_HANDLE;
        void destroy(DeviceContext& ctx) {
            if (set != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(ctx.device, set, nullptr);
                set = VK_NULL_HANDLE;
            }
        }
    };

    static constexpr std::uint32_t kCubeVerts = 36;  // volume proxy, 12 triangles
    static constexpr std::uint32_t kSliceVerts = 6;  // slice.vert's kST

    // GL clip conventions (the ses camera's output) -> Vulkan clip: y is
    // flipped and depth maps [-1,1] -> [0,1].
    static void store_corrected_mvp(const ses::Mat4& mvp, float* out16) {
        ses::Mat4 c{};  // column-major
        c.m[0] = 1.0;
        c.m[5] = -1.0;
        c.m[10] = 0.5;
        c.m[14] = 0.5;
        c.m[15] = 1.0;
        const ses::Mat4 corrected = c * mvp;
        for (int i = 0; i < 16; ++i) {
            out16[i] = static_cast<float>(corrected.m[i]);
        }
    }

    static void set_viewport_scissor(VkCommandBuffer cb, int x, int y, int w,
                                     int h, float dmin, float dmax) {
        VkViewport vp{};
        vp.x = static_cast<float>(x);
        vp.y = static_cast<float>(y);
        vp.width = static_cast<float>(w);
        vp.height = static_cast<float>(h);
        vp.minDepth = dmin;
        vp.maxDepth = dmax;
        vkCmdSetViewport(cb, 0, 1, &vp);
        VkRect2D sc{{x, y},
                    {static_cast<std::uint32_t>(w),
                     static_cast<std::uint32_t>(h)}};
        vkCmdSetScissor(cb, 0, 1, &sc);
    }

    bool create_samplers() {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(ctx_->device, &sci, nullptr, &samp_3d_) !=
            VK_SUCCESS) {
            return false;
        }
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;  // cyclic phase LUT
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        if (vkCreateSampler(ctx_->device, &sci, nullptr, &samp_1d_) !=
            VK_SUCCESS) {
            return false;
        }
        sci.magFilter = VK_FILTER_NEAREST;  // conservative occupancy tests
        sci.minFilter = VK_FILTER_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        return vkCreateSampler(ctx_->device, &sci, nullptr, &samp_nearest_) ==
               VK_SUCCESS;
    }

    // Fixed-size aux volumes in grid-independent normalized coords: occupancy
    // (build + dilated) + shadow transmittance, rebuilt on field/absorbance
    // change.
    bool create_volume_aux(const RenderKernels& blobs) {
        const auto simg = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        const auto cis = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        const auto ubo = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (!occ_k_.create(*ctx_, blobs.occupancy.data(), blobs.occupancy.size(),
                           {{0, simg}, {1, ubo}, {2, cis}}) ||
            !dilate_k_.create(*ctx_, blobs.occ_dilate.data(),
                              blobs.occ_dilate.size(),
                              {{0, simg}, {1, simg}}) ||
            !shadow_k_.create(*ctx_, blobs.shadow.data(), blobs.shadow.size(),
                              {{0, simg}, {1, ubo}, {2, cis}})) {
            return false;
        }
        const auto create_aux = [this](std::uint32_t n,
                                       DeviceContext::Image* out) {
            return ctx_->create_storage_image_3d(n, n, n, VK_FORMAT_R32_SFLOAT,
                                                 out);
        };
        if (!create_aux(kOccSize, &occ_a_) ||
            !create_aux(kOccSize, &occ_b_) ||
            !create_aux(kShadowSize, &shadow_vol_)) {
            return false;
        }
        if (!one_shot([this](VkCommandBuffer cb) {
                transition_to_general(cb, {&occ_a_, &occ_b_, &shadow_vol_});
            })) {
            return false;
        }

        occ_set_ = arena_.allocate(*ctx_, occ_k_.set_layout());
        dilate_set_ = arena_.allocate(*ctx_, dilate_k_.set_layout());
        shadow_set_ = arena_.allocate(*ctx_, shadow_k_.set_layout());
        if (occ_set_ == VK_NULL_HANDLE || dilate_set_ == VK_NULL_HANDLE ||
            shadow_set_ == VK_NULL_HANDLE) {
            return false;
        }
        arena_.write_image(*ctx_, occ_set_, 0, occ_a_.view);
        arena_.write_buffer(*ctx_, occ_set_, 1, ubo, volume_ubuf_.buf,
                            sizeof(VolumeUbo));
        arena_.write_image(*ctx_, dilate_set_, 0, occ_b_.view);
        arena_.write_image(*ctx_, dilate_set_, 1, occ_a_.view);
        arena_.write_image(*ctx_, shadow_set_, 0, shadow_vol_.view);
        arena_.write_buffer(*ctx_, shadow_set_, 1, ubo, volume_ubuf_.buf,
                            sizeof(VolumeUbo));
        // Binding 2 (psi) of occ/shadow follows point_volume_binding; seed 3D.
        arena_.write_sampled(*ctx_, occ_set_, 2, occ_b_.view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        arena_.write_sampled(*ctx_, shadow_set_, 2, occ_b_.view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        return true;
    }

    bool create_ubos() {
        const MeshUbo m0{};
        const VolumeUbo v0{};
        return write_host(&scene_ubuf_, &m0, sizeof(m0),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) &&
               write_host(&gizmo_ubuf_, &m0, sizeof(m0),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) &&
               write_host(&volume_ubuf_, &v0, sizeof(v0),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) &&
               write_host(&zlabel_vbuf_, nullptr,
                          kZLabelVerts * kMeshVertexFloats * sizeof(float),
                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    }

    bool write_host(Buffer* b, const void* data, VkDeviceSize size,
                    VkBufferUsageFlags usage) {
        if (!ctx_->create_host_buffer(size, usage, b)) {
            return false;
        }
        if (data != nullptr) {
            std::memcpy(b->mapped, data, size);
            vmaFlushAllocation(ctx_->allocator, b->alloc, 0, VK_WHOLE_SIZE);
        }
        return true;
    }

    // OneShot scaffold: begin -> record(cb) -> submit_and_wait.
    bool one_shot(auto&& record,
                  std::source_location loc = std::source_location::current()) {
        OneShot shot;
        if (!shot.begin(*ctx_)) {
            return false;
        }
        record(shot.cb());
        const bool ok = shot.submit_and_wait(*ctx_, loc);
        return ok;
    }

    // Fresh storage images: UNDEFINED -> GENERAL before first compute access.
    static void transition_to_general(
        VkCommandBuffer cb,
        std::initializer_list<const DeviceContext::Image*> imgs) {
        for (const DeviceContext::Image* im : imgs) {
            image_layout_barrier(cb, im->img, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL,
                                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_ACCESS_SHADER_READ_BIT |
                                     VK_ACCESS_SHADER_WRITE_BIT);
        }
    }


    static constexpr VkFormat kSceneColorFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    static constexpr VkFormat kSceneDepthFormat = VK_FORMAT_D32_SFLOAT;

    bool create_target() {
        // COLOR_ATTACHMENT (scene draw) + STORAGE (post chain) + SAMPLED
        // (the bloom-down samples it; the shell samples present_).
        if (!create_attachment(kSceneColorFormat,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                   VK_IMAGE_USAGE_STORAGE_BIT |
                                   VK_IMAGE_USAGE_SAMPLED_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT, &color_, width_,
                               height_) ||
            !create_attachment(kSceneDepthFormat,
                               VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT, &depth_, width_,
                               height_)) {
            return false;
        }
        return create_post_chain();
    }

    bool create_attachment(VkFormat fmt, VkImageUsageFlags usage,
                           VkImageAspectFlags aspect,
                           DeviceContext::Image* out, std::uint32_t w,
                           std::uint32_t h) {
        return create_image(VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, fmt,
                            {w, h, 1}, usage, aspect, out);
    }

    bool create_image(VkImageType type, VkImageViewType view_type, VkFormat fmt,
                      VkExtent3D extent, VkImageUsageFlags usage,
                      VkImageAspectFlags aspect, DeviceContext::Image* out) {
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = type;
        ici.format = fmt;
        ici.extent = extent;
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VmaAllocationCreateInfo alc{};
        alc.usage = VMA_MEMORY_USAGE_AUTO;
        if (vmaCreateImage(ctx_->allocator, &ici, &alc, &out->img, &out->alloc,
                           nullptr) != VK_SUCCESS) {
            return false;
        }
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = out->img;
        vci.viewType = view_type;
        vci.format = fmt;
        vci.subresourceRange = {aspect, 0, 1, 0, 1};
        if (vkCreateImageView(ctx_->device, &vci, nullptr, &out->view) !=
            VK_SUCCESS) {
            ctx_->destroy_image(out);
            return false;
        }
        return true;
    }

    void destroy_target() {
        targets_ready_ = false;
        present_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
        ctx_->destroy_image(&color_);
        ctx_->destroy_image(&depth_);
        ctx_->destroy_image(&accum_);
        for (int i = 0; i < 3; ++i) {
            ctx_->destroy_image(&bloom_[i]);
        }
        ctx_->destroy_image(&present_);
    }

    // Post-chain images (all kept in GENERAL except present, which round-trips
    // to SHADER_READ_ONLY for the shell) + their sets, rebuilt on resize.
    bool create_post_chain() {
        const std::uint32_t hw = std::max(1u, width_ / 2);
        const std::uint32_t hh = std::max(1u, height_ / 2);
        const std::uint32_t qw = std::max(1u, hw / 2);
        const std::uint32_t qh = std::max(1u, hh / 2);
        const std::uint32_t ew = std::max(1u, qw / 2);
        const std::uint32_t eh = std::max(1u, qh / 2);
        const VkImageUsageFlags post_usage =
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!create_attachment(VK_FORMAT_R16G16B16A16_SFLOAT, post_usage,
                               VK_IMAGE_ASPECT_COLOR_BIT, &accum_, width_,
                               height_) ||
            !create_attachment(VK_FORMAT_R16G16B16A16_SFLOAT, post_usage,
                               VK_IMAGE_ASPECT_COLOR_BIT, &bloom_[0], hw, hh) ||
            !create_attachment(VK_FORMAT_R16G16B16A16_SFLOAT, post_usage,
                               VK_IMAGE_ASPECT_COLOR_BIT, &bloom_[1], qw, qh) ||
            !create_attachment(VK_FORMAT_R16G16B16A16_SFLOAT, post_usage,
                               VK_IMAGE_ASPECT_COLOR_BIT, &bloom_[2], ew, eh) ||
            // TRANSFER_SRC: the shell's --dump-frame readback copies from it.
            !create_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                               post_usage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                               VK_IMAGE_ASPECT_COLOR_BIT, &present_, width_,
                               height_)) {
            return false;
        }
        bloom_size_[0] = {hw, hh};
        bloom_size_[1] = {qw, qh};
        bloom_size_[2] = {ew, eh};

        if (!one_shot([this](VkCommandBuffer cb) {
                transition_to_general(cb, {&accum_, &bloom_[0], &bloom_[1],
                                           &bloom_[2], &present_});
            })) {
            return false;
        }
        present_layout_ = VK_IMAGE_LAYOUT_GENERAL;
        force_accum_reset_ = true;

        // (Re)point the post sets at the fresh images.
        const auto ubo = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (accum_set_ == VK_NULL_HANDLE) {
            accum_set_ = arena_.allocate(*ctx_, accum_k_.set_layout());
            for (int i = 0; i < 3; ++i) {
                down_set_[i] = arena_.allocate(*ctx_, down_k_.set_layout());
            }
            for (int i = 0; i < 2; ++i) {
                up_set_[i] = arena_.allocate(*ctx_, up_k_.set_layout());
            }
            compose_set_ = arena_.allocate(*ctx_, compose_k_.set_layout());
            // Interactive-frame variants: bloom + composite read the scene color
            // directly (accumulation skipped).
            down0_color_set_ = arena_.allocate(*ctx_, down_k_.set_layout());
            compose_color_set_ = arena_.allocate(*ctx_, compose_k_.set_layout());
            if (accum_set_ == VK_NULL_HANDLE ||
                down_set_[0] == VK_NULL_HANDLE ||
                down_set_[1] == VK_NULL_HANDLE ||
                down_set_[2] == VK_NULL_HANDLE ||
                up_set_[0] == VK_NULL_HANDLE || up_set_[1] == VK_NULL_HANDLE ||
                compose_set_ == VK_NULL_HANDLE ||
                down0_color_set_ == VK_NULL_HANDLE ||
                compose_color_set_ == VK_NULL_HANDLE) {
                accum_set_ = VK_NULL_HANDLE;
                for (int i = 0; i < 3; ++i) {
                    down_set_[i] = VK_NULL_HANDLE;
                }
                for (int i = 0; i < 2; ++i) {
                    up_set_[i] = VK_NULL_HANDLE;
                }
                compose_set_ = VK_NULL_HANDLE;
                down0_color_set_ = VK_NULL_HANDLE;
                compose_color_set_ = VK_NULL_HANDLE;
                return false;
            }
        }
        arena_.write_image(*ctx_, accum_set_, 0, color_.view);
        arena_.write_image(*ctx_, accum_set_, 1, accum_.view);
        arena_.write_buffer(*ctx_, accum_set_, 2, ubo, accum_ubo_.buf,
                            sizeof(AccumParams));
        // Down pyramid: accum -> half (bright pass) -> quarter -> eighth;
        // sampled reads run in GENERAL.
        const VkImageView down_src[3] = {accum_.view, bloom_[0].view,
                                         bloom_[1].view};
        for (int i = 0; i < 3; ++i) {
            arena_.write_sampled(*ctx_, down_set_[i], 0, down_src[i], samp_3d_,
                                 VK_IMAGE_LAYOUT_GENERAL);
            arena_.write_image(*ctx_, down_set_[i], 1, bloom_[i].view);
            arena_.write_buffer(*ctx_, down_set_[i], 2, ubo,
                                down_ubo_[i].buf, sizeof(DownParams));
        }
        // Upsample additive: eighth -> quarter, quarter -> half.
        arena_.write_sampled(*ctx_, up_set_[0], 0, bloom_[2].view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        arena_.write_image(*ctx_, up_set_[0], 1, bloom_[1].view);
        arena_.write_sampled(*ctx_, up_set_[1], 0, bloom_[1].view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        arena_.write_image(*ctx_, up_set_[1], 1, bloom_[0].view);
        // Compose: accum + half-res bloom -> present.
        arena_.write_image(*ctx_, compose_set_, 0, accum_.view);
        arena_.write_sampled(*ctx_, compose_set_, 1, bloom_[0].view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        arena_.write_image(*ctx_, compose_set_, 2, present_.view);
        arena_.write_buffer(*ctx_, compose_set_, 3, ubo, compose_ubo_.buf,
                            sizeof(ComposeParams));
        arena_.write_sampled(*ctx_, down0_color_set_, 0, color_.view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        arena_.write_image(*ctx_, down0_color_set_, 1, bloom_[0].view);
        arena_.write_buffer(*ctx_, down0_color_set_, 2, ubo, down_ubo_[0].buf,
                            sizeof(DownParams));
        arena_.write_image(*ctx_, compose_color_set_, 0, color_.view);
        arena_.write_sampled(*ctx_, compose_color_set_, 1, bloom_[0].view,
                             samp_3d_, VK_IMAGE_LAYOUT_GENERAL);
        arena_.write_image(*ctx_, compose_color_set_, 2, present_.view);
        arena_.write_buffer(*ctx_, compose_color_set_, 3, ubo,
                            compose_ubo_.buf, sizeof(ComposeParams));

        // Constant down-pass params (bright threshold on the first).
        const DownParams d0{.bright = 1, .threshold = kBloomThreshold};
        const DownParams dn{};
        write_ubo(*ctx_, down_ubo_[0], d0);
        write_ubo(*ctx_, down_ubo_[1], dn);
        write_ubo(*ctx_, down_ubo_[2], dn);
        targets_ready_ = true;
        return true;
    }

    VkShaderModule make_module(Blob spv) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size();
        smci.pCode = reinterpret_cast<const std::uint32_t*>(spv.data());
        VkShaderModule mod = VK_NULL_HANDLE;
        vkCreateShaderModule(ctx_->device, &smci, nullptr, &mod);
        return mod;
    }

    bool create_pipelines(const RenderKernels& blobs) {
        const VkShaderStageFlags vf =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        {
            const VkDescriptorSetLayoutBinding b{
                0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, vf, nullptr};
            VkDescriptorSetLayoutCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            ci.bindingCount = 1;
            ci.pBindings = &b;
            if (vkCreateDescriptorSetLayout(ctx_->device, &ci, nullptr,
                                            &mesh_dsl_holder_.set) !=
                VK_SUCCESS) {
                return false;
            }
        }
        {
            const VkDescriptorSetLayoutBinding bs[5] = {
                {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, vf, nullptr},
                {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                 VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                 VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                 VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
                {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                 VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            ci.bindingCount = 5;
            ci.pBindings = bs;
            if (vkCreateDescriptorSetLayout(ctx_->device, &ci, nullptr,
                                            &vol_dsl_holder_.set) !=
                VK_SUCCESS) {
                return false;
            }
        }
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &mesh_dsl_holder_.set;
        if (vkCreatePipelineLayout(ctx_->device, &plci, nullptr, &mesh_pl_) !=
            VK_SUCCESS) {
            return false;
        }
        plci.pSetLayouts = &vol_dsl_holder_.set;
        if (vkCreatePipelineLayout(ctx_->device, &plci, nullptr, &vol_pl_) !=
            VK_SUCCESS) {
            return false;
        }

        const VkVertexInputBindingDescription mesh_binds[] = {
            {0, 9 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX},
        };
        const VkVertexInputAttributeDescription mesh_attrs[] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 3 * sizeof(float)},
            {2, 0, VK_FORMAT_R32G32B32_SFLOAT, 6 * sizeof(float)},
        };
        const VkVertexInputBindingDescription cube_binds[] = {
            {0, 3 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX},
        };
        const VkVertexInputAttributeDescription cube_attrs[] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        };
        const VkVertexInputBindingDescription marker_binds[] = {
            {0, 6 * sizeof(float), VK_VERTEX_INPUT_RATE_VERTEX},
            {1, 8 * sizeof(float), VK_VERTEX_INPUT_RATE_INSTANCE},
        };
        const VkVertexInputAttributeDescription marker_attrs[] = {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, 3 * sizeof(float)},
            {2, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0},
            {3, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 4 * sizeof(float)},
        };
        mesh_pipe_ = build_pipeline({.vs = blobs.mesh_vert,
                                     .fs = blobs.mesh_frag,
                                     .layout = mesh_pl_,
                                     .binds = mesh_binds,
                                     .attrs = mesh_attrs,
                                     .depth = Depth::TestAndWrite,
                                     .blend = Blend::Off});
        volume_pipe_ = build_pipeline({.vs = blobs.volume_vert,
                                       .fs = blobs.volume_frag,
                                       .layout = vol_pl_,
                                       .binds = cube_binds,
                                       .attrs = cube_attrs,
                                       .cull = VK_CULL_MODE_FRONT_BIT});
        slice_pipe_ = build_pipeline({.vs = blobs.slice_vert,
                                      .fs = blobs.slice_frag,
                                      .layout = vol_pl_});
        marker_pipe_ = build_pipeline({.vs = blobs.marker_vert,
                                       .fs = blobs.marker_frag,
                                       .layout = mesh_pl_,
                                       .binds = marker_binds,
                                       .attrs = marker_attrs,
                                       .depth = Depth::Test});
        return mesh_pipe_ != VK_NULL_HANDLE && volume_pipe_ != VK_NULL_HANDLE &&
               slice_pipe_ != VK_NULL_HANDLE &&
               marker_pipe_ != VK_NULL_HANDLE;
    }

    enum class Depth { Off, Test, TestAndWrite };
    enum class Blend { Off, Premultiplied };

    struct PipelineDesc {
        Blob vs;
        Blob fs;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        std::span<const VkVertexInputBindingDescription> binds{};
        std::span<const VkVertexInputAttributeDescription> attrs{};
        VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkCullModeFlags cull = VK_CULL_MODE_NONE;
        Depth depth = Depth::Off;
        Blend blend = Blend::Premultiplied;
    };

    VkPipeline build_pipeline(const PipelineDesc& desc) {
        VkShaderModule vs = make_module(desc.vs);
        VkShaderModule fs = make_module(desc.fs);
        if (vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) {
            if (vs != VK_NULL_HANDLE) {
                vkDestroyShaderModule(ctx_->device, vs, nullptr);
            }
            if (fs != VK_NULL_HANDLE) {
                vkDestroyShaderModule(ctx_->device, fs, nullptr);
            }
            std::fprintf(stderr, "vk_render: shader module create failed\n");
            return VK_NULL_HANDLE;
        }
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vin{};
        vin.sType =
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vin.vertexBindingDescriptionCount =
            static_cast<std::uint32_t>(desc.binds.size());
        vin.pVertexBindingDescriptions = desc.binds.data();
        vin.vertexAttributeDescriptionCount =
            static_cast<std::uint32_t>(desc.attrs.size());
        vin.pVertexAttributeDescriptions = desc.attrs.data();

        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = desc.topology;

        VkPipelineViewportStateCreateInfo vpst{};
        vpst.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vpst.viewportCount = 1;
        vpst.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = desc.cull;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType =
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = desc.depth != Depth::Off ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable =
            desc.depth == Depth::TestAndWrite ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_LESS;

        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (desc.blend == Blend::Premultiplied) {
            ba.blendEnable = VK_TRUE;
            ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.colorBlendOp = VK_BLEND_OP_ADD;
            ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            ba.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        VkPipelineColorBlendStateCreateInfo cbst{};
        cbst.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cbst.attachmentCount = 1;
        cbst.pAttachments = &ba;

        const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT,
                                       VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynst{};
        dynst.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynst.dynamicStateCount = 2;
        dynst.pDynamicStates = dyn;

        // Dynamic rendering: pipeline declares attachment formats (no render
        // pass).
        VkPipelineRenderingCreateInfo prci{};
        prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        prci.colorAttachmentCount = 1;
        prci.pColorAttachmentFormats = &kSceneColorFormat;
        prci.depthAttachmentFormat = kSceneDepthFormat;
        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &prci;
        gpci.stageCount = 2;
        gpci.pStages = stages;
        gpci.pVertexInputState = &vin;
        gpci.pInputAssemblyState = &ia;
        gpci.pViewportState = &vpst;
        gpci.pRasterizationState = &rs;
        gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &ds;
        gpci.pColorBlendState = &cbst;
        gpci.pDynamicState = &dynst;
        gpci.layout = desc.layout;
        gpci.renderPass = VK_NULL_HANDLE;
        VkPipeline pipe = VK_NULL_HANDLE;
        if (vkCreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gpci,
                                      nullptr, &pipe) != VK_SUCCESS) {
            std::fprintf(stderr, "vk_render: graphics pipeline create failed\n");
            pipe = VK_NULL_HANDLE;
        }
        vkDestroyShaderModule(ctx_->device, vs, nullptr);
        vkDestroyShaderModule(ctx_->device, fs, nullptr);
        return pipe;
    }

    bool create_post_kernels(const RenderKernels& blobs) {
        const auto simg = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        const auto cis = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        const auto ubo = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (!accum_k_.create(*ctx_, blobs.accum.data(), blobs.accum.size(),
                             {{0, simg}, {1, simg}, {2, ubo}}) ||
            !down_k_.create(*ctx_, blobs.bloom_down.data(),
                            blobs.bloom_down.size(),
                            {{0, cis}, {1, simg}, {2, ubo}}) ||
            !up_k_.create(*ctx_, blobs.bloom_up.data(), blobs.bloom_up.size(),
                          {{0, cis}, {1, simg}}) ||
            !compose_k_.create(*ctx_, blobs.compose.data(), blobs.compose.size(),
                               {{0, simg}, {1, cis}, {2, simg}, {3, ubo}})) {
            return false;
        }
        const AccumParams accum0{};
        const DownParams down0{};
        const ComposeParams compose0{};
        return write_host(&accum_ubo_, &accum0, sizeof(accum0),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) &&
               write_host(&down_ubo_[0], &down0, sizeof(down0),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) &&
               write_host(&down_ubo_[1], &down0, sizeof(down0),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) &&
               write_host(&down_ubo_[2], &down0, sizeof(down0),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) &&
               write_host(&compose_ubo_, &compose0, sizeof(compose0),
                          VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    }

    // Probability-flow streaklines: the trail SSBO, its advection kernel, and
    // the LINE_STRIP pipeline drawn inside the scene pass.
    bool create_flow(const RenderKernels& blobs) {
        const auto sbuf = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const auto cis = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        const auto ubo = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        if (!particles_k_.create(*ctx_, blobs.particles.data(),
                                 blobs.particles.size(),
                                 {{0, sbuf}, {1, ubo}, {2, cis}, {3, cis}})) {
            return false;
        }
        // Flow draw set layout: trail SSBO + volume UBO, vertex stage (flow.vert
        // draws premultiplied white; it samples neither psi nor the LUT).
        {
            const VkDescriptorSetLayoutBinding bs[] = {
                {0, sbuf, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
                {1, ubo, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            ci.bindingCount = static_cast<std::uint32_t>(std::size(bs));
            ci.pBindings = bs;
            if (vkCreateDescriptorSetLayout(ctx_->device, &ci, nullptr,
                                            &flow_dsl_holder_.set) !=
                VK_SUCCESS) {
                return false;
            }
        }
        // Push constant trail_len: flow.vert indexes
        // trail[instance*trail_len + vertex] and fades along the streak.
        const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0,
                                      sizeof(std::int32_t)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &flow_dsl_holder_.set;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(ctx_->device, &plci, nullptr, &flow_pl_) !=
            VK_SUCCESS) {
            return false;
        }
        flow_pipe_ =
            build_pipeline({.vs = blobs.flow_vert,
                            .fs = blobs.flow_frag,
                            .layout = flow_pl_,
                            .topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP});
        if (flow_pipe_ == VK_NULL_HANDLE) {
            return false;
        }

        // Seed the trail buffer: every slot collapsed to one born-dead position
        // in the inner half; the first frame respawns them onto |psi|^2.
        std::vector<float> seed(4 * kFlowStreaks * kFlowTrail);
        std::uint32_t rng = 0x9e3779b9u;
        auto rnd = [&rng]() {
            rng = rng * 747796405u + 2891336453u;
            std::uint32_t w = ((rng >> ((rng >> 28u) + 4u)) ^ rng) * 277803737u;
            w = (w >> 22u) ^ w;
            return static_cast<float>(w) / 4294967296.0f;
        };
        const float ext[3] = {
            static_cast<float>(grid_.x.xmax - grid_.x.xmin),
            static_cast<float>(grid_.y.xmax - grid_.y.xmin),
            static_cast<float>(grid_.z.xmax - grid_.z.xmin)};
        const float lo[3] = {static_cast<float>(grid_.x.xmin),
                             static_cast<float>(grid_.y.xmin),
                             static_cast<float>(grid_.z.xmin)};
        for (std::uint32_t i = 0; i < kFlowStreaks; ++i) {
            const float px = lo[0] + ext[0] * (0.25f + 0.5f * rnd());
            const float py = lo[1] + ext[1] * (0.25f + 0.5f * rnd());
            const float pz = lo[2] + ext[2] * (0.25f + 0.5f * rnd());
            for (std::uint32_t k = 0; k < kFlowTrail; ++k) {
                const std::size_t o = 4 * (i * kFlowTrail + k);
                seed[o + 0] = px;
                seed[o + 1] = py;
                seed[o + 2] = pz;
                seed[o + 3] = 1e9f;  // born dead
            }
        }
        if (!upload_device_buffer(&flow_buf_, seed.data(),
                                  seed.size() * sizeof(float),
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  VK_ACCESS_SHADER_READ_BIT |
                                      VK_ACCESS_SHADER_WRITE_BIT)) {
            return false;
        }

        const FlowParams zero_params{};
        if (!write_host(&flow_ubo_, &zero_params, sizeof(FlowParams),
                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)) {
            return false;
        }
        particles_set_ = arena_.allocate(*ctx_, particles_k_.set_layout());
        flow_set_ = arena_.allocate(*ctx_, flow_dsl_holder_.set);
        if (particles_set_ == VK_NULL_HANDLE || flow_set_ == VK_NULL_HANDLE) {
            return false;
        }
        arena_.write_buffer(*ctx_, particles_set_, 0, sbuf, flow_buf_.buf);
        arena_.write_buffer(*ctx_, particles_set_, 1, ubo, flow_ubo_.buf,
                            sizeof(FlowParams));
        arena_.write_buffer(*ctx_, flow_set_, 0, sbuf, flow_buf_.buf);
        arena_.write_buffer(*ctx_, flow_set_, 1, ubo, volume_ubuf_.buf,
                            sizeof(VolumeUbo));
        // Bindings 2 & 3 (psi, velocity) pointed per frame; seed with 3D view.
        arena_.write_sampled(*ctx_, particles_set_, 2, occ_b_.view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        arena_.write_sampled(*ctx_, particles_set_, 3, occ_b_.view, samp_3d_,
                             VK_IMAGE_LAYOUT_GENERAL);
        return true;
    }

    // Scene overlays: LINE_STRIP + TRIANGLE_STRIP pipelines vertex-pulling one
    // packed SSBO [positions 3f...][colors 4f...]; mvp = scene MeshUbo.
    bool create_overlay(const RenderKernels& blobs) {
        const auto sbuf = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        const auto ubo = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        {
            const VkDescriptorSetLayoutBinding bs[2] = {
                {0, sbuf, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
                {1, ubo, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
            };
            VkDescriptorSetLayoutCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            ci.bindingCount = 2;
            ci.pBindings = bs;
            if (vkCreateDescriptorSetLayout(ctx_->device, &ci, nullptr,
                                            &overlay_dsl_holder_.set) !=
                VK_SUCCESS) {
                return false;
            }
        }
        const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0,
                                      8 * sizeof(float)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &overlay_dsl_holder_.set;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (vkCreatePipelineLayout(ctx_->device, &plci, nullptr,
                                   &overlay_pl_) != VK_SUCCESS) {
            return false;
        }
        overlay_pipe_ =
            build_pipeline({.vs = blobs.overlay_vert,
                            .fs = blobs.overlay_frag,
                            .layout = overlay_pl_,
                            .topology = VK_PRIMITIVE_TOPOLOGY_LINE_STRIP});
        if (overlay_pipe_ == VK_NULL_HANDLE) {
            return false;
        }
        overlay_fill_pipe_ =
            build_pipeline({.vs = blobs.overlay_vert,
                            .fs = blobs.overlay_frag,
                            .layout = overlay_pl_,
                            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP});
        if (overlay_fill_pipe_ == VK_NULL_HANDLE) {
            return false;
        }
        // Seed a minimal SSBO so the set is valid before the first upload
        // grows it.
        const float zeros[12] = {};
        if (!write_host(&overlay_buf_, zeros, sizeof(zeros),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
            return false;
        }
        overlay_buf_bytes_ = sizeof(zeros);
        overlay_set_ = arena_.allocate(*ctx_, overlay_dsl_holder_.set);
        if (overlay_set_ == VK_NULL_HANDLE) {
            return false;
        }
        arena_.write_buffer(*ctx_, overlay_set_, 0, sbuf, overlay_buf_.buf);
        arena_.write_buffer(*ctx_, overlay_set_, 1, ubo, scene_ubuf_.buf,
                            sizeof(MeshUbo));
        return true;
    }

    // Pack the frame's overlay curves into the grow-only SSBO (descriptor
    // re-pointed on regrow): positions first, then the rgba curves' colors.
    // Records each curve's first vertex (firstVertex) and each rgba curve's
    // color base (push-constant offset).
    bool upload_overlay(const FrameInput& in) {
        const int nc = std::min(in.overlay_count, kMaxOverlayCurves);
        std::size_t total = 0;
        std::size_t ctotal = 0;
        for (int c = 0; c < nc; ++c) {
            if (in.overlay[c].xyz != nullptr && in.overlay[c].count > 0) {
                total += static_cast<std::size_t>(in.overlay[c].count);
                if (in.overlay[c].rgba != nullptr) {
                    ctotal += static_cast<std::size_t>(in.overlay[c].count);
                }
            }
        }
        if (total == 0) {
            return true;
        }
        const VkDeviceSize bytes = (total * 3 + ctotal * 4) * sizeof(float);
        if (bytes > overlay_buf_bytes_) {
            vkDeviceWaitIdle(ctx_->device);
            ctx_->destroy_buffer(&overlay_buf_);
            const VkDeviceSize grown = grown_bytes(overlay_buf_bytes_, bytes);
            if (!ctx_->create_host_buffer(
                    grown, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    &overlay_buf_)) {
                overlay_buf_bytes_ = 0;
                return false;
            }
            overlay_buf_bytes_ = grown;
            arena_.write_buffer(*ctx_, overlay_set_, 0,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                overlay_buf_.buf);
        }
        float* dst = static_cast<float*>(overlay_buf_.mapped);
        int first = 0;
        std::size_t col = total * 3;  // color region starts after positions
        for (int c = 0; c < nc; ++c) {
            overlay_first_[c] = first;
            const OverlayCurve& cv = in.overlay[c];
            if (cv.xyz == nullptr || cv.count <= 0) {
                continue;
            }
            std::memcpy(dst + 3 * first, cv.xyz,
                        static_cast<std::size_t>(cv.count) * 3 *
                            sizeof(float));
            if (cv.rgba != nullptr) {
                std::memcpy(dst + col, cv.rgba,
                            static_cast<std::size_t>(cv.count) * 4 *
                                sizeof(float));
                // Shader color address = 4*gl_VertexIndex + offset; gl_VertexIndex
                // includes firstVertex, so fold the position base out (may go
                // negative; shader uses ints).
                overlay_col_off_[c] = static_cast<int>(col) - 4 * first;
                col += static_cast<std::size_t>(cv.count) * 4;
            }
            first += cv.count;
        }
        vmaFlushAllocation(ctx_->allocator, overlay_buf_.alloc, 0,
                           VK_WHOLE_SIZE);
        return true;
    }

    // Record the post chain: accumulation (skipped on interactive frames),
    // the dual-filter bloom pyramid, and the tonemapped composite into the
    // present image (handed to SHADER_READ_ONLY for the shell).
    void record_post(VkCommandBuffer cb, bool use_accum) {
        auto dispatch_2d = [cb](const Kernel& k, VkDescriptorSet set,
                                std::uint32_t w, std::uint32_t h) {
            k.bind(cb, set);
            vkCmdDispatch(cb, group_count(w, kPostGroup),
                          group_count(h, kPostGroup), 1);
        };
        if (use_accum) {
            dispatch_2d(accum_k_, accum_set_, width_, height_);
            barrier_compute_to_compute(cb);
        }
        // Bright pass + down pyramid.
        dispatch_2d(down_k_, use_accum ? down_set_[0] : down0_color_set_,
                    bloom_size_[0].width, bloom_size_[0].height);
        barrier_compute_to_compute(cb);
        dispatch_2d(down_k_, down_set_[1], bloom_size_[1].width,
                    bloom_size_[1].height);
        barrier_compute_to_compute(cb);
        dispatch_2d(down_k_, down_set_[2], bloom_size_[2].width,
                    bloom_size_[2].height);
        barrier_compute_to_compute(cb);
        // Up pyramid (additive).
        dispatch_2d(up_k_, up_set_[0], bloom_size_[1].width,
                    bloom_size_[1].height);
        barrier_compute_to_compute(cb);
        dispatch_2d(up_k_, up_set_[1], bloom_size_[0].width,
                    bloom_size_[0].height);
        barrier_compute_to_compute(cb);
        // Composite -> present, then hand it to the shell's sampling.
        if (present_layout_ != VK_IMAGE_LAYOUT_GENERAL) {
            image_layout_barrier(
                cb, present_.img, present_layout_, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT);
        }
        dispatch_2d(compose_k_, use_accum ? compose_set_ : compose_color_set_,
                    width_, height_);
        image_layout_barrier(cb, present_.img, VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_ACCESS_SHADER_READ_BIT);
        present_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    void destroy_pipe(VkPipeline& p) {
        if (p != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx_->device, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    }
    void destroy_layout(VkPipelineLayout& l) {
        if (l != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(ctx_->device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
    }

    // ---- static geometry --------------------------------------------------
    static float* put_vertex(float* row, const ses::Vec3d& pt,
                             const ses::Vec3d& n, float r, float g, float b) {
        row[0] = static_cast<float>(pt.x);
        row[1] = static_cast<float>(pt.y);
        row[2] = static_cast<float>(pt.z);
        row[3] = static_cast<float>(n.x);
        row[4] = static_cast<float>(n.y);
        row[5] = static_cast<float>(n.z);
        row[6] = r;
        row[7] = g;
        row[8] = b;
        return row + kMeshVertexFloats;
    }

    bool upload_device_vbuf(Buffer* dst, const void* data,
                            VkDeviceSize bytes) {
        return upload_device_buffer(dst, data, bytes,
                                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                    VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT);
    }

    // Fresh device-local buffer filled through staging; dst_* = first reader.
    bool upload_device_buffer(Buffer* dst, const void* data, VkDeviceSize bytes,
                              VkBufferUsageFlags usage,
                              VkPipelineStageFlags2 dst_stage,
                              VkAccessFlags2 dst_access) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo alc{};
        alc.usage = VMA_MEMORY_USAGE_AUTO;
        if (vmaCreateBuffer(ctx_->allocator, &bci, &alc, &dst->buf,
                            &dst->alloc, nullptr) != VK_SUCCESS) {
            return false;
        }
        if (!ensure_staging(bytes)) {
            return false;
        }
        std::memcpy(staging_.mapped, data, bytes);
        vmaFlushAllocation(ctx_->allocator, staging_.alloc, 0, VK_WHOLE_SIZE);
        return one_shot([&](VkCommandBuffer cb) {
            const VkBufferCopy up{0, 0, bytes};
            vkCmdCopyBuffer(cb, staging_.buf, dst->buf, 1, &up);
            memory_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_ACCESS_TRANSFER_WRITE_BIT,
                           dst_stage, dst_access);
        });
    }

    bool ensure_staging(VkDeviceSize bytes) {
        if (bytes <= staging_bytes_) {
            return true;
        }
        vkDeviceWaitIdle(ctx_->device);
        ctx_->destroy_buffer(&staging_);
        staging_bytes_ = 0;
        if (!ctx_->create_host_buffer(bytes,
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                      &staging_)) {
            return false;
        }
        staging_bytes_ = bytes;
        return true;
    }

    // Glass-shell marker balls (both views): fill the persistent host-mapped
    // instance VBO of the static unit sphere.
    bool ensure_marker_vbuf(const FrameInput& in) {
        marker_instance_count_ = 0;
        if (marker_vbuf_.buf == VK_NULL_HANDLE ||
            marker_inst_vbuf_.mapped == nullptr) {
            return false;
        }
        const int n = std::min(in.marker_count, kMaxMarkers);
        if (n <= 0) {
            return true;
        }
        float* dst = static_cast<float*>(marker_inst_vbuf_.mapped);
        int lit = 0;
        for (int m = 0; m < n; ++m) {
            const Marker& mk = in.markers[m];
            if (!(mk.opacity > 0.0f) || !(mk.radius > 0.0f)) {
                continue;
            }
            float* row = dst + static_cast<std::size_t>(lit) * 8u;
            row[0] = mk.x;
            row[1] = mk.y;
            row[2] = mk.z;
            row[3] = mk.radius;
            row[4] = mk.r;
            row[5] = mk.g;
            row[6] = mk.b;
            row[7] = mk.opacity;
            ++lit;
        }
        marker_instance_count_ = lit;
        if (lit > 0) {
            vmaFlushAllocation(ctx_->allocator, marker_inst_vbuf_.alloc, 0,
                               static_cast<VkDeviceSize>(lit) * 8u *
                                   sizeof(float));
        }
        return true;
    }

    bool create_static_geometry() {
        // Static unit UV sphere + persistent per-instance marker VBO.
        {
            const ses::Mesh unit =
                ses::sphere_mesh(ses::Vec3d{0.0, 0.0, 0.0}, 1.0, 16, 24);
            std::vector<float> uv;
            uv.reserve(unit.vertices.size() * 6u);
            for (std::size_t i = 0; i < unit.vertices.size(); ++i) {
                const ses::Vec3d& p = unit.vertices[i];
                const ses::Vec3d& n = unit.normals[i];
                uv.push_back(static_cast<float>(p.x));
                uv.push_back(static_cast<float>(p.y));
                uv.push_back(static_cast<float>(p.z));
                uv.push_back(static_cast<float>(n.x));
                uv.push_back(static_cast<float>(n.y));
                uv.push_back(static_cast<float>(n.z));
            }
            marker_vertex_count_ = static_cast<int>(unit.vertices.size());
            if (!upload_device_vbuf(&marker_vbuf_, uv.data(),
                                    uv.size() * sizeof(float)) ||
                !ctx_->create_host_buffer(
                    static_cast<VkDeviceSize>(kMaxMarkers) * 8u * sizeof(float),
                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &marker_inst_vbuf_)) {
                return false;
            }
        }
        // XYZ gizmo: three colored arrows.
        {
            struct Axis {
                ses::Vec3d dir;
                float r, g, b;
            };
            const Axis axes[3] = {
                {ses::Vec3d{1.0, 0.0, 0.0}, 0.95f, 0.25f, 0.25f},
                {ses::Vec3d{0.0, 1.0, 0.0}, 0.30f, 0.85f, 0.30f},
                {ses::Vec3d{0.0, 0.0, 1.0}, 0.35f, 0.55f, 1.00f},
            };
            std::vector<float> iv;
            for (const Axis& ax : axes) {
                const ses::Mesh arrow =
                    ses::arrow_mesh(ax.dir, 1.0, 0.045, 0.13, 0.32, 16);
                const std::size_t at = iv.size();
                iv.resize(at + arrow.vertices.size() * kMeshVertexFloats);
                float* row = iv.data() + at;
                for (std::size_t i = 0; i < arrow.vertices.size(); ++i) {
                    row = put_vertex(row, arrow.vertices[i], arrow.normals[i],
                                     ax.r, ax.g, ax.b);
                }
            }
            gizmo_vertex_count_ =
                static_cast<int>(iv.size() / kMeshVertexFloats);
            if (!upload_device_vbuf(&gizmo_vbuf_, iv.data(),
                                    iv.size() * sizeof(float))) {
                return false;
            }
        }
        // Volume proxy cube: 12 triangles, CCW seen from OUTSIDE.
        {
            const float lo[3] = {static_cast<float>(grid_.x.xmin),
                                 static_cast<float>(grid_.y.xmin),
                                 static_cast<float>(grid_.z.xmin)};
            const float hi[3] = {static_cast<float>(grid_.x.xmax),
                                 static_cast<float>(grid_.y.xmax),
                                 static_cast<float>(grid_.z.xmax)};
            const float v[] = {
                lo[0],lo[1],lo[2], lo[0],lo[1],hi[2], lo[0],hi[1],hi[2],
                lo[0],lo[1],lo[2], lo[0],hi[1],hi[2], lo[0],hi[1],lo[2],
                hi[0],lo[1],lo[2], hi[0],hi[1],lo[2], hi[0],hi[1],hi[2],
                hi[0],lo[1],lo[2], hi[0],hi[1],hi[2], hi[0],lo[1],hi[2],
                lo[0],lo[1],lo[2], hi[0],lo[1],lo[2], hi[0],lo[1],hi[2],
                lo[0],lo[1],lo[2], hi[0],lo[1],hi[2], lo[0],lo[1],hi[2],
                lo[0],hi[1],lo[2], lo[0],hi[1],hi[2], hi[0],hi[1],hi[2],
                lo[0],hi[1],lo[2], hi[0],hi[1],hi[2], hi[0],hi[1],lo[2],
                lo[0],lo[1],lo[2], lo[0],hi[1],lo[2], hi[0],hi[1],lo[2],
                lo[0],lo[1],lo[2], hi[0],hi[1],lo[2], hi[0],lo[1],lo[2],
                lo[0],lo[1],hi[2], hi[0],lo[1],hi[2], hi[0],hi[1],hi[2],
                lo[0],lo[1],hi[2], hi[0],hi[1],hi[2], lo[0],hi[1],hi[2],
            };
            static_assert(sizeof(v) == kCubeVerts * 3 * sizeof(float));
            if (!upload_device_vbuf(&cube_vbuf_, v, sizeof(v))) {
                return false;
            }
        }
        return true;
    }

    // The cyclic phase colormap as a repeating 1D RGBA8 texture.
    bool create_phase_lut() {
        // RGBA8 (not float): 1/255 color steps are invisible, and 8-bit texels
        // filter at full rate on the raymarch's hottest per-step tap.
        const std::vector<ses::Rgb> lut = ses::phase_lut(kPhaseLutSize);
        std::vector<std::uint8_t> texels(4 * lut.size());
        auto quantize = [](double c) {
            return static_cast<std::uint8_t>(
                std::lround(std::clamp(c, 0.0, 1.0) * 255.0));
        };
        for (std::size_t i = 0; i < lut.size(); ++i) {
            texels[4 * i + 0] = quantize(lut[i].r);
            texels[4 * i + 1] = quantize(lut[i].g);
            texels[4 * i + 2] = quantize(lut[i].b);
            texels[4 * i + 3] = 255;
        }
        if (!create_image(VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D,
                          VK_FORMAT_R8G8B8A8_UNORM, {kPhaseLutSize, 1, 1},
                          VK_IMAGE_USAGE_SAMPLED_BIT |
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          VK_IMAGE_ASPECT_COLOR_BIT, &phase_tex_)) {
            return false;
        }
        return upload_image(phase_tex_.img, texels.data(), texels.size(),
                            {kPhaseLutSize, 1, 1});
    }

    // staging -> image (whole extent), UNDEFINED/READ -> DST -> READ_ONLY.
    bool upload_image(VkImage img, const void* data, VkDeviceSize bytes,
                      VkExtent3D extent, bool first = true) {
        if (!ensure_staging(bytes)) {
            return false;
        }
        std::memcpy(staging_.mapped, data, bytes);
        vmaFlushAllocation(ctx_->allocator, staging_.alloc, 0, VK_WHOLE_SIZE);
        constexpr VkPipelineStageFlags kShaderReadStages =
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        return one_shot([&](VkCommandBuffer cb) {
            image_layout_barrier(
                cb, img,
                first ? VK_IMAGE_LAYOUT_UNDEFINED
                      : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                first ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : kShaderReadStages,
                first ? 0 : VK_ACCESS_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = extent;
            vkCmdCopyBufferToImage(cb, staging_.buf, img,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                                   &region);
            image_layout_barrier(cb, img,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_ACCESS_TRANSFER_WRITE_BIT,
                                 kShaderReadStages,
                                 VK_ACCESS_SHADER_READ_BIT);
        });
    }

    // Says a failed upload on stderr, once per streak of failures.
    bool reported(const char* what, bool ok) {
        if (!ok && !upload_failure_reported_) {
            std::fprintf(stderr, "SceneRenderer: %s upload failed\n", what);
        }
        upload_failure_reported_ = !ok;
        return ok;
    }

    // CPU fallback (no GPU engine): the RG staging IS the texel layout, whole
    // volume in one buffer-to-image copy.
    [[nodiscard]] bool upload_fallback_volume(
        const std::vector<float>& psi_staging) {
        const std::uint32_t nx = static_cast<std::uint32_t>(grid_.x.n);
        const std::uint32_t ny = static_cast<std::uint32_t>(grid_.y.n);
        const std::uint32_t nz = static_cast<std::uint32_t>(grid_.z.n);
        bool first = false;
        if (fallback_tex_.img == VK_NULL_HANDLE) {
            // Filled by vkCmdCopyBufferToImage: TRANSFER_DST is required usage.
            if (!ctx_->create_storage_image_3d(nx, ny, nz,
                                               VK_FORMAT_R32G32_SFLOAT,
                                               &fallback_tex_, false,
                                               VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
                return false;
            }
            first = true;
        }
        if (!upload_image(fallback_tex_.img, psi_staging.data(),
                          psi_staging.size() * sizeof(float), {nx, ny, nz},
                          first)) {
            if (first) {
                // Never written: drop it, so nothing samples it and the next
                // call restarts the layout chain from UNDEFINED.
                ctx_->destroy_image(&fallback_tex_);
            }
            return false;
        }
        // Same view, new field: the occupancy/shadow volumes built from the
        // old one would let rays skip the cloud's new position.
        aux_valid_ = false;
        return true;
    }

    // Point the psi bindings (raymarch, particle advection, occupancy/shadow)
    // at the live volume (engine bridge or fallback).
    void point_volume_binding(VkImageView engine_view) {
        VkImageView view = engine_view;
        if (view == VK_NULL_HANDLE) {
            view = fallback_tex_.view;
        }
        if (view == VK_NULL_HANDLE || view == volume_bound_view_) {
            volume_bound_view_ = view;
            return;
        }
        arena_.write_sampled(*ctx_, volume_set_, 1, view, samp_3d_);
        arena_.write_sampled(*ctx_, particles_set_, 2, view, samp_3d_);
        arena_.write_sampled(*ctx_, occ_set_, 2, view, samp_3d_);
        arena_.write_sampled(*ctx_, shadow_set_, 2, view, samp_3d_);
        aux_valid_ = false;  // fresh field: rebuild occupancy + shadow
        volume_bound_view_ = view;
    }
    // Re-point the advect set's velocity binding at the ping-pong engine
    // velocity volume each frame; cached to skip redundant writes.
    void point_flow_velocity_binding(VkImageView engine_view) {
        if (engine_view == VK_NULL_HANDLE ||
            engine_view == flow_vel_bound_view_) {
            return;
        }
        arena_.write_sampled(*ctx_, particles_set_, 3, engine_view, samp_3d_);
        flow_vel_bound_view_ = engine_view;
    }

    // Grow-only host-visible mesh vertex buffer (isosurface refresh).
    [[nodiscard]] bool upload_mesh(const ses::Mesh& mesh,
                                   const std::vector<ses::Rgb>& colors) {
        mesh_vertex_count_ = static_cast<int>(mesh.vertices.size());
        const VkDeviceSize bytes =
            mesh.vertices.size() * kMeshVertexFloats * sizeof(float);
        if (bytes == 0) {
            return true;
        }
        if (mesh_vbuf_.buf == VK_NULL_HANDLE || mesh_vbuf_bytes_ < bytes) {
            vkDeviceWaitIdle(ctx_->device);
            ctx_->destroy_buffer(&mesh_vbuf_);
            const VkDeviceSize grown = grown_bytes(mesh_vbuf_bytes_, bytes);
            if (!ctx_->create_host_buffer(
                    grown, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &mesh_vbuf_)) {
                mesh_vbuf_bytes_ = 0;
                mesh_vertex_count_ = 0;
                return false;
            }
            mesh_vbuf_bytes_ = grown;
        }
        float* row = static_cast<float*>(mesh_vbuf_.mapped);
        for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
            row = put_vertex(row, mesh.vertices[i], mesh.normals[i],
                             static_cast<float>(colors[i].r),
                             static_cast<float>(colors[i].g),
                             static_cast<float>(colors[i].b));
        }
        vmaFlushAllocation(ctx_->allocator, mesh_vbuf_.alloc, 0,
                           VK_WHOLE_SIZE);
        return true;
    }

    // Per-frame camera math.
    void update_ubos(const FrameInput& in) {
        const double aspect = static_cast<double>(width_) /
                              std::max(1u, height_);
        const ses::Mat4 proj =
            ses::perspective(ses::kStageFovy, aspect, 0.1,  // = pick_stage
                             far_plane(grid_, in));
        const ses::Vec3d eye =
            ses::orbit_eye(in.azimuth, in.elevation, in.distance, ses::Vec3d{});
        const ses::Mat4 view =
            ses::look_at(eye, ses::Vec3d{}, ses::Vec3d{0.0, 1.0, 0.0});
        const ses::Mat4 mvp = proj * view;

        MeshUbo scene_u{};
        store_corrected_mvp(mvp, scene_u.mvp);
        scene_u.eye[0] = static_cast<float>(eye.x);
        scene_u.eye[1] = static_cast<float>(eye.y);
        scene_u.eye[2] = static_cast<float>(eye.z);
        write_ubo(*ctx_, scene_ubuf_, scene_u);

        const GizmoCamera gizmo = gizmo_camera(in.azimuth, in.elevation);
        MeshUbo gizmo_u{};
        store_corrected_mvp(gizmo.mvp, gizmo_u.mvp);
        gizmo_u.eye[0] = static_cast<float>(gizmo.eye.x);
        gizmo_u.eye[1] = static_cast<float>(gizmo.eye.y);
        gizmo_u.eye[2] = static_cast<float>(gizmo.eye.z);
        write_ubo(*ctx_, gizmo_ubuf_, gizmo_u);

        const ZLabelVerts zdata = build_z_label_verts(gizmo.view, gizmo.eye);
        std::memcpy(zlabel_vbuf_.mapped, zdata.data(), sizeof(zdata));
        vmaFlushAllocation(ctx_->allocator, zlabel_vbuf_.alloc, 0,
                           VK_WHOLE_SIZE);

        VolumeUbo vol_u{};
        store_corrected_mvp(mvp, vol_u.mvp);
        vol_u.eye[0] = static_cast<float>(eye.x);
        vol_u.eye[1] = static_cast<float>(eye.y);
        vol_u.eye[2] = static_cast<float>(eye.z);
        vol_u.box_min[0] = static_cast<float>(grid_.x.xmin);
        vol_u.box_min[1] = static_cast<float>(grid_.y.xmin);
        vol_u.box_min[2] = static_cast<float>(grid_.z.xmin);
        vol_u.box_max[0] = static_cast<float>(grid_.x.xmax);
        vol_u.box_max[1] = static_cast<float>(grid_.y.xmax);
        vol_u.box_max[2] = static_cast<float>(grid_.z.xmax);
        vol_u.inv_peak =
            static_cast<float>(in.peak > 0.0 ? 1.0 / in.peak : 0.0);
        vol_u.absorbance = static_cast<float>(in.absorbance);
        // Nucleus marker balls; count 0 = none.
        const int nmk = std::min(in.marker_count, kMaxMarkers);
        for (int m = 0; m < nmk; ++m) {
            const Marker& mk = in.markers[m];
            vol_u.marker_cr[m][0] = mk.x;
            vol_u.marker_cr[m][1] = mk.y;
            vol_u.marker_cr[m][2] = mk.z;
            vol_u.marker_cr[m][3] = mk.radius;
            vol_u.marker_col[m][0] = mk.r;
            vol_u.marker_col[m][1] = mk.g;
            vol_u.marker_col[m][2] = mk.b;
            vol_u.marker_col[m][3] = mk.opacity;
        }
        vol_u.marker_meta[0] = static_cast<float>(nmk);
        // Rotate the raymarch jitter only while accumulating: a still frame
        // averages the pattern into many samples; a moving scene keeps a static
        // dither (no shimmer).
        vol_u.jitter_frame = in.averaged() ? in.frame_index : 0.0f;
        vol_u.clip[0] = in.section.clip_on ? 1.0f : 0.0f;
        vol_u.clip[1] = static_cast<float>(in.section.clip_axis);
        vol_u.clip[2] = static_cast<float>(in.section.clip_sign);
        vol_u.clip[3] = in.section.clip_offset;
        vol_u.slice[0] = in.section.slice_on ? 1.0f : 0.0f;
        vol_u.slice[1] = static_cast<float>(in.section.slice_axis);
        vol_u.slice[2] = in.section.slice_offset;
        vol_u.slice[3] = static_cast<float>(in.section.slice_map);
        vol_u.barrier[0] = in.barrier_on ? 1.0f : 0.0f;
        vol_u.barrier[1] = in.barrier_lo;
        vol_u.barrier[2] = in.barrier_hi;
        vol_u.barrier[3] = kBarrierFogDensity;
        write_ubo(*ctx_, volume_ubuf_, vol_u);
    }

    DeviceContext* ctx_ = nullptr;
    ses::Grid3D grid_{};
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;

    DeviceContext::Image color_{};  // HDR scene (RGBA16F)
    DeviceContext::Image depth_{};
    // Post chain: temporal accumulation, bloom pyramid, tonemapped present.
    DeviceContext::Image accum_{};
    DeviceContext::Image bloom_[3]{};
    VkExtent2D bloom_size_[3]{};
    DeviceContext::Image present_{};  // RGBA8, what the shell samples
    VkImageLayout present_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    bool force_accum_reset_ = true;
    Kernel accum_k_;
    Kernel down_k_;
    Kernel up_k_;
    Kernel compose_k_;
    VkDescriptorSet accum_set_ = VK_NULL_HANDLE;
    VkDescriptorSet down_set_[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE,
                                    VK_NULL_HANDLE};
    VkDescriptorSet up_set_[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkDescriptorSet compose_set_ = VK_NULL_HANDLE;
    // Interactive-frame variants: read the scene color instead of accum_.
    VkDescriptorSet down0_color_set_ = VK_NULL_HANDLE;
    VkDescriptorSet compose_color_set_ = VK_NULL_HANDLE;
    Buffer accum_ubo_{};
    Buffer down_ubo_[3]{};
    Buffer compose_ubo_{};
    // Probability-flow particles.
    // Sparse streaklines: kFlowStreaks strips, each a kFlowTrail-vertex trail
    // of recent positions (low frame cost).
    static constexpr std::uint32_t kFlowStreaks = 512;
    static constexpr std::uint32_t kFlowTrail = 40;
    struct alignas(16) FlowParams {
        float box_min[4];
        float box_max[4];
        float dt;
        float inv_peak;
        float lifetime;
        float frame;
        std::int32_t n_streaks;
        std::int32_t trail_len;
        std::int32_t animate;
        std::int32_t reset;
    };
    std::uint32_t flow_frame_ = 0;   // frames advected since enable (RNG + head)
    bool flow_was_on_ = false;       // enable-edge detect -> one reset dispatch
    // Occupancy skipping + self-shadow.
    // Aux volume sides + workgroup sides; mirror the *.comp.slang numthreads.
    static constexpr std::uint32_t kOccSize = 32;     // occupancy cells/axis
    static constexpr std::uint32_t kShadowSize = 64;  // shadow texels/axis
    static constexpr std::uint32_t kDilateGroup = 4;  // occ_dilate.comp
    static constexpr std::uint32_t kShadowGroup = 4;  // shadow.comp
    static constexpr std::uint32_t kPostGroup = 16;   // 2D post kernels
    Kernel occ_k_;
    Kernel dilate_k_;
    Kernel shadow_k_;
    DeviceContext::Image occ_a_{};
    DeviceContext::Image occ_b_{};
    DeviceContext::Image shadow_vol_{};
    VkDescriptorSet occ_set_ = VK_NULL_HANDLE;
    VkDescriptorSet dilate_set_ = VK_NULL_HANDLE;
    VkDescriptorSet shadow_set_ = VK_NULL_HANDLE;
    VkSampler samp_nearest_ = VK_NULL_HANDLE;
    bool aux_valid_ = false;
    bool targets_ready_ = false;
    // Converged-frame counter (mirrors accum.comp's sample cap).
    static constexpr int kAccumCap = SES_ACCUM_CAP;
    int accum_frames_ = 0;

    Kernel particles_k_;
    DslHolder flow_dsl_holder_;
    VkPipelineLayout flow_pl_ = VK_NULL_HANDLE;
    VkPipeline flow_pipe_ = VK_NULL_HANDLE;
    Buffer flow_buf_{};
    Buffer flow_ubo_{};
    VkDescriptorSet particles_set_ = VK_NULL_HANDLE;
    VkDescriptorSet flow_set_ = VK_NULL_HANDLE;

    // Scene overlay polylines and triangle strips.
    DslHolder overlay_dsl_holder_;
    VkPipelineLayout overlay_pl_ = VK_NULL_HANDLE;
    VkPipeline overlay_pipe_ = VK_NULL_HANDLE;
    VkPipeline overlay_fill_pipe_ = VK_NULL_HANDLE;
    Buffer overlay_buf_{};
    VkDeviceSize overlay_buf_bytes_ = 0;
    VkDescriptorSet overlay_set_ = VK_NULL_HANDLE;
    int overlay_first_[kMaxOverlayCurves] = {};
    int overlay_col_off_[kMaxOverlayCurves] = {};  // rgba curves only

    DslHolder mesh_dsl_holder_;
    DslHolder vol_dsl_holder_;
    VkPipelineLayout mesh_pl_ = VK_NULL_HANDLE;
    VkPipelineLayout vol_pl_ = VK_NULL_HANDLE;
    VkPipeline mesh_pipe_ = VK_NULL_HANDLE;
    VkPipeline volume_pipe_ = VK_NULL_HANDLE;
    VkPipeline slice_pipe_ = VK_NULL_HANDLE;
    VkPipeline marker_pipe_ = VK_NULL_HANDLE;
    VkSampler samp_3d_ = VK_NULL_HANDLE;
    VkSampler samp_1d_ = VK_NULL_HANDLE;
    DescriptorArena arena_;
    VkDescriptorSet scene_set_ = VK_NULL_HANDLE;
    VkDescriptorSet gizmo_set_ = VK_NULL_HANDLE;
    VkDescriptorSet volume_set_ = VK_NULL_HANDLE;
    VkImageView volume_bound_view_ = VK_NULL_HANDLE;
    VkImageView flow_vel_bound_view_ = VK_NULL_HANDLE;

    Buffer scene_ubuf_{};
    Buffer gizmo_ubuf_{};
    Buffer volume_ubuf_{};
    Buffer marker_vbuf_{};
    Buffer marker_inst_vbuf_{};
    Buffer gizmo_vbuf_{};
    Buffer cube_vbuf_{};
    Buffer zlabel_vbuf_{};
    Buffer mesh_vbuf_{};
    Buffer staging_{};
    VkDeviceSize staging_bytes_ = 0;
    VkDeviceSize mesh_vbuf_bytes_ = 0;
    DeviceContext::Image phase_tex_{};
    DeviceContext::Image fallback_tex_{};
    int marker_vertex_count_ = 0;
    int marker_instance_count_ = 0;
    int gizmo_vertex_count_ = 0;
    int mesh_vertex_count_ = 0;
    bool upload_failure_reported_ = false;
};

}  // namespace ses_vk
