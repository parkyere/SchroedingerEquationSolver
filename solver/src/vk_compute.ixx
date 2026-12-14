module;
#include <volk.h>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <initializer_list>
#include <source_location>
#include <span>
#include <string>
#include <vector>
export module ses.vk.compute;
export import ses.vk.device;


// ses_vk compute layer: kernel/descriptor/one-shot construction + barriers.
//
// volk.h in the GMF supplies the VK_* macros (macros don't cross module
// boundaries) and inoculates the TU against GMF/textual std redefinitions.
// No VMA: this module never names vma*; each vma-calling module includes
// ses_vma.h (the one VMA configuration) in its own GMF.


export namespace ses_vk {

// Hand mirrors of the shaders' numthreads, for callers that size a dispatch
// with group_count: a stale one silently mis-dispatches. Element-wise 1D
// kernels declare kWorkgroupSize, spin_fused_gate and spin_mf_* kFusedWorkgroup.
// Kernel::dispatch_1d reads the SPIR-V instead and needs neither.
inline constexpr std::uint32_t kWorkgroupSize = 256;
inline constexpr std::uint32_t kFusedWorkgroup = 64;
inline constexpr std::uint64_t kFenceTimeoutNs = 10ull * 1000 * 1000 * 1000;

// What the user reads once the GPU is gone (DeviceContext::loss_cause).
inline std::string loss_notice(VkResult cause) {
    std::string why;
    switch (cause) {
        case VK_TIMEOUT:
            why = std::format("a batch did not finish within {} s",
                              kFenceTimeoutNs / 1'000'000'000);
            break;
        case VK_ERROR_DEVICE_LOST:
            why = "the driver lost the device";
            break;
        default:
            why = std::format("a command failed ({})", vk_result_str(cause));
            break;
    }
    return std::format("GPU stopped: {}. The simulation is halted. Please "
                       "restart the program.",
                       why);
}

inline constexpr std::uint32_t group_count(
    std::uint64_t n, std::uint32_t group = kWorkgroupSize) {
    return static_cast<std::uint32_t>((n + group - 1) / group);
}

// Workgroups folded into rows: no dimension passes the 65535 every device
// takes (256^3 cells are 65536 groups). The shader reads its place with
// dispatch.slang's cell_index / line_index.
inline constexpr std::uint32_t kRowGroups = 32768;
struct GroupRows {
    std::uint32_t x;
    std::uint32_t y;
};
inline constexpr GroupRows group_rows(std::uint32_t groups) {
    return groups <= kRowGroups
               ? GroupRows{groups, 1}
               : GroupRows{kRowGroups, group_count(groups, kRowGroups)};
}
inline void dispatch_rows(VkCommandBuffer cb, std::uint32_t groups) {
    const GroupRows r = group_rows(groups);
    vkCmdDispatch(cb, r.x, r.y, 1);
}

// Binding index matches the shader's layout(); spec-list order is irrelevant.
struct BindingDesc {
    std::uint32_t binding;
    VkDescriptorType type;
};

// x of the module's OpExecutionMode LocalSize; 0 = it has none.
inline std::uint32_t spirv_local_size_x(std::span<const unsigned char> spv) {
    constexpr std::size_t kHeaderWords = 5;
    constexpr std::uint32_t kOpExecutionMode = 16;
    constexpr std::uint32_t kLocalSize = 17;
    const auto word = [&spv](std::size_t i) {
        std::uint32_t w = 0;
        std::memcpy(&w, spv.data() + i * sizeof(w), sizeof(w));
        return w;
    };
    const std::size_t words = spv.size() / sizeof(std::uint32_t);
    std::size_t i = kHeaderWords;
    while (i + 3 < words) {
        const std::uint32_t op = word(i) & 0xffffu;
        const std::uint32_t length = word(i) >> 16;
        if (op == kOpExecutionMode && word(i + 2) == kLocalSize) {
            return word(i + 3);
        }
        if (length == 0) {
            break;  // malformed
        }
        i += length;
    }
    return 0;
}

class Kernel {
public:
    Kernel() = default;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    [[nodiscard]] bool create(DeviceContext& ctx, const unsigned char* spv,
                std::size_t spv_size, std::initializer_list<BindingDesc> spec) {
        if (spv == nullptr) {
            spv_size = 0;
        }
        return create(ctx, std::span<const unsigned char>{spv, spv_size}, spec);
    }

    [[nodiscard]] bool create(DeviceContext& ctx,
                              std::span<const unsigned char> spv,
                              std::initializer_list<BindingDesc> spec) {
        if (spv.empty() || (spv.size() % 4u) != 0u) {
            std::fprintf(stderr, "vk: invalid SPIR-V blob\n");
            return false;
        }
        local_size_x_ = spirv_local_size_x(spv);
        if (local_size_x_ == 0) {
            std::fprintf(stderr, "vk: compute SPIR-V declares no LocalSize\n");
            return false;
        }
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size();
        smci.pCode = reinterpret_cast<const std::uint32_t*>(spv.data());
        if (vkCreateShaderModule(ctx.device, &smci, nullptr, &module_) !=
            VK_SUCCESS) {
            std::fprintf(stderr, "vk: shader module create failed\n");
            return false;
        }
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.reserve(spec.size());
        for (const BindingDesc& b : spec) {
            VkDescriptorSetLayoutBinding lb{};
            lb.binding = b.binding;
            lb.descriptorType = b.type;
            lb.descriptorCount = 1;
            lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings.push_back(lb);
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = static_cast<std::uint32_t>(bindings.size());
        dslci.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &dsl_) !=
            VK_SUCCESS) {
            std::fprintf(stderr, "vk: descriptor set layout create failed\n");
            destroy(ctx);
            return false;
        }
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl_;
        if (vkCreatePipelineLayout(ctx.device, &plci, nullptr, &layout_) !=
            VK_SUCCESS) {
            std::fprintf(stderr, "vk: pipeline layout create failed\n");
            destroy(ctx);
            return false;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module_;
        cpci.stage.pName = "main";
        cpci.layout = layout_;
        if (vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpci,
                                     nullptr, &pipe_) != VK_SUCCESS) {
            std::fprintf(stderr, "vk: compute pipeline create failed\n");
            destroy(ctx);
            return false;
        }
        // Module consumed by pipeline creation; drop now (destroy() still
        // guards it for the early-return path).
        vkDestroyShaderModule(ctx.device, module_, nullptr);
        module_ = VK_NULL_HANDLE;
        return true;
    }

    void destroy(DeviceContext& ctx) {
        if (pipe_ != VK_NULL_HANDLE) vkDestroyPipeline(ctx.device, pipe_, nullptr);
        if (layout_ != VK_NULL_HANDLE)
            vkDestroyPipelineLayout(ctx.device, layout_, nullptr);
        if (dsl_ != VK_NULL_HANDLE)
            vkDestroyDescriptorSetLayout(ctx.device, dsl_, nullptr);
        if (module_ != VK_NULL_HANDLE)
            vkDestroyShaderModule(ctx.device, module_, nullptr);
        pipe_ = VK_NULL_HANDLE;
        layout_ = VK_NULL_HANDLE;
        dsl_ = VK_NULL_HANDLE;
        module_ = VK_NULL_HANDLE;
    }

    VkDescriptorSetLayout set_layout() const { return dsl_; }
    VkPipelineLayout pipeline_layout() const { return layout_; }
    VkPipeline pipeline() const { return pipe_; }

    void bind(VkCommandBuffer cb, VkDescriptorSet set) const {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0,
                                1, &set, 0, nullptr);
    }

    // UNIFORM_BUFFER_DYNAMIC binding: dynamic offset = a slot in a multi-slot UBO.
    void bind(VkCommandBuffer cb, VkDescriptorSet set,
              std::uint32_t dynamic_offset) const {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0,
                                1, &set, 1, &dynamic_offset);
    }

    // One thread per element of 0..n-1 (the shader's numthreads is (x, 1, 1)
    // and its element cell_index).
    void dispatch_1d(VkCommandBuffer cb, std::uint64_t n) const {
        dispatch_rows(cb, group_count(n, local_size_x_));
    }

private:
    std::uint32_t local_size_x_ = 1;
    VkShaderModule module_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipe_ = VK_NULL_HANDLE;
};

// Growable descriptor arena: chains a same-shape pool when the current runs dry.
class DescriptorArena {
public:
    DescriptorArena() = default;
    DescriptorArena(const DescriptorArena&) = delete;
    DescriptorArena& operator=(const DescriptorArena&) = delete;

    [[nodiscard]] bool create(DeviceContext& ctx, std::uint32_t max_sets,
                std::uint32_t storage_descs, std::uint32_t uniform_descs,
                std::uint32_t dynamic_uniform_descs = 0,
                std::uint32_t storage_images = 0,
                std::uint32_t combined_samplers = 0) {
        max_sets_ = max_sets;
        storage_ = storage_descs;
        uniform_ = uniform_descs;
        dynamic_ = dynamic_uniform_descs;
        images_ = storage_images;
        samplers_ = combined_samplers;
        return add_pool(ctx);
    }

    VkDescriptorSet allocate(DeviceContext& ctx, VkDescriptorSetLayout dsl) {
        VkDescriptorSet set = try_allocate(ctx, dsl);
        if (set == VK_NULL_HANDLE) {
            if (!add_pool(ctx)) {
                return VK_NULL_HANDLE;
            }
            set = try_allocate(ctx, dsl);
            if (set == VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(ctx.device, pools_.back(), nullptr);
                pools_.pop_back();
                std::fprintf(stderr, "vk: descriptor set alloc failed\n");
            }
        }
        return set;
    }

    void write_buffer(DeviceContext& ctx, VkDescriptorSet set,
                      std::uint32_t binding, VkDescriptorType type,
                      VkBuffer buf, VkDeviceSize range = VK_WHOLE_SIZE) {
        const VkDescriptorBufferInfo info{buf, 0, range};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = type;
        w.pBufferInfo = &info;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    }

    void write_image(DeviceContext& ctx, VkDescriptorSet set,
                     std::uint32_t binding, VkImageView view,
                     VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL) {
        assert(view != VK_NULL_HANDLE);
        const VkDescriptorImageInfo info{VK_NULL_HANDLE, view, layout};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w.pImageInfo = &info;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    }

    void write_sampled(DeviceContext& ctx, VkDescriptorSet set,
                       std::uint32_t binding, VkImageView view,
                       VkSampler sampler,
                       VkImageLayout layout =
                           VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        assert(view != VK_NULL_HANDLE);
        const VkDescriptorImageInfo info{sampler, view, layout};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &info;
        vkUpdateDescriptorSets(ctx.device, 1, &w, 0, nullptr);
    }

    void destroy(DeviceContext& ctx) {
        for (VkDescriptorPool p : pools_) {
            vkDestroyDescriptorPool(ctx.device, p, nullptr);
        }
        pools_.clear();
    }

private:
    bool add_pool(DeviceContext& ctx) {
        VkDescriptorPoolSize sizes[5] = {
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storage_ > 0 ? storage_ : 1},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, uniform_ > 0 ? uniform_ : 1},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
             dynamic_ > 0 ? dynamic_ : 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, images_ > 0 ? images_ : 1},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
             samplers_ > 0 ? samplers_ : 1},
        };
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = max_sets_;
        dpci.poolSizeCount = 5;
        dpci.pPoolSizes = sizes;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        if (vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &pool) !=
            VK_SUCCESS) {
            std::fprintf(stderr, "vk: descriptor pool create failed\n");
            return false;
        }
        pools_.push_back(pool);
        return true;
    }

    VkDescriptorSet try_allocate(DeviceContext& ctx,
                                 VkDescriptorSetLayout dsl) {
        if (pools_.empty()) {
            return VK_NULL_HANDLE;
        }
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = pools_.back();
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        VkDescriptorSet set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(ctx.device, &dsai, &set) != VK_SUCCESS) {
            return VK_NULL_HANDLE;
        }
        return set;
    }

    std::vector<VkDescriptorPool> pools_;
    std::uint32_t max_sets_ = 0;
    std::uint32_t storage_ = 0;
    std::uint32_t uniform_ = 0;
    std::uint32_t dynamic_ = 0;
    std::uint32_t images_ = 0;
    std::uint32_t samplers_ = 0;
};

// Record/submit/wait over the context's persistent pool/cb/fence (lazy, reset
// per use; nothing per-shot to free). One-in-flight invariant: each OneShot
// fence-waits before the next begin resets the pool. WARNING: never begin one
// OneShot while another records.
class OneShot {
public:
    OneShot() = default;
    OneShot(const OneShot&) = delete;
    OneShot& operator=(const OneShot&) = delete;

    // Main (graphics) queue's scratch set.
    [[nodiscard]] bool begin(DeviceContext& ctx) {
        return begin_on(ctx, ctx.oneshot_pool, ctx.oneshot_cb,
                        ctx.oneshot_fence, ctx.queue_family, ctx.queue);
    }

    // Compute queue's scratch set (compute-only family if present, else main).
    [[nodiscard]] bool begin_compute(DeviceContext& ctx) {
        return begin_on(ctx, ctx.compute_oneshot_pool, ctx.compute_oneshot_cb,
                        ctx.compute_oneshot_fence, ctx.compute_family,
                        ctx.compute_queue);
    }

    VkCommandBuffer cb() const { return cb_; }

    // Default source_location captures the caller, so a failure names which op hung.
    [[nodiscard]] bool submit_and_wait(
        DeviceContext& ctx,
        std::source_location loc = std::source_location::current()) {
        if (ctx.device_lost) {
            return false;
        }
        const auto fail = [&](const char* what, VkResult why) {
            std::fprintf(stderr, "vk: %s %s in %s (%s:%u)\n", what,
                         vk_result_str(why), loc.function_name(),
                         loc.file_name(), static_cast<unsigned>(loc.line()));
            ctx.lose(why);
            return false;
        };
        const VkResult er = vkEndCommandBuffer(cb_);
        if (er != VK_SUCCESS) {
            return fail("end command buffer", er);
        }
        // Seam: the cb is ended but never submitted -- exactly a failed
        // vkQueueSubmit (same latch, same return; the pool reset on the next
        // begin retires the orphaned recording).
        if (ctx.fault.take_submit()) {
            return fail("INJECTED submit", ctx.fault.submit_result);
        }
        const VkResult fr = vkResetFences(ctx.device, 1, &fence_);
        if (fr != VK_SUCCESS) {
            return fail("fence reset", fr);
        }
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb_;
        const VkResult sr = vkQueueSubmit(queue_, 1, &si, fence_);
        if (sr != VK_SUCCESS) {
            return fail("queue submit", sr);
        }
        const VkResult wr = vkWaitForFences(ctx.device, 1, &fence_, VK_TRUE,
                                            kFenceTimeoutNs);
        if (wr != VK_SUCCESS) {
            return fail("fence wait", wr);
        }
        return true;
    }

private:
    [[nodiscard]] bool begin_on(DeviceContext& ctx, VkCommandPool& pool,
                  VkCommandBuffer& cb, VkFence& fence, std::uint32_t family,
                  VkQueue queue) {
        if (ctx.fault.take(ctx.fault.begin) || ctx.fault.take_begin()) {
            std::fprintf(stderr, "vk: INJECTED one-shot begin failure\n");
            return false;
        }
        // After a loss (or a fence timeout) the pool's cb may still be
        // pending: resetting it would be illegal, and the submit would be
        // refused anyway.
        if (ctx.device_lost) {
            return false;
        }
        if (pool == VK_NULL_HANDLE) {
            VkCommandPoolCreateInfo cpci{};
            cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            cpci.queueFamilyIndex = family;
            if (vkCreateCommandPool(ctx.device, &cpci, nullptr, &pool) !=
                VK_SUCCESS) {
                std::fprintf(stderr, "vk: command pool create failed\n");
                return false;
            }
            // Unwind on partial failure: a pool with a null cb/fence would
            // take the reset branch next time and begin a null cb.
            const auto unwind = [&] {
                vkDestroyCommandPool(ctx.device, pool, nullptr);
                pool = VK_NULL_HANDLE;
                cb = VK_NULL_HANDLE;
                fence = VK_NULL_HANDLE;
            };
            VkCommandBufferAllocateInfo cbai{};
            cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            cbai.commandPool = pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbai.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(ctx.device, &cbai, &cb) !=
                VK_SUCCESS) {
                std::fprintf(stderr, "vk: command buffer alloc failed\n");
                unwind();
                return false;
            }
            VkFenceCreateInfo fci{};
            fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            if (vkCreateFence(ctx.device, &fci, nullptr, &fence) !=
                VK_SUCCESS) {
                std::fprintf(stderr, "vk: fence create failed\n");
                unwind();
                return false;
            }
        } else if (vkResetCommandPool(ctx.device, pool, 0) != VK_SUCCESS) {
            std::fprintf(stderr, "vk: command pool reset failed\n");
            return false;
        }
        VkCommandBufferBeginInfo cbbi{};
        cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vkBeginCommandBuffer(cb, &cbbi) != VK_SUCCESS) {
            std::fprintf(stderr, "vk: command buffer begin failed\n");
            return false;  // never record into a cb that did not begin
        }
        cb_ = cb;
        fence_ = fence;
        queue_ = queue;
        return true;
    }

    VkCommandBuffer cb_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
};

// Global memory barrier (not per-buffer), synchronization2 (Vulkan 1.3).
// Callers may pass 1.x stage/access bits: value-equal to their _2 aliases here.
inline void memory_barrier(VkCommandBuffer cb, VkPipelineStageFlags2 src_stage,
                           VkAccessFlags2 src_access,
                           VkPipelineStageFlags2 dst_stage,
                           VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = src_stage;
    mb.srcAccessMask = src_access;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &dep);
}

inline void barrier_transfer_to_compute(VkCommandBuffer cb) {
    memory_barrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

// RAW between dispatches sharing a buffer; required between aliasing step dispatches.
inline void barrier_compute_to_compute(VkCommandBuffer cb) {
    memory_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
}

inline void barrier_compute_to_transfer(VkCommandBuffer cb) {
    memory_barrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_READ_BIT);
}

inline void barrier_transfer_to_host(VkCommandBuffer cb) {
    memory_barrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
                   VK_ACCESS_2_HOST_READ_BIT);
}

// One-shot staged full-buffer copy on the compute queue, fence-synced.
// to_device: copy then transfer->compute barrier (data visible to later
// dispatches, cross-submit included). to_host: compute->transfer barrier first,
// then transfer->host; caller still vma-invalidates its host allocation.
enum class CopyDir { to_device, to_host };

[[nodiscard]] inline bool copy_sync(
    DeviceContext& ctx, VkBuffer src, VkBuffer dst, VkDeviceSize bytes,
    CopyDir dir,
    std::source_location loc = std::source_location::current()) {
    OneShot shot;
    if (!shot.begin_compute(ctx)) {
        return false;
    }
    VkCommandBuffer cb = shot.cb();
    if (dir == CopyDir::to_host) {
        barrier_compute_to_transfer(cb);
    }
    const VkBufferCopy r{0, 0, bytes};
    vkCmdCopyBuffer(cb, src, dst, 1, &r);
    if (dir == CopyDir::to_device) {
        barrier_transfer_to_compute(cb);
    } else {
        barrier_transfer_to_host(cb);
    }
    return shot.submit_and_wait(ctx, loc);
}

// Image layout transition (one mip, one layer), synchronization2.
inline void image_layout_barrier(VkCommandBuffer cb, VkImage img,
                                 VkImageLayout from, VkImageLayout to,
                                 VkPipelineStageFlags2 src_stage,
                                 VkAccessFlags2 src_access,
                                 VkPipelineStageFlags2 dst_stage,
                                 VkAccessFlags2 dst_access,
                                 VkImageAspectFlags aspect =
                                     VK_IMAGE_ASPECT_COLOR_BIT) {
    VkImageMemoryBarrier2 ib{};
    ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    ib.srcStageMask = src_stage;
    ib.srcAccessMask = src_access;
    ib.dstStageMask = dst_stage;
    ib.dstAccessMask = dst_access;
    ib.oldLayout = from;
    ib.newLayout = to;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = img;
    ib.subresourceRange = {aspect, 0, 1, 0, 1};
    VkDependencyInfo dep{};
    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &ib;
    vkCmdPipelineBarrier2(cb, &dep);
}

}  // namespace ses_vk
