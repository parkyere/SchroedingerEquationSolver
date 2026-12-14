module;
#include <volk.h>
#include "ses_vma.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>
export module ses.vk.device;


// ses_vk: framework-free Vulkan bootstrap (volk + VMA).
// volk: VK_NO_PROTOTYPES loader -- downstream code + VkFFT link unmodified.
// VMA: VMA_STATIC_VULKAN_FUNCTIONS=0, rides volk's dynamically fetched pointers.


export namespace ses_vk {

// The ONE Vulkan version the app is written against: the instance's
// VkApplicationInfo::apiVersion, VMA's vulkanApiVersion and ImGui's ApiVersion
// (1.3, not 1.4: see create_instance).
inline constexpr std::uint32_t kInstanceApiVersion = VK_API_VERSION_1_3;

// pUserData is the owning DeviceContext's validation_errors counter.
inline VKAPI_ATTR VkBool32 VKAPI_CALL debug_utils_callback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*types*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0 &&
        user != nullptr) {
        static_cast<std::atomic<int>*>(user)->fetch_add(
            1, std::memory_order_relaxed);
    }
    std::fprintf(stderr, "[vk-validation] %s\n",
                 (data != nullptr && data->pMessage != nullptr) ? data->pMessage
                                                                : "(null)");
    return VK_FALSE;
}

enum class Boot {
    ok,
    no_driver,  // no loader, driver or device -> harness SKIP (77)
    error,      // present but broken -> harness FAIL
};

struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    void* mapped = nullptr;  // non-null only for host-visible buffers
};

inline const char* vk_result_str(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_INCOMPLETE: return "VK_INCOMPLETE";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
        case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR: return "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR";
        case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
        default: return "VK_ERROR_(other)";
    }
}

struct DeviceContext {
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    // Async-compute family when present (engine overlaps graphics), else aliases
    // the main queue. ALL engine submits go here, so engine-internal buffers
    // stay EXCLUSIVE; what the renderer reads on the graphics queue (MC vbuf/
    // indirect, display volumes) is created with share_across_queues (CONCURRENT).
    std::uint32_t compute_family = 0;
    VkQueue compute_queue = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;
    bool validation_active = false;
    // Validation-layer ERROR count; harnesses check it is still zero after GPU
    // work (catches a barrier/usage bug even when the numbers came out right).
    std::atomic<int> validation_errors{0};
    // Set on first engine submit/fence failure; further submits skip and the
    // director falls back to the CPU path.
    bool device_lost = false;
    // Fault-injection seam for the failure-path selftests: each flag is
    // ONE-SHOT and consumed where the real failure would be detected
    // (`project` re-arms `begin` for the deposit's own begin), so the
    // production error handling is what gets exercised.
    // Unarmed cost: one bool test per site. vkcheck arms it; in the app only
    // the arcs --selftest-probe-fault (begin) and --selftest-project-fault
    // (project) do.
    struct FaultInjector {
        int submit_fail_after = -1;  // >= 0: the (n+1)-th next submit fails
        int begin_fail_after = -1;   // >= 0: the (n+1)-th next OneShot begin fails
        bool begin = false;          // next OneShot begin fails
        bool vkfft = false;          // next VkFFTAppend fails
        bool async_begin = false;    // next step_async begin fails
        bool async_end = false;      // next step_async end fails
        bool project = false;  // the first project_psi to reach its begin fails there
        bool take_submit() noexcept {
            if (submit_fail_after < 0) {
                return false;
            }
            if (submit_fail_after == 0) {
                submit_fail_after = -1;
                return true;
            }
            --submit_fail_after;
            return false;
        }
        bool take_begin() noexcept {
            if (begin_fail_after < 0) {
                return false;
            }
            if (begin_fail_after == 0) {
                begin_fail_after = -1;
                return true;
            }
            --begin_fail_after;
            return false;
        }
        static bool take(bool& flag) noexcept {
            const bool armed = flag;
            flag = false;
            return armed;
        }
    } fault;
    // create_device enables ONLY the supported subset. synchronization2 (and
    // dynamicRendering for a presenting device) are hard requirements: every
    // barrier is vkCmdPipelineBarrier2, which volk leaves NULL on a pre-1.3
    // device; the rest are optional fast paths.
    bool feat_timeline_semaphore = false;
    bool feat_synchronization2 = false;
    bool feat_dynamic_rendering = false;
    bool feat_host_query_reset = false;
    bool feat_storage16 = false;
    bool feat_demote_to_helper = false;
    float timestamp_period = 1.0f;  // ns per timestamp tick
    std::uint32_t timestamp_valid_bits = 0;  // compute-queue width; 0 = no HW timestamps
    char device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE] = {};

    DeviceContext() = default;
    DeviceContext(const DeviceContext&) = delete;
    DeviceContext& operator=(const DeviceContext&) = delete;
    ~DeviceContext() { destroy(); }

    Boot create(bool want_validation) {
        const Boot inst = create_instance(want_validation, {});
        return inst == Boot::ok ? create_device(VK_NULL_HANDLE) : inst;
    }

    // `extra_exts` = window-system surface extensions; the GUI shell creates its
    // VkSurfaceKHR between this and create_device().
    [[nodiscard]] Boot create_instance(bool want_validation,
                         const std::vector<const char*>& extra_exts) {
        if (volkInitialize() != VK_SUCCESS) {
            return Boot::no_driver;
        }

        const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";
        std::vector<const char*> layers;
        std::vector<const char*> exts{extra_exts};
        if (want_validation) {
            std::uint32_t count = 0;
            vkEnumerateInstanceLayerProperties(&count, nullptr);
            std::vector<VkLayerProperties> props(count);
            vkEnumerateInstanceLayerProperties(&count, props.data());
            for (const VkLayerProperties& p : props) {
                if (std::strcmp(p.layerName, kValidationLayer) == 0) {
                    validation_active = true;
                    break;
                }
            }
            if (validation_active) {
                layers.push_back(kValidationLayer);
                exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            } else {
                std::fprintf(stderr,
                             "validation requested but %s not discoverable "
                             "(set VK_ADD_LAYER_PATH); continuing without\n",
                             kValidationLayer);
            }
        }

        VkApplicationInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        ai.pApplicationName = "sesolver";
        // Vulkan 1.3 not 1.4: apiVersion 1.4 hangs the GPU (device lost) on some
        // NVIDIA drivers and no 1.4 feature is used. VMA and ImGui are given
        // this same version (VMA requires <= the instance's apiVersion); the
        // boot gate in create_device guarantees the device has >= 1.3.
        ai.apiVersion = kInstanceApiVersion;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &ai;
        ici.enabledLayerCount = static_cast<std::uint32_t>(layers.size());
        ici.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
        ici.enabledExtensionCount = static_cast<std::uint32_t>(exts.size());
        ici.ppEnabledExtensionNames = exts.empty() ? nullptr : exts.data();
        const VkResult made = vkCreateInstance(&ici, nullptr, &instance);
        if (made != VK_SUCCESS) {
            instance = VK_NULL_HANDLE;
            std::fprintf(stderr, "vk: instance create %s\n",
                         vk_result_str(made));
            return made == VK_ERROR_INCOMPATIBLE_DRIVER ? Boot::no_driver
                                                        : Boot::error;
        }
        volkLoadInstance(instance);

        if (validation_active) {
            VkDebugUtilsMessengerCreateInfoEXT mi{};
            mi.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
            mi.messageSeverity =
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            mi.messageType =
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            mi.pfnUserCallback = debug_utils_callback;
            mi.pUserData = &validation_errors;
            if (vkCreateDebugUtilsMessengerEXT(instance, &mi, nullptr,
                                               &messenger) != VK_SUCCESS) {
                messenger = VK_NULL_HANDLE;  // non-fatal: layer still logs
            }
        }
        return Boot::ok;
    }

    // Non-null `present_surface` => presenting device: the queue family must
    // support present and VK_KHR_swapchain is enabled (headless passes null).
    [[nodiscard]] Boot create_device(VkSurfaceKHR present_surface) {
        // Prefer a discrete GPU, else the first.
        std::uint32_t dev_count = 0;
        vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
        if (dev_count == 0) {
            return Boot::no_driver;
        }
        std::vector<VkPhysicalDevice> devs(dev_count);
        vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());
        phys_dev = devs[0];
        for (VkPhysicalDevice d : devs) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(d, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                phys_dev = d;
                break;
            }
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(phys_dev, &props);
        std::memcpy(device_name, props.deviceName, sizeof(device_name));

        // Presenting: the first compute+graphics family that can present, else
        // Boot::error. Headless: the first compute+graphics family, else the
        // last compute one.
        std::uint32_t qf_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qf_count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &qf_count, qf.data());
        bool found = false;
        for (std::uint32_t i = 0; i < qf_count; ++i) {
            const VkQueueFlags flags = qf[i].queueFlags;
            if ((flags & VK_QUEUE_COMPUTE_BIT) == 0) {
                continue;
            }
            if (present_surface != VK_NULL_HANDLE) {
                if ((flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    continue;
                }
                VkBool32 can_present = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(phys_dev, i, present_surface,
                                                     &can_present);
                if (can_present != VK_TRUE) {
                    continue;
                }
            }
            queue_family = i;
            found = true;
            if ((flags & VK_QUEUE_GRAPHICS_BIT) != 0) {
                break;
            }
        }
        if (!found) {
            return Boot::error;
        }

        // Async-compute family: COMPUTE without GRAPHICS (overlaps rendering);
        // absent one, the engine queue aliases the main queue.
        compute_family = queue_family;
        for (std::uint32_t i = 0; i < qf_count; ++i) {
            const VkQueueFlags flags = qf[i].queueFlags;
            if ((flags & VK_QUEUE_COMPUTE_BIT) != 0 &&
                (flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                compute_family = i;
                break;
            }
        }

        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qcis[2] = {};
        qcis[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qcis[0].queueFamilyIndex = queue_family;
        qcis[0].queueCount = 1;
        qcis[0].pQueuePriorities = &prio;
        qcis[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qcis[1].queueFamilyIndex = compute_family;
        qcis[1].queueCount = 1;
        qcis[1].pQueuePriorities = &prio;
        const char* kSwapchainExt = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = compute_family != queue_family ? 2u : 1u;
        dci.pQueueCreateInfos = qcis;
        if (present_surface != VK_NULL_HANDLE) {
            dci.enabledExtensionCount = 1;
            dci.ppEnabledExtensionNames = &kSwapchainExt;
        }

        // PROBE phys_dev support, then ENABLE only that subset. pEnabledFeatures
        // stays null; features ride the pNext chain of
        // VkPhysicalDeviceVulkan1{1,2,3}Features.
        VkPhysicalDeviceVulkan13Features probe13{};
        probe13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features probe12{};
        probe12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        probe12.pNext = &probe13;
        VkPhysicalDeviceVulkan11Features probe11{};
        probe11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        probe11.pNext = &probe12;
        VkPhysicalDeviceFeatures2 probe{};
        probe.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        probe.pNext = &probe11;
        vkGetPhysicalDeviceFeatures2(phys_dev, &probe);
        // timeline, storage16 and demote: negotiated, but no baked shader or
        // engine uses them.
        feat_timeline_semaphore = probe12.timelineSemaphore == VK_TRUE;
        feat_host_query_reset = probe12.hostQueryReset == VK_TRUE;
        feat_synchronization2 = probe13.synchronization2 == VK_TRUE;
        feat_dynamic_rendering = probe13.dynamicRendering == VK_TRUE;
        feat_storage16 = probe11.storageBuffer16BitAccess == VK_TRUE;
        feat_demote_to_helper =
            probe13.shaderDemoteToHelperInvocation == VK_TRUE;
        const bool feat_storage_img_ext =
            probe.features.shaderStorageImageExtendedFormats == VK_TRUE;
        // A 1.3 instance happily creates a device on a 1.2 physical device
        // (unknown pNext feature structs are ignored) and volk then resolves
        // the 1.3 entry points to NULL: refuse here, not at the first barrier.
        if (props.apiVersion < VK_API_VERSION_1_3 || !feat_synchronization2 ||
            !feat_storage_img_ext ||
            (present_surface != VK_NULL_HANDLE && !feat_dynamic_rendering)) {
            std::fprintf(stderr,
                         "vk: %s lacks required Vulkan 1.3 / "
                         "synchronization2 / extended storage-image features\n",
                         props.deviceName);
            return Boot::error;
        }
        timestamp_period = props.limits.timestampPeriod;
        timestamp_valid_bits = qf[compute_family].timestampValidBits;

        VkPhysicalDeviceVulkan13Features en13{};
        en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        en13.synchronization2 = feat_synchronization2 ? VK_TRUE : VK_FALSE;
        en13.dynamicRendering = feat_dynamic_rendering ? VK_TRUE : VK_FALSE;
        en13.shaderDemoteToHelperInvocation =
            feat_demote_to_helper ? VK_TRUE : VK_FALSE;
        VkPhysicalDeviceVulkan12Features en12{};
        en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        en12.timelineSemaphore = feat_timeline_semaphore ? VK_TRUE : VK_FALSE;
        en12.hostQueryReset = feat_host_query_reset ? VK_TRUE : VK_FALSE;
        en12.pNext = &en13;
        VkPhysicalDeviceVulkan11Features en11{};
        en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        en11.storageBuffer16BitAccess = feat_storage16 ? VK_TRUE : VK_FALSE;
        en11.pNext = &en12;
        VkPhysicalDeviceFeatures2 en_feat{};
        en_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        en_feat.features.shaderStorageImageExtendedFormats = VK_TRUE;
        en_feat.pNext = &en11;
        dci.pNext = &en_feat;

        if (vkCreateDevice(phys_dev, &dci, nullptr, &device) != VK_SUCCESS) {
            return Boot::error;
        }
        volkLoadDevice(device);
        vkGetDeviceQueue(device, queue_family, 0, &queue);
        if (compute_family != queue_family) {
            vkGetDeviceQueue(device, compute_family, 0, &compute_queue);
        } else {
            compute_queue = queue;
        }

        VmaVulkanFunctions fns{};
        fns.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
        fns.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
        VmaAllocatorCreateInfo aci{};
        aci.physicalDevice = phys_dev;
        aci.device = device;
        aci.instance = instance;
        aci.pVulkanFunctions = &fns;
        // VMA: <= VkApplicationInfo::apiVersion (the device may report 1.4).
        aci.vulkanApiVersion = kInstanceApiVersion;
        if (vmaCreateAllocator(&aci, &allocator) != VK_SUCCESS) {
            return Boot::error;
        }
        return Boot::ok;
    }

    // Device-local storage buffer; `extra` adds usage (vertex/indirect for the
    // GPU mesh path).
    [[nodiscard]] bool create_device_buffer(VkDeviceSize size, Buffer* out,
                              VkBufferUsageFlags extra = 0,
                              bool share_across_queues = false) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra;
        // Cross-queue (compute writes, graphics reads): CONCURRENT skips the
        // ownership transfer -- host fences already order the accesses.
        // EXCLUSIVE otherwise.
        const std::uint32_t families[2] = {queue_family, compute_family};
        if (share_across_queues && compute_family != queue_family) {
            bci.sharingMode = VK_SHARING_MODE_CONCURRENT;
            bci.queueFamilyIndexCount = 2;
            bci.pQueueFamilyIndices = families;
        } else {
            bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }
        VmaAllocationCreateInfo alc{};
        alc.usage = VMA_MEMORY_USAGE_AUTO;
        return vmaCreateBuffer(allocator, &bci, &alc, &out->buf, &out->alloc,
                               nullptr) == VK_SUCCESS;
    }

    [[nodiscard]] bool create_host_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                            Buffer* out) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VmaAllocationCreateInfo alc{};
        alc.usage = VMA_MEMORY_USAGE_AUTO;
        alc.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                    VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo info{};
        if (vmaCreateBuffer(allocator, &bci, &alc, &out->buf, &out->alloc,
                            &info) != VK_SUCCESS) {
            return false;
        }
        if (info.pMappedData == nullptr) {
            vmaDestroyBuffer(allocator, out->buf, out->alloc);
            out->buf = VK_NULL_HANDLE;
            out->alloc = VK_NULL_HANDLE;
            out->mapped = nullptr;
            return false;
        }
        out->mapped = info.pMappedData;
        return true;
    }

    void destroy_buffer(Buffer* b) {
        if (b->buf != VK_NULL_HANDLE) {
            vmaDestroyBuffer(allocator, b->buf, b->alloc);
            b->buf = VK_NULL_HANDLE;
            b->alloc = VK_NULL_HANDLE;
            b->mapped = nullptr;
        }
    }

    // 3D image + view: STORAGE (compute writes) + SAMPLED (renderer samples same image).
    struct Image {
        VkImage img = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VmaAllocation alloc = VK_NULL_HANDLE;
    };

    // `extra_usage`: e.g. TRANSFER_DST for an image filled by buffer copies.
    [[nodiscard]] bool create_storage_image_3d(std::uint32_t w, std::uint32_t h,
                                 std::uint32_t d, VkFormat format,
                                 Image* out,
                                 bool share_across_queues = false,
                                 VkImageUsageFlags extra_usage = 0) {
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_3D;
        ici.format = format;
        ici.extent = {w, h, d};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                    extra_usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        // Cross-queue (compute writes, graphics samples): CONCURRENT skips
        // ownership barriers -- host fences already order the accesses.
        const std::uint32_t families[2] = {queue_family, compute_family};
        if (share_across_queues && compute_family != queue_family) {
            ici.sharingMode = VK_SHARING_MODE_CONCURRENT;
            ici.queueFamilyIndexCount = 2;
            ici.pQueueFamilyIndices = families;
        }
        VmaAllocationCreateInfo alc{};
        alc.usage = VMA_MEMORY_USAGE_AUTO;
        if (vmaCreateImage(allocator, &ici, &alc, &out->img, &out->alloc,
                           nullptr) != VK_SUCCESS) {
            return false;
        }
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = out->img;
        vci.viewType = VK_IMAGE_VIEW_TYPE_3D;
        vci.format = format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(device, &vci, nullptr, &out->view) !=
            VK_SUCCESS) {
            vmaDestroyImage(allocator, out->img, out->alloc);
            out->img = VK_NULL_HANDLE;
            out->alloc = VK_NULL_HANDLE;
            return false;
        }
        return true;
    }

    void destroy_image(Image* im) {
        if (im->view != VK_NULL_HANDLE) {
            vkDestroyImageView(device, im->view, nullptr);
            im->view = VK_NULL_HANDLE;
        }
        if (im->img != VK_NULL_HANDLE) {
            vmaDestroyImage(allocator, im->img, im->alloc);
            im->img = VK_NULL_HANDLE;
            im->alloc = VK_NULL_HANDLE;
        }
    }

    void destroy() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
        }
        if (oneshot_fence != VK_NULL_HANDLE) {
            vkDestroyFence(device, oneshot_fence, nullptr);
            oneshot_fence = VK_NULL_HANDLE;
        }
        if (oneshot_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, oneshot_pool, nullptr);
            oneshot_pool = VK_NULL_HANDLE;
            oneshot_cb = VK_NULL_HANDLE;
        }
        if (compute_oneshot_fence != VK_NULL_HANDLE) {
            vkDestroyFence(device, compute_oneshot_fence, nullptr);
            compute_oneshot_fence = VK_NULL_HANDLE;
        }
        if (compute_oneshot_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, compute_oneshot_pool, nullptr);
            compute_oneshot_pool = VK_NULL_HANDLE;
            compute_oneshot_cb = VK_NULL_HANDLE;
        }
        if (allocator != VK_NULL_HANDLE) {
            vmaDestroyAllocator(allocator);
            allocator = VK_NULL_HANDLE;
        }
        if (device != VK_NULL_HANDLE) {
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        if (messenger != VK_NULL_HANDLE) {
            vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
            messenger = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
    }

    // OneShot scratch (ses.vk.compute): transient pool + cb + fence per queue,
    // reset per submission. Main = graphics queue, compute = engine (pools are
    // per-family).
    VkCommandPool oneshot_pool = VK_NULL_HANDLE;
    VkCommandBuffer oneshot_cb = VK_NULL_HANDLE;
    VkFence oneshot_fence = VK_NULL_HANDLE;
    VkCommandPool compute_oneshot_pool = VK_NULL_HANDLE;
    VkCommandBuffer compute_oneshot_cb = VK_NULL_HANDLE;
    VkFence compute_oneshot_fence = VK_NULL_HANDLE;
};

// Host-visible UBO write: memcpy into the persistent mapping + flush.
template <typename T>
    requires std::is_trivially_copyable_v<T>
void write_ubo(DeviceContext& ctx, Buffer& b, const T& params) {
    std::memcpy(b.mapped, &params, sizeof(T));
    vmaFlushAllocation(ctx.allocator, b.alloc, 0, VK_WHOLE_SIZE);
}

}  // namespace ses_vk
