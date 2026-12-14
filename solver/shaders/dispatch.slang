// Kernel::dispatch_1d folds its workgroups into rows of kRowGroups, so that no
// dimension passes the 65535 every Vulkan device takes.
module dispatch;

static const uint kRowGroups = 32768;  // = ses_vk::kRowGroups

// The element of a numthreads(x, 1, 1) kernel.
public uint cell_index(uint3 tid) {
    return tid.x + tid.y * (kRowGroups * WorkgroupSize().x);
}

// The line of a kernel with one workgroup per line.
public uint line_index(uint3 grp) { return grp.x + grp.y * kRowGroups; }
