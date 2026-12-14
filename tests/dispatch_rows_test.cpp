// Element-wise dispatches fold into rows of workgroups. Contract for
// group_rows (solver/src/vk_compute.ixx) and dispatch.slang.

#include <gtest/gtest.h>

#include <cstdint>

import ses.vk.compute;

namespace {

// Vulkan guarantees 65535 workgroups per dimension; 256^3 cells are 65536
// groups of 256, 512^3 cells eight times that.
TEST(DispatchRows, NoDimensionPassesWhatEveryDeviceTakes) {
    constexpr std::uint64_t kGuaranteed = 65535;
    const auto cube = [](std::uint64_t n) { return n * n * n; };
    for (const std::uint64_t cells :
         {std::uint64_t{1}, cube(128), std::uint64_t{40000} * 256, cube(256),
          cube(512)}) {
        const std::uint64_t groups = ses_vk::group_count(cells);
        const ses_vk::GroupRows r = ses_vk::group_rows(
            static_cast<std::uint32_t>(groups));
        EXPECT_LE(r.x, kGuaranteed) << cells;
        EXPECT_LE(r.y, kGuaranteed) << cells;
        // Every group, in no more rows than it takes.
        EXPECT_GE(std::uint64_t{r.x} * r.y, groups) << cells;
        EXPECT_LT(std::uint64_t{r.x} * (r.y - 1), groups) << cells;
    }
}

TEST(DispatchRows, ADispatchThatFitsStaysOneRow) {
    for (const std::uint32_t groups : {1u, 256u, ses_vk::kRowGroups}) {
        const ses_vk::GroupRows r = ses_vk::group_rows(groups);
        EXPECT_EQ(r.x, groups);
        EXPECT_EQ(r.y, 1u);
    }
}

}  // namespace
