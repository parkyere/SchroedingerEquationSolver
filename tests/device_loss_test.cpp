// A lost GPU: which failure is remembered and what the user is told. Contract
// for DeviceContext::lose and loss_notice (solver/src/vk_compute.ixx).

#include <gtest/gtest.h>

#include <string>

#include <volk.h>

import ses.vk.compute;

namespace {

bool has(const std::string& text, const char* part) {
    return text.find(part) != std::string::npos;
}

// Every call after the first failure fails too: only the first says why.
TEST(DeviceLoss, TheFirstFailureIsTheCause) {
    ses_vk::DeviceContext ctx;
    EXPECT_FALSE(ctx.device_lost);
    ctx.lose(VK_TIMEOUT);
    ctx.lose(VK_ERROR_DEVICE_LOST);
    EXPECT_TRUE(ctx.device_lost);
    EXPECT_EQ(ctx.loss_cause, VK_TIMEOUT);
}

TEST(DeviceLoss, TheNoticeNamesTheCauseAndTheWayOut) {
    const std::string slow = ses_vk::loss_notice(VK_TIMEOUT);
    const std::string lost = ses_vk::loss_notice(VK_ERROR_DEVICE_LOST);
    const std::string other =
        ses_vk::loss_notice(VK_ERROR_OUT_OF_DEVICE_MEMORY);
    EXPECT_TRUE(has(slow, "10 s")) << slow;
    EXPECT_TRUE(has(lost, "lost")) << lost;
    EXPECT_TRUE(has(other, "VK_ERROR_OUT_OF_DEVICE_MEMORY")) << other;
    for (const std::string& notice : {slow, lost, other}) {
        EXPECT_TRUE(has(notice, "restart")) << notice;
    }
}

TEST(DeviceLoss, AFailedSubmitRecordsItsResult) {
    for (const VkResult why : {VK_TIMEOUT, VK_ERROR_DEVICE_LOST}) {
        ses_vk::DeviceContext ctx;
        const ses_vk::Boot boot = ctx.create(false);
        if (boot == ses_vk::Boot::no_driver) {
            GTEST_SKIP() << "no Vulkan driver";
        }
        ASSERT_EQ(boot, ses_vk::Boot::ok);
        ses_vk::OneShot shot;
        ASSERT_TRUE(shot.begin(ctx));
        ctx.fault.submit_fail_after = 0;
        ctx.fault.submit_result = why;
        EXPECT_FALSE(shot.submit_and_wait(ctx));
        EXPECT_TRUE(ctx.device_lost);
        EXPECT_EQ(ctx.loss_cause, why);
    }
}

}  // namespace
