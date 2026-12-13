// Pure integer decision; the probe is ses.vk.vram_probe (untested shell).

#include <gtest/gtest.h>

#include <cstdint>

import ses.vram_budget;

namespace {

using ses::choose_state_precision;
using ses::GpuPrecision;

// Real workload: the n<=6 manifold at 256^3.
constexpr int kNumStates = 91;
constexpr std::int64_t kBytesPerStateFp32 = 256LL * 256 * 256 * 2 * 4;  // complex fp32
constexpr std::int64_t kHeadroom = 512LL * 1024 * 1024;  // textures/fbo/working
constexpr std::int64_t kGiB = 1024LL * 1024 * 1024;

TEST(ChooseStatePrecision, AmpleVramKeepsFp32) {
    const ses::PrecisionChoice c = choose_state_precision(
        16 * kGiB, kNumStates, kBytesPerStateFp32, kHeadroom);
    EXPECT_EQ(c.p, GpuPrecision::Fp32);
    EXPECT_TRUE(c.fits);
}

TEST(ChooseStatePrecision, Fp32OverflowsButFp16Fits) {
    // 8 GB card: need32 ~= 12.2 GB > budget, need16 ~= 6.1 GB <= budget.
    const ses::PrecisionChoice c = choose_state_precision(
        8 * kGiB, kNumStates, kBytesPerStateFp32, kHeadroom);
    EXPECT_EQ(c.p, GpuPrecision::Fp16);
    EXPECT_TRUE(c.fits);
}

TEST(ChooseStatePrecision, EvenFp16OverflowsStillPicksFp16AndFlags) {
    // 4 GB: even fp16 (~6.1 GB) overflows; pick smallest anyway, flag so caller can shrink the box.
    const ses::PrecisionChoice c = choose_state_precision(
        4 * kGiB, kNumStates, kBytesPerStateFp32, kHeadroom);
    EXPECT_EQ(c.p, GpuPrecision::Fp16);
    EXPECT_FALSE(c.fits);
}

TEST(ChooseStatePrecision, UnmeasurableBudgetDefaultsToFp32) {
    // kVramUnknown = VK_EXT_memory_budget unavailable; do NOT downgrade fidelity on an unmeasurable budget.
    const ses::PrecisionChoice c = choose_state_precision(
        ses::kVramUnknown, kNumStates, kBytesPerStateFp32, kHeadroom);
    EXPECT_EQ(c.p, GpuPrecision::Fp32);
    EXPECT_TRUE(c.fits);
    // Any negative (nonsense) free value: same default.
    const ses::PrecisionChoice neg = choose_state_precision(
        -5, kNumStates, kBytesPerStateFp32, kHeadroom);
    EXPECT_EQ(neg.p, GpuPrecision::Fp32);
    EXPECT_TRUE(neg.fits);
}

}  // namespace
