#pragma once
#include "dma_rows.hpp"
#include <atomic>

// TIM2 中断是唯一的生产者，前台是唯一的消费者。
// 生产者轮询 DMA，将数据生成和校验的实际开销计入测量。
namespace paced {
using dma::word;
constexpr uintptr_t timer = 0x40000000;
#ifdef PROBE_TARGET
constexpr uint32_t height = scene::height, bytes = scene::bytes;
#else
constexpr uint32_t height = 240, bytes = 640;
#endif
#ifdef PROBE_VGA
constexpr uint32_t high = PROBE_VGA_MAX;
constexpr uint32_t rates[]{high - 3, high - 2, high - 1, high, 6};
#else
constexpr uint32_t rates[]{15, 20, 25, 30, 15};
#endif
struct Trial {
    uint32_t fps, frames, valid, dropped, skippedRows, maxIrq, maxPush, recovered;
};
static_assert(sizeof(Trial) == 32);
static volatile Trial results[5] __attribute__((section(".paced")));
static dma::Rows<bytes> rows;
static_assert(std::atomic<uint32_t>::is_always_lock_free);
static std::atomic<uint32_t> issued{0}, slots[2]{}, error{0};
static volatile Trial *trial;
static uint32_t period;
static bool discard;

inline void tick() {
    const auto begin = profile::now();
    word(timer + 0x10) = 0;
    const uint32_t n = issued.load(std::memory_order_relaxed);
    const auto y = n % height;
    if (!y) discard = false;
    auto &slot = slots[y & 1];
    if (!discard && slot.load(std::memory_order_acquire)) {
        discard = true;
        ++trial->dropped;
    }
#ifdef PROBE_TARGET
    const auto sourceRow = n;
#else
    const auto sourceRow = y;
#endif
    if (discard) {
        ++trial->skippedRows;
    } else if (rows.copy(sourceRow)) {
        slot.store(n + 1, std::memory_order_release);
    } else {
        error.store(10);
    }
    const auto elapsed = profile::now() - begin;
    if (elapsed > trial->maxIrq) trial->maxIrq = elapsed;
    if (elapsed >= period || (word(timer + 0x10) & 1)) error.store(11);
    if (n + 1 == trial->frames * height || error.load()) word(timer) = 0;
    issued.store(n + 1, std::memory_order_release);
}

inline void start(unsigned index) {
    trial = &results[index];
    trial->fps = rates[index];
    trial->frames = index == 4 ? 5 : 100;
#ifdef PROBE_ENDURANCE
    if (index == 3) trial->frames = 10000;
#endif
    issued.store(0);
    word(0x40023840) |= 1; // 置位 RCC_APB1ENR.TIM2EN，使能 TIM2 时钟。
    asm volatile("dsb" ::: "memory");
    const uint32_t ticks = (84000000u + trial->fps * height / 2) / (trial->fps * height);
    period = 2 * ticks;
    word(timer + 0x28) = 0;
    word(timer + 0x2c) = ticks - 1;
    word(timer + 0x14) = 1; // 置位 UG，触发更新以装载 PSC 和 ARR。
    word(timer + 0x10) = 0;
    word(0xe000e280) = 1u << 28;
    word(0xe000e100) = 1u << 28;
    word(timer + 0x0c) = 1;
    asm volatile("dsb" ::: "memory");
    word(timer) = 1;
}

inline void stop() {
    word(timer) = 0;
    word(timer + 0x0c) = 0;
    word(0xe000e180) = 1u << 28;
    asm volatile("dsb; isb" ::: "memory");
}

template <class Stream> bool feed(Stream &stream, unsigned frame, bool inject) {
    bool intact = true;
    for (unsigned y = 0; y < height; ++y) {
        const auto seq = frame * height + y + 1;
        const auto begin = profile::now();
        while (issued.load(std::memory_order_acquire) < seq) {
            if (error.load()) return false;
            if (profile::now() - begin > 1680000) {
                error.store(12);
                return false;
            }
        }
        auto &slot = slots[y & 1];
        if (slot.load(std::memory_order_acquire) != seq) {
            intact = false;
            continue;
        }
        if (inject && y == 10) {
            const auto hold = profile::now();
            while (profile::now() - hold < period * 3) {
            }
        }
        const auto push = profile::now();
        stream.pushRow(rows.data(y), bytes);
        const auto elapsed = profile::now() - push;
        if (elapsed > trial->maxPush) trial->maxPush = elapsed;
        ++dma::stats.rows[y & 1];
        slot.store(0, std::memory_order_release);
    }
    return intact;
}
} // namespace paced

extern "C" void TIM2_IRQHandler() { paced::tick(); }
