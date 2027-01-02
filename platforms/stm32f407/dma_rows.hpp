#pragma once
#include "profile.hpp"
#ifdef PROBE_TARGET
#include "scene.hpp"
#endif
#include <array>
#include <cstdint>
#include <cstring>

// 本测试独占 DMA2 数据流 0，参见 STM32F407 参考手册 RM0090。
// 存储器间传输使用普通模式并启用 FIFO，由软件交替选择两个 SRAM 目标缓冲区。
namespace dma {
struct Stats {
    uint32_t frames, rows[2], rejected, timeouts, recovered, errors, mismatches;
    uint32_t maxWait, maxPush, minFrame, maxFrame;
};
static_assert(sizeof(Stats) == 48);
static volatile Stats stats __attribute__((section(".dma_report")));

inline volatile uint32_t &word(uintptr_t address) {
    return *reinterpret_cast<volatile uint32_t *>(address);
}

enum class Result { OK, BUSY, TIMEOUT, ERROR };

template <size_t Bytes> class Rows {
    static_assert(Bytes && Bytes % 4 == 0 && Bytes / 4 <= 65535);
    static constexpr uintptr_t base = 0x40026400;
    static constexpr uintptr_t cr = base + 0x10;
    static constexpr uint32_t errors = 0x0d, complete = 0x20, flags = 0x3d;
    static constexpr uint32_t limit = 168000; // 标称主频 168 MHz 下为 1 毫秒。
    using Line = std::array<uint8_t, Bytes>;
    alignas(4) Line buffers[2]{};
#ifdef PROBE_TARGET
    scene::Image image;
    const uint8_t *source = nullptr;
#elif defined(PROBE_PATTERN)
    // x*13 + y*31 的低字节每 256 字节重复。预设四种相位，保证任意偏移下
    // 都能从字对齐地址开始读取。197 是 13 模 256 的乘法逆元。
    alignas(4) uint8_t pattern[4][Bytes + 256]{};
    const uint8_t *source = nullptr;
#else
    alignas(4) uint8_t source[Bytes]{};
#endif
    int active = 0, borrowed = 0;

    bool stop() {
        word(cr) &= ~1u;
        const auto start = profile::now();
        while (word(cr) & 1u)
            if (profile::now() - start >= limit) return false;
        word(base + 8) = flags;
        asm volatile("dsb" ::: "memory");
        active = -1;
        return true;
    }

    Result start(int y) {
        const int slot = y & 1;
        if (slot == borrowed || active != -1) return Result::BUSY;
        if (word(cr) & 1u) return Result::ERROR;
#ifdef PROBE_TARGET
        source = image.row(y);
#elif defined(PROBE_PATTERN)
        const unsigned shift = (y * 31u * 197u) & 255u;
        source = pattern[shift % 4] + (shift & ~3u);
#else
        for (size_t x = 0; x < Bytes; ++x)
            source[x] = uint8_t(x * 13 + y * 31);
#endif
        active = slot;
        word(base + 8) = flags;
        word(cr + 8) = reinterpret_cast<uintptr_t>(source);
        word(cr + 12) = reinterpret_cast<uintptr_t>(buffers[slot].data());
        word(cr + 4) = Bytes / 4;
        word(cr + 20) = 7; // 启用 FIFO，阈值设为满。
        // MSIZE 和 PSIZE 均设为字宽，两端地址自增，DIR 设为存储器间传输。
        constexpr uint32_t config = (2u << 13) | (2u << 11) | (3u << 9) | (2u << 6);
        asm volatile("dmb" ::: "memory");
        word(cr) = config | 1;
        return Result::OK;
    }

    Result acquire(int y, uint32_t budget) {
        if (borrowed != -1 || active != (y & 1)) return Result::BUSY;
        const auto begin = profile::now();
        Result result = Result::TIMEOUT;
        while (profile::now() - begin < budget) {
            const auto status = word(base);
            if (status & errors) {
                result = Result::ERROR;
                break;
            }
            if (status & complete) {
                result = Result::OK;
                break;
            }
        }
        if (!stop()) return Result::ERROR;
        if (result != Result::OK) return result;
        const auto elapsed = profile::now() - begin;
        if (elapsed > stats.maxWait) stats.maxWait = elapsed;
        borrowed = y & 1;
        // 两个 SRAM 数组均按字对齐。逐位比较全部数据，包括色度分量。
        uint32_t diff = 0;
#pragma GCC unroll 8
        for (size_t x = 0; x < Bytes; x += 4) {
            uint32_t a, b;
            std::memcpy(&a, source + x, 4);
            std::memcpy(&b, buffers[borrowed].data() + x, 4);
            diff |= a ^ b;
        }
        if (diff) {
            ++stats.mismatches;
            return Result::ERROR;
        }
        return Result::OK;
    }

  public:
    bool selfTest() {
#ifdef PROBE_TARGET
        image.init();
#elif defined(PROBE_PATTERN)
        for (unsigned i = 0; i < 4; ++i)
            for (size_t x = 0; x < Bytes + 256; ++x)
                pattern[i][x] = uint8_t((x + i) * 13);
#endif
        borrowed = -1;
        word(0x40023830) |= 1u << 22; // 置位 RCC_AHB1ENR.DMA2EN，使能 DMA2 时钟。
        if (!(word(0x40023830) & (1u << 22)) || !stop()) return false;
        // 超时设为零时强制取消传输，即使传输完成标志 TC 已置位。
        if (start(0) != Result::OK || acquire(0, 0) != Result::TIMEOUT) return false;
        ++stats.timeouts;
        if (start(0) != Result::OK || acquire(0, limit) != Result::OK) return false;
        ++stats.recovered;
        if (start(2) != Result::BUSY) return false;
        ++stats.rejected;
        borrowed = -1;
        stats.minFrame = UINT32_MAX;
        return true;
    }

    // 仅供中断生产者调用。调用方保留槽位 y%2，直到前台释放。
    bool copy(int y) {
        if (start(y) != Result::OK || acquire(y, limit) != Result::OK) return false;
        borrowed = -1;
        return true;
    }

    const uint8_t *data(int y) const { return buffers[y & 1].data(); }

    template <class Stream> bool feed(Stream &stream, int height) {
        const auto begin = profile::now();
        if (start(0) != Result::OK) return false;
        profile::ticks[profile::Input] += profile::now() - begin;
        for (int y = 0; y < height; ++y) {
            const auto input = profile::now();
            if (acquire(y, limit) != Result::OK) return false;
            if (y + 1 < height && start(y + 1) != Result::OK) return false;
            profile::ticks[profile::Input] += profile::now() - input;
            const auto push = profile::now();
            stream.pushRow(buffers[borrowed].data(), Bytes);
            const auto elapsed = profile::now() - push;
            if (elapsed > stats.maxPush) stats.maxPush = elapsed;
            ++stats.rows[borrowed];
            borrowed = -1; // 所有同步图消费者均已返回。
        }
        return true;
    }
};
} // namespace dma
