#pragma once
#include "profile.hpp"
#include <array>
#include <cstdint>
#include <cstring>

// STM32F407 RM0090. This standalone probe exclusively owns DMA2 stream 0.
// M2M uses normal mode with FIFO. Software alternates two SRAM destinations.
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
    static constexpr uint32_t limit = 168000; // 1 ms at nominal 168 MHz
    using Line = std::array<uint8_t, Bytes>;
    alignas(4) Line buffers[2]{};
#ifdef PROBE_PATTERN
    // x*13 + y*31 repeats every 256 bytes. Four phases allow word-aligned
    // starts for every shift. 197 is the inverse of 13 modulo 256.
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
#ifdef PROBE_PATTERN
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
        word(cr + 20) = 7; // FIFO enabled, full threshold
        // MSIZE = PSIZE = word, increment both addresses, DIR = M2M.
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
        // Both SRAM arrays are word aligned. Compare all bits, including chroma.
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
#ifdef PROBE_PATTERN
        for (unsigned i = 0; i < 4; ++i)
            for (size_t x = 0; x < Bytes + 256; ++x)
                pattern[i][x] = uint8_t((x + i) * 13);
#endif
        borrowed = -1;
        word(0x40023830) |= 1u << 22; // RCC_AHB1ENR.DMA2EN
        if (!(word(0x40023830) & (1u << 22)) || !stop()) return false;
        // A zero deadline forces cancellation even if TC has already arrived.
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

    // IRQ producer only. The caller reserves slot y%2 until foreground release.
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
            borrowed = -1; // All synchronous graph consumers have returned.
        }
        return true;
    }
};
} // namespace dma
