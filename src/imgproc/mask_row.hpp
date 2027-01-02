#pragma once
#include <cstdint>
#include <cstring>

namespace mycv::detail {
// 用 memcpy 读写，支持非对齐地址和原地处理，避免通过不兼容的指针类型访问数据。
inline uint32_t loadMaskWord(const uint8_t *p) {
    uint32_t value;
    std::memcpy(&value, p, sizeof value);
    return value;
}

inline void thresholdRow(const uint8_t *src, uint8_t *dst, int width, uint8_t threshold,
                         bool inverse) {
    int x = 0;
#if defined(__ARM_FEATURE_SIMD32) && defined(__thumb2__) && defined(__GNUC__)
    const uint32_t limit = threshold * 0x01010101u;
    const uint32_t low = 0u - unsigned(inverse);
    for (; x <= width - 4; x += 4) {
        uint32_t result;
        // 阈值大于或等于像素值时置位对应的 GE 位，阈值为 0 或 255 时也包含相等的情况。
        asm("usub8 %0, %1, %2\n\tsel %0, %3, %4"
            : "=&r"(result)
            : "r"(limit), "r"(loadMaskWord(src + x)), "r"(low), "r"(~low)
            : "cc");
        std::memcpy(dst + x, &result, sizeof result);
    }
#endif
    for (; x < width; ++x)
        dst[x] = uint8_t(0u - unsigned((src[x] > threshold) != inverse));
}

// 每轮输出四个像素，偶数列和奇数列各占一对 16 位通道。
// 纵向加权和最多需要 10 位，横向加权和最多需要 12 位。
// dst 可能与 top 共用存储，写入前先保存前一列的结果。
inline void gaussianMaskRow(const uint8_t *a, const uint8_t *b, const uint8_t *c, int width,
                            uint8_t *dst, uint8_t threshold, bool inverse) {
    auto column = [&](int x) { return unsigned(a[x] + 2 * b[x] + c[x]); };
    unsigned left = column(width > 1 ? 1 : 0);
    int x = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    // 整数除法下，(sum + 8) / 16 > t 等价于 sum >= 16*t + 8。用第 15 位标记，避免跨通道进位。
    const uint32_t bias = (32768u - 16u * threshold - 8u) * 0x10001u;
    const uint32_t flip = 0u - unsigned(inverse);
    constexpr uint32_t mask = 0x00ff00ffu;
    for (; x <= width - 5; x += 4) {
        const auto u = loadMaskWord(a + x);
        const auto v = loadMaskWord(b + x);
        const auto w = loadMaskWord(c + x);
        const auto even = (u & mask) + 2 * (v & mask) + (w & mask);
        const auto odd = ((u >> 8) & mask) + 2 * ((v >> 8) & mask) + ((w >> 8) & mask);
        const auto e = 2 * even + odd + ((odd << 16) | left) + bias;
        const auto o = 2 * odd + even + ((even >> 16) | (column(x + 4) << 16)) + bias;
        left = odd >> 16;
        const auto bits = ((e >> 15) & 0x00010001u) | ((o >> 7) & 0x01000100u);
        const uint32_t out = (bits * 255u) ^ flip;
        std::memcpy(dst + x, &out, sizeof out);
    }
#endif
    for (; x < width; ++x) {
        const auto center = column(x);
        const auto right = x + 1 < width ? column(x + 1) : left;
        const auto value = (left + 2 * center + right + 8) >> 4;
        dst[x] = ((value > threshold) != inverse) ? 255 : 0;
        left = center;
    }
}

// 仅适用于像素值为 0 或 255 的掩码。覆盖 top 前先保存前一列的纵向运算结果。
// 求最小值或最大值时，重复边缘像素与镜像扩展的结果相同。
template <bool Erode>
void maskMorphRow(const uint8_t *top, const uint8_t *mid, const uint8_t *bottom, int width,
                  uint8_t *dst) {
    auto combine = [](uint32_t a, uint32_t b, uint32_t c) {
        return Erode ? (a & b & c) : (a | b | c);
    };
    auto column = [&](int x) { return combine(top[x], mid[x], bottom[x]); };
    uint32_t left = column(0);
    int x = 0;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#if defined(MYCV_PACKED_ROWS) || (defined(__ARM_FEATURE_SIMD32) && defined(__thumb2__))
    // 提前计算下一个字的纵向结果。即使 dst 与 top 共用存储，下一块也尚未被覆盖。
    // 最后一个完整字留给边界循环处理。
    if constexpr (Erode) {
        // 腐蚀时中心像素为零，输出必为零。遇到含非零像素的块即停止跳过，
        // 并为右边界保留一个完整字。即使 dst 与 top 共用存储，
        // 跨块时也只需保留前一列的纵向运算结果。
        for (; x <= width - 20; x += 16) {
            const auto *p = mid + x;
            if (loadMaskWord(p) | loadMaskWord(p + 4) | loadMaskWord(p + 8) | loadMaskWord(p + 12))
                break;
            std::memset(dst + x, 0, 16);
            left = 0;
        }
    }
    if (width - x >= 8) {
        auto reduced = [&](int i) {
            return combine(loadMaskWord(top + i), loadMaskWord(mid + i), loadMaskWord(bottom + i));
        };
        auto v = reduced(x);
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
        for (; x <= width - 8; x += 4) {
            const auto next = reduced(x + 4);
            const auto out = combine((v << 8) | left, v, (v >> 8) | (next << 24));
            left = v >> 24;
            v = next;
            std::memcpy(dst + x, &out, sizeof out);
        }
    }
#endif
    for (; x <= width - 5; x += 4) {
        const auto v =
            combine(loadMaskWord(top + x), loadMaskWord(mid + x), loadMaskWord(bottom + x));
        const auto out = combine((v << 8) | left, v, (v >> 8) | (column(x + 4) << 24));
        left = v >> 24;
        std::memcpy(dst + x, &out, sizeof out);
    }
#endif
    for (; x < width; ++x) {
        const auto v = column(x);
        dst[x] = uint8_t(combine(left, v, x + 1 < width ? column(x + 1) : v));
        left = v;
    }
}
} // namespace mycv::detail
