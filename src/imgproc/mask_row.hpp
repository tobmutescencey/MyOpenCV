#pragma once
#include <cstdint>
#include <cstring>

namespace mycv::detail {
// memcpy permits unaligned and in-place rows without type punning.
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
        // GE lane is set for threshold >= pixel, including equality at 0 and 255.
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

// Only valid for 0/255 masks. Retain the previous vertical reduction before
// overwriting top. Repeating the edge is equivalent to reflection for min/max.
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
