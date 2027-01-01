#pragma once
#include <cstdint>

namespace mycv::detail {
// 15 位定点系数参考 OpenCV 4.10 color.simd_helpers.hpp，权重和为 2^15。
constexpr int grayBlue = 3735, grayGreen = 19235, grayRed = 9798;
static_assert(grayBlue + grayGreen + grayRed == (1 << 15));

inline uint8_t grayPixel(const uint8_t *src) {
    int sum = src[0] * grayBlue + src[1] * grayGreen + src[2] * grayRed;
    return static_cast<uint8_t>((sum + 16384) >> 15);
}

inline void grayRowScalar(const uint8_t *src, uint8_t *dst, int width) {
    for (int x = 0; x < width; ++x, src += 3)
        dst[x] = grayPixel(src);
}

void grayThresholdRow(const uint8_t *src, uint8_t *dst, int width, bool accelerated,
                      uint8_t threshold, bool inverse);
void grayRow(const uint8_t *src, uint8_t *dst, int width, bool accelerated);
void grayRow(const uint8_t *src, uint8_t *dst, int width);
} // namespace mycv::detail
