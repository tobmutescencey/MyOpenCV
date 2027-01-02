#pragma once
#include <cstdint>

namespace scene {
#ifdef PROBE_VGA
constexpr unsigned scale = 2;
#else
constexpr unsigned scale = 1;
#endif
constexpr unsigned width = 320 * scale, height = 240 * scale, bytes = 2 * width;
// 在加长的 YUYV 行内移动字对齐窗口，无需复制数据即可移动目标块。
struct Image {
    alignas(4) uint8_t background[bytes], strip[2 * bytes];

    void init() {
        for (unsigned x = 0; x < bytes; ++x) {
            strip[2 * x] = x >= width && x < width + 40 ? 235 : 16;
            strip[2 * x + 1] = 128;
            background[x] = x % 2 ? 128 : 16;
        }
    }

    const uint8_t *row(unsigned sequence) const {
        const unsigned frame = sequence / height;
        const unsigned top = 8 + frame % (height - 48);
        const unsigned left = 8 + 2 * (frame % ((width - 56) / 2));
        return sequence % height - top < 32 ? strip + bytes - 2 * left : background;
    }
};
} // namespace scene
