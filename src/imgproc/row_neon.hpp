#pragma once
#include <arm_neon.h>

namespace mycv::detail {
// 每次交织读取八个 BGR 像素，先扩成 16 位，再用 32 位累加和舍入右移。
inline int grayNeon(const uint8_t *src, uint8_t *dst, int width) {
    int x = 0;
    for (; width - x >= 8; x += 8, src += 24) {
        auto rgb = vld3_u8(src);
        auto b = vmovl_u8(rgb.val[0]), g = vmovl_u8(rgb.val[1]), r = vmovl_u8(rgb.val[2]);
        auto half = [](uint16x4_t b, uint16x4_t g, uint16x4_t r) {
            auto s = vmull_n_u16(b, 3735);
            s = vmlal_n_u16(s, g, 19235);
            return vrshrn_n_u32(vmlal_n_u16(s, r, 9798), 15);
        };
        auto lo = half(vget_low_u16(b), vget_low_u16(g), vget_low_u16(r));
        auto hi = half(vget_high_u16(b), vget_high_u16(g), vget_high_u16(r));
        vst1_u8(dst + x, vmovn_u16(vcombine_u16(lo, hi)));
    }
    return x;
}

template <bool Horizontal>
int sobelNeon(const uint8_t *top, const uint8_t *mid, const uint8_t *bottom,
              uint8_t *dst, int width) {
    auto diff = [](const uint8_t *p, const uint8_t *q) {
        return vreinterpretq_s16_u16(vsubl_u8(vld1_u8(p), vld1_u8(q)));
    };
    int x = 1;
    for (; width - x >= 9; x += 8) {
        auto a = diff(bottom + x + 1, top + x - 1);
        auto b = diff(top + x + 1, bottom + x - 1);
        auto m = Horizontal ? diff(mid + x + 1, mid + x - 1) : diff(bottom + x, top + x);
        auto diagonal = Horizontal ? vaddq_s16(a, b) : vsubq_s16(a, b);
        vst1_u8(dst + x, vqmovun_s16(vaddq_s16(diagonal, vaddq_s16(m, m))));
    }
    return x;
}
} // namespace mycv::detail
