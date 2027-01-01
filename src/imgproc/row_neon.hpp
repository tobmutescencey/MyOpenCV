#pragma once
#include "gray.hpp"
#include <arm_neon.h>
#include <type_traits>

namespace mycv::detail {
// 同时处理两组八像素，保留标量路径的 15 位权重和唯一一次舍入。
inline uint8x8_t gray8(uint8x8_t blue, uint8x8_t green, uint8x8_t red) {
    const auto b = vmovl_u8(blue), g = vmovl_u8(green), r = vmovl_u8(red);
    auto lo = vmull_n_u16(vget_low_u16(b), grayBlue);
    auto hi = vmull_high_n_u16(b, grayBlue);
    lo = vmlal_n_u16(lo, vget_low_u16(g), grayGreen);
    hi = vmlal_high_n_u16(hi, g, grayGreen);
    lo = vmlal_n_u16(lo, vget_low_u16(r), grayRed);
    hi = vmlal_high_n_u16(hi, r, grayRed);
    return vmovn_u16(vrshrn_high_n_u32(vrshrn_n_u32(lo, 15), hi, 15));
}

template <bool Binary = false>
inline int grayNeon(const uint8_t *src, uint8_t *dst, int width, uint8_t threshold = 0,
                    bool inverse = false) {
    int x = 0;
    for (; width - x >= 16; x += 16, src += 48) {
        const auto p = vld3q_u8(src);
        auto lo = gray8(vget_low_u8(p.val[0]), vget_low_u8(p.val[1]), vget_low_u8(p.val[2]));
        auto hi = gray8(vget_high_u8(p.val[0]), vget_high_u8(p.val[1]), vget_high_u8(p.val[2]));
        auto bytes = vcombine_u8(lo, hi);
        if constexpr (Binary) {
            bytes = vcgtq_u8(bytes, vdupq_n_u8(threshold));
            if (inverse) bytes = vmvnq_u8(bytes);
        }
        vst1q_u8(dst + x, bytes);
    }
    if (width - x >= 8) {
        auto p = vld3_u8(src);
        auto bytes = gray8(p.val[0], p.val[1], p.val[2]);
        if constexpr (Binary) {
            bytes = vcgt_u8(bytes, vdup_n_u8(threshold));
            if (inverse) bytes = vmvn_u8(bytes);
        }
        vst1_u8(dst + x, bytes);
        x += 8;
    }
    return x;
}

template <bool X, bool Y, class D>
int sobelNeon(const uint8_t *top, const uint8_t *mid, const uint8_t *bottom, D *dx, D *dy,
              int width) {
    auto store = [](D *out, int16x8_t g) {
        if constexpr (std::is_same_v<D, uint8_t>)
            vst1_u8(out, vqmovun_s16(g));
        else
            vst1q_s16(out, g);
    };
    auto diff = [](const uint8_t *p, const uint8_t *q) {
        return vreinterpretq_s16_u16(vsubl_u8(vld1_u8(p), vld1_u8(q)));
    };
    int x = 1;
    for (; width - x >= 9; x += 8) {
        auto a = diff(bottom + x + 1, top + x - 1);
        auto b = diff(top + x + 1, bottom + x - 1);
        // 双向输出复用对角差。16 位结果保留符号，8 位结果饱和。
        if constexpr (X) {
            auto h = diff(mid + x + 1, mid + x - 1);
            store(dx + x, vaddq_s16(vaddq_s16(a, b), vaddq_s16(h, h)));
        }
        if constexpr (Y) {
            auto v = diff(bottom + x, top + x);
            store(dy + x, vaddq_s16(vsubq_s16(a, b), vaddq_s16(v, v)));
        }
    }
    return x;
}
} // namespace mycv::detail
