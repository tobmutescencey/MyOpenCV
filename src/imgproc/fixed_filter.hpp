#pragma once
#include "../core/parallel.hpp"
#include <algorithm>
#include <array>
#include <mycv/imgproc/filter.hpp>
#include <type_traits>

namespace mycv::detail {
enum class FixedFilter { Gaussian, Minimum, Maximum };

// 权重和分别为 4、16、64，纵向结果最大 16320，横向累加使用 int。
template <FixedFilter Op, int Radius, class Sample> inline int reduceWindow(Sample v) {
    if constexpr (Op == FixedFilter::Gaussian) {
        if constexpr (Radius == 1)
            return v(0) + 2 * v(1) + v(2);
        else if constexpr (Radius == 2)
            return v(0) + v(4) + 4 * (v(1) + v(3)) + 6 * v(2);
        else
            return 2 * (v(0) + v(6)) + 7 * (v(1) + v(5)) + 14 * (v(2) + v(4)) + 18 * v(3);
    } else {
        auto value = v(0);
        for (int i = 1; i <= 2 * Radius; ++i) {
            if constexpr (Op == FixedFilter::Minimum)
                value = std::min(value, v(i));
            else
                value = std::max(value, v(i));
        }
        return value;
    }
}

// 仅用于互不重叠的 1..4 通道 8U 图像。块可跨像素切分，左右邻点相隔 cn 字节。
template <FixedFilter Op, int Radius> void fixedFilter(const Mat &src, Mat &dst) {
    static_assert(Radius >= 1 && Radius <= 3);
    constexpr bool gaussian = Op == FixedFilter::Gaussian;
    constexpr auto border = gaussian ? BORDER_REFLECT_101 : BORDER_REPLICATE;
    constexpr size_t block = 256;
    const size_t cn = channels(src.type), width = size_t(src.cols) * cn, halo = Radius * cn;
    parallelRows(dst, [&](int y) {
        std::array<const uint8_t *, 2 * Radius + 1> rows;
        for (int i = 0; i <= 2 * Radius; ++i)
            rows[i] = src.ptr(borderInterpolate(int64_t(y) + i - Radius, src.rows, border));
        auto vertical = [&](size_t x) {
            return reduceWindow<Op, Radius>([&](int i) { return rows[i][x]; });
        };
        using T = std::conditional_t<gaussian, uint16_t, uint8_t>;
        T tmp[block + 2 * Radius * 4];
        auto out = dst.ptr(y);
        for (size_t start = 0; start < width;) {
            const size_t n = std::min(width - start, block);
            const size_t first = start < halo ? halo - start : 0;
            const size_t end = halo + std::min(width - start, n + halo);
            // 只有真实图像边界需要按像素映射，内部块直接读取相邻块的输入。
            auto edge = [&](size_t i) {
                const size_t x = start + i;
                const auto col = borderInterpolate(int64_t(x / cn) - Radius, src.cols, border);
                return vertical(size_t(col) * cn + x % cn);
            };
            for (size_t i = 0; i < first; ++i) tmp[i] = T(edge(i));
            for (size_t i = first; i < end; ++i) tmp[i] = T(vertical(start + i - halo));
            for (size_t i = end; i < n + 2 * halo; ++i) tmp[i] = T(edge(i));
            // 将通道步长移出主循环，各指针均沿连续字节（或 16 位元素）递增。
            std::array<const T *, 2 * Radius + 1> taps;
            for (size_t j = 0; j < taps.size(); ++j) taps[j] = tmp + j * cn;
            auto blockOut = out + start;
            for (size_t i = 0; i < n; ++i) {
                int v = reduceWindow<Op, Radius>([&](int j) { return taps[j][i]; });
                if constexpr (gaussian) {
                    constexpr int shift = 4 * Radius;
                    v = (v + (1 << (shift - 1))) >> shift;
                }
                blockOut[i] = uint8_t(v);
            }
            start += n;
        }
    });
}
} // namespace mycv::detail
