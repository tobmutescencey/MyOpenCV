#pragma once
#include "../core/parallel.hpp"
#include <algorithm>
#include <mycv/imgproc/row_pipeline.hpp>
#include <type_traits>

namespace mycv::detail {
template <RowOp Op, bool Binary>
void filter3Row(const uint8_t *a, const uint8_t *b, const uint8_t *c, int w, uint8_t *dst,
                uint8_t threshold, bool inverse) {
    static_assert(Op == RowOp::Gaussian3 || Op == RowOp::Erode3 || Op == RowOp::Dilate3);
    auto vertical = [&](int x) {
        if constexpr (Op == RowOp::Gaussian3)
            return a[x] + 2 * b[x] + c[x];
        else if constexpr (Op == RowOp::Erode3)
            return std::min({a[x], b[x], c[x]});
        else
            return std::max({a[x], b[x], c[x]});
    };
    // 先缓存小块纵向结果及左右邻点，再横向写回。跨块保留上一列，
    // 避免依赖已被覆盖的旧行，横向循环的各列可以独立向量化。
    using T = std::conditional_t<Op == RowOp::Gaussian3, uint16_t, uint8_t>;
    constexpr int block = 64;
    T v[block + 2];
    v[0] = vertical(w > 1 ? 1 : 0);
    for (int start = 0; start < w;) {
        int n = std::min(block, w - start);
        for (int i = 0; i < n; ++i)
            v[i + 1] = vertical(start + i);
        v[n + 1] = start + n < w ? vertical(start + n) : v[n - 1];
        for (int i = 0; i < n; ++i) {
            uint8_t value;
            if constexpr (Op == RowOp::Gaussian3)
                value = uint8_t((v[i] + 2 * v[i + 1] + v[i + 2] + 8) >> 4);
            else if constexpr (Op == RowOp::Erode3)
                value = std::min({v[i], v[i + 1], v[i + 2]});
            else
                value = std::max({v[i], v[i + 1], v[i + 2]});
            if constexpr (Binary) value = ((value > threshold) != inverse) ? 255 : 0;
            dst[start + i] = value;
        }
        v[0] = v[n];
        start += n;
    }
}

// 调用方已经隔离输入和输出。对完整 3×3 极值核，镜像仅重复有效邻点，
// 与跳过越界点等价。单行、单列重复自身，高斯权重仍归一化。
template <RowOp Op> void filter3Image(const Mat &src, Mat &dst) {
    parallelRows(dst, [&](int y) {
        const int last = src.rows - 1;
        const int top = y ? y - 1 : std::min(1, last);
        const int bottom = y < last ? y + 1 : top;
        filter3Row<Op, false>(src.ptr(top), src.ptr(y), src.ptr(bottom), src.cols, dst.ptr(y),
                              0, false);
    });
}
} // namespace mycv::detail
