#pragma once
#include "row_pipeline.hpp"
#include <algorithm>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/filter.hpp>
#include <vector>

namespace mycv::filter_detail {
template <class F> void outputDepth(int depth, F fn) {
    switch (depth) {
    case -1:
    case DEPTH_8U:
        return fn(uint8_t{});
    case DEPTH_16S:
        return fn(int16_t{});
    case DEPTH_32F:
        return fn(float{});
    case DEPTH_64F:
        return fn(double{});
    default:
        throw std::invalid_argument("Unsupported filter output depth");
    }
}

template <class Acc, class D, class K, class Finish>
void separable(const Mat &src, Mat &dst, const std::vector<K> &kx, const std::vector<K> &ky,
               Point anchor, BorderType border, int depth, Finish finish) {
    const int cn = channels(src.type), W = src.cols, kw = int(kx.size()), kh = int(ky.size());
    const size_t width = size_t(W) * cn;
    if (anchor.x == -1) anchor.x = kw / 2;
    if (anchor.y == -1) anchor.y = kh / 2;
    MYCV_ASSERT(anchor.x >= 0 && anchor.x < kw && anchor.y >= 0 && anchor.y < kh);
    std::vector<Acc> sum(width);
    // 边界按像素映射后再乘通道数。
    std::vector<size_t> offsets(size_t(W) + kw - 1);
    for (size_t x = 0; x < offsets.size(); ++x)
        offsets[x] = size_t(borderInterpolate(int64_t(x) - anchor.x, W, border)) * cn;
    dst.create(src.rows, W, makeType(depth, cn));
    auto horizontal = [&](const uint8_t *s, Acc *row, bool) {
        auto edge = [&](int x) {
            for (int c = 0; c < cn; ++c) {
                Acc v = 0;
                for (int j = 0; j < kw; ++j)
                    v += Acc(kx[j]) * s[offsets[size_t(x) + j] + c];
                row[size_t(x) * cn + c] = v;
            }
        };
        // 内部区每个核系数对应一段连续的标量，按 j 递增累加，保留舍入顺序。
        const int left = std::min(anchor.x, W);
        const int right = std::max(left, W - (kw - 1 - anchor.x));
        for (int x = 0; x < left; ++x) edge(x);
        if (right > left) {
            auto dstRow = row + size_t(left) * cn;
            const size_t length = size_t(right - left) * cn;
            std::fill_n(dstRow, length, Acc{});
            for (int j = 0; j < kw; ++j) {
                auto samples = s + size_t(j) * cn;
                const Acc weight = kx[j];
                for (size_t x = 0; x < length; ++x)
                    dstRow[x] += weight * samples[x];
            }
        }
        for (int x = right; x < W; ++x) edge(x);
    };
    auto vertical = [&](int y, auto window) {
        std::fill(sum.begin(), sum.end(), 0);
        for (int j = 0; j < kh; ++j) {
            auto h = window(j);
            for (size_t x = 0; x < width; ++x)
                sum[x] += Acc(ky[j]) * h[x];
        }
        auto out = dst.ptr<D>(y);
        for (size_t x = 0; x < width; ++x)
            out[x] = finish(sum[x]);
    };
    detail::streamRows<Acc>(src, width, kh, anchor.y, 1, border, std::pmr::new_delete_resource(),
                            horizontal, vertical);
}
} // namespace mycv::filter_detail
