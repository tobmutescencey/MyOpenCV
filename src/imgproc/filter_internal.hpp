#pragma once
#include "row_ring.hpp"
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
        MYCV_THROW(std::invalid_argument("Unsupported filter output depth"));
    }
}

template <class Acc, class D, class K, class Finish>
void separable(const Mat &src, Mat &dst, const std::vector<K> &kx, const std::vector<K> &ky,
               Point anchor, BorderType border, int depth, Finish finish) {
    const int cn = channels(src.type), W = src.cols, kw = int(kx.size()), kh = int(ky.size());
    if (anchor.x == -1) anchor.x = kw / 2;
    if (anchor.y == -1) anchor.y = kh / 2;
    MYCV_ASSERT(anchor.x >= 0 && anchor.x < kw && anchor.y >= 0 && anchor.y < kh);
    MYCV_ASSERT(border == BORDER_REFLECT_101 || border == BORDER_REPLICATE);
    // 按整像素划分纵向条带。所有条带复用同一行环，至多 512 个标量或一个宽像素。
    const int pixels = std::max(1, 512 / cn);
    const int tile = W <= pixels ? W : (pixels >= 16 ? pixels / 16 * 16 : pixels);
    // 仅缓存两侧边界用到的列，避免每行重复反射和取模。
    const int leftCount = std::min(W, anchor.x);
    const int rightStart = std::max(leftCount, W - (kw - 1 - anchor.x));
    // 短图的两侧映射可能重叠，重叠部分由右侧表提供。
    const size_t lastSpan = rightStart < W ? size_t(W - rightStart) + kw - 1 : 0;
    size_t firstSpan = leftCount ? size_t(leftCount) + kw - 1 : 0;
    if (lastSpan) firstSpan = std::min(firstSpan, size_t(rightStart));
    std::vector<size_t> offsets(firstSpan + lastSpan);
    for (size_t i = 0; i < offsets.size(); ++i) {
        const int64_t x = i < firstSpan ? int64_t(i) : int64_t(i - firstSpan) + rightStart;
        offsets[i] = size_t(borderInterpolate(x - anchor.x, W, border)) * cn;
    }
    const size_t pitch = size_t(tile) * cn;
    std::vector<Acc> rows;
    MYCV_ASSERT(size_t(kh) <= rows.max_size() / pitch);
    rows.resize(pitch * kh);
    detail::RowRing<Acc> ring(rows.data(), rows.size(), pitch, kh);
    dst.create(src.rows, W, makeType(depth, cn));

    for (int begin = 0; begin < W;) {
        const int end = begin + std::min(W - begin, tile);
        const int left = std::clamp(leftCount, begin, end);
        const int right = std::clamp(rightStart, begin, end);
        const size_t width = size_t(end - begin) * cn;
        auto horizontal = [&](const uint8_t *s, Acc *row) {
            auto edge = [&](int x) {
                auto pixel = row + size_t(x - begin) * cn;
                const size_t pos = x < leftCount ? size_t(x) : firstSpan + (x - rightStart);
                for (int c = 0; c < cn; ++c) {
                    Acc v = 0;
                    for (int j = 0; j < kw; ++j)
                        v += Acc(kx[j]) * s[offsets[pos + j] + c];
                    pixel[c] = v;
                }
            };
            for (int x = begin; x < left; ++x)
                edge(x);
            if (right > left) {
                auto dstRow = row + size_t(left - begin) * cn;
                const size_t length = size_t(right - left) * cn;
                const auto first = s + size_t(left - anchor.x) * cn;
                for (size_t x = 0; x < length; ++x)
                    dstRow[x] = Acc{} + Acc(kx[0]) * first[x];
                for (int j = 1; j < kw; ++j) {
                    const auto samples = first + size_t(j) * cn;
                    const Acc weight = kx[j];
                    for (size_t x = 0; x < length; ++x)
                        dstRow[x] += weight * samples[x];
                }
            }
            for (int x = right; x < end; ++x)
                edge(x);
        };

        int64_t next = 0;
        for (int y = 0; y < src.rows; ++y) {
            for (; next < int64_t(y) + kh; ++next) {
                const int sy = borderInterpolate(next - anchor.y, src.rows, border);
                horizontal(src.ptr(sy), ring.slot(next));
            }
            // 最旧的逻辑行将在下一步被覆盖，可就地累加。保持系数顺序和舍入位置。
            auto sum = ring.slot(y);
            for (size_t x = 0; x < width; ++x)
                sum[x] = Acc{} + Acc(ky[0]) * sum[x];
            for (int j = 1; j < kh; ++j) {
                const auto h = ring.slot(int64_t(y) + j);
                for (size_t x = 0; x < width; ++x)
                    sum[x] += Acc(ky[j]) * h[x];
            }
            auto out = dst.ptr<D>(y) + size_t(begin) * cn;
            for (size_t x = 0; x < width; ++x)
                out[x] = finish(sum[x]);
        }
        begin = end;
    }
}
} // namespace mycv::filter_detail
