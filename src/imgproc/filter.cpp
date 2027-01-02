#include "filter_internal.hpp"
#include "detail.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include <mycv/core/check.hpp>
#include <mycv/core/types.hpp>
#include <mycv/imgproc/filter.hpp>

namespace mycv {
using namespace filter_detail;
// BORDER_REFLECT_101 镜像扩展不重复边缘像素，示意为 gfedcb|abcdefgh|gfedcba。
int borderInterpolate(int64_t i, int n, BorderType border) {
    MYCV_ASSERT(n > 0 && (border == BORDER_REPLICATE || border == BORDER_REFLECT_101));
    if (n == 1) return 0;
    if (i >= 0 && i < n) return int(i);
    if (border == BORDER_REPLICATE) return i < 0 ? 0 : n - 1;
    int64_t period = 2LL * (n - 1);
    i %= period;
    if (i < 0) i += period;
    return int(i < n ? i : period - i);
}
Mat convolve2D(const Mat &src, const Mat &kernel, Point anchor, int ddepth, BorderType border) {
    Mat dst;
    convolve2D(src, dst, kernel, anchor, ddepth, border);
    return dst;
}

void convolve2D(const Mat &input, Mat &dst, const Mat &kernel, Point anchor, int ddepth,
                BorderType border) {
    filter2D(input, dst, ddepth, kernel, anchor, 0, border);
}

Mat filter2D(const Mat &src, int ddepth, const Mat &kernel, Point anchor, double delta,
             BorderType border) {
    Mat dst;
    filter2D(src, dst, ddepth, kernel, anchor, delta, border);
    return dst;
}

void filter2D(const Mat &input, Mat &dst, int ddepth, const Mat &kernel, Point anchor, double delta,
              BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    MYCV_ASSERT(!kernel.empty());
    MYCV_ASSERT(depthOf(src.type) == DEPTH_8U);
    MYCV_ASSERT(depthOf(kernel.type) == DEPTH_32F);
    MYCV_ASSERT(channels(kernel.type) == 1);

    // 只有 -1 表示"取核中心"，其他负数要落到下面的断言里
    // (2026.11.20 15:48 记录）原来写的是 < 0，结果 anchor={-5,0} 也被当成默认值，断言永远不触发
    const int ax = anchor.x == -1 ? kernel.cols / 2 : anchor.x;
    const int ay = anchor.y == -1 ? kernel.rows / 2 : anchor.y;
    MYCV_ASSERT(ax >= 0 && ax < kernel.cols);
    MYCV_ASSERT(ay >= 0 && ay < kernel.rows);

    const int cn = channels(src.type);
    const int H = src.rows, W = src.cols;
    const int kh = kernel.rows, kw = kernel.cols;

    // 核预取成紧凑数组，避免内层反复 kernel.ptr<float>()
    std::vector<float> kbuf(static_cast<std::size_t>(kh) * static_cast<std::size_t>(kw));
    for (int ky = 0; ky < kh; ++ky) {
        const float *kr = kernel.ptr<float>(ky);
        std::memcpy(kbuf.data() + static_cast<std::size_t>(ky) * kw, kr,
                    static_cast<std::size_t>(kw) * sizeof(float));
    }

    borderInterpolate(0, H, border);
    outputDepth(ddepth, [&](auto value) {
        using D = decltype(value);
        dst.create(H, W, makeType(ddepth == -1 ? DEPTH_8U : ddepth, cn));

        // 内部区：邻域完整落在图内，不需要反射。原来每个像素要调 ksize*ksize 次
        // reflect101（每次一个 while 循环），这部分现在完全省掉
        const int yLo = ay, yHi = H - kh + ay;
        const int xLo = ax, xHi = W - kw + ax;

        std::vector<const uint8_t *> srows(static_cast<std::size_t>(kh));

        for (int y = 0; y < H; ++y) {
            D *d = dst.ptr<D>(y);
            const bool innerY = (y >= yLo && y < yHi);

            for (int ky = 0; ky < kh; ++ky) {
                const int64_t sy = int64_t(y) + ky - ay;
                srows[ky] = innerY ? src.ptr(sy) : src.ptr(borderInterpolate(sy, H, border));
            }

            for (int x = 0; x < W; ++x) {
                const bool inner = innerY && (x >= xLo && x < xHi);
                for (int c = 0; c < cn; ++c) {
                    double sum = 0.0;
                    if (inner) {
                        for (int ky = 0; ky < kh; ++ky) {
                            const uint8_t *srow = srows[ky];
                            const float *kr = kbuf.data() + static_cast<std::size_t>(ky) * kw;
                            const uint8_t *p = srow + (x - ax) * cn + c;
                            for (int kx = 0; kx < kw; ++kx)
                                sum += kr[kx] * p[kx * cn];
                        }
                    } else {
                        for (int ky = 0; ky < kh; ++ky) {
                            const uint8_t *srow = srows[ky];
                            const float *kr = kbuf.data() + static_cast<std::size_t>(ky) * kw;
                            for (int kx = 0; kx < kw; ++kx) {
                                sum +=
                                    kr[kx] *
                                    srow[borderInterpolate(int64_t(x) + kx - ax, W, border) * cn +
                                         c];
                            }
                        }
                    }
                    // 银行家舍入，和 cvRound 一致
                    d[x * cn + c] = saturate_cast<D>(sum + delta);
                }
            }
        }
    });
}

Mat sepFilter2D(const Mat &src, int ddepth, const Mat &kernelX, const Mat &kernelY, Point anchor,
                double delta, BorderType border) {
    Mat dst;
    sepFilter2D(src, dst, ddepth, kernelX, kernelY, anchor, delta, border);
    return dst;
}

void sepFilter2D(const Mat &input, Mat &dst, int ddepth, const Mat &kernelX, const Mat &kernelY,
                 Point anchor, double delta, BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty() && depthOf(src.type) == DEPTH_8U);
    auto coefficients = [](const Mat &k) {
        MYCV_ASSERT(!k.empty() && k.type == F32C1 && (k.rows == 1 || k.cols == 1));
        std::vector<float> a(std::max(k.rows, k.cols));
        for (int i = 0; i < int(a.size()); ++i)
            a[i] = k.at<float>(i % k.rows, i % k.cols);
        return a;
    };
    auto kx = coefficients(kernelX), ky = coefficients(kernelY);
    outputDepth(ddepth, [&](auto v) {
        using D = decltype(v);
        separable<double, D>(src, dst, kx, ky, anchor, border, ddepth == -1 ? DEPTH_8U : ddepth,
                             [delta](double x) { return saturate_cast<D>(x + delta); });
    });
}

Mat copyMakeBorder(const Mat &src, int top, int bottom, int left, int right, BorderType border) {
    Mat dst;
    copyMakeBorder(src, dst, top, bottom, left, right, border);
    return dst;
}

void copyMakeBorder(const Mat &input, Mat &dst, int top, int bottom, int left, int right,
                    BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty() && top >= 0 && bottom >= 0 && left >= 0 && right >= 0);
    MYCV_ASSERT(int64_t(top) + src.rows + bottom <= std::numeric_limits<int>::max());
    MYCV_ASSERT(int64_t(left) + src.cols + right <= std::numeric_limits<int>::max());
    size_t bytes = elemSize(src.type);
    dst.create(top + src.rows + bottom, left + src.cols + right, src.type);
    for (int y = 0; y < dst.rows; ++y) {
        auto s = src.ptr(borderInterpolate(y - top, src.rows, border));
        auto d = dst.ptr(y);
        for (int x = 0; x < dst.cols; ++x)
            std::memcpy(d + x * bytes, s + borderInterpolate(x - left, src.cols, border) * bytes,
                        bytes);
    }
}

} // namespace mycv
