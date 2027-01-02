#include "../core/workspace.hpp"
#include "../core/workspace_layout.hpp"
#include "detail.hpp"
#include "filter3.hpp"
#include "filter_internal.hpp"
#include "fixed_filter.hpp"
#include "row_pipeline.hpp"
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
namespace {
std::vector<int32_t> gaussianKernelFixed(int n, double sigma) {
    std::vector<double> k(static_cast<std::size_t>(n), 0.0);
    if (sigma <= 0) {
        static const double k3[] = {0.25, 0.5, 0.25};
        static const double k5[] = {1 / 16., 4 / 16., 6 / 16., 4 / 16., 1 / 16.};
        static const double k7[] = {2 / 64.,  7 / 64., 14 / 64., 18 / 64.,
                                    14 / 64., 7 / 64., 2 / 64.};
        static const double k9[] = {4 / 256.,  13 / 256., 30 / 256., 51 / 256., 60 / 256.,
                                    51 / 256., 30 / 256., 13 / 256., 4 / 256.};
        const double *t = nullptr;
        if (n == 3)
            t = k3;
        else if (n == 5)
            t = k5;
        else if (n == 7)
            t = k7;
        else if (n == 9)
            t = k9;
        if (t) {
            for (int i = 0; i < n; ++i)
                k[i] = t[i];
        } else {
            sigma = 0.15 * n + 0.35;
        }
    }
    if (sigma > 0) {
        const double c = (n - 1) * 0.5;
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double d = i - c;
            // 先按 σ 缩放距离，避免 σ² 下溢时中心权重为 0/0。
            const double z = d / sigma;
            k[i] = std::exp(-0.5 * z * z);
            sum += k[i];
        }
        for (int i = 0; i < n; ++i)
            k[i] /= sum;
    }

    // 误差扩散 + 中心补齐
    std::vector<int32_t> f(static_cast<std::size_t>(n), 0);
    double err = 0.0;
    int32_t s = 0;
    for (int i = 0; i < n / 2; ++i) {
        const double adj = k[i] * 256.0 + err;
        const int32_t v = static_cast<int32_t>(std::nearbyint(adj));
        err = adj - v;
        f[i] = v;
        f[n - 1 - i] = v;
        s += v;
    }
    f[n / 2] = 256 - 2 * s;
    return f;
}

} // namespace

static bool wideBlurSum(Size kernel) {
    return int64_t(kernel.width) * kernel.height > std::numeric_limits<int32_t>::max() / 256;
}

MemoryRequirement blurMemory(Size size, int type, Size ksize, BorderType border) {
    MYCV_ASSERT(size.width > 0 && size.height > 0 && type >= 0 && depthOf(type) == DEPTH_8U);
    MYCV_ASSERT(border == BORDER_REPLICATE || border == BORDER_REFLECT_101);
    if (ksize.width <= 0 || ksize.height <= 0 || ksize.width % 2 == 0 || ksize.height % 2 == 0)
        MYCV_THROW(std::runtime_error("blur: ksize 必须是正的奇数"));
    const int cn = channels(type);
    MYCV_ASSERT(size.width <= std::numeric_limits<int>::max() / cn);
    MYCV_ASSERT(int64_t(ksize.width) * ksize.height <= std::numeric_limits<int64_t>::max() / 256);
    detail::WorkspaceLayout layout;
    layout.add<int>(size.width, 2); // 移出和移入的列索引
    const size_t rows = size_t(ksize.height) + 1; // 横向和环形缓存及列和
    if (wideBlurSum(ksize))
        layout.add<int64_t>(size.width * cn, rows);
    else
        layout.add<int32_t>(size.width * cn, rows);
    return layout.finish(size.width, size.height, cn);
}

Mat blur(const Mat &src, Size ksize, BorderType border) {
    Mat dst;
    blur(src, dst, ksize, border);
    return dst;
}

void blur(const Mat &input, Mat &dst, Size ksize, BorderType border) {
    Workspace workspace;
    blur(input, dst, ksize, workspace, border);
}

void blur(const Mat &input, Mat &dst, Size ksize, Workspace &workspace, BorderType border) {
    MYCV_ASSERT(!input.empty());
    blurMemory({input.cols, input.rows}, input.type, ksize, border);
    auto pool = WorkspaceAccess::get(workspace);
    const Mat src = detail::readable(input, dst);
    const int cn = channels(src.type);
    const int W = src.cols * cn; // 按"通道像素"算宽度，多通道一视同仁
    const int H = src.rows;
    const int rx = ksize.width / 2;
    const int ry = ksize.height / 2;
    const int64_t area = int64_t(ksize.width) * ksize.height;
    dst.create(H, src.cols, src.type);
    std::pmr::vector<int> outgoing(src.cols, pool), incoming(src.cols, pool);
    for (int x = 1; x < src.cols; ++x) {
        outgoing[x] = borderInterpolate(x - rx - 1, src.cols, border) * cn;
        incoming[x] = borderInterpolate(int64_t(x) + rx, src.cols, border) * cn;
    }
    auto run = [&](auto zero) {
        using Sum = decltype(zero);
        std::pmr::vector<Sum> colSum(W, 0, pool);
        const Sum divisor = static_cast<Sum>(area);
        // 用新行覆盖最旧的横向和之前，从列和中扣除旧值。
        auto horizontal = [&](const uint8_t *s, Sum *h, bool replacing) {
            if (replacing)
                for (int x = 0; x < W; ++x)
                    colSum[x] -= h[x];
            for (int c = 0; c < cn; ++c) {
                Sum sum = 0;
                for (int k = -rx; k <= rx; ++k)
                    sum += s[borderInterpolate(k, src.cols, border) * cn + c];
                h[c] = sum;
                for (int x = 1; x < src.cols; ++x) {
                    sum -= s[outgoing[x] + c]; // 移出窗口
                    sum += s[incoming[x] + c]; // 移进窗口
                    h[x * cn + c] = sum;
                }
            }
            // 第二趟：垂直滑动和 + 输出。colSum 维护"当前行上下各 ry 行的列和"
            for (int x = 0; x < W; ++x)
                colSum[x] += h[x];
        };
        auto vertical = [&](int y, auto) {
            auto d = dst.ptr(y);
            for (int x = 0; x < W; ++x)
                d[x] = (colSum[x] + divisor / 2) / divisor;
        };
        detail::streamRows<Sum>(src, W, ksize.height, ry, 1, border, pool, horizontal, vertical);
    };
    if (!wideBlurSum(ksize))
        run(int32_t{});
    else
        run(int64_t{});
}

Mat gaussianBlur(const Mat &src, Size ksize, double sigmaX, double sigmaY, BorderType border) {
    Mat dst;
    gaussianBlur(src, dst, ksize, sigmaX, sigmaY, border);
    return dst;
}

void gaussianBlur(const Mat &input, Mat &dst, Size ksize, double sigmaX, double sigmaY,
                  BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    MYCV_ASSERT(depthOf(src.type) == DEPTH_8U);
    MYCV_ASSERT(std::isfinite(sigmaX) && std::isfinite(sigmaY));
    if (ksize.width <= 0 || ksize.height <= 0 || ksize.width % 2 == 0 || ksize.height % 2 == 0)
        MYCV_THROW(std::runtime_error("gaussianBlur: ksize 必须是正的奇数"));

    const int H = src.rows, W = src.cols;
    // 单行/单列图：OpenCV 把那维的核缩成 1，旧版 reflect101 在 n=1 上会原地打转
    const int kw = (W == 1) ? 1 : ksize.width;
    const int kh = (H == 1) ? 1 : ksize.height;
    if (kw > 2LL * W - 1 || kh > 2LL * H - 1)
        MYCV_THROW(std::runtime_error("gaussianBlur: ksize 比图大太多"));

    if (channels(src.type) <= 4 && ksize.width == ksize.height && ksize.width >= 3 &&
        ksize.width <= 7 && sigmaX <= 0 && sigmaY <= 0 && border == BORDER_REFLECT_101) {
        dst.create(H, W, src.type);
        constexpr auto op = detail::FixedFilter::Gaussian;
        if (ksize.width == 5) return detail::fixedFilter<op, 2>(src, dst);
        if (ksize.width == 7) return detail::fixedFilter<op, 3>(src, dst);
        if (src.type == U8C1) return detail::filter3Image<RowOp::Gaussian3>(src, dst);
        return detail::fixedFilter<op, 1>(src, dst);
    }

    // sigmaY<=0 取 sigmaX，和 OpenCV 的 sigma2=sigma1 一致
    const std::vector<int32_t> kx = gaussianKernelFixed(kw, sigmaX);
    const std::vector<int32_t> ky = gaussianKernelFixed(kh, sigmaY > 0 ? sigmaY : sigmaX);

    // 第一趟水平：整数累加不舍入，最大 255*256，int32 富余
    // 第二趟垂直 + 唯一一次舍入 (acc + 2^15) >> 16，CV_DESCALE 是 round half up
    separable<int32_t, uint8_t>(src, dst, kx, ky, {kw / 2, kh / 2}, border, DEPTH_8U,
                                [](int32_t v) { return (v + (1 << 15)) >> 16; });
}

namespace {
struct Sorted3 {
    uint8_t low, mid, high;
};

inline Sorted3 sort3(uint8_t a, uint8_t b, uint8_t c) {
    auto lo = std::min(a, b), hi = std::max(a, b);
    return {std::min(lo, c), std::max(lo, std::min(hi, c)), std::max(hi, c)};
}

// 各行排好序后，最小值列的两个较小者和最大值列的两个较大者可排除。
// 剩下五个数中，中间列的最小和最大也可排除，最后只需取三个数的中值。
inline uint8_t median9(Sorted3 a, Sorted3 b, Sorted3 c) {
    auto low = std::max(std::max(a.low, b.low), c.low);
    auto mid = sort3(a.mid, b.mid, c.mid).mid;
    auto high = std::min(std::min(a.high, b.high), c.high);
    return sort3(low, mid, high).mid;
}

void median3x3(const Mat &src, Mat &dst) {
    const size_t cn = channels(src.type), last = size_t(src.cols - 1) * cn;
    for (int y = 0; y < src.rows; ++y) {
        auto top = src.ptr(std::max(y - 1, 0));
        auto mid = src.ptr(y);
        auto bottom = src.ptr(std::min(y + 1, src.rows - 1));
        auto out = dst.ptr(y);
        auto pixel = [&](size_t l, size_t i, size_t r) {
            out[i] = median9(sort3(top[l], top[i], top[r]), sort3(mid[l], mid[i], mid[r]),
                             sort3(bottom[l], bottom[i], bottom[r]));
        };
        for (size_t c = 0; c < cn; ++c) {
            pixel(c, c, std::min(cn, last) + c);
            if (last) pixel(last - cn + c, last + c, last + c);
        }
        // 按字节遍历内部区，左右邻居相隔一个像素，通道互不混合。
#ifdef _OPENMP
#pragma omp simd
#endif
        for (size_t i = cn; i < last; ++i)
            pixel(i - cn, i, i + cn);
    }
}
} // namespace

Mat medianBlur(const Mat &src, int ksize) {
    Mat dst;
    medianBlur(src, dst, ksize);
    return dst;
}

void medianBlur(const Mat &input, Mat &dst, int ksize) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    MYCV_ASSERT(depthOf(src.type) == DEPTH_8U);
    if (ksize < 1 || ksize % 2 == 0)
        MYCV_THROW(std::runtime_error("medianBlur: ksize 必须是不小于 1 的奇数"));
    MYCV_ASSERT(ksize <= 46340);
    if (ksize == 1) {
        dst.create(src.rows, src.cols, src.type);
        for (int y = 0; y < src.rows; ++y)
            std::memcpy(dst.ptr(y), src.ptr(y), size_t(src.cols) * elemSize(src.type));
        return;
    }

    const int H = src.rows, W = src.cols, cn = channels(src.type);
    const int r = ksize / 2;
    dst.create(H, W, src.type);
    if (ksize == 3) return median3x3(src, dst);

    const int n = ksize * ksize;
    const int m = n / 2; // 中值是第 m 个（0 基）最小元素

    std::vector<int> hist(256);
    std::vector<const uint8_t *> win(static_cast<size_t>(ksize));
    for (int y = 0; y < H; ++y) {
        for (int j = 0; j < ksize; ++j) {
            int row = borderInterpolate(int64_t(y) + j - r, H, BORDER_REPLICATE);
            win[j] = src.ptr(row);
        }
        uint8_t *d = dst.ptr(y);

        for (int c = 0; c < cn; ++c) {
            std::fill(hist.begin(), hist.end(), 0);
            // 首个窗口的左半边全部复制第 0 列，窄图右侧也复制端点。
            for (auto row : win) {
                hist[row[c]] += r + 1;
                for (int i = 1; i <= r; ++i)
                    ++hist[row[size_t(std::min(i, W - 1)) * cn + c]];
            }
            // below = 严格小于 med 的个数；中值满足 below <= m < below + hist[med]
            int below = 0, med = 0;
            while (below + hist[med] <= m) {
                below += hist[med];
                ++med;
            }
            d[c] = static_cast<uint8_t>(med);

            for (int x = 1; x < W; ++x) {
                // 移入右列、移出左列。先扩宽再加半径，按字节计算偏移。
                const size_t addX = std::min(size_t(x) + r, size_t(W - 1)) * cn + c;
                const size_t subX = size_t(std::max(x - r - 1, 0)) * cn + c;
                for (int j = 0; j < ksize; ++j) {
                    const uint8_t *s = win[j];
                    const uint8_t va = s[addX];
                    const uint8_t vs = s[subX];
                    ++hist[va];
                    --hist[vs];
                    if (va < med) ++below;
                    if (vs < med) --below;
                }
                // 中值指针上下修正，通常只走 0~2 步
                while (below > m) {
                    --med;
                    below -= hist[med];
                }
                while (below + hist[med] <= m) {
                    below += hist[med];
                    ++med;
                }
                d[size_t(x) * cn + c] = static_cast<uint8_t>(med);
            }
        }
    }
}

} // namespace mycv
