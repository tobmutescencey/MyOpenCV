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
// BORDER_REFLECT_101: gfedcb|abcdefgh|gfedcba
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
namespace {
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

// 高度为 h 的滑动窗口只保留 h 行水平滤波结果。逻辑行 y 和 y+h 共用槽位，
// 覆盖之前要先用完旧行。中间存储从整幅图缩小到 O(width * h)。
template <class T> class RowRing {
    size_t width, count;
    std::vector<T> rows;

  public:
    RowRing(size_t w, size_t h) : width(w), count(h) {
        MYCV_ASSERT(w && h && h <= rows.max_size() / w);
        rows.resize(w * h);
    }
    T *operator[](size_t y) { return rows.data() + (y % count) * width; }
};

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
            k[i] = std::exp(-d * d / (2 * sigma * sigma));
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

Mat blur(const Mat &src, Size ksize, BorderType border) {
    Mat dst;
    blur(src, dst, ksize, border);
    return dst;
}

void blur(const Mat &input, Mat &dst, Size ksize, BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    MYCV_ASSERT(depthOf(src.type) == DEPTH_8U);
    if (ksize.width <= 0 || ksize.height <= 0 || ksize.width % 2 == 0 || ksize.height % 2 == 0)
        throw std::runtime_error("blur: ksize 必须是正的奇数");

    const int cn = channels(src.type);
    MYCV_ASSERT(src.cols <= std::numeric_limits<int>::max() / cn);
    const int W = src.cols * cn; // 按"通道像素"算宽度，多通道一视同仁
    const int H = src.rows;
    const int rx = ksize.width / 2;
    const int ry = ksize.height / 2;
    const int64_t area = int64_t(ksize.width) * ksize.height;
    MYCV_ASSERT(area <= std::numeric_limits<int64_t>::max() / 256);
    dst.create(H, src.cols, src.type);
    std::vector<int> outgoing(src.cols), incoming(src.cols);
    for (int x = 1; x < src.cols; ++x) {
        outgoing[x] = borderInterpolate(x - rx - 1, src.cols, border) * cn;
        incoming[x] = borderInterpolate(int64_t(x) + rx, src.cols, border) * cn;
    }
    auto run = [&](auto zero) {
        using Sum = decltype(zero);
        RowRing<Sum> ring(W, ksize.height);
        std::vector<Sum> colSum(W, 0);
        const Sum divisor = static_cast<Sum>(area);
        auto mapIndex = [border](int64_t x, int len) { return borderInterpolate(x, len, border); };

        // 第一趟：水平滑动和。原来每像素要重算 ksize 次，
        // 现在整行只做一次初始窗口，之后每个像素一加一减
        // 注意反射要按"像素"做再乘 cn，按字节反射会让三通道错位
        for (int64_t i = 0; i < int64_t(H) + 2 * ry; ++i) {
            const uint8_t *s = src.ptr(mapIndex(i - ry, H));
            Sum *h = ring[i];
            if (i >= ksize.height)
                for (int x = 0; x < W; ++x)
                    colSum[x] -= h[x];
            for (int c = 0; c < cn; ++c) {
                Sum sum = 0;
                for (int k = -rx; k <= rx; ++k)
                    sum += s[mapIndex(k, src.cols) * cn + c];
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
            if (i < 2 * ry) continue;
            auto d = dst.ptr(int(i - 2 * ry));
            for (int x = 0; x < W; ++x)
                d[x] = (colSum[x] + divisor / 2) / divisor;
        }
    };
    if (area <= std::numeric_limits<int32_t>::max() / 256)
        run(int32_t{});
    else
        run(int64_t{});
}

namespace {
template <class Acc, class D, class K, class Finish>
void separable(const Mat &src, Mat &dst, const std::vector<K> &kx, const std::vector<K> &ky,
               Point anchor, BorderType border, int depth, Finish finish) {
    const int cn = channels(src.type), W = src.cols, kw = int(kx.size()), kh = int(ky.size());
    const size_t width = size_t(W) * cn;
    if (anchor.x == -1) anchor.x = kw / 2;
    if (anchor.y == -1) anchor.y = kh / 2;
    MYCV_ASSERT(anchor.x >= 0 && anchor.x < kw && anchor.y >= 0 && anchor.y < kh);
    RowRing<Acc> ring(width, kh);
    std::vector<Acc> sum(width);
    // 反射索引预计算，按像素反射再乘 cn；直接按字节反射会让三通道错位 (2026.11.21记录)
    std::vector<size_t> offsets(size_t(W) + kw - 1);
    for (size_t x = 0; x < offsets.size(); ++x)
        offsets[x] = size_t(borderInterpolate(int64_t(x) - anchor.x, W, border)) * cn;
    dst.create(src.rows, W, makeType(depth, cn));
    for (int64_t i = 0; i < int64_t(src.rows) + kh - 1; ++i) {
        auto s = src.ptr(borderInterpolate(i - anchor.y, src.rows, border));
        Acc *row = ring[i];
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < cn; ++c) {
                Acc v = 0;
                for (int j = 0; j < kw; ++j)
                    v += Acc(kx[j]) * s[offsets[size_t(x) + j] + c];
                row[size_t(x) * cn + c] = v;
            }
        if (i < kh - 1) continue;
        const int y = int(i - kh + 1);
        std::fill(sum.begin(), sum.end(), 0);
        for (int j = 0; j < kh; ++j) {
            auto h = ring[size_t(y) + j];
            for (size_t x = 0; x < width; ++x)
                sum[x] += Acc(ky[j]) * h[x];
        }
        auto out = dst.ptr<D>(y);
        for (size_t x = 0; x < width; ++x)
            out[x] = finish(sum[x]);
    }
}
} // namespace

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
    if (ksize.width <= 0 || ksize.height <= 0 || ksize.width % 2 == 0 || ksize.height % 2 == 0)
        throw std::runtime_error("gaussianBlur: ksize 必须是正的奇数");

    const int H = src.rows, W = src.cols;
    // 单行/单列图：OpenCV 把那维的核缩成 1，旧版 reflect101 在 n=1 上会原地打转
    const int kw = (W == 1) ? 1 : ksize.width;
    const int kh = (H == 1) ? 1 : ksize.height;
    if (kw > 2LL * W - 1 || kh > 2LL * H - 1)
        throw std::runtime_error("gaussianBlur: ksize 比图大太多");

    // sigmaY<=0 取 sigmaX，和 OpenCV 的 sigma2=sigma1 一致
    const std::vector<int32_t> kx = gaussianKernelFixed(kw, sigmaX);
    const std::vector<int32_t> ky = gaussianKernelFixed(kh, sigmaY > 0 ? sigmaY : sigmaX);

    // 第一趟水平：整数累加不舍入，最大 255*256，int32 富余
    // 第二趟垂直 + 唯一一次舍入 (acc + 2^15) >> 16，CV_DESCALE 是 round half up
    separable<int32_t, uint8_t>(src, dst, kx, ky, {kw / 2, kh / 2}, border, DEPTH_8U,
                                [](int32_t v) { return (v + (1 << 15)) >> 16; });
}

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
        throw std::runtime_error("medianBlur: ksize 必须是不小于 1 的奇数");
    MYCV_ASSERT(ksize <= 46340);
    if (ksize == 1) {
        dst.create(src.rows, src.cols, src.type);
        for (int y = 0; y < src.rows; ++y)
            std::memcpy(dst.ptr(y), src.ptr(y), size_t(src.cols) * elemSize(src.type));
        return;
    }

    const int H = src.rows, W = src.cols, cn = channels(src.type);
    const int r = ksize / 2;
    const int n = ksize * ksize;
    const int m = n / 2; // 中值是第 m 个（0 基）最小元素

    // 边界 REPLICATE：越界坐标夹到边缘。
    auto cl = [](int i, int dim) { return borderInterpolate(i, dim, BORDER_REPLICATE); };

    std::vector<const uint8_t *> rows(static_cast<std::size_t>(H));
    for (int y = 0; y < H; ++y)
        rows[y] = src.ptr(y);

    dst.create(H, W, src.type);

    std::vector<int> hist(256);
    std::vector<const uint8_t *> win(static_cast<std::size_t>(ksize)); // 窗口的 k 行
    std::vector<int> xmap(static_cast<std::size_t>(W) * ksize);
    for (int x = 0; x < W; ++x)
        for (int j = 0; j < ksize; ++j)
            xmap[static_cast<std::size_t>(x) * ksize + j] = cl(x + j - r, W) * cn;

    for (int y = 0; y < H; ++y) {
        for (int j = 0; j < ksize; ++j)
            win[j] = rows[cl(y + j - r, H)];
        uint8_t *d = dst.ptr(y);

        for (int c = 0; c < cn; ++c) {
            std::fill(hist.begin(), hist.end(), 0);
            // x=0 的窗口
            for (int j = 0; j < ksize; ++j) {
                const uint8_t *s = win[j];
                const int *x0 = xmap.data();
                for (int i = 0; i < ksize; ++i)
                    ++hist[s[x0[i] + c]];
            }
            // below = 严格小于 med 的个数；中值满足 below <= m < below + hist[med]
            int below = 0, med = 0;
            while (below + hist[med] <= m) {
                below += hist[med];
                ++med;
            }
            d[c] = static_cast<uint8_t>(med);

            for (int x = 1; x < W; ++x) {
                // 向右滑一列：进来 cl(x+r)，出去 cl(x-r-1)
                const int addX = cl(x + r, W) * cn + c;
                const int subX = cl(x - r - 1, W) * cn + c;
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
                d[x * cn + c] = static_cast<uint8_t>(med);
            }
        }
    }
}

Mat sobel(const Mat &src, int dx, int dy, int ksize, int ddepth, BorderType border) {
    Mat dst;
    sobel(src, dst, dx, dy, ksize, ddepth, border);
    return dst;
}

void sobel(const Mat &input, Mat &dst, int dx, int dy, int ksize, int ddepth, BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    if (ksize != 3) throw std::runtime_error("sobel: 目前只支持 ksize=3");
    if (!((dx == 1 && dy == 0) || (dx == 0 && dy == 1)))
        throw std::runtime_error("sobel: 只支持 dx+dy==1");

    // OpenCV 的 Sobel 不做归一化，核和是 0；8U 输出会大量饱和到 0/255
    if (src.type == U8C1) {
        borderInterpolate(0, src.cols, border);
        outputDepth(ddepth, [&](auto val) {
            using D = decltype(val);
            dst.create(src.rows, src.cols, ddepth == -1 ? U8C1 : ddepth);
            std::vector<int16_t> gx(src.cols), gy(src.cols);
            for (int y = 0; y < src.rows; ++y) {
                detail::gradientRow(src, y, gx.data(), gy.data(), border);
                auto d = dst.ptr<D>(y);
                auto g = dx ? gx.data() : gy.data();
                for (int x = 0; x < src.cols; ++x) {
                    if constexpr (std::is_same_v<D, uint8_t>)
                        d[x] = std::clamp<int>(g[x], 0, 255);
                    else
                        d[x] = g[x];
                }
            }
        });
        return;
    }
    static const float kx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    static const float ky[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
    const float *src9 = (dx == 1) ? kx : ky;

    Mat k;
    k.create(3, 3, F32C1);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            k.at<float>(r, c) = src9[r * 3 + c];

    filter2D(src, dst, ddepth, k, {-1, -1}, 0, border);
}

Mat scharr(const Mat &src, int dx, int dy, int ddepth, BorderType border) {
    Mat dst;
    scharr(src, dst, dx, dy, ddepth, border);
    return dst;
}

void scharr(const Mat &input, Mat &dst, int dx, int dy, int ddepth, BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    if (!((dx == 1 && dy == 0) || (dx == 0 && dy == 1)))
        throw std::runtime_error("scharr: 只支持 dx+dy==1");

    // 核和是 0，不归一化；8U 输出一样会大量饱和
    static const float kx[9] = {-3, 0, 3, -10, 0, 10, -3, 0, 3};
    static const float ky[9] = {-3, -10, -3, 0, 0, 0, 3, 10, 3};
    const float *src9 = (dx == 1) ? kx : ky;

    Mat k;
    k.create(3, 3, F32C1);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            k.at<float>(r, c) = src9[r * 3 + c];

    filter2D(src, dst, ddepth, k, {-1, -1}, 0, border);
}

Mat laplacian(const Mat &src, int ksize, int ddepth, BorderType border) {
    Mat dst;
    laplacian(src, dst, ksize, ddepth, border);
    return dst;
}

void laplacian(const Mat &input, Mat &dst, int ksize, int ddepth, BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    if (ksize != 1 && ksize != 3) throw std::runtime_error("laplacian: 只支持 ksize=1 或 3");

    // ksize=1 是 4 邻域（只有上下左右），ksize=3 是 8 邻域（含对角，中心 -8）。
    static const float k1[9] = {0, 1, 0, 1, -4, 1, 0, 1, 0};
    static const float k3[9] = {2, 0, 2, 0, -8, 0, 2, 0, 2};
    const float *src9 = (ksize == 1) ? k1 : k3;

    Mat k;
    k.create(3, 3, F32C1);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            k.at<float>(r, c) = src9[r * 3 + c];

    filter2D(src, dst, ddepth, k, {-1, -1}, 0, border);
}

void spatialGradient(const Mat &input, Mat &dx, Mat &dy) {
    const Mat src = input;
    MYCV_ASSERT(!src.empty());
    if (depthOf(src.type) != DEPTH_8U || channels(src.type) != 1)
        throw std::runtime_error("spatialGradient: 只支持 U8C1");

    MYCV_ASSERT(&dx != &dy);
    const int H = src.rows, W = src.cols;
    dx.create(H, W, S16C1);
    dy.create(H, W, S16C1);
    if (dx.owner == dy.owner) {
        // 同一父图内的两个输出 ROI 可以并排放置。交叠时为 dy 单独分配。
        const size_t distance = static_cast<size_t>(std::abs(dx.data - dy.data));
        const size_t row = distance / dx.step, offset = distance % dx.step;
        const size_t bytes = size_t(W) * sizeof(int16_t);
        if ((row < size_t(H) && offset < bytes) ||
            (row + 1 < size_t(H) && dx.step - offset < bytes)) {
            dy.release();
            dy.create(H, W, S16C1);
        }
    }
    // 3x3 Sobel 核直接展开，省掉 convolve2D 的核循环。
    // 输出 16 位装得下 ±1020，不饱和
    for (int y = 0; y < H; ++y)
        detail::gradientRow(src, y, dx.ptr<int16_t>(y), dy.ptr<int16_t>(y), BORDER_REFLECT_101);
}
} // namespace mycv
