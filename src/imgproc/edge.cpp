#include "detail.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include <mycv/core/check.hpp>
#include <mycv/core/types.hpp>
#include <mycv/imgproc/edge.hpp>

namespace mycv {
namespace {

// tan(22.5°) * 2^15，OpenCV canny.cpp 里的定点常数，用整数比较代替 atan2
constexpr int TG22 = 13573;

// Canny 内部的 Sobel 必须出 16 位：8 位会饱和
// 后面 0..1020 的阈值就没意义。边界是 BORDER_REPLICATE，
// 和 convolve2D 默认的 REFLECT_101 不一样
} // namespace

Mat canny(const Mat &src, double low, double high, bool L2gradient) {
    Mat dst;
    canny(src, dst, low, high, L2gradient);
    return dst;
}

void canny(const Mat &input, Mat &dst, double low, double high, bool L2gradient) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    if (depthOf(src.type) != DEPTH_8U || channels(src.type) != 1)
        throw std::runtime_error("canny: 只支持 U8C1");

    const int H = src.rows, W = src.cols;
    MYCV_ASSERT(std::isfinite(low) && std::isfinite(high));
    if (low > high) std::swap(low, high);
    std::vector<int16_t> gx(size_t(W) * 2), gy(size_t(W) * 2);

    // （抄袭）OpenCV 先 cvFloor 成 int：L2 时阈值平方（上限 32767），L1 时直接用
    int lo = 0, hi = 0;
    if (L2gradient) {
        const double l = std::min(32767.0, low);
        const double h = std::min(32767.0, high);
        lo = saturate_cast<int>(std::floor(l > 0 ? l * l : l));
        hi = saturate_cast<int>(std::floor(h > 0 ? h * h : h));
    } else {
        lo = saturate_cast<int>(std::floor(low));
        hi = saturate_cast<int>(std::floor(high));
    }

    // 幅值和 map 都多留一圈边，外面填 0 / 1，所有邻域访问就不用判越界
    const std::ptrdiff_t stride = std::ptrdiff_t(W) + 2;
    const std::size_t total = (size_t(H) + 2) * stride;
    // NMS 需要前、中、后三行幅值，只需保留当前和下一行的梯度。
    std::vector<int32_t> mag(3 * stride, 0);
    auto magnitude = [&](size_t i) { return mag.data() + (i % 3) * stride; };
    auto prepare = [&](int y) {
        auto m = magnitude(size_t(y) + 1) + 1;
        if (y == H) {
            std::fill_n(m, W, 0);
            return;
        }
        auto sx = gx.data() + size_t(y % 2) * W;
        auto sy = gy.data() + size_t(y % 2) * W;
        detail::gradientRow(src, y, sx, sy, BORDER_REPLICATE);
        if (L2gradient) {
            for (int x = 0; x < W; ++x)
                m[x] = int(sx[x]) * sx[x] + int(sy[x]) * sy[x];
        } else {
            for (int x = 0; x < W; ++x)
                m[x] = std::abs(int(sx[x])) + std::abs(int(sy[x]));
        }
    };
    prepare(0);

    // 0 = 弱候选（过了 NMS 没过 high），1 = 不是边，2 = 强边
    std::vector<uint8_t> map(total, 1);
    std::vector<std::ptrdiff_t> stack;
    stack.reserve(1024);

    for (int y = 1; y <= H; ++y) {
        prepare(y);
        const auto sx = gx.data() + size_t((y - 1) % 2) * W;
        const auto sy = gy.data() + size_t((y - 1) % 2) * W;
        const auto ma = magnitude(y);
        const auto mp = magnitude(y - 1);
        const auto mn = magnitude(size_t(y) + 1);
        uint8_t *pm = map.data() + static_cast<std::size_t>(y) * stride;

        for (int x = 1; x <= W; ++x) {
            const int32_t m = ma[x];
            if (m <= lo) continue; // 严格大于，等于 low 的丢掉

            const int xs = sx[x - 1], ys = sy[x - 1];
            const int gxa = std::abs(xs);
            const int gya = std::abs(ys) << 15;
            const int tg22x = gxa * TG22;

            bool keep = false;
            if (gya < tg22x) {
                // 梯度偏水平，沿 x 找极大。左边 >、右边 >=：相等时留左边那个，
                // OpenCV 的破平方式，写成两个 > 会多出一半的边
                keep = m > ma[x - 1] && m >= ma[x + 1];
            } else if (gya > tg22x + (gxa << 16)) {
                keep = m > mp[x] && m >= mn[x];
            } else {
                // 对角：gx、gy 同号走 ↘，异号走 ↗；这两项都是严格的 >
                const int s = (xs ^ ys) < 0 ? -1 : 1;
                keep = m > mp[x - s] && m > mn[x + s];
            }
            if (!keep) continue;

            if (m > hi) {
                pm[x] = 2;
                stack.push_back(y * stride + x);
            } else {
                pm[x] = 0;
            }
        }
    }

    // 滞后阈值：从每个强边出发 8 邻域泛洪，把连着的弱候选升成边
    while (!stack.empty()) {
        const auto idx = stack.back();
        stack.pop_back();
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const auto n = idx + dy * stride + dx;
                if (map[static_cast<std::size_t>(n)] == 0) {
                    map[static_cast<std::size_t>(n)] = 2;
                    stack.push_back(n);
                }
            }
        }
    }

    dst.create(H, W, U8C1);
    for (int y = 0; y < H; ++y) {
        const uint8_t *pm = map.data() + static_cast<std::size_t>(y + 1) * stride + 1;
        uint8_t *d = dst.ptr(y);
        for (int x = 0; x < W; ++x)
            d[x] = pm[x] == 2 ? 255 : 0;
    }
}

} // namespace mycv
