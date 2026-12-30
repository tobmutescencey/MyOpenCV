#include "detail.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

// 标记图外围一圈固定为背景，内部按八邻域连通。
constexpr uint8_t background = 0, weak = 1, edge = 2, parentBase = 3;

// 每条待回溯的边只需要记住从父像素走来的方向。退出时恢复为确定的边。
void linkEdges(uint8_t *map, std::ptrdiff_t stride, size_t total) {
    const std::ptrdiff_t step[] = {
        -stride - 1, -stride, -stride + 1, -1, 1, stride - 1, stride, stride + 1};
    // 跳过首尾哨兵。扫描到行间的两列背景也安全，它们永远不会成为种子。
    auto end = map + total - stride - 1;
    for (auto seed = map + stride + 1; seed < end; ++seed) {
        // 弱点和强边各占一位。上一个分量的回溯标记已全部清除。
        uint8_t neighbors = 0;
        for (auto offset : step)
            neighbors |= seed[offset];
        if (*seed != weak || !(neighbors & edge)) continue;

        // 从紧邻强边的弱点出发，走遍整个弱连通分量。已标记的点不会再次进入。
        *seed = edge;
        auto p = seed;
        for (;;) {
            int dir = 0;
            while (dir < 8 && p[step[dir]] != weak) ++dir;
            if (dir < 8) {
                p += step[dir];
                *p = uint8_t(parentBase + dir);
            } else {
                if (p == seed) break;
                dir = *p - parentBase;
                *p = edge;
                p -= step[dir];
            }
        }
    }
}
} // namespace

Mat canny(const Mat &src, double low, double high, bool L2gradient) {
    Mat dst;
    canny(src, dst, low, high, L2gradient);
    return dst;
}

void canny(const Mat &input, Mat &dst, double low, double high, bool L2gradient) {
    // 写 dst 前已读完所有输入，交叠视图也无需快照。
    const Mat &src = input;
    MYCV_ASSERT(!src.empty());
    if (depthOf(src.type) != DEPTH_8U || channels(src.type) != 1)
        throw std::runtime_error("canny: 只支持 U8C1");

    const int H = src.rows, W = src.cols;
    MYCV_ASSERT(std::isfinite(low) && std::isfinite(high));
    if (low > high) std::swap(low, high);
    // 带一圈边界的整图偏移和相邻行间距必须能用 ptrdiff_t 表示。
    const size_t maxOffset = std::numeric_limits<std::ptrdiff_t>::max();
    MYCV_ASSERT(size_t(W) + 2 <= maxOffset / (size_t(H) + 2));
    std::vector<int16_t> gx(size_t(W) * 2), gy(size_t(W) * 2);

    // 沿用 OpenCV 阈值规则。L2 先将正阈值限制到 32767 再平方，最后向下取整。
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

    // 幅值和标记图外围都补零，邻域访问无需逐点判断边界。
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

    std::vector<uint8_t> map(total, background);
    uint8_t kinds = 0;

    for (int row = 0; row < H; ++row) {
        const int y = row + 1;
        prepare(y);
        const auto sx = gx.data() + size_t(row % 2) * W;
        const auto sy = gy.data() + size_t(row % 2) * W;
        const auto ma = magnitude(y);
        const auto mp = magnitude(row);
        const auto mn = magnitude(size_t(y) + 1);
        uint8_t *pm = map.data() + static_cast<std::size_t>(y) * stride;

        for (std::ptrdiff_t x = 1; x <= W; ++x) {
            const int32_t m = ma[x];
            if (m <= lo) continue; // 严格大于，等于 low 的丢掉

            const int xs = sx[x - 1], ys = sy[x - 1];
            const int gxa = std::abs(xs);
            const int gya = std::abs(ys) << 15;
            const int tg22x = gxa * TG22;

            bool keep = false;
            if (gya < tg22x) {
                // 梯度偏水平，沿 x 找极大。左边 >、右边 >=：相等时留左边那个，
                // 与 OpenCV 的平台峰处理一致。
                keep = m > ma[x - 1] && m >= ma[x + 1];
            } else if (gya > tg22x + (gxa << 16)) {
                keep = m > mp[x] && m >= mn[x];
            } else {
                // 对角：gx、gy 同号走 ↘，异号走 ↗；这两项都是严格的 >
                const int s = (xs ^ ys) < 0 ? -1 : 1;
                keep = m > mp[x - s] && m > mn[x + s];
            }
            if (!keep) continue;

            pm[x] = m > hi ? edge : weak;
            kinds |= pm[x];
        }
    }

    if (kinds == (weak | edge)) linkEdges(map.data(), stride, total);

    dst.create(H, W, U8C1);
    for (int y = 0; y < H; ++y) {
        const uint8_t *pm = map.data() + static_cast<std::size_t>(y + 1) * stride + 1;
        uint8_t *d = dst.ptr(y);
        for (int x = 0; x < W; ++x)
            d[x] = pm[x] == edge ? 255 : 0;
    }
}

} // namespace mycv
