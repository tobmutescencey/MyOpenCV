#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/calib3d/stereo.hpp>
#include <mycv/core/check.hpp>
#include <vector>

namespace mycv {
namespace {
struct Match {
    int cost = std::numeric_limits<int>::max();
    int disparity = -1;

    void consider(int sad, int d) {
        if (sad < cost) {
            cost = sad;
            disparity = d;
        } else if (sad == cost) {
            disparity = -1; // 最低代价不唯一
        }
    }
};
} // namespace

StereoResult stereoBlockMatch(const Mat &left, const Mat &right, double fx, double baseline,
                              int maxDisparity, int blockSize) {
    const int w = left.cols, h = left.rows;
    MYCV_ASSERT(!left.empty() && left.type == U8C1 && right.type == U8C1 && right.rows == h &&
                right.cols == w);
    MYCV_ASSERT(blockSize >= 3 && blockSize % 2 && blockSize <= std::min(w, h));
    MYCV_ASSERT(255LL * blockSize <= std::numeric_limits<int>::max() / blockSize);
    MYCV_ASSERT(maxDisparity > 0 && maxDisparity <= w - blockSize);
    const double factor = fx * baseline;
    MYCV_ASSERT(fx > 0 && baseline > 0 && factor <= std::numeric_limits<float>::max() &&
                factor / maxDisparity >= std::numeric_limits<float>::denorm_min());
    StereoResult out{Mat::zeros(h, w, F32C1), Mat::zeros(h, w, F32C1), Mat::zeros(h, w, U8C1)};
    const int radius = blockSize / 2;
    // 每个视差仅保存当前窗口的逐列绝对差之和，左右匹配共用同一次代价计算。
    MYCV_ASSERT(size_t(w) <= std::vector<int>().max_size() / (maxDisparity + 1));
    std::vector<int> columns(size_t(w) * (maxDisparity + 1));
    std::vector<Match> forward(w), reverse(w);
    for (int y = 0; y < h; ++y) {
        std::fill(forward.begin(), forward.end(), Match{});
        std::fill(reverse.begin(), reverse.end(), Match{});
        auto l = left.ptr(y), r = right.ptr(y);
        for (int d = 0; d <= maxDisparity; ++d) {
            auto col = columns.data() + size_t(d) * w;
            if (y >= blockSize) {
                auto oldL = left.ptr(y - blockSize), oldR = right.ptr(y - blockSize);
                for (int x = d; x < w; ++x)
                    col[x] -= std::abs(oldL[x] - oldR[x - d]);
            }
            for (int x = d; x < w; ++x)
                col[x] += std::abs(l[x] - r[x - d]);
            if (y < blockSize - 1) continue;
            int sad = 0;
            for (int x = d; x < d + blockSize; ++x)
                sad += col[x];
            for (int x = d + radius; x < w - radius; ++x) {
                if (x > d + radius) sad += col[x + radius] - col[x - radius - 1];
                forward[x].consider(sad, d);
                reverse[x - d].consider(sad, d);
            }
        }
        if (y < blockSize - 1) continue;
        auto disp = out.disparity.ptr<float>(y - radius);
        auto depth = out.depth.ptr<float>(y - radius);
        auto status = out.status.ptr(y - radius);
        for (int x = radius; x < w - radius; ++x) {
            const int d = forward[x].disparity;
            if (d < 0) continue;
            int back = reverse[x - d].disparity;
            if (back > d) {
                // 同一右图位置更支持近处物体，左图背景可能被遮挡。
                status[x] = uint8_t(StereoStatus::PossibleOcclusion);
            } else if (d > 0 && back == d) {
                status[x] = uint8_t(StereoStatus::Valid);
                disp[x] = float(d);
                depth[x] = float(factor / d);
            }
        }
    }
    return out;
}
} // namespace mycv
