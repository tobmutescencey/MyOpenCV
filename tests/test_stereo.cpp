#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/calib3d/stereo.hpp>

using namespace mycv;

static void checkLayers(int noise) {
    // 两个平行平面，背景 Z=8、前景 Z=2。用右相机投影覆盖被挡住的背景。
    constexpr int w = 160, h = 64;
    Mat left = Mat::zeros(h, w + 7, U8C1).colRange(3, w + 3);
    Mat right = Mat::zeros(h, w + 9, U8C1).colRange(1, w + 1);
    std::mt19937 rng(927);
    double vertical = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w + 4; ++x) {
            auto value = uint8_t(rng());
            if (x < w) left.ptr(y)[x] = value;
            if (x >= 4) right.ptr(y)[x - 4] = value;
        }
        for (int x = 72; x < 116; ++x) {
            auto value = uint8_t(rng());
            left.ptr(y)[x] = right.ptr(y)[x - 16] = value;
        }
    }
    if (noise) {
        std::uniform_int_distribution<int> delta(-noise, noise);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                auto &pixel = right.ptr(y)[x];
                pixel = uint8_t(std::clamp(pixel + delta(rng), 0, 255));
            }
    }
    auto result = stereoBlockMatch(left, right, 160, .2, 16);
    CHECK(result.status.type == U8C1 && result.depth.type == F32C1 && result.disparity.type == F32C1);
    int tested = 0, errors = 0, marked = 0, hidden = 0, rejected = 0;
    double maxDepth = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            auto status = StereoStatus(result.status.ptr(y)[x]);
            float d = result.disparity.at<float>(y, x), z = result.depth.at<float>(y, x);
            if (status != StereoStatus::Valid) CHECK(d == 0 && z == 0);
            if (y < 2 || y >= h - 2 || x < 2 || x >= w - 2) {
                CHECK(status == StereoStatus::Invalid);
                continue;
            }
            if (x >= 60 && x < 72) {
                ++hidden;
                marked += status == StereoStatus::PossibleOcclusion;
                rejected += status != StereoStatus::Valid;
            }
            // 只在匹配窗口完全位于同一可见平面时统计精度。
            if (!((x >= 6 && x < 58) || (x >= 74 && x < 114) || x >= 118)) continue;
            ++tested;
            bool near = x >= 74 && x < 114;
            errors += d != (near ? 16 : 4);
            maxDepth = std::max(maxDepth, std::abs(z - (near ? 2. : 8.)));
            // 单独沿右图竖直方向搜索，避免把同行搜索约束当成实测残差。
            int best = 10000, dy = 0;
            for (int j = -1; j <= 1; ++j) {
                int cost = 0;
                for (int k = -2; k <= 2; ++k)
                    cost += std::abs(left.ptr(y)[x + k] - right.ptr(y + j)[x + k - int(d)]);
                if (cost < best) {
                    best = cost;
                    dy = j;
                }
            }
            vertical += std::abs(dy);
        }
    }
    std::printf("bad=%d/%d maxDepthError=%g meanVertical=%g rejected=%d/%d marked=%d\n",
                errors, tested, maxDepth, vertical / tested, rejected, hidden, marked);
    CHECK(errors == 0 && maxDepth == 0 && vertical == 0);
    CHECK(rejected > .8 * hidden && marked > .3 * hidden);
}

int main() {
    checkLayers(0);
    checkLayers(4);
    auto flat = Mat::zeros(9, 20, U8C1);
    auto out = stereoBlockMatch(flat, flat, 100, .1, 8, 3);
    for (int y = 0; y < flat.rows; ++y)
        for (int x = 0; x < flat.cols; ++x)
            CHECK(out.status.ptr(y)[x] == uint8_t(StereoStatus::Invalid));
    CHECK_THROWS(stereoBlockMatch(flat, flat, 100, 0, 8));
    CHECK_THROWS(stereoBlockMatch(flat, flat, 100, .1, 16));
    CHECK_THROWS(stereoBlockMatch(flat, flat, 100, .1, 8, 4));
    CHECK_THROWS(stereoBlockMatch(flat, flat.rowRange(0, 8), 100, .1, 8));
    return testResult("test_stereo");
}
