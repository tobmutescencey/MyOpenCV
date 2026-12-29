#include "brief.hpp"
#include <array>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/features2d/features2d.hpp>
#include <mycv/imgproc/filter.hpp>
#include <random>

namespace mycv {
namespace {
struct Pair {
    Point a, b;
};

// 固定随机序列，采样半径 13，另留 2 像素给 5×5 均值滤波。
std::array<Pair, 256> makePattern() {
    std::mt19937 random(0x42524945);
    auto offset = [&] { return int(random() % 27) - 13; };
    std::array<Pair, 256> pattern;
    for (auto &pair : pattern) {
        pair.a = {offset(), offset()};
        do {
            pair.b = {offset(), offset()};
        } while (pair.a.x == pair.b.x && pair.a.y == pair.b.y);
    }
    return pattern;
}
} // namespace

void detail::describeBrief(const Mat &smooth, int x, int y, double radians, uint8_t *row) {
    static const auto pattern = makePattern();
    const double c = std::cos(radians), s = std::sin(radians);
    auto sample = [&](Point d) {
        if (radians == 0) return smooth.ptr(y + d.y)[x + d.x];
        int u = int(std::lround(c * d.x - s * d.y));
        int v = int(std::lround(s * d.x + c * d.y));
        return smooth.ptr(y + v)[x + u];
    };
    for (int j = 0; j < 32; ++j) {
        int byte = 0;
        for (int bit = 0; bit < 8; ++bit) {
            auto pair = pattern[8 * j + bit];
            if (sample(pair.a) < sample(pair.b)) byte |= 1 << bit;
        }
        row[j] = uint8_t(byte);
    }
}

BinaryFeatures brief(const Mat &gray, const std::vector<Point2f> &points) {
    MYCV_ASSERT(!gray.empty() && gray.type == U8C1);
    BinaryFeatures result;
    for (auto p : points) {
        double x = std::round(double(p.x)), y = std::round(double(p.y));
        if (x >= 15 && y >= 15 && x < gray.cols - 15 && y < gray.rows - 15)
            result.points.push_back(p);
    }
    if (result.points.empty()) return result;
    MYCV_ASSERT(result.points.size() <= size_t(INT32_MAX));
    Mat smooth = blur(gray, {5, 5});
    result.descriptors.create(int(result.points.size()), 32, U8C1);
    for (int i = 0; i < result.descriptors.rows; ++i) {
        auto p = result.points[i];
        int x = int(std::round(p.x)), y = int(std::round(p.y));
        detail::describeBrief(smooth, x, y, 0, result.descriptors.ptr(i));
    }
    return result;
}
} // namespace mycv
