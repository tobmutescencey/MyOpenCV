#include "brief.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/core/matrix_ops.hpp>
#include <mycv/features2d/features2d.hpp>
#include <mycv/imgproc/corners.hpp>
#include <mycv/imgproc/geom.hpp>

namespace mycv {
namespace {
// 旋转采样最远偏移 round(13 * sqrt(2)) = 18，均值滤波另需 2 像素。
constexpr int MARGIN = 20;

// 半径 15 的圆形区域，质心方向为 atan2(m01, m10)。
double orientation(const Mat &image, int x, int y) {
    int mx = 0, my = 0;
    for (int v = -15; v <= 15; ++v) {
        int half = int(std::sqrt(225 - v * v));
        auto row = image.ptr(y + v) + x;
        for (int u = -half; u <= half; ++u) {
            mx += u * row[u];
            my += v * row[u];
        }
    }
    return mx || my ? std::atan2(double(my), double(mx)) : 0;
}

struct Candidate {
    int x, y;
    float score;
};

std::vector<Candidate> detect(const Mat &image, int limit, int threshold) {
    std::vector<Candidate> candidates;
    auto points = fast(image, threshold);
    if (points.empty()) return candidates;
    auto response = cornerHarris(image, 7, 3, 0.04);
    for (auto p : points) {
        int x = int(p.x), y = int(p.y);
        if (x < MARGIN || y < MARGIN || x >= image.cols - MARGIN || y >= image.rows - MARGIN)
            continue;
        candidates.push_back({x, y, response.ptr<float>(y)[x]});
    }
    auto better = [](Candidate a, Candidate b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    };
    size_t count = std::min(candidates.size(), size_t(limit));
    std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(), better);
    candidates.resize(count);
    return candidates;
}
} // namespace

OrbFeatures orb(const Mat &gray, int maxFeatures, double factor, int levels, int threshold) {
    MYCV_ASSERT(!gray.empty() && gray.type == U8C1);
    MYCV_ASSERT(maxFeatures >= 0 && std::isfinite(factor) && factor > 1);
    MYCV_ASSERT(levels > 0 && levels <= 64 && threshold >= 0 && threshold <= 255);
    OrbFeatures result;
    if (!maxFeatures) return result;

    // 去掉尺寸重复或容不下完整采样区域的层，按实际缩放比例分配特征数量。
    std::vector<Size> sizes;
    double weight = 0, scale = 1;
    for (int i = 0; i < levels; ++i, scale /= factor) {
        Size size{int(std::round(gray.cols * scale)), int(std::round(gray.rows * scale))};
        if (std::min(size.width, size.height) <= 2 * MARGIN) break;
        if (!sizes.empty() && sizes.back().width == size.width &&
            sizes.back().height == size.height)
            continue;
        sizes.push_back(size);
        weight += double(size.width) / gray.cols;
    }
    Mat image = gray;
    std::vector<Mat> blocks;
    int remaining = maxFeatures;
    for (size_t level = 0; level < sizes.size() && remaining; ++level) {
        auto size = sizes[level];
        if (level) image = resize(image, size);
        double w = double(size.width) / gray.cols;
        int limit = level + 1 == sizes.size()
                        ? remaining
                        : int(std::round(remaining * std::min(1.0, w / weight)));
        weight -= w;
        limit = std::max(1, limit);
        auto points = detect(image, limit, threshold);
        if (points.empty()) continue;
        remaining -= int(points.size());
        Mat smooth = blur(image, {5, 5});
        blocks.emplace_back(int(points.size()), 32, U8C1);
        for (int i = 0; i < int(points.size()); ++i) {
            auto p = points[i];
            double angle = orientation(image, p.x, p.y);
            detail::describeBrief(smooth, p.x, p.y, angle, blocks.back().ptr(i));
            // resize 使用半像素中心，按实际层宽高映射回原图。
            result.points.push_back({float((p.x + .5) * gray.cols / size.width - .5),
                                     float((p.y + .5) * gray.rows / size.height - .5)});
            float degrees = float(angle * (180.0 / std::acos(-1.0)));
            if (degrees < 0) degrees += 360;
            result.angles.push_back(degrees >= 360 ? 0 : degrees);
            result.octaves.push_back(int(level));
        }
    }
    if (!blocks.empty()) vconcat(blocks, result.descriptors);
    return result;
}
} // namespace mycv
