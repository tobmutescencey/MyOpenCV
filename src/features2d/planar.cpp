#include "pairs.hpp"
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/features2d/planar.hpp>
#include <mycv/imgproc/contours.hpp>
#include <mycv/imgproc/geom.hpp>
#include <utility>

namespace mycv {
namespace {
// 同号分母排除穿越无穷远的投影，正向凸四边形排除镜像和塌缩。
bool projectCorners(Size size, PlanarMatch &m) {
    const auto &h = m.homography;
    auto a = h.ptr<double>(0), b = h.ptr<double>(1), c = h.ptr<double>(2);
    auto &q = m.corners;
    for (int i = 0; i < 4; ++i) {
        double x = i == 1 || i == 2 ? size.width - 1 : 0;
        double y = i >= 2 ? size.height - 1 : 0;
        double w = c[0] * x + c[1] * y + c[2];
        if (w == 0 || (w < 0) != (c[2] < 0)) return false;
        double u = (a[0] * x + a[1] * y + a[2]) / w;
        double v = (b[0] * x + b[1] * y + b[2]) / w;
        constexpr double limit = std::numeric_limits<float>::max();
        if (!(std::abs(u) <= limit && std::abs(v) <= limit)) return false;
        q[i] = {float(u), float(v)};
    }
    for (int i = 0; i < 4; ++i) {
        auto p = q[i], r = q[(i + 1) % 4], s = q[(i + 2) % 4];
        double cross = (double(r.x) - p.x) * (double(s.y) - p.y) -
                       (double(r.y) - p.y) * (double(s.x) - p.x);
        if (!(cross > 0)) return false;
    }
    return true;
}
} // namespace

PlanarTemplate::PlanarTemplate(const Mat &pattern, int maxFeatures)
    : size{pattern.cols, pattern.rows}, limit(maxFeatures) {
    MYCV_ASSERT(limit >= 8);
    features = orb(pattern, limit, 1.2, 8, 15);
}

bool PlanarTemplate::match(const Mat &image, PlanarMatch &result, double threshold) const {
    MYCV_ASSERT(!image.empty() && image.type == U8C1 && threshold > 0 && std::isfinite(threshold));
    if (features.points.size() < 8) return false;
    auto scene = orb(image, limit, 1.2, 8, 15);
    if (scene.points.size() < 8) return false;
    std::vector<Point2f> src, dst;
    detail::mutualPairs(features, scene, src, dst);
    if (src.size() < 8) return false;

    PlanarMatch candidate;
    candidate.matches = int(src.size());
    Mat mask;
    candidate.homography = findHomography(src, dst, RANSAC, threshold, mask);
    if (candidate.homography.empty()) return false;
    std::vector<Point> support;
    for (int i = 0; i < candidate.matches; ++i)
        if (mask.ptr(i)[0])
            support.push_back({int(std::round(src[i].x)), int(std::round(src[i].y))});
    candidate.inliers = int(support.size());
    if (candidate.inliers < 8 || candidate.inliers < .4 * candidate.matches) return false;
    // 局部相似的小块也可能有很多内点，外推到整个模板前先检查空间覆盖。
    candidate.coverage = contourArea(convexHull(std::move(support))) /
                         (double(size.width - 1) * (size.height - 1));
    if (candidate.coverage < .08 || !projectCorners(size, candidate)) return false;
    result = std::move(candidate);
    return true;
}
} // namespace mycv
