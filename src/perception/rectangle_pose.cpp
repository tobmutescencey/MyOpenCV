#include "../calib3d/camera_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/perception/rectangle_pose.hpp>

namespace mycv {
namespace {
std::optional<RectanglePose> fitBoard(const CameraModel &camera, const std::vector<Point3f> &model,
                                      const std::vector<Point2f> &corners, double maxError) {
    Vec3d r, t;
    if (!solvePnP(model, corners, camera, r, t)) return {};
    auto pose = RigidTransform::fromRodrigues(r, t);
    ReprojectionStats stats;
    double sum = 0;
    for (size_t i = 0; i < corners.size(); ++i) {
        auto p = pose.transformPoint({model[i].x, model[i].y, 0});
        if (!(p[2] > 0)) return {};
        auto pixel = calib::pixel(camera, p[0] / p[2], p[1] / p[2]);
        double error = std::hypot(pixel.x - corners[i].x, pixel.y - corners[i].y);
        if (!(error <= maxError)) return {};
        stats.maxError = std::max(stats.maxError, error);
        sum += error * error;
        ++stats.count;
    }
    stats.rms = std::sqrt(sum / stats.count);
    return RectanglePose{pose, stats};
}
} // namespace

std::optional<RectanglePose> locateRectangle(const CameraModel &camera,
                                             const std::array<Point2f, 4> &corners,
                                             double width, double height, double maxError) {
    calib::validate(camera);
    MYCV_ASSERT(maxError > 0 && std::isfinite(maxError));
    auto half = [](double length) {
        MYCV_ASSERT(length > 0 && length / 2 <= std::numeric_limits<float>::max());
        float value = float(length / 2);
        MYCV_ASSERT(value > 0);
        return value;
    };
    float x = half(width), y = half(height);
    // 图像 y 向下，正面投影应为严格凸的顺时针四边形。
    for (int i = 0; i < 4; ++i) {
        auto a = corners[i], b = corners[(i + 1) % 4], c = corners[(i + 2) % 4];
        double cross = (double(b.x) - a.x) * (double(c.y) - a.y) -
                       (double(b.y) - a.y) * (double(c.x) - a.x);
        if (!(cross > 0) || !std::isfinite(cross)) return {};
    }
    std::vector<Point3f> model{{-x, -y, 0}, {x, -y, 0}, {x, y, 0}, {-x, y, 0}};
    return fitBoard(camera, model, {corners.begin(), corners.end()}, maxError);
}

std::optional<RectanglePose> locateChessboard(const CameraModel &camera, Size pattern,
                                              double squareSize, const std::vector<Point2f> &corners,
                                              double maxRms) {
    calib::validate(camera);
    MYCV_ASSERT(pattern.width >= 3 && pattern.height >= 3);
    MYCV_ASSERT(squareSize > 0 && std::isfinite(squareSize));
    MYCV_ASSERT(std::isfinite(maxRms) && maxRms > 0);
    if (corners.size() != size_t(pattern.width) * pattern.height) return {};
    MYCV_ASSERT(squareSize * std::max(pattern.width, pattern.height) <=
                std::numeric_limits<float>::max());
    std::vector<Point3f> model;
    model.reserve(corners.size());
    for (int y = 0; y < pattern.height; ++y)
        for (int x = 0; x < pattern.width; ++x) {
            auto p = corners[model.size()];
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) return {};
            model.push_back({float((x - (pattern.width - 1) * .5) * squareSize),
                             float((y - (pattern.height - 1) * .5) * squareSize), 0});
        }
    auto pose = fitBoard(camera, model, corners, std::numeric_limits<double>::max());
    if (pose && pose->reprojection.rms > maxRms) return {};
    return pose;
}
} // namespace mycv
