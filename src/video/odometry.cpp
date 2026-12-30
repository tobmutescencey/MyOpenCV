#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/video/odometry.hpp>
#include <utility>

namespace mycv {
bool MonocularOdometry::initialize(const CameraModel &model, const std::vector<Point2f> &first,
                                   const std::vector<Point2f> &second, double minParallax) {
    MYCV_ASSERT(first.size() == second.size());
    MYCV_ASSERT(minParallax > 0 && minParallax < std::acos(0.));
    if (first.size() < 8) return false;
    for (const auto *view : {&first, &second})
        for (auto p : *view)
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
    auto a = undistortPoints(first, model), b = undistortPoints(second, model);
    Matx33d e;
    MonocularOdometry next;
    if (!estimateEssential(a, b, e) || !recoverPose(e, a, b, next.current, minParallax))
        return false;
    next.camera = model;
    next.trackCount = first.size();
    for (size_t i = 0; i < a.size(); ++i) {
        TriangulatedPoint p;
        if (!triangulatePoint(a[i], b[i], next.current, p, minParallax) || p.position[2] <= 0 ||
            p.secondDepth <= 0)
            continue;
        next.landmarks.push_back(
            {float(p.position[0]), float(p.position[1]), float(p.position[2])});
        next.indices.push_back(i);
    }
    if (next.landmarks.size() < 6) return false;
    *this = std::move(next);
    return true;
}

bool MonocularOdometry::track(const std::vector<Point2f> &pixels, double threshold) {
    if (!initialized()) return false;
    MYCV_ASSERT(pixels.size() == trackCount && threshold > 0 && std::isfinite(threshold));
    std::vector<Point3f> objects;
    std::vector<Point2f> observations;
    for (size_t i = 0; i < landmarks.size(); ++i) {
        auto p = pixels[indices[i]];
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) continue;
        objects.push_back(landmarks[i]);
        observations.push_back(p);
    }
    // 始终对首帧地图定位，避免把每段单目平移都当成一个单位长度。
    if (objects.size() < 6) return false;
    Vec3d rotation, translation;
    std::vector<int> inliers;
    if (!solvePnPRansac(objects, observations, camera, rotation, translation, inliers, 500,
                        threshold) ||
        inliers.size() < 6 || inliers.size() <= objects.size() / 2)
        return false;
    current = {rodrigues(rotation), translation};
    return true;
}

Vec3d MonocularOdometry::cameraCenter() const {
    MYCV_ASSERT(initialized());
    Vec3d center;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            center[i] -= current.rotation(j, i) * current.translation[j];
    return center;
}
} // namespace mycv
