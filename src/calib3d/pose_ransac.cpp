#include "../geometry/ransac.hpp"
#include "camera_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <numeric>
#include <random>

namespace mycv {
using namespace calib;
namespace {
struct PoseConsensus {
    Vec3d rotation, translation;
    std::vector<int> indices;
    double cost = 0;
};

// 拟合子集后按所有观测点的像素误差评分。相机后方的点不能成为内点。
bool tryPose(const std::vector<Point3f> &objects, const Pixels &pixels, const CameraModel &camera,
             const std::vector<int> &subset, int minimum, double threshold, PoseConsensus &best) {
    std::vector<Point3f> sample;
    Pixels image;
    for (int i : subset) {
        sample.push_back(objects[i]);
        image.push_back(pixels[i]);
    }
    PoseConsensus trial;
    if (!solvePnP(sample, image, camera, trial.rotation, trial.translation)) return false;
    auto r = rodrigues(trial.rotation);
    for (int i = 0; i < int(objects.size()); ++i) {
        auto p = objects[i];
        auto q = rotate(r, {p.x, p.y, p.z});
        for (int j = 0; j < 3; ++j)
            q[j] += trial.translation[j];
        if (q[2] <= 0) continue;
        auto uv = pixel(camera, q[0] / q[2], q[1] / q[2]);
        double error = std::hypot(uv.x - pixels[i].x, uv.y - pixels[i].y);
        if (error <= threshold) {
            trial.indices.push_back(i);
            trial.cost += error * error;
        }
    }
    if (!detail::betterConsensus(trial.indices.size(), trial.cost, best.indices.size(), best.cost,
                                 minimum))
        return false;
    best = std::move(trial);
    return true;
}
} // namespace

bool solvePnPRansac(const std::vector<Point3f> &objects, const Pixels &pixels,
                    const CameraModel &camera, Vec3d &rvec, Vec3d &tvec, std::vector<int> &inliers,
                    int maxIterations, double threshold, double confidence) {
    validate(camera);
    MYCV_ASSERT(&rvec != &tvec && objects.size() == pixels.size() &&
                objects.size() <= INT32_MAX / 2);
    MYCV_ASSERT(maxIterations > 0 && threshold > 0 && std::isfinite(threshold));
    MYCV_ASSERT(confidence > 0 && confidence < 1);
    const int n = int(objects.size());
    if (n < 4) return false;
    Vec3d center;
    for (int i = 0; i < n; ++i) {
        auto p = objects[i];
        for (float value : {p.x, p.y, p.z, pixels[i].x, pixels[i].y})
            if (!std::isfinite(value)) return false;
        center[0] += p.x;
        center[1] += p.y;
        center[2] += p.z;
    }
    World world;
    for (auto p : objects)
        world.emplace_back(p.x - center[0] / n, p.y - center[1] / n, p.z - center[2] / n);
    Mat axes;
    int minimum;
    try {
        minimum = sampleSize(world, axes);
    } catch (const std::runtime_error &) {
        return false;
    }
    if (!minimum || n < minimum) return false;
    if (n == minimum) maxIterations = 1;
    std::mt19937 random(0x504e50);
    std::vector<int> ids(n), subset(minimum);
    std::iota(ids.begin(), ids.end(), 0);
    PoseConsensus best;
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        for (int j = 0; j < minimum; ++j) {
            int k = std::uniform_int_distribution<int>(j, n - 1)(random);
            std::swap(ids[j], ids[k]);
            subset[j] = ids[j];
        }
        if (!tryPose(objects, pixels, camera, subset, minimum, threshold, best)) continue;
        // 用当前内点重估，再依据无放回抽样概率更新剩余迭代上限。
        for (int pass = 0; pass < 3 && int(best.indices.size()) > minimum; ++pass) {
            auto previous = best.indices;
            if (!tryPose(objects, pixels, camera, previous, minimum, threshold, best) ||
                previous == best.indices)
                break;
        }
        if (int(best.indices.size()) == n) break;
        maxIterations =
            detail::iterationLimit(n, int(best.indices.size()), minimum, confidence, maxIterations);
    }
    if (best.indices.empty()) return false;
    rvec = best.rotation;
    tvec = best.translation;
    inliers = std::move(best.indices);
    return true;
}

} // namespace mycv
