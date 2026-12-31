#include "../geometry/ransac.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/calib3d/hand_eye.hpp>
#include <mycv/core/check.hpp>
#include <random>
#include <utility>

namespace mycv {
namespace {
RigidTransform board(const HandEyeSample &s, const RigidTransform &mount) {
    return s.toolToBase * mount * s.boardToCamera;
}

// 将四元数统一到同一半球，再平均各组观测给出的标定板位姿。
RigidTransform meanBoard(const std::vector<HandEyeSample> &subset, const RigidTransform &mount) {
    auto ref = board(subset.front(), mount).quaternion();
    Quaterniond sum{0, 0, 0, 0};
    Vec3d t;
    for (auto &s : subset) {
        auto pose = board(s, mount);
        auto q = pose.quaternion();
        double sign = ref.w * q.w + ref.x * q.x + ref.y * q.y + ref.z * q.z < 0 ? -1 : 1;
        sum.w += sign * q.w;
        sum.x += sign * q.x;
        sum.y += sign * q.y;
        sum.z += sign * q.z;
        for (int i = 0; i < 3; ++i)
            t[i] += pose.translation()[i] / subset.size();
    }
    return RigidTransform::fromQuaternion(sum, t);
}
} // namespace

std::optional<HandEyeConsensus> calibrateHandEyeRansac(const std::vector<HandEyeSample> &samples,
                                                       double maxAngle, double maxDistance,
                                                       int maxIterations) {
    MYCV_ASSERT(maxAngle > 0 && maxAngle <= std::acos(-1.) && maxDistance > 0 &&
                std::isfinite(maxDistance) && maxIterations > 0 && samples.size() <= INT32_MAX);
    int n = int(samples.size());
    if (n < 4) return {};
    std::vector<HandEyeSample> subset;
    std::vector<int> ids, best;
    auto fit = [&](const std::vector<int> &indices) {
        subset.clear();
        for (int i : indices)
            subset.push_back(samples[i]);
        return calibrateHandEye(subset);
    };
    auto score = [&](const RigidTransform &mount, const RigidTransform &center) {
        auto inverse = center.inverse();
        ids.clear();
        double cost = 0;
        for (int i = 0; i < n; ++i) {
            auto delta = inverse * board(samples[i], mount);
            auto r = delta.rotationVector(), t = delta.translation();
            double a = std::hypot(r[0], r[1], r[2]) / maxAngle;
            double d = std::hypot(t[0], t[1], t[2]) / maxDistance;
            if (a <= 1 && d <= 1) {
                ids.push_back(i);
                cost += a * a + d * d;
            }
        }
        return cost;
    };
    std::mt19937 rng(0x48414e44);
    std::uniform_int_distribution<int> pick(0, n - 1);
    double bestCost = 0;
    const int minimum = std::max(4, n / 2 + 1);
    for (int pass = 0; pass < maxIterations; ++pass) {
        ids.clear();
        while (ids.size() < 3) {
            int i = pick(rng);
            if (std::find(ids.begin(), ids.end(), i) == ids.end()) ids.push_back(i);
        }
        auto trial = fit(ids);
        if (!trial) continue;
        auto &x = trial->cameraToTool;
        double cost = score(x, meanBoard(subset, x));
        if (!detail::betterConsensus(ids.size(), cost, best.size(), bestCost, minimum)) continue;
        best = ids;
        bestCost = cost;
        if (int(best.size()) == n) break;
    }
    // 最终模型和下标必须相互一致。拒绝无法稳定收敛的边缘样本集。
    for (int pass = 0; pass < 8 && int(best.size()) >= minimum; ++pass) {
        auto model = fit(best);
        if (!model) return {};
        auto center = meanBoard(subset, model->cameraToTool);
        score(model->cameraToTool, center);
        if (ids == best) return HandEyeConsensus{*model, center, std::move(best)};
        best.swap(ids);
    }
    return {};
}
} // namespace mycv
