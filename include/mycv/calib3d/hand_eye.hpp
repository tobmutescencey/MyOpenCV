#pragma once
#include <mycv/calib3d/rigid.hpp>
#include <optional>
#include <vector>

namespace mycv {
// 眼在手上，标定板固定在基座环境中。每组为同一时刻的观测，所有平移同单位。
struct HandEyeSample {
    RigidTransform toolToBase;
    RigidTransform boardToCamera;
};

struct HandEyeResult {
    RigidTransform cameraToTool;
    double rotationRms; // 相对运动闭合角误差，弧度
    double translationRms; // 相对运动闭合平移误差，与输入同单位
};

// 至少三组观测。缺少独立旋转轴或平移方程退化时返回空。
std::optional<HandEyeResult> calibrateHandEye(const std::vector<HandEyeSample> &samples);

struct HandEyeConsensus {
    HandEyeResult calibration;
    RigidTransform boardToBase;
    std::vector<int> inliers; // 通过两项门限的原始观测下标，升序
};

// 按标定板在基座中的位姿筛选整组观测。门限分别为弧度与输入长度单位。
// 至少四组内点且须超过半数。仅最终内点参与重估和闭合误差统计。
std::optional<HandEyeConsensus> calibrateHandEyeRansac(const std::vector<HandEyeSample> &samples,
                                                       double maxAngle, double maxDistance,
                                                       int maxIterations = 100);
} // namespace mycv
