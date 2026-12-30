#pragma once
#include <mycv/calib3d/epipolar.hpp>

namespace mycv {
struct BundleObservation {
    int frame, point;
    Point2f pixel;
};

// 固定内参、首帧（单位旋转、零平移）和前两帧基线长度。
// poses 表示世界到相机的变换，每点至少在两帧可见，输入为已筛选的原始像素。
// 返回 false 时保留位姿和地图点。
bool bundleAdjust(const CameraModel &camera, const std::vector<BundleObservation> &observations,
                  std::vector<RelativePose> &poses, std::vector<Vec3d> &points,
                  int maxIterations = 30);
} // namespace mycv
