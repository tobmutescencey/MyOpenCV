#pragma once
#include <mycv/calib3d/camera.hpp>
#include <mycv/calib3d/rigid.hpp>
#include <mycv/perception/target.hpp>

namespace mycv {
enum class PlaneStatus { Located, Lost, InvalidRay, Grazing, BehindCamera, OutOfRange };

struct PlaneResult {
    PlaneStatus status;
    std::optional<Vec3d> point; // 工作系坐标，长度单位与相机平移一致
    std::optional<double> timestamp;
    bool valid() const { return status == PlaneStatus::Located && point.has_value(); }
};

struct WorkPlaneOptions {
    double height = 0; // 工作系平面 z
    double minCosine = 1e-6; // 单位射线与平面法向点积的绝对值下限
    double maxDistance = 0; // 相机光心至交点的距离，0 不限
};

// 固定相机位姿快照。输入像素须与内参、畸变所属图像一致。
class WorkPlaneLocator {
  public:
    WorkPlaneLocator(CameraModel camera, RigidTransform cameraToWork,
                     WorkPlaneOptions options = {});
    PlaneResult locate(Point2f pixel, std::optional<double> timestamp = {}) const;
    PlaneResult locateTarget(const TargetResult &target) const;

  private:
    CameraModel camera_;
    RigidTransform cameraToWork_;
    WorkPlaneOptions options_;
};
} // namespace mycv
