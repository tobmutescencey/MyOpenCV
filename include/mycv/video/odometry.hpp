#pragma once
#include <mycv/calib3d/epipolar.hpp>

namespace mycv {
// 单目稀疏里程计。输入为相同下标对应同一场景点的原始像素轨迹。
// 首帧定义世界坐标，前两帧的相机中心距离定义为 1。失败时保留原状态。
class MonocularOdometry {
  public:
    // 使用已筛除错配的两帧建立固定地图，成功后位姿对应第二帧。
    bool initialize(const CameraModel &camera, const std::vector<Point2f> &first,
                    const std::vector<Point2f> &second, double minParallax = .005);
    // 保持初始化时的点数和顺序，缺失观测用非有限坐标表示。
    bool track(const std::vector<Point2f> &pixels, double threshold = 3.);
    bool initialized() const { return !landmarks.empty(); }
    // Xcurrent = R Xfirst + t。仅在初始化后读取。
    const RelativePose &pose() const { return current; }
    Vec3d cameraCenter() const;

  private:
    CameraModel camera{};
    RelativePose current{};
    std::vector<Point3f> landmarks;
    std::vector<size_t> indices;
    size_t trackCount = 0;
};
} // namespace mycv
