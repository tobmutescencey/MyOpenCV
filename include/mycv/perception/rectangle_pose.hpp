#pragma once
#include <array>
#include <mycv/calib3d/camera.hpp>
#include <mycv/calib3d/rigid.hpp>
#include <optional>

namespace mycv {
struct RectanglePose {
    RigidTransform objectToCamera;
    ReprojectionStats reprojection;
};

// 正面四角按物体左上、右上、右下、左下对应。原点在中心，x 向右，y 向下。
// width、height 为对应角点间的物理距离。最大单角重投影误差以像素为单位。
std::optional<RectanglePose> locateRectangle(const CameraModel &camera,
                                             const std::array<Point2f, 4> &corners, double width,
                                             double height, double maxError = 3.);
} // namespace mycv
