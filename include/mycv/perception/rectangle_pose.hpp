#pragma once
#include <array>
#include <mycv/calib3d/camera.hpp>
#include <mycv/calib3d/rigid.hpp>
#include <optional>
#include <vector>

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

// 内角点按行排列，原点为棋盘中心，X 随列号、Y 随行号增加。
// 平移与 squareSize 同单位。缺点、求解失败或 RMS 超限返回空。
std::optional<RectanglePose> locateChessboard(const CameraModel &camera, Size pattern,
                                              double squareSize,
                                              const std::vector<Point2f> &corners,
                                              double maxRms = .6);
} // namespace mycv
