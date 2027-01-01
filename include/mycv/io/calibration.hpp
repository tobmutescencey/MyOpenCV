#pragma once
#include <mycv/calib3d/camera.hpp>
#include <mycv/calib3d/rigid.hpp>
#include <optional>
#include <string>

namespace mycv {
// 分辨率属于内参。旧文件允许省略 RMS，不能将缺失值解释为零误差。
struct CameraCalibration {
    Size imageSize{};
    CameraModel camera{};
    std::optional<double> rmsPixels;
};

// X_camera = R * X_board + t，平移单位为毫米。相机或标定板移动后需重新求解。
struct BoardExtrinsics {
    RigidTransform boardToCamera;
    double rmsPixels = 0;
};

// 单文件单记录。可指定预期图像尺寸。格式、数值或文件访问错误抛出 runtime_error。
CameraCalibration loadCameraCalibration(const std::string &path,
                                        std::optional<Size> expectedSize = {});
void saveCameraCalibration(const std::string &path, const CameraCalibration &data);
BoardExtrinsics loadBoardExtrinsics(const std::string &path);
void saveBoardExtrinsics(const std::string &path, const BoardExtrinsics &data);
} // namespace mycv
