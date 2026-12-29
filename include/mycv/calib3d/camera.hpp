#pragma once
#include <mycv/core/mat.hpp>
#include <vector>

namespace mycv {
// 零倾斜针孔相机，焦距和主点以像素为单位。径向 k1,k2,k3，切向 p1,p2。
struct CameraModel {
    double fx, fy, cx, cy;
    double k1 = 0, k2 = 0, p1 = 0, p2 = 0, k3 = 0;
};

// 旋转向量方向为旋转轴，长度为弧度。相机坐标 Xc = R * Xw + t。
Matx33d rodrigues(Vec3d rvec);
std::vector<Point2f> projectPoints(const std::vector<Point3f> &points, Vec3d rvec, Vec3d tvec,
                                   const CameraModel &camera);

// 点去畸变输出归一化相机坐标。图像去畸变保持原内参和尺寸。
std::vector<Point2f> undistortPoints(const std::vector<Point2f> &points, const CameraModel &camera);
void initUndistortMap(const CameraModel &camera, Size size, Mat &mapX, Mat &mapY);
Mat undistort(const Mat &src, const CameraModel &camera);
void undistort(const Mat &src, Mat &dst, const CameraModel &camera);

// 平面至少 4 对点，非平面至少 6 对点。失败返回 false 并保留输出。
bool solvePnP(const std::vector<Point3f> &objectPoints, const std::vector<Point2f> &imagePoints,
              const CameraModel &camera, Vec3d &rvec, Vec3d &tvec);

// RANSAC 按像素重投影距离筛选内点。inliers 返回原始点对的升序下标。
// 无有效模型时返回 false，保留旋转、平移和内点输出。
bool solvePnPRansac(const std::vector<Point3f> &objectPoints,
                    const std::vector<Point2f> &imagePoints, const CameraModel &camera, Vec3d &rvec,
                    Vec3d &tvec, std::vector<int> &inliers, int maxIterations = 500,
                    double threshold = 3.0, double confidence = 0.99);

// 在 U8C3 图像上绘制物体坐标轴，X 红、Y 绿、Z 蓝。长度与平移同单位。
void drawFrameAxes(Mat &image, const CameraModel &camera, Vec3d rvec, Vec3d tvec, double length,
                   int thickness = 3);

// pattern 为每行、每列的内角点数。完整棋盘按行输出亚像素角点。
bool findChessboardCorners(const Mat &image, Size pattern, std::vector<Point2f> &corners);

struct CalibrationResult {
    CameraModel camera{};
    std::vector<Vec3d> rvecs, tvecs;
    double rms = 0; // 每个角点的均方根重投影误差，单位为像素
};

// 张正友平面标定。至少三幅不同倾角的完整棋盘，squareSize 决定平移向量单位。
bool calibrateCamera(const std::vector<std::vector<Point2f>> &views, Size imageSize, Size pattern,
                     double squareSize, CalibrationResult &result);
} // namespace mycv
