#pragma once
#include <array>
#include <mycv/calib3d/camera.hpp>

namespace mycv {
// X2 = R X1 + t，返回满足 x2ᵀ F x1 = 0 的基础矩阵。只使用无畸变像素内参。
// 纯旋转返回零矩阵，无法定义唯一对极线。
Matx33d fundamentalFromPose(const CameraModel &first, const CameraModel &second,
                            const Matx33d &rotation, Vec3d translation);

enum class EpipolarView { First, Second };

// source 指定输入点所在视图，输出另一视图的直线 ax + by + c = 0，a²+b² = 1。
// 无有限直线时返回 false 并保留 line。
bool epipolarLine(const Matx33d &fundamental, Point2f point, EpipolarView source, Vec3d &line);

// 点到直线的无符号距离，允许未归一化的非退化直线。
double pointLineDistance(Point2f point, Vec3d line);

// 归一化八点法，至少 8 对同序匹配。F 使用无畸变像素，E 使用归一化相机坐标。
// 不剔除外点。点数不足或构型退化时返回 false，保留输出。
bool estimateFundamental(const std::vector<Point2f> &first, const std::vector<Point2f> &second,
                         Matx33d &f);
bool estimateEssential(const std::vector<Point2f> &first, const std::vector<Point2f> &second,
                       Matx33d &e);

// 一阶几何误差的平方，F 对应像素²。梯度为零时返回正无穷。
double sampsonDistance(Point2f first, Point2f second, const Matx33d &matrix);

// X2 = R X1 + t。平移仅有方向，重建时以基线长度为单位。
struct RelativePose {
    Matx33d rotation;
    Vec3d translation;
};

// 每两个相邻候选共用旋转、平移方向相反。输入应已满足本质矩阵约束。
// 零矩阵（纯旋转）、非有限值或奇异值比例不符时返回 false，保留输出。
bool decomposeEssential(const Matx33d &e, std::array<RelativePose, 4> &poses);

struct TriangulatedPoint {
    Vec3d position; // 第一相机坐标，单位与平移相同
    double secondDepth;
    double parallax; // 两条观测射线的夹角，弧度
};

// 输入为归一化相机坐标。返回两条直线最近点的中点，允许负深度。
// 接近平行或反平行、零基线或非有限结果时返回 false，保留输出。
bool triangulatePoint(Point2f first, Point2f second, const RelativePose &pose,
                      TriangulatedPoint &point, double minParallax = 1e-4);

// 在四组候选中选择唯一获过半输入点双侧正深度支持的位姿，失败保留输出。
bool recoverPose(const Matx33d &e, const std::vector<Point2f> &first,
                 const std::vector<Point2f> &second, RelativePose &pose, double minParallax = 1e-4);
} // namespace mycv
