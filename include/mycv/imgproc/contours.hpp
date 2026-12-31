#pragma once

#include <array>
#include <mycv/core/workspace.hpp>
#include <vector>

#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>

namespace mycv {
// 从二值图提取外轮廓，用 Moore 邻域跟踪。
// 输入必须是 U8C1，非零当前景。每条轮廓的点是闭合的（首尾不重复）。
// 只取外轮廓，内孔不单独返回。
std::vector<std::vector<Point>> findContours(const Mat &binary);

// 轮廓的外接矩形（轴对齐，包含两端）。宽或高超出 int 范围时抛 runtime_error。
Rect boundingRect(const std::vector<Point> &contour);

// 轮廓面积（鞋带公式）
double contourArea(const std::vector<Point> &contour);

// 简单闭合轮廓，一次扫描。面积为零时质心无定义，返回 (0,0)。
struct ContourStats {
    Rect bounds{};
    double area = 0, perimeter = 0, cx = 0, cy = 0;
    bool convex = false;
};
ContourStats analyzeContour(const std::vector<Point> &points);
double arcLength(const std::vector<Point> &points, bool closed);
// 严格凸性，要求简单多边形。共线相邻边返回 false。
bool isContourConvex(const std::vector<Point> &points);

// 非空轮廓，内部为正，外部为负，边界为零。默认仅返回符号。
double pointPolygonTest(const std::vector<Point> &points, Point2f point, bool distance = false);

// 按点到线段的最大允许距离简化。输入输出必须独立，输出可复用容量。
void approxPolyDP(const std::vector<Point> &points, std::vector<Point> &out, double epsilon,
                  bool closed, Workspace &workspace);
std::vector<Point> approxPolyDP(const std::vector<Point> &points, double epsilon, bool closed);

// 面积归一化中心矩，针对轮廓包围的连续区域。零面积返回 false 并保留输出。
struct ShapeMoments {
    double n20, n11, n02, n30, n21, n12, n03;
};
bool shapeMoments(const std::vector<Point> &points, ShapeMoments &out);
// U8C1 掩膜，每个非零像素权重为一。
bool shapeMoments(const Mat &mask, ShapeMoments &out);
std::array<double, 7> huMoments(const ShapeMoments &m);

// 凸包，顺时针，去掉共线点。点数少于 3 时返回原值
std::vector<Point> convexHull(std::vector<Point> pts);

// 最小面积外接旋转矩形。退化为点或线时沿用 boundingRect 的尺寸限制。
RotatedRect minAreaRect(const std::vector<Point> &contour);

struct Line2d {
    double x = 0, y = 0; // 质心
    double vx = 1, vy = 0; // 单位方向，vx > 0 或竖直向下
};

// 正交最小二乘。至少两个点，主方向不唯一时失败。
bool fitLine(const std::vector<Point> &points, Line2d &line);
bool fitLine(const std::vector<Point2f> &points, Line2d &line);

// 至少五点，返回长短轴全长及长轴角度。退化或非椭圆解返回 false。
// 两种拟合失败均保留输出，非有限输入抛出异常。
bool fitEllipse(const std::vector<Point> &points, RotatedRect &ellipse);
bool fitEllipse(const std::vector<Point2f> &points, RotatedRect &ellipse);

} // namespace mycv
