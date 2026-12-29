#pragma once

#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>

namespace mycv {
// 就地修改非空的 1～4 通道 8U 图像。通道数超出范围时在写入前抛 runtime_error。
// 坐标允许在图外，只绘制可见部分。thickness = -1 填实闭合图形，line 按 1 处理。
void line(Mat &img, Point pt1, Point pt2, const Scalar &color, int thickness = 1);
void rectangle(Mat &img, Point pt1, Point pt2, const Scalar &color, int thickness = 1);
void circle(Mat &img, Point center, int radius, const Scalar &color, int thickness = 1);

// 轴对齐椭圆（目前不支持旋转角度和圆弧）
void ellipse(Mat &img, Point center, Size axes, const Scalar &color, int thickness = 1);

} // namespace mycv
