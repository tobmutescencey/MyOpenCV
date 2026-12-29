#pragma once
#include <mycv/core/mat.hpp>
#include <vector>

namespace mycv {
// 交换行与列，dst(j,i) = src(i,j)。多通道像素整体移动，复数不取共轭。
void transpose(const Mat &src, Mat &dst);
Mat transpose(const Mat &src);

// 水平拼接，所有输入须同类型、等高，输出宽度为各输入宽度之和。
void hconcat(const std::vector<Mat> &src, Mat &dst);
// 垂直拼接，所有输入须同类型、等宽，输出高度为各输入高度之和。
void vconcat(const std::vector<Mat> &src, Mat &dst);
void hconcat(const Mat &a, const Mat &b, Mat &dst);
void vconcat(const Mat &a, const Mat &b, Mat &dst);
Mat hconcat(const Mat &a, const Mat &b);
Mat vconcat(const Mat &a, const Mat &b);

// 纵向平铺 ny 次，横向平铺 nx 次。两个次数都必须为正。
void repeat(const Mat &src, int ny, int nx, Mat &dst);
Mat repeat(const Mat &src, int ny, int nx);
} // namespace mycv
