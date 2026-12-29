#pragma once
#include <mycv/core/mat.hpp>
#include <vector>
namespace mycv {
// 按通道顺序拆成独立的单通道矩阵，输出向量被整体替换。
void split(const Mat &src, std::vector<Mat> &planes);
std::vector<Mat> split(const Mat &src);

// 将同尺寸、同深度的矩阵按给定顺序合并，输出通道数为各输入通道数之和。
void merge(const std::vector<Mat> &planes, Mat &dst);
Mat merge(const std::vector<Mat> &planes);

// 单独复制第 channel 个通道，从 0 开始计数。BGR 图像中的 1 表示绿色。
void extractChannel(const Mat &src, Mat &dst, int channel);
Mat extractChannel(const Mat &src, int channel);
} // namespace mycv
