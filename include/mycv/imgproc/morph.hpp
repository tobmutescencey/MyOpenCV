#pragma once

#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>

namespace mycv {
enum MorphShape {
    MORPH_RECT = 0,
    MORPH_CROSS = 1,
    MORPH_ELLIPSE = 2,
};

// 生成 U8C1 结构元素。值为 1 的位置决定哪些邻点参与运算。
Mat getStructuringElement(int shape, Size ksize);
void getStructuringElement(int shape, Size ksize, Mat &dst);

// 腐蚀对核选中的邻域逐通道取最小值，可缩小亮区域。
Mat erode(const Mat &src, const Mat &kernel);
void erode(const Mat &input, Mat &dst, const Mat &kernel);

// 膨胀对同一邻域逐通道取最大值，可扩大亮区域。
Mat dilate(const Mat &src, const Mat &kernel);
void dilate(const Mat &input, Mat &dst, const Mat &kernel);

} // namespace mycv
