#pragma once

#include <mycv/core/mat.hpp>
namespace mycv {

enum ThreshType {
    THRESH_BINARY = 0,
    THRESH_BINARY_INV = 1,
    THRESH_TRUNC = 2,
    THRESH_TOZERO = 3,
    THRESH_TOZERO_INV = 4,
};

// 对 8U 各通道独立比较。BINARY 将严格大于阈值的元素置为 maxval，其余置零。
// TRUNC 限制上界，TOZERO 将未超过阈值的元素清零，INV 反转判断条件。
Mat threshold(const Mat &src, double thresh, double maxval, int type);
void threshold(const Mat &input, Mat &dst, double thresh, double maxval, int type);

} // namespace mycv