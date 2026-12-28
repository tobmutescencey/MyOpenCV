#pragma once
#include <mycv/core/mat.hpp>
namespace mycv {

// 同尺寸、同类型矩阵逐通道相加，输出保持输入类型。
// 8/16 位整数饱和，32S 回绕，32F/64F 按原精度相加。
void add(const Mat &src1, const Mat &src2, Mat &dst);
Mat add(const Mat &src1, const Mat &src2);
} // namespace mycv
