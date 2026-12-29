#pragma once
#include <mycv/core/mat.hpp>
namespace mycv {

// 同尺寸、同类型矩阵逐元素、逐通道运算，输出保持输入类型，支持原地和重叠 ROI。
// 8/16 位整数饱和，32S 回绕，32F/64F 按原精度计算。
void add(const Mat &src1, const Mat &src2, Mat &dst);
Mat add(const Mat &src1, const Mat &src2);

void subtract(const Mat &src1, const Mat &src2, Mat &dst);
Mat subtract(const Mat &src1, const Mat &src2);

// 对应元素相乘（Hadamard 积）。
void multiply(const Mat &src1, const Mat &src2, Mat &dst);
Mat multiply(const Mat &src1, const Mat &src2);
} // namespace mycv
