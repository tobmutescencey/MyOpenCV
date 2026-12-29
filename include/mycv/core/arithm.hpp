#pragma once
#include <mycv/core/mat.hpp>
namespace mycv {

// 同尺寸、同类型矩阵逐元素、逐通道运算，输出保持输入类型，支持原地和重叠 ROI。
// 8/16 位整数饱和，32S 回绕，32F/64F 按原精度计算。

// 逐元素相加，dst = src1 + src2。
void add(const Mat &src1, const Mat &src2, Mat &dst);
Mat add(const Mat &src1, const Mat &src2);

// 逐元素相减，dst = src1 - src2。无符号输入的负差值饱和到 0。
void subtract(const Mat &src1, const Mat &src2, Mat &dst);
Mat subtract(const Mat &src1, const Mat &src2);

// 对应元素相乘（Hadamard 积）。
void multiply(const Mat &src1, const Mat &src2, Mat &dst);
Mat multiply(const Mat &src1, const Mat &src2);

// 逐元素取绝对差 |a - b|，可用于帧差检测。32S 超出正数范围时会回绕。
void absdiff(const Mat &a, const Mat &b, Mat &dst);
Mat absdiff(const Mat &a, const Mat &b);

// 以下运算用 double 计算，整数输出舍入并饱和（包括 32S）。
// scale * a / b，整数除零输出 0，浮点除零遵循 IEEE 754。
void divide(const Mat &a, const Mat &b, Mat &dst, double scale = 1);
Mat divide(const Mat &a, const Mat &b, double scale = 1);

// 加权混合两幅图像，gamma 是加到每个通道上的偏移量。
// dst = alpha * a + beta * b + gamma。
void addWeighted(const Mat &a, double alpha, const Mat &b, double beta, double gamma, Mat &dst);
Mat addWeighted(const Mat &a, double alpha, const Mat &b, double beta, double gamma);
} // namespace mycv
