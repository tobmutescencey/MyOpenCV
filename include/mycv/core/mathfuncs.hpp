#pragma once
#include <mycv/core/mat.hpp>

namespace mycv {
// 以下函数对非空 32F/64F 矩阵的每个通道独立计算，保持尺寸和类型。
// 可返回新矩阵或写入 dst，支持原地运算和重叠 ROI。

// 算术平方根 √x。例如用平方和求梯度幅值。负数得到 NaN。
void sqrt(const Mat &src, Mat &dst);
Mat sqrt(const Mat &src);

// 幂运算。整数指数计算 x^power，非整数指数计算 |x|^power。
// 例如 x = -4 时，指数 3 得到 -64，指数 0.5 得到 2。
void pow(const Mat &src, double power, Mat &dst);
Mat pow(const Mat &src, double power);

// 自然指数 e^x，可把对数域中的值还原到原来的正数尺度。
void exp(const Mat &src, Mat &dst);
Mat exp(const Mat &src);

// 绝对值的自然对数 ln(|x|)，可压缩幅值的动态范围。零得到负无穷。
// 正负同幅值输入的结果相同，exp(log(src)) 无法恢复原符号。
void log(const Mat &src, Mat &dst);
Mat log(const Mat &src);
} // namespace mycv
