#pragma once
#include <mycv/core/mat.hpp>
namespace mycv {
enum NormTypes { NORM_INF = 1, NORM_L1 = 2, NORM_L2 = 4, NORM_HAMMING = 6 };

// 按通道累加全部像素，结果保存在 Scalar 对应分量。sum 和 mean 最多支持 4 通道。
Scalar sum(const Mat &src);

// 每个通道的算术平均值，等于该通道的总和除以 rows * cols。
Scalar mean(const Mat &src);

// 查找单通道最小值、最大值及其 (列, 行) 坐标。可用 nullptr 跳过不需要的结果。
// 重复极值取按行扫描的第一个位置，忽略 NaN。全为 NaN 时返回 0 和 (-1,-1)。
void minMaxLoc(const Mat &src, double *minVal, double *maxVal, Point *minLoc = nullptr,
               Point *maxLoc = nullptr);

// 所有通道合并统计。INF 为最大绝对值，L1 为绝对值之和，L2 为平方和的平方根。
// NORM_INF 遇到 NaN（含两输入相减产生的 NaN）时返回 NaN。
// NORM_HAMMING 仅支持 U8C1，统计置位数，双输入时统计异或后的置位数。
double norm(const Mat &src, int normType = NORM_L2);

// 计算同尺寸、同类型矩阵之间的距离。先转为 double 再相减，保留负差值。
double norm(const Mat &a, const Mat &b, int normType = NORM_L2);
} // namespace mycv
