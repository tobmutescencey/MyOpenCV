#pragma once
#include <mycv/core/mat.hpp>

namespace mycv {
// 将第二张图投影到第一张图的坐标系，自动扩展画布，按距边缘的距离羽化。
// 输入须同为 U8C1 或 U8C3。可传入已知的 3×3 单应矩阵，省略时自动配准。
// 匹配不足、投影无界或画布过大时返回空矩阵。
Mat stitch(const Mat &base, const Mat &other, const Mat &otherToBase = {});
} // namespace mycv
