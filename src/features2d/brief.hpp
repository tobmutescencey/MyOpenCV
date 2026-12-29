#pragma once
#include <mycv/core/mat.hpp>

namespace mycv::detail {
// 输入为已平滑的灰度图。旋转时调用方须保留至少 18 像素的采样半径。
void describeBrief(const Mat &smooth, int x, int y, double radians, uint8_t *row);
} // namespace mycv::detail
