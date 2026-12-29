#pragma once

#include <mycv/core/mat.hpp>

namespace mycv {
// 颜色转换枚举值与 OpenCV 对齐。
enum ColorCode { COLOR_BGR2GRAY = 6 };

// 将 BGR 三通道按亮度权重合成为灰度图，仅支持 U8C3 到 U8C1。
Mat cvtColor(const Mat &src, int code);
void cvtColor(const Mat &input, Mat &dst, int code);

} // namespace mycv
