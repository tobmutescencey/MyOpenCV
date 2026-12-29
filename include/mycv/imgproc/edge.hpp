#pragma once

#include <mycv/core/mat.hpp>

namespace mycv {

// 在 U8C1 图像中检测边缘，输出边缘为 255、背景为 0。
// high 筛选强边缘，超过 low 的弱候选需与强边缘连通才保留。默认幅值为 |gx|+|gy|。
// L2gradient=true 时幅值用 gx²+gy²（省开方），阈值也跟着平方
Mat canny(const Mat &src, double low, double high, bool L2gradient = false);
void canny(const Mat &input, Mat &dst, double low, double high, bool L2gradient = false);

} // namespace mycv
