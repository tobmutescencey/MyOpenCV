#pragma once

#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>
namespace mycv {

enum InterpFlag { INTER_NEAREST = 0, INTER_LINEAR = 1 };
// 将 U8C1 或 U8C3 缩放到指定宽高。目前仅实现双线性插值，INTER_NEAREST 会抛出异常。
Mat resize(const Mat &src, Size dstSize, int interpolation = INTER_LINEAR);
void resize(const Mat &input, Mat &dst, Size dstSize, int interpolation = INTER_LINEAR);

} // namespace mycv