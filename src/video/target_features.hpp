#pragma once
#include <mycv/core/mat.hpp>
#include <vector>

namespace mycv::detail {
// 返回原图坐标，纹理不足或角点分布过于集中时返回空。
std::vector<Point2f> targetFeatures(const Mat &gray, Rect target);
} // namespace mycv::detail
