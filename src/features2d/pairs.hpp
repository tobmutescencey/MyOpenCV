#pragma once
#include <mycv/features2d/features2d.hpp>

namespace mycv::detail {
// 通过距离比和双向最近邻检查的对应点，按查询下标排列。
void mutualPairs(const BinaryFeatures &a, const BinaryFeatures &b,
                 std::vector<Point2f> &src, std::vector<Point2f> &dst);
} // namespace mycv::detail
