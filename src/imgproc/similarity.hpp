#pragma once
#include <memory_resource>
#include <mycv/core/mat.hpp>
#include <vector>

namespace mycv::detail {
// 调用者可预先绑定 N×1 掩码和 2×3 变换矩阵。临时内点表从 pool 申请。
bool fitSimilarity(const std::vector<Point2f> &src, const std::vector<Point2f> &dst, Mat &mask,
                   Mat &motion, std::pmr::memory_resource *pool, double threshold,
                   int maxIters = 1000, double confidence = .99);
} // namespace mycv::detail
