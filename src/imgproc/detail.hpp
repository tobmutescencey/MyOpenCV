#pragma once
#include "../core/overlap.hpp"
#include "../core/parallel.hpp"
#include <functional>
#include <mycv/imgproc/filter.hpp>

namespace mycv::detail {
// 在扫描过程中按行、列升序交付 FAST 点，调用方可以直接筛选。
void visitFast(const Mat &src, int threshold, bool suppress,
               const std::function<void(int, int)> &visit);
void sobelGray(const Mat &src, Mat &dst, bool horizontal, int depth, BorderType border);
void gradientRow(const Mat &src, int y, int16_t *ox, int16_t *oy, BorderType border);
} // namespace mycv::detail
