#pragma once
#include "../core/overlap.hpp"
#include "../core/parallel.hpp"
#include <mycv/imgproc/filter.hpp>

namespace mycv::detail {
void sobelGray(const Mat &src, Mat &dst, bool horizontal, int depth, BorderType border);
void gradientRow(const Mat &src, int y, int16_t *ox, int16_t *oy, BorderType border);
} // namespace mycv::detail
