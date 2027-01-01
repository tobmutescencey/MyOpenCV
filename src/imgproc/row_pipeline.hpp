#pragma once
#include "row_ring.hpp"
#include <memory_resource>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/filter.hpp>
#include <vector>

namespace mycv::detail {
// 输出 y 的窗口覆盖逻辑行 [y*step, y*step+height)。映射到输入时减去锚点。
// produce 在覆盖旧行前可读取其内容以维护滑动和。consume 只在窗口完整时调用。
// 行指针仅在回调内有效。调用方负责处理输入与输出的存储交叠。
template <class T, class Produce, class Consume>
void streamRows(const Mat &src, size_t width, int height, int anchor, int step, BorderType border,
                std::pmr::memory_resource *pool, Produce produce, Consume consume) {
    MYCV_ASSERT(height > 0 && anchor >= 0 && anchor < height && step > 0 && step <= height);
    std::pmr::vector<T> rows(pool);
    MYCV_ASSERT(width && size_t(height) <= rows.max_size() / width);
    rows.resize(width * height);
    RowRing<T> ring(rows.data(), rows.size(), width, height);

    int64_t next = 0;
    for (int y = 0; y <= (src.rows - 1) / step; ++y) {
        const int64_t first = int64_t(y) * step;
        // 首个窗口填满 height 行，此后每次只补 step 行。
        for (; next < first + height; ++next) {
            int sy = borderInterpolate(next - anchor, src.rows, border);
            produce(src.ptr(sy), ring.slot(next), next >= height);
        }
        consume(y, [&](int j) -> const T * { return ring.slot(first + j); });
    }
}
} // namespace mycv::detail
