#pragma once
#include <algorithm>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/components.hpp>

namespace mycv::detail {
// 调用方已通过扫描器预算检查 options。标记分类只会减少分量数。
template <class Result>
MemoryRequirement componentResults(Size size, const ComponentOptions &options, size_t workspace,
                                   size_t limit) {
    constexpr auto max = std::numeric_limits<size_t>::max();
    MYCV_ASSERT(size.width > 0 && size.height > 0 && size_t(size.width) <= max / size.height);
    const auto p = options.requiredPixel;
    const bool selected = p.x >= 0 && p.x < size.width && p.y >= 0 && p.y < size.height;
    MYCV_ASSERT(selected || (p.x == -1 && p.y == -1));
    const int margin = options.excludeBorder ? 1 : 0;
    const size_t w = std::max(0, size.width - 2 * margin);
    const size_t h = std::max(0, size.height - 2 * margin);
    // 每个分量取一个代表点。4 连通时代表点不能相邻，8 连通时每个 2×2 块至多一个。
    const size_t pixels = w * h;
    const size_t packing = options.connectivity == 4 ? pixels / 2 + pixels % 2
                                                     : ((w + 1) / 2) * ((h + 1) / 2);
    size_t count = std::min({limit, packing, pixels / options.minPixels});
    if (selected) {
        const bool inside = p.x >= margin && p.y >= margin && p.x < size.width - margin &&
                            p.y < size.height - margin;
        count = std::min(count, size_t(inside));
    }
    MYCV_ASSERT(count <= max / sizeof(Result));
    return {workspace, count * sizeof(Result), 0, 1,
            limit == max ? MemoryBound::UpperBound : MemoryBound::CapacityBound};
}
} // namespace mycv::detail
