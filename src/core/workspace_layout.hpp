#pragma once
#include <algorithm>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/workspace.hpp>

namespace mycv::detail {
// 按固定 Workspace 的申请顺序模拟对齐与偏移，不分配存储。
class WorkspaceLayout {
  public:
    template <class T> void add(std::size_t count, std::size_t rows = 1) {
        constexpr auto max = std::numeric_limits<std::size_t>::max();
        const auto padding = (alignof(T) - bytes_ % alignof(T)) % alignof(T);
        MYCV_ASSERT(rows && padding <= max - bytes_);
        MYCV_ASSERT(count <= (max - bytes_ - padding) / sizeof(T) / rows);
        bytes_ += padding + count * rows * sizeof(T);
        alignment_ = std::max(alignment_, alignof(T));
    }

    MemoryRequirement finish(std::size_t width, std::size_t height, std::size_t channels) const {
        MYCV_ASSERT(height && channels &&
                    width <= std::numeric_limits<std::size_t>::max() / height / channels);
        return {bytes_, width * height * channels, 0, alignment_, MemoryBound::Exact};
    }

  private:
    std::size_t bytes_ = 0, alignment_ = 1;
};
} // namespace mycv::detail
