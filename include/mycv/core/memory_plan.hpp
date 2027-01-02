#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/workspace.hpp>
#include <stdexcept>

namespace mycv {
// [begin, end) 覆盖从首次写入到最后一次读取，含回调和对象析构。
struct BufferLifetime {
    std::size_t bytes, alignment, begin, end;

    static BufferLifetime scratch(MemoryRequirement req, std::size_t begin, std::size_t end) {
        return {req.workspaceBytes, req.alignment, begin, end};
    }
};

enum class PlanningStrategy { FirstFit, LargestFirst, LongestLifetimeFirst, BestOfHeuristics };

struct MemoryPlanStats {
    std::size_t plannedBytes, lowerBoundBytes, overheadBytes;
    double efficiency;
};

// 默认按声明顺序首次适配。规划和绑定均不分配堆内存，执行顺序由调用方保证。
template <std::size_t N> class MemoryPlan {
  public:
    explicit MemoryPlan(const std::array<BufferLifetime, N> &buffers,
                        PlanningStrategy strategy = PlanningStrategy::FirstFit)
        : buffers_(buffers) {
        for (const auto &b : buffers_) {
            if (b.begin >= b.end || !b.alignment || (b.alignment & (b.alignment - 1)))
                MYCV_THROW(std::invalid_argument("MemoryPlan: invalid lifetime or alignment"));
            if (b.bytes) alignment_ = std::max(alignment_, b.alignment);
        }
        bool found = false;
        for (auto candidate : {PlanningStrategy::FirstFit, PlanningStrategy::LargestFirst,
                               PlanningStrategy::LongestLifetimeFirst}) {
            if (strategy == candidate || strategy == PlanningStrategy::BestOfHeuristics)
                found |= tryLayout(candidate, found);
        }
        if (!found) MYCV_THROW(std::overflow_error("MemoryPlan: no representable layout"));
    }

    MemoryPlanStats stats() const noexcept {
        // 存活量只可能在开始时刻增加。有效布局保证同时存活的字节和不溢出。
        std::size_t peak = 0;
        for (const auto &event : buffers_) {
            std::size_t live = 0;
            for (const auto &b : buffers_)
                if (b.begin <= event.begin && event.begin < b.end) live += b.bytes;
            peak = std::max(peak, live);
        }
        return {bytes_, peak, bytes_ - peak, bytes_ ? double(peak) / double(bytes_) : 1.0};
    }

    std::size_t bytes() const noexcept { return bytes_; }
    std::size_t alignment() const noexcept { return alignment_; }
    BufferLifetime lifetime(std::size_t i) const { return buffers_.at(i); }
    std::size_t offset(std::size_t i) const { return offsets_.at(i); }

    // 检查整份计划的容量与首地址。零字节块返回空指针。
    std::byte *address(std::size_t i, void *base, std::size_t capacity) const {
        const auto &b = buffers_.at(i);
        if (capacity < bytes_) MYCV_THROW(std::bad_alloc());
        if (bytes_ && (!base || reinterpret_cast<std::uintptr_t>(base) % alignment_))
            MYCV_THROW(std::invalid_argument("MemoryPlan: null or misaligned storage"));
        return b.bytes ? static_cast<std::byte *>(base) + offsets_[i] : nullptr;
    }

    Workspace workspace(std::size_t i, void *base, std::size_t capacity) const {
        return Workspace(address(i, base, capacity), buffers_.at(i).bytes);
    }

  private:
    bool tryLayout(PlanningStrategy strategy, bool found) {
        std::array<std::size_t, N> sequence{}, offsets{};
        auto priority = [&](std::size_t i) {
            const auto &b = buffers_[i];
            if (strategy == PlanningStrategy::LargestFirst) return b.bytes;
            if (strategy == PlanningStrategy::LongestLifetimeFirst) return b.end - b.begin;
            return std::size_t(0);
        };
        // 稳定插入排序，优先级相同时保留声明顺序。
        for (std::size_t i = 0; i < N; ++i) {
            auto k = i;
            while (k && priority(sequence[k - 1]) < priority(i)) {
                sequence[k] = sequence[k - 1];
                --k;
            }
            sequence[k] = i;
        }
        std::size_t bytes = 0;
        constexpr auto max = std::numeric_limits<std::size_t>::max();
        std::array<std::size_t, N> order{}; // 已放置的非空块，按偏移排序
        std::size_t count = 0;
        for (auto i : sequence) {
            const auto &b = buffers_[i];
            if (!b.bytes) continue;
            std::size_t pos = 0;
            for (std::size_t k = 0; k < count; ++k) {
                const auto j = order[k];
                const auto &other = buffers_[j];
                if (b.end <= other.begin || other.end <= b.begin) continue;
                if (pos <= offsets[j] && b.bytes <= offsets[j] - pos) break;
                const auto next = offsets[j] + other.bytes;
                if (next <= pos) continue;
                const auto pad = (b.alignment - next % b.alignment) % b.alignment;
                if (pad > max - next) return false;
                pos = next + pad;
            }
            if (b.bytes > max - pos) return false;
            offsets[i] = pos;
            bytes = std::max(bytes, pos + b.bytes);
            auto k = count++;
            while (k && offsets[order[k - 1]] > pos) {
                order[k] = order[k - 1];
                --k;
            }
            order[k] = i;
        }
        if (!found || bytes < bytes_) {
            offsets_ = offsets;
            bytes_ = bytes;
        }
        return true;
    }

    std::array<BufferLifetime, N> buffers_;
    std::array<std::size_t, N> offsets_{};
    std::size_t bytes_ = 0, alignment_ = 1;
};
} // namespace mycv
