#pragma once
#include <initializer_list>
#include <mycv/core/memory_plan.hpp>

namespace mycv {
// 一次写入产生一个逻辑缓冲区。原始输入和调用方另行提供的输出无需登记。
struct BufferWrite {
    std::size_t id, bytes, alignment = 1;

    static BufferWrite scratch(std::size_t id, MemoryRequirement req) {
        return {id, req.workspaceBytes, req.alignment};
    }
};

// 同步顺序执行。N 是逻辑缓冲区数，每个编号只能写一次，可被多步读取。
template <std::size_t N> class BufferSchedule {
  public:
    void step(std::initializer_list<std::size_t> reads, std::initializer_list<BufferWrite> writes) {
        if (steps_ >= std::numeric_limits<std::size_t>::max() - 1)
            MYCV_THROW(std::overflow_error("BufferSchedule: too many steps"));
        // 整步验证通过后才更新区间，禁止读取本步新建的缓冲区。
        for (auto id : reads)
            if (!buffers_.at(id).end)
                MYCV_THROW(std::invalid_argument("BufferSchedule: read before write"));
        std::array<bool, N> seen{};
        for (auto w : writes) {
            if (buffers_.at(w.id).end || seen[w.id])
                MYCV_THROW(std::invalid_argument("BufferSchedule: duplicate write"));
            if (!w.alignment || (w.alignment & (w.alignment - 1)))
                MYCV_THROW(std::invalid_argument("BufferSchedule: invalid alignment"));
            seen[w.id] = true;
        }

        for (auto id : reads)
            buffers_[id].end = steps_ + 1;
        for (auto w : writes)
            buffers_[w.id] = {w.bytes, w.alignment, steps_, steps_ + 1};
        ++steps_;
    }

    // 保留的结果视为在末尾另有一次读取。生成计划不改变当前记录。
    MemoryPlan<N> compile(std::initializer_list<std::size_t> retained = {},
                          PlanningStrategy strategy = PlanningStrategy::FirstFit) const {
        auto ranges = buffers_;
        for (const auto &b : ranges)
            if (!b.end) MYCV_THROW(std::invalid_argument("BufferSchedule: missing write"));
        for (auto id : retained)
            ranges.at(id).end = steps_ + 1;
        return MemoryPlan<N>(ranges, strategy);
    }

  private:
    std::array<BufferLifetime, N> buffers_{};
    std::size_t steps_ = 0;
};
} // namespace mycv
