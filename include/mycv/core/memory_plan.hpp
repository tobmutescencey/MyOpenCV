#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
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

// 按声明顺序首次适配。规划和绑定均不分配堆内存，执行顺序由调用方保证。
template <std::size_t N> class MemoryPlan {
  public:
    explicit MemoryPlan(const std::array<BufferLifetime, N> &buffers) : buffers_(buffers) {
        constexpr auto max = std::numeric_limits<std::size_t>::max();
        std::array<std::size_t, N> order{}; // 已放置的非空块，按偏移排序
        std::size_t count = 0;
        for (std::size_t i = 0; i < N; ++i) {
            const auto &b = buffers_[i];
            if (b.begin >= b.end || !b.alignment || (b.alignment & (b.alignment - 1)))
                throw std::invalid_argument("MemoryPlan: invalid lifetime or alignment");
            if (!b.bytes) continue;
            alignment_ = std::max(alignment_, b.alignment);
            std::size_t pos = 0;
            for (std::size_t k = 0; k < count; ++k) {
                const auto j = order[k];
                const auto &other = buffers_[j];
                if (b.end <= other.begin || other.end <= b.begin) continue;
                if (pos <= offsets_[j] && b.bytes <= offsets_[j] - pos) break;
                const auto next = offsets_[j] + other.bytes;
                if (next <= pos) continue;
                const auto pad = (b.alignment - next % b.alignment) % b.alignment;
                if (pad > max - next) throw std::overflow_error("MemoryPlan: alignment overflow");
                pos = next + pad;
            }
            if (b.bytes > max - pos) throw std::overflow_error("MemoryPlan: size overflow");
            offsets_[i] = pos;
            bytes_ = std::max(bytes_, pos + b.bytes);
            auto k = count++;
            while (k && offsets_[order[k - 1]] > pos) {
                order[k] = order[k - 1];
                --k;
            }
            order[k] = i;
        }
    }

    std::size_t bytes() const noexcept { return bytes_; }
    std::size_t alignment() const noexcept { return alignment_; }
    BufferLifetime lifetime(std::size_t i) const { return buffers_.at(i); }
    std::size_t offset(std::size_t i) const { return offsets_.at(i); }

    // 检查整份计划的容量与首地址。零字节块返回空指针。
    std::byte *address(std::size_t i, void *base, std::size_t capacity) const {
        const auto &b = buffers_.at(i);
        if (capacity < bytes_) throw std::bad_alloc();
        if (bytes_ && (!base || reinterpret_cast<std::uintptr_t>(base) % alignment_))
            throw std::invalid_argument("MemoryPlan: null or misaligned storage");
        return b.bytes ? static_cast<std::byte *>(base) + offsets_[i] : nullptr;
    }

    Workspace workspace(std::size_t i, void *base, std::size_t capacity) const {
        return Workspace(address(i, base, capacity), buffers_.at(i).bytes);
    }

  private:
    std::array<BufferLifetime, N> buffers_;
    std::array<std::size_t, N> offsets_{};
    std::size_t bytes_ = 0, alignment_ = 1;
};
} // namespace mycv
