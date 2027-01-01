#pragma once
#include <array>
#include <cstddef>
#include <memory>
#include <memory_resource>

namespace mycv {
// 非重叠、预分配输出时的存储需求。输出只计有效像素或结果元素，跨帧状态单列。
enum class MemoryBound { Exact, UpperBound, CapacityBound };
struct MemoryRequirement {
    std::size_t workspaceBytes; // 在 alignment 对齐的空工作区上
    std::size_t outputBytes;
    std::size_t persistentBytes;
    std::size_t alignment;
    MemoryBound bound;
};

// 一次只供一个同步调用使用。复制实例不复制缓存，输出不引用临时区。
class Workspace final : private std::pmr::memory_resource {
  public:
    // 独占固定区的原始字节分配。可嵌套，按构造逆序销毁，不管理对象析构。
    class Scope {
      public:
        explicit Scope(Workspace &workspace);
        ~Scope();
        Scope(const Scope &) = delete;
        Scope &operator=(const Scope &) = delete;
        void *allocate(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t));

      private:
        Workspace &workspace_;
        Scope *previous_;
        std::size_t mark_;
    };

    Workspace() = default;
    // 借用独占的可写缓冲区。容量不足抛 std::bad_alloc，不向堆申请。
    Workspace(void *buffer, std::size_t capacity);
    // 复制构造得到空动态空间，赋值仅重置目标，保留其模式与绑定。
    Workspace(const Workspace &) noexcept {}
    Workspace &operator=(const Workspace &) noexcept {
        release();
        return *this;
    }
    bool isFixed() const noexcept { return fixed_; }
    // 当前用量与自上次 release 起的峰值。固定模式含对齐填充，动态模式只计活跃请求。
    std::size_t usedBytes() const noexcept { return used_; }
    std::size_t peakBytes() const noexcept { return peak_; }
    void release() noexcept;
    std::size_t reservedBytes() const noexcept;
    std::size_t allocations() const noexcept { return allocations_; }

  private:
    friend struct WorkspaceAccess;
    struct Block {
        std::unique_ptr<std::byte[]> data;
        std::size_t size = 0;
        bool used = false;
    };
    // 当前最多同时使用四个向量。更多请求直接转交标准分配器。
    std::array<Block, 4> blocks_;
    Scope *scope_ = nullptr;
    void *allocateFixed(std::size_t bytes, std::size_t alignment);
    bool fixed_ = false;
    std::byte *buffer_ = nullptr;
    std::size_t capacity_ = 0, active_ = 0;
    std::size_t used_ = 0, peak_ = 0;
    std::size_t allocations_ = 0;
    void *do_allocate(std::size_t bytes, std::size_t alignment) override;
    void do_deallocate(void *p, std::size_t bytes, std::size_t alignment) override;
    bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override {
        return this == &other;
    }
};
} // namespace mycv
