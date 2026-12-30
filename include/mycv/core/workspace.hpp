#pragma once
#include <array>
#include <cstddef>
#include <memory>
#include <memory_resource>

namespace mycv {
// 一次只供一个同步调用使用。复制实例不复制缓存，输出不引用临时区。
class Workspace final : private std::pmr::memory_resource {
  public:
    Workspace() = default;
    Workspace(const Workspace &) noexcept {}
    Workspace &operator=(const Workspace &) noexcept {
        release();
        return *this;
    }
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
    std::size_t allocations_ = 0;
    void *do_allocate(std::size_t bytes, std::size_t alignment) override;
    void do_deallocate(void *p, std::size_t bytes, std::size_t alignment) override;
    bool do_is_equal(const std::pmr::memory_resource &other) const noexcept override {
        return this == &other;
    }
};
} // namespace mycv
