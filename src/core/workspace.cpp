#include <mycv/core/check.hpp>
#include <mycv/core/workspace.hpp>

#include <algorithm>
#include <exception>
#include <stdexcept>

namespace mycv {
Workspace::Workspace(void *buffer, std::size_t capacity)
    : fixed_(true), buffer_(static_cast<std::byte *>(buffer)), capacity_(capacity) {
    if (!buffer && capacity) MYCV_THROW(std::invalid_argument("Workspace: null buffer"));
}

void Workspace::release() noexcept {
    for (auto &block : blocks_)
        if (!block.used) block = {};
    allocations_ = 0;
    peak_ = used_;
}

std::size_t Workspace::reservedBytes() const noexcept {
    if (fixed_) return capacity_;
    std::size_t total = 0;
    for (auto &block : blocks_)
        total += block.size;
    return total;
}

Workspace::Scope::Scope(Workspace &ws) : workspace_(ws), previous_(ws.scope_), mark_(ws.used_) {
    if (!ws.fixed_ || ws.active_) MYCV_THROW(std::logic_error("Workspace: need idle fixed arena"));
    ws.scope_ = this;
}

Workspace::Scope::~Scope() {
    if (workspace_.scope_ != this) std::terminate();
    workspace_.used_ = mark_;
    workspace_.scope_ = previous_;
}

void *Workspace::Scope::allocate(std::size_t bytes, std::size_t alignment) {
    if (workspace_.scope_ != this) MYCV_THROW(std::logic_error("Workspace: inactive scope"));
    if (!bytes || !alignment || (alignment & (alignment - 1)))
        MYCV_THROW(std::invalid_argument("Workspace: invalid size or alignment"));
    return workspace_.allocateFixed(bytes, alignment);
}

void *Workspace::allocateFixed(std::size_t bytes, std::size_t alignment) {
    auto remaining = capacity_ - used_;
    if (!remaining || bytes > remaining) MYCV_THROW(std::bad_alloc());
    void *ptr = buffer_ + used_;
    if (!std::align(alignment, bytes, ptr, remaining)) MYCV_THROW(std::bad_alloc());
    used_ = capacity_ - remaining + bytes;
    peak_ = std::max(peak_, used_);
    return ptr;
}

void *Workspace::do_allocate(std::size_t bytes, std::size_t alignment) {
    if (fixed_) {
        if (scope_) MYCV_THROW(std::logic_error("Workspace: raw scope is active"));
        auto ptr = allocateFixed(bytes, alignment);
        ++active_;
        return ptr;
    }

    Block *fit = nullptr, *grow = nullptr;
    if (alignment <= alignof(std::max_align_t)) {
        // 优先最小的可用块。空间不足则替换最小的空闲块。
        for (auto &block : blocks_) {
            if (block.used) continue;
            if (!grow || block.size < grow->size) grow = &block;
            if (block.data && block.size >= bytes && (!fit || block.size < fit->size)) fit = &block;
        }
    }
    void *result;
    if (!fit && !grow) {
        result = std::pmr::new_delete_resource()->allocate(bytes, alignment);
        ++allocations_;
    } else {
        if (!fit) {
            grow->data.reset(new std::byte[bytes]);
            grow->size = bytes;
            ++allocations_;
            fit = grow;
        }
        fit->used = true;
        result = fit->data.get();
    }
    used_ += bytes;
    peak_ = std::max(peak_, used_);
    return result;
}

void Workspace::do_deallocate(void *p, std::size_t bytes, std::size_t alignment) {
    if (fixed_) {
        // 最后一个向量析构时整体回收，异常展开和非逆序释放同样适用。
        if (--active_ == 0) used_ = 0;
        return;
    }
    used_ -= bytes;
    for (auto &block : blocks_) {
        if (block.data.get() == p) {
            block.used = false;
            return;
        }
    }
    std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
}
} // namespace mycv
