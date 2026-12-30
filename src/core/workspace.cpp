#include <mycv/core/workspace.hpp>

#include <algorithm>
#include <stdexcept>

namespace mycv {
Workspace::Workspace(void *buffer, std::size_t capacity)
    : fixed_(true), buffer_(static_cast<std::byte *>(buffer)), capacity_(capacity) {
    if (!buffer && capacity) throw std::invalid_argument("Workspace: null buffer");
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

void *Workspace::do_allocate(std::size_t bytes, std::size_t alignment) {
    if (fixed_) {
        auto remaining = capacity_ - used_;
        if (!remaining) throw std::bad_alloc();
        void *ptr = buffer_ + used_;
        if (!std::align(alignment, bytes, ptr, remaining)) throw std::bad_alloc();
        used_ = capacity_ - remaining + bytes;
        peak_ = std::max(peak_, used_);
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
