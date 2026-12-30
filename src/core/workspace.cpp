#include <mycv/core/workspace.hpp>

namespace mycv {
void Workspace::release() noexcept {
    for (auto &block : blocks_)
        if (!block.used) block = {};
    allocations_ = 0;
}

std::size_t Workspace::reservedBytes() const noexcept {
    std::size_t total = 0;
    for (auto &block : blocks_) total += block.size;
    return total;
}

void *Workspace::do_allocate(std::size_t bytes, std::size_t alignment) {
    Block *fit = nullptr, *grow = nullptr;
    if (alignment <= alignof(std::max_align_t)) {
        // 优先最小的可用块。空间不足则替换最小的空闲块。
        for (auto &block : blocks_) {
            if (block.used) continue;
            if (!grow || block.size < grow->size) grow = &block;
            if (block.data && block.size >= bytes && (!fit || block.size < fit->size))
                fit = &block;
        }
    }
    if (!fit) {
        if (!grow) {
            auto p = std::pmr::new_delete_resource()->allocate(bytes, alignment);
            ++allocations_;
            return p;
        }
        grow->data.reset(new std::byte[bytes]);
        grow->size = bytes;
        ++allocations_;
        fit = grow;
    }
    fit->used = true;
    return fit->data.get();
}

void Workspace::do_deallocate(void *p, std::size_t bytes, std::size_t alignment) {
    for (auto &block : blocks_) {
        if (block.data.get() == p) {
            block.used = false;
            return;
        }
    }
    std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
}
} // namespace mycv
