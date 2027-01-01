#include "allocation_counter.hpp"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>

namespace allocation_counter {
std::atomic<std::size_t> live{0}, peak{0}, calls{0}, requested{0};
}

namespace {
// 不在分配回调里创建容器。块头保留原地址和请求长度，统计不含块头和对齐填充。
struct Header {
    void *base;
    size_t bytes;
};
using namespace allocation_counter;

void *allocate(size_t n, size_t alignment) {
    alignment = std::max(alignment, alignof(Header));
    if (n > std::numeric_limits<size_t>::max() - sizeof(Header) - alignment) throw std::bad_alloc();
    size_t space = n + alignment;
    void *base = std::malloc(sizeof(Header) + space);
    if (!base) throw std::bad_alloc();
    void *ptr = static_cast<char *>(base) + sizeof(Header);
    std::align(alignment, std::max(n, size_t{1}), ptr, space);
    new (static_cast<char *>(ptr) - sizeof(Header)) Header{base, n};
    ++calls;
    requested += n;
    size_t current = (live += n);
    size_t old = peak.load();
    while (old < current && !peak.compare_exchange_weak(old, current)) {
    }
    return ptr;
}

void release(void *ptr) noexcept {
    if (!ptr) return;
    auto h = reinterpret_cast<Header *>(static_cast<char *>(ptr) - sizeof(Header));
    live -= h->bytes;
    std::free(h->base);
}
} // namespace

void *operator new(size_t n) { return allocate(n, __STDCPP_DEFAULT_NEW_ALIGNMENT__); }
void *operator new(size_t n, std::align_val_t a) { return allocate(n, size_t(a)); }
void *operator new[](size_t n) { return ::operator new(n); }
void *operator new[](size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete[](void *p) noexcept { release(p); }
void operator delete[](void *p, size_t) noexcept { release(p); }
void operator delete[](void *p, std::align_val_t) noexcept { release(p); }
void operator delete[](void *p, size_t, std::align_val_t) noexcept { release(p); }
void operator delete(void *p) noexcept { release(p); }
void operator delete(void *p, size_t) noexcept { release(p); }
void operator delete(void *p, std::align_val_t) noexcept { release(p); }
void operator delete(void *p, size_t, std::align_val_t) noexcept { release(p); }
