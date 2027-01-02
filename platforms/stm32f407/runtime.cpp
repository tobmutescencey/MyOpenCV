#include <cstddef>
#include <cstdint>
#include <cerrno>

extern "C" {
extern char _heap, _heap_end;
void _init() {}
void _fini() {}
void *__dso_handle = nullptr;

// Newlib 的堆与栈分别限长。堆扩展次数不能代替分配次数。
void *_sbrk(std::ptrdiff_t increment) {
    static auto cursor = reinterpret_cast<uintptr_t>(&_heap);
    const auto next = cursor + increment;
    if (next < reinterpret_cast<uintptr_t>(&_heap) ||
        next > reinterpret_cast<uintptr_t>(&_heap_end)) {
        errno = ENOMEM;
        return reinterpret_cast<void *>(-1);
    }
    const auto previous = cursor;
    cursor = next;
    return reinterpret_cast<void *>(previous);
}
}
