#include <cstddef>
#include <cstdint>

// One counter per phase. Count at the C allocator boundary so new -> malloc
// is a single request. The linker wraps the allocation entry points below.
extern "C" {
volatile uint32_t heapAudit[6] __attribute__((section(".audit")));
volatile uint32_t heapPhase;

#ifdef PROBE_NO_HEAP
[[noreturn]] void probeStop(uint32_t status);
#define GUARD(name, args, call)                              \
    void *__wrap_##name args {                               \
        ++heapAudit[heapPhase];                              \
        probeStop(0x80 + heapPhase);                         \
    }
#else
#define GUARD(name, args, call)                              \
    void *__real_##name args;                                \
    void *__wrap_##name args {                               \
        ++heapAudit[heapPhase];                              \
        return __real_##name call;                           \
    }
#endif
GUARD(malloc, (size_t n), (n))
GUARD(calloc, (size_t n, size_t size), (n, size))
GUARD(realloc, (void *p, size_t n), (p, n))
GUARD(memalign, (size_t a, size_t n), (a, n))
GUARD(aligned_alloc, (size_t a, size_t n), (a, n))
#ifdef PROBE_NO_HEAP
GUARD(_malloc_r, (void *, size_t), ())
GUARD(_calloc_r, (void *, size_t, size_t), ())
GUARD(_realloc_r, (void *, void *, size_t), ())
GUARD(_memalign_r, (void *, size_t, size_t), ())
#endif
#undef GUARD
}

#ifdef PROBE_NO_HEAP
// libstdc++ is built with exceptions even for -fno-exceptions clients.
extern "C" {
[[noreturn]] void __wrap__ZSt20__throw_length_errorPKc(const char *) { probeStop(0xa0 + heapPhase); }
[[noreturn]] void __wrap__ZSt24__throw_out_of_range_fmtPKcz(const char *, ...) {
    probeStop(0xa0 + heapPhase);
}
[[noreturn]] void __wrap__ZSt28__throw_bad_array_new_lengthv() { probeStop(0xa0 + heapPhase); }
[[noreturn]] void __wrap__ZSt17__throw_bad_allocv() { probeStop(0xa0 + heapPhase); }
[[noreturn]] void __wrap__ZSt9terminatev() { probeStop(0xa0 + heapPhase); }
[[noreturn]] void *__wrap___cxa_allocate_exception(size_t) { probeStop(0xa0 + heapPhase); }
[[noreturn]] void __wrap___cxa_free_exception(void *) { probeStop(0xa0 + heapPhase); }
void __wrap_free(void *p) {
    if (p) probeStop(0xb0 + heapPhase);
}
}
#include <new>
void *operator new(size_t n) { return __wrap_malloc(n); }
void *operator new[](size_t n) { return __wrap_malloc(n); }
void *operator new(size_t n, std::align_val_t) { return __wrap_malloc(n); }
void *operator new[](size_t n, std::align_val_t) { return __wrap_malloc(n); }
#endif
