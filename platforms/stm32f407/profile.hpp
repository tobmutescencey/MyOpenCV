#pragma once
#include <cstdint>

namespace profile {
enum Part { Input, Gray, Gaussian, Threshold, Erode, Dilate, Callback, Count };
inline uint32_t ticks[Count]{};

inline uint32_t now() {
    asm volatile("" ::: "memory");
    auto value = *reinterpret_cast<volatile uint32_t *>(0xe0001004);
    asm volatile("" ::: "memory");
    return value;
}

struct Timer {
    Part part;
    uint32_t start = now();
    ~Timer() { ticks[part] += now() - start; }
};
} // namespace profile
