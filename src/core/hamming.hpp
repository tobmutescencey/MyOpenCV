#pragma once
#include <cstddef>
#include <cstdint>

namespace mycv::detail {
// 用固定查找表统计每个字节的置位数，支持任意对齐的 ROI。
inline uint64_t hamming(const uint8_t *a, const uint8_t *b, int bytes) {
    constexpr uint8_t bits[] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
    uint64_t total = 0;
    for (int i = 0; i < bytes; ++i) {
        int v = b ? a[i] ^ b[i] : a[i];
        total += bits[v & 15] + bits[v >> 4];
    }
    return total;
}
} // namespace mycv::detail
