#pragma once
#include <cstddef>

namespace mycv::detail {
// 仅在 MYCV_MEMORY_STATS 构建中提供。并行任务结束后读取进程级统计。
struct BufferStats {
    std::size_t allocations, liveBytes, peakBytes;
};
BufferStats bufferStats();
// 从当前存活字节重新计峰值。只在没有并发分配或释放的测量边界调用。
void resetBufferPeak();

// 最近一次选点的向量容量，按当前线程记录。不含扩容时短暂共存的旧块。
struct CornerStats {
    std::size_t candidateBytes, gridBytes;
};
CornerStats cornerStats();
} // namespace mycv::detail
