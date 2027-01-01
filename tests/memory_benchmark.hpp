#pragma once
#include "../src/core/memory_stats.hpp"
#include "allocation_counter.hpp"
#include "test_utils.hpp"
#include <cstdio>
#include <vector>

namespace memory_benchmark {
using namespace mycv;
using namespace allocation_counter;

// 每个场景只保留它自己的输入、输出和状态。Mat 计数是总计的子集。
inline size_t baseline;
template <class F> void measure(const char *name, const Mat &src, F run) {
    const size_t start = live.load();
    auto before = detail::bufferStats();
    detail::resetBufferPeak();
    peak = start;
    calls = requested = 0;
    run();
    auto after = detail::bufferStats();
    const size_t end = live.load(), high = peak.load();
    CHECK(high >= start && high >= end);
    CHECK(high - baseline >= after.peakBytes);
    CHECK(calls >= after.allocations - before.allocations);
    std::printf("%s,%dx%d,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", name, src.cols, src.rows,
                start - baseline, high - baseline, end - baseline, high - start, calls.load(),
                requested.load(), before.liveBytes, after.peakBytes,
                after.allocations - before.allocations);
}

inline void begin() {
    std::puts("case,size,start_bytes,peak_bytes,end_bytes,above_start,allocations,requested_bytes,"
              "mat_start,mat_peak,mat_allocations");
    baseline = live.load();
    {
        Mat m(8, 16, U8C1);
        auto held = live.load();
        CHECK(held >= baseline + 128);
        std::vector<uint8_t> bytes(512);
        CHECK(live >= held + 512);
    }
}
} // namespace memory_benchmark
