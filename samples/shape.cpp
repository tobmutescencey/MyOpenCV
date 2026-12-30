#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mycv/imgproc/shape_match.hpp>
#ifdef MYCV_MEMORY_STATS
#include "../src/core/memory_stats.hpp"
#endif

int main() {
    using namespace mycv;
    Mat pattern(33, 37, U8C1, 20);
    pattern.roi({5, 5, 9, 23}).setTo(210);
    pattern.roi({5, 20, 26, 8}).setTo(210);
    ShapeTemplate model(pattern);

    // 亮度偏移后逆时针旋转 90°，工件中心放在 (48, 34)。
    Mat image(72, 96, U8C1, 40);
    for (int y = 0; y < pattern.rows; ++y)
        for (int x = 0; x < pattern.cols; ++x)
            image.ptr(34 - (x - 18))[48 + (y - 16)] = pattern.ptr(y)[x] + 20;
    const std::vector<double> angles{-90, 0, 45, 90, 180}, scales{.8, 1, 1.2};
    ShapeMatch match{};
    for (int i = 0; i < 3; ++i)
        if (!model.match(image, angles, scales, match)) return 1;
    double ms[20];
    using Clock = std::chrono::steady_clock;
    for (auto &time : ms) {
        auto start = Clock::now();
        if (!model.match(image, angles, scales, match)) return 1;
        time = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(ms, ms + 20);
    std::printf("center=(%.3f,%.3f) angle=%g scale=%g score=%.4f P50=%.3f ms P95=%.3f ms\n",
                match.center.x, match.center.y, match.angle, match.scale, match.score, ms[9],
                ms[18]);
#ifdef MYCV_MEMORY_STATS
    detail::resetBufferPeak();
    auto before = detail::bufferStats();
    model.match(image, angles, scales, match);
    auto after = detail::bufferStats();
    std::printf("Mat allocations=%zu peak delta=%zu B\n", after.allocations - before.allocations,
                after.peakBytes - before.liveBytes);
#endif
}
