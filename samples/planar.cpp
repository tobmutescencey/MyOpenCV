#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mycv/features2d/planar.hpp>
#include <random>
#ifdef MYCV_MEMORY_STATS
#include "../src/core/memory_stats.hpp"
#endif

int main() {
    using namespace mycv;
    std::mt19937 rng(440);
    Mat pattern(192, 240, U8C1), scene(288, 400, U8C1);
    for (auto p : {&pattern, &scene})
        for (int y = 0; y < p->rows; ++y)
            for (int x = 0; x < p->cols; ++x)
                p->ptr(y)[x] = uint8_t(rng());
    auto target = scene.roi({53, 47, 240, 192});
    pattern.copyTo(target);
    target.roi({160, 0, 80, 192}).setTo(110);
    PlanarTemplate model(pattern);
    PlanarMatch result;
    for (int i = 0; i < 3; ++i)
        if (!model.match(scene, result)) return 1;
    double ms[20];
    using Clock = std::chrono::steady_clock;
    for (auto &time : ms) {
        auto start = Clock::now();
        if (!model.match(scene, result)) return 1;
        time = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(ms, ms + 20);
    std::printf("inliers=%d/%d coverage=%.3f P50=%.3f ms P95=%.3f ms\n", result.inliers,
                result.matches, result.coverage, ms[9], ms[18]);
    for (auto p : result.corners)
        std::printf("(%.2f, %.2f)\n", p.x, p.y);
#ifdef MYCV_MEMORY_STATS
    detail::resetBufferPeak();
    auto before = detail::bufferStats();
    if (!model.match(scene, result)) return 1;
    auto after = detail::bufferStats();
    std::printf("Mat allocations=%zu peak delta=%zu B\n", after.allocations - before.allocations,
                after.peakBytes - before.liveBytes);
#endif
}
