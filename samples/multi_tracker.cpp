#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mycv/imgproc/filter.hpp>
#include <mycv/video/multi_tracker.hpp>
#include <random>
#ifdef MYCV_MEMORY_STATS
#include "../src/core/memory_stats.hpp"
#endif

using namespace mycv;

int main() {
    std::mt19937 rng(464);
    Mat frame(160, 320, U8C1, 80), a(56, 64, U8C1), b(56, 64, U8C1);
    for (auto pattern : {&a, &b}) {
        for (int y = 0; y < pattern->rows; ++y)
            for (int x = 0; x < pattern->cols; ++x)
                pattern->ptr(y)[x] = uint8_t(rng());
        *pattern = blur(*pattern, {3, 3});
    }
    MultiTargetTracker manager;
    std::vector<double> times;
    int wrong = 0, lost = 0, recovered = 0;
#ifdef MYCV_MEMORY_STATS
    size_t peak = 0, allocations = 0;
#endif
    for (int i = 0; i <= 40; ++i) {
        frame.setTo(80);
        bool visible = i < 12 || i >= 20;
        Rect first{i < 12 ? 10 + 3 * i : 249 - 2 * (i - 20), 12, 64, 56};
        Rect second{230 - 3 * i, 90, 64, 56};
        auto bottom = frame.roi(second);
        b.copyTo(bottom);
        if (visible) {
            auto top = frame.roi(first);
            a.copyTo(top);
        }
        if (!i) {
            if (!manager.add(1, frame, first) || !manager.add(2, frame, second)) return 1;
            continue;
        }
#ifdef MYCV_MEMORY_STATS
        detail::resetBufferPeak();
        auto before = detail::bufferStats();
#endif
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        auto observations = manager.update(frame);
        times.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
#ifdef MYCV_MEMORY_STATS
        auto after = detail::bufferStats();
        peak = std::max(peak, after.peakBytes - before.liveBytes);
        allocations = std::max(allocations, after.allocations - before.allocations);
#endif
        for (const auto &o : observations) {
            bool present = o.id == 2 || visible;
            if (!o.track) {
                ++lost;
                wrong += present;
                continue;
            }
            auto box = o.id == 1 ? first : second;
            auto p = o.track->center;
            wrong += !present || std::hypot(p.x - box.x - 31.5, p.y - box.y - 27.5) > 1;
            if (o.state == TrackState::Reacquired) {
                ++recovered;
                std::printf("frame=%d reacquired id=%d center=(%.2f,%.2f)\n", i, o.id, p.x, p.y);
            }
        }
    }
    std::sort(times.begin(), times.end());
    std::printf("lost=%d recovered=%d wrong=%d P50=%.3f ms P95=%.3f ms\n", lost, recovered, wrong,
                times[19], times[37]);
#ifdef MYCV_MEMORY_STATS
    std::printf("max Mat allocations=%zu peak delta=%zu B\n", allocations, peak);
#endif
    return wrong || recovered != 1;
}
