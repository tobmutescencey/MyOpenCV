#include "marker_scene.hpp"
#include "perception_scene.hpp"
#include <algorithm>
#include <chrono>
#include <map>
#include <string>

using namespace mycv;
using Samples = std::vector<double>;

template <class F> static double timeMs(F run) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    run();
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static void report(const char *name, Size size, Samples &ms) {
    std::sort(ms.begin(), ms.end());
    auto percentile = [&](size_t p) { return ms[(ms.size() * p + 99) / 100 - 1]; };
    std::printf("%s,%dx%d,%zu,%.6f,%.6f\n", name, size.width, size.height, ms.size(),
                percentile(50), percentile(95));
}

static void compare(Size size) {
    marker_scene::Scene scene(size);
    MarkerPipeline pipeline(MarkerDetector(size, scene.options, {2}), scene.tracker);
    Samples direct, composed, difference;
    for (int pass = -1; pass < 4; ++pass) {
        scene.tracker.reset(scene.seed());
        pipeline.tracker().reset(scene.seed());
        for (int i = 0; i < scene.frames; ++i) {
            scene.draw(i, 16);
            MarkerObservation a{}, b{};
            double ta, tb;
            auto first = [&] { ta = timeMs([&] { a = scene.process(); }); };
            auto second = [&] { tb = timeMs([&] { b = pipeline.run(scene.image).observation; }); };
            // 交换先后顺序，避免同一条路径总是读到热缓存。
            if ((i + pass) % 2) {
                first();
                second();
            } else {
                second();
                first();
            }
            CHECK(a.state == b.state && a.marker.has_value() == b.marker.has_value());
            if (pass < 0) continue;
            direct.push_back(ta);
            composed.push_back(tb);
            difference.push_back(tb - ta);
        }
    }
    report("direct", size, direct);
    report("pipeline", size, composed);
    report("paired_delta", size, difference);
}

int main() {
    std::puts("case,size,n,p50_ms,p95_ms");
    for (bool texture : {false, true}) {
        std::map<std::string, Samples> phases;
        for (int i = -2; i < 40; ++i) {
            perception_scene::replay(texture, [&](const char *phase, const Mat &, auto run) {
                double elapsed = timeMs(run);
                if (i >= 0) phases[phase].push_back(elapsed);
            });
        }
        for (auto &[phase, samples] : phases)
            report(((texture ? "texture_" : "color_") + phase).c_str(), {320, 240}, samples);
    }
    for (Size size : {Size{640, 480}, Size{1280, 720}, Size{1920, 1080}}) compare(size);
    return testResult("bench_perception");
}
