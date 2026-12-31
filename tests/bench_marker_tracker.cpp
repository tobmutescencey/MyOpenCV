#include "marker_scene.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>

using namespace mycv;
using marker_scene::Scene;

static void benchmark(Size size, int gap, bool occlusion, MarkerTrackerOptions options = {}) {
    Scene scene(size);
    scene.tracker = MarkerTracker(MarkerShape::Circle, scene.seed(), options);
    std::array<double, Scene::frames> ms{};
    int correct = 0, wrong = 0, missed = 0, silent = 0, recovered = 0, longest = 0, run = 0;
    scene.draw(0, gap);
    for (int i = 0; i < 5; ++i)
        scene.process();
    scene.tracker.reset(scene.seed());
    for (int i = 0; i < scene.frames; ++i) {
        bool visible = !occlusion || i < 28 || i > 34;
        auto target = scene.draw(i, gap, visible);
        auto start = std::chrono::steady_clock::now();
        auto result = scene.process();
        auto duration = std::chrono::steady_clock::now() - start;
        ms[i] = std::chrono::duration<double, std::milli>(duration).count();
        if (!result.marker) {
            if (visible)
                ++missed;
            else
                ++silent;
            longest = std::max(longest, ++run);
            continue;
        }
        run = 0;
        auto p = result.marker->center;
        if (visible && std::hypot(p.x - target.x, p.y - target.y) <= 2) {
            ++correct;
            if (result.state == TrackState::Reacquired) ++recovered;
        } else
            ++wrong;
    }
    std::sort(ms.begin(), ms.end());
    std::printf(
        "%dx%d gap=%d hide=%d radius=%.0f misses=%d P50=%.3f P95=%.3f workspace=%zu/%zu correct=%d "
        "wrong=%d missed=%d silent=%d recovered=%d longestLost=%d\n",
        size.width, size.height, gap, int(occlusion), options.radius, options.maxMisses, ms[30],
        ms[57], scene.workspace.peakBytes(), scene.storage.size(), correct, wrong, missed, silent,
        recovered, longest);
}

int main() {
    for (Size size : {Size{640, 480}, Size{1280, 720}, Size{1920, 1080}})
        benchmark(size, 16, false);
    benchmark({640, 480}, 32, false);
    benchmark({640, 480}, 0, false);
    benchmark({640, 480}, 0, true);
    benchmark({640, 480}, 0, true, {24, 2, 7});
    benchmark({640, 480}, 0, true, {8, 2, 5});
    benchmark({640, 480}, 0, true, {8, 2, 7});
}
