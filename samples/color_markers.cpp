#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mycv/mycv.hpp>

using namespace mycv;

int main() {
    constexpr Size size{320, 240};
    ColorMarkerOptions options;
    options.range = {170, 10, 100, 255, 80, 255};
    options.lighting = {16, 20, 0};
    options.shape = MarkerShape::Circle;
    options.maxPixels = 1200;
    ComponentOptions base;
    base.minPixels = options.minPixels;
    base.excludeBorder = true;
    base.mode = ComponentMode::Centroid;
    std::vector<uint8_t> buffer(colorMarkerWorkspaceBytes(size, options));
    Workspace workspace(buffer.data(), buffer.size());
    std::vector<GeometricMarker> markers;
    markers.reserve(8);
    std::vector<double> times, combined;
    // 只在启动时提供一次粗略位置，不再使用逐帧真值做关联。
    auto selected = options;
    selected.maxAspect = 1.05;
    selected.circleAnisotropyLimit = .013;
    MarkerPipeline pipeline(MarkerDetector(size, selected, {8}),
                            MarkerTracker(MarkerShape::Circle, {40, 60}),
                            {true, std::chrono::milliseconds(5)});
    int late = 0, overflow = 0;
    std::size_t peak = 0;
    int reacquired = 0, lost = 0;
    int tp[5]{}, fp[5]{}, targets = 0;
    for (int i = 0; i < 120; ++i) {
        Mat frame(size.height, size.width, U8C3, Scalar(60, 40, 25));
        Point center{30 + i * 2, 55};
        bool visible = i % 5 != 0;
        targets += visible;
        Scalar red(15, 20, 210);
        if (visible) circle(frame, center, 10 + i % 9, red, -1);
        rectangle(frame, {15, 130}, {44, 159}, red, -1);
        rectangle(frame, {70, 130}, {130, 141}, red, -1);
        circle(frame, {180, 145}, 25, red, -1);
        circle(frame, {250, 145}, 14, Scalar(210, 20, 15), -1);
        // 略扁的同色椭圆，用于检查放宽圆形容差的代价。
        for (int y = -14; y <= 14; ++y)
            for (int x = -15; x <= 15; ++x)
                if (x * x * 196 + y * y * 225 <= 225 * 196) {
                    auto p = frame.ptr(200 + y) + 3 * (70 + x);
                    p[0] = 15;
                    p[1] = 20;
                    p[2] = 210;
                }
        if (i % 10 == 0) circle(frame, {280, 200}, 14, red, -1);
        for (int y = 0; y < frame.rows; ++y) {
            auto p = frame.ptr(y);
            for (int x = 0; x < frame.cols; ++x) {
                int gain = 15 + 85 * x / (frame.cols - 1);
                for (int c = 0; c < 3; ++c, ++p)
                    *p = uint8_t(*p * gain / 100);
            }
        }
        bool matched[5]{};
        auto score = [&](int method, double x, double y) {
            if (visible && !matched[method] && std::hypot(x - center.x, y - center.y) <= 2) {
                ++tp[method];
                matched[method] = true;
            } else
                ++fp[method];
        };
        auto mask = hsvMask(frame, options.range, options.lighting);
        for (auto &r : analyzeComponents(mask, base))
            score(0, r.cx, r.cy);
        options.maxAspect = 1.2;
        options.circleAnisotropyLimit = .012;
        detectColorMarkers(frame, markers, workspace, options);
        for (auto &m : markers)
            score(1, m.center.x, m.center.y);
        options.circleAnisotropyLimit = .013;
        detectColorMarkers(frame, markers, workspace, options);
        for (auto &m : markers)
            score(2, m.center.x, m.center.y);
        auto report = pipeline.run(frame, [&](const MarkerObservation &obs) {
            lost += obs.state == TrackState::Lost;
            reacquired += obs.state == TrackState::Reacquired;
            if (obs.marker) score(4, obs.marker->center.x, obs.marker->center.y);
        });
        late += report.late;
        overflow += report.overflow;
        peak = std::max(peak, report.workspacePeak);
        combined.push_back((report.detection + report.tracking).count() / 1e6);
        times.push_back(report.detection.count() / 1e6);
        for (auto &m : pipeline.detector().lastMarkers())
            score(3, m.center.x, m.center.y);
    }
    const char *names[]{"color", "default", "adjusted", "aspect", "tracking"};
    for (int i = 0; i < 5; ++i)
        std::printf("%s TP=%d FP=%d FN=%d\n", names[i], tp[i], fp[i], targets - tp[i]);
    std::sort(combined.begin(), combined.end());
    std::printf("lost=%d reacquired=%d detection+tracking P95=%.3f ms\n", lost, reacquired,
                combined[113]);
    std::sort(times.begin(), times.end());
    std::printf("geometry P95=%.3f ms, workspace peak=%zu B, buffers=%zu B\n", times[113], peak,
                pipeline.detector().reservedBytes());
    std::printf("overflow=%d over 5 ms (including output)=%d\n", overflow, late);
}
