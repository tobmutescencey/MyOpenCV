#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <mycv/mycv.hpp>
#include <string_view>

static int trackMarkers(mycv::VideoCapture &cap) {
    using namespace mycv;
    using Clock = std::chrono::steady_clock;
    using Millis = std::chrono::duration<double, std::milli>;
    constexpr int count = 300;
    ColorMarkerOptions options;
    options.range = {170, 10, 100, 255, 80, 255};
    options.shape = MarkerShape::Circle;
    MarkerDetector detector(Size{cap.width(), cap.height()}, options);
    MarkerTracker tracker(MarkerShape::Circle, {});
    bool seeded = false;
    int detected = 0, tracked = 0, recovered = 0, overflow = 0;
    std::array<double, count> times{};
    std::optional<Point2f> lastCenter;
    Mat frame;
    const auto start = Clock::now();
    for (int i = 0; i < count; ++i) {
        if (!cap.read(frame)) {
            std::cerr << "读取第 " << i + 1 << " 帧失败\n";
            return 1;
        }
        const auto received = Clock::now();
        auto batch = detector.detect(frame);
        detected += batch.total > 0;
        const bool truncated = batch.total > batch.markers.size();
        overflow += truncated;
        if (!seeded && batch.total == 1) {
            tracker.reset(batch.markers.front().center);
            seeded = true;
        }
        if (seeded) {
            static const std::vector<GeometricMarker> empty;
            const auto observation = tracker.update(truncated ? empty : batch.markers);
            if (observation.marker) {
                ++tracked;
                recovered += observation.state == TrackState::Reacquired;
                lastCenter = observation.marker->center;
            }
        }
        times[i] = Millis(Clock::now() - received).count();
    }
    const double elapsed = Millis(Clock::now() - start).count();
    std::sort(times.begin(), times.end());
    std::cout << "frames=" << count << " FPS=" << 1000 * count / elapsed
              << " detection+tracking P95 (ms)=" << times[count * 95 / 100 - 1]
              << " detected=" << detected << " tracked=" << tracked << " reacquired=" << recovered
              << " overflow=" << overflow << " expired=" << tracker.expired() << '\n';
    if (lastCenter) std::cout << "last center=" << lastCenter->x << ',' << lastCenter->y << '\n';
    return 0;
}

// 以 read 返回时刻统计应用收到的帧间隔，不推断驱动层丢帧。
static int benchmark(mycv::VideoCapture &cap) {
    using Clock = std::chrono::steady_clock;
    using Millis = std::chrono::duration<double, std::milli>;
    constexpr int count = 300;
    std::array<double, count> intervals{}, conversion{};
    mycv::Mat frame, gray;
    Clock::time_point previous;
    double total = 0;
    int gaps = 0;
    for (int i = -10; i < count; ++i) {
        if (!cap.read(frame)) {
            std::cerr << "读取第 " << i + 11 << " 帧失败\n";
            return 1;
        }
        auto received = Clock::now();
        mycv::cvtColor(frame, gray, mycv::COLOR_BGR2GRAY);
        auto done = Clock::now();
        if (i >= 0) {
            intervals[i] = Millis(received - previous).count();
            conversion[i] = Millis(done - received).count();
            total += intervals[i];
            if (cap.fps() > 0 && intervals[i] > 1500 / cap.fps()) ++gaps;
        }
        previous = received;
    }
    auto report = [](const char *name, auto &times) {
        std::sort(times.begin(), times.end());
        std::cout << name << " (ms) P50=" << times[count / 2 - 1]
                  << " P95=" << times[count * 95 / 100 - 1] << " max=" << times.back() << '\n';
    };
    std::cout << "frames=" << count << " measured FPS=" << 1000 * count / total << '\n';
    if (cap.fps() > 0) std::cout << "intervals > 1.5 periods=" << gaps << '\n';
    report("interval", intervals);
    report("BGR to gray", conversion);
    return 0;
}

int main(int argc, char **argv) {
    bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    bool track = argc == 2 && std::string_view(argv[1]) == "--track-red";
    if (argc != 1 && !bench && !track) {
        std::cerr << "Usage: sample_capture [--bench | --track-red]\n";
        return 2;
    }
    mycv::VideoCapture cap(0, 640, 480, (bench || track) ? 30 : 0);
    if (!cap.isOpened()) {
        std::cerr << "无法打开 /dev/video0，请检查设备、访问权限和采集格式\n";
        return 1;
    }
    std::cout << cap.width() << " x " << cap.height() << ", FPS = " << cap.fps() << '\n';
    if (bench) return benchmark(cap);
    if (track) return trackMarkers(cap);
    mycv::Mat frame;
    for (int i = 0; i < 30; ++i) {
        if (!cap.read(frame)) {
            std::cerr << "读取第 " << i + 1 << " 帧失败\n";
            return 1;
        }
    }
    mycv::imwrite("capture.ppm", frame);
}
