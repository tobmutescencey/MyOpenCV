#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <mycv/mycv.hpp>
#include <string_view>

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
    bool bench = false;
    int device = 0;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--bench") {
            bench = true;
        } else if (arg == "--device" && i + 1 < argc) {
            device = std::stoi(argv[++i]);
        } else {
            std::cerr << "Usage: sample_capture [--bench] [--device N]\n";
            return 2;
        }
    }
    mycv::VideoCapture cap(device, 640, 480, bench ? 30 : 0);
    if (!cap.isOpened()) {
        std::cerr << "无法打开 /dev/video" << device
                  << "，请检查设备节点（ls /dev/v4l/by-id/）、访问权限和采集格式\n";
        return 1;
    }
    std::cout << cap.width() << " x " << cap.height() << ", FPS = " << cap.fps() << '\n';
    if (bench) return benchmark(cap);
    mycv::Mat frame;
    for (int i = 0; i < 30; ++i) {
        if (!cap.read(frame)) {
            std::cerr << "读取第 " << i + 1 << " 帧失败\n";
            return 1;
        }
    }
    mycv::imwrite("capture.ppm", frame);
}
