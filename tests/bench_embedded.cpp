// Linux: bound the worker stack and workspaces, or exercise a real camera without saving frames.
#include "allocation_counter.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mycv/mycv.hpp>
#include <ucontext.h>
#include <vector>

namespace {
using namespace mycv;
constexpr Size size{640, 480};
constexpr size_t poolBytes = 48 * 1024, stackBytes = 80 * 1024;
alignas(64) std::byte storage[stackBytes + poolBytes];
constexpr int frames = 3600;
using Samples = std::vector<double>;

void report(const char *label, Samples &values) {
    std::sort(values.begin(), values.end());
    std::printf("%s ms P50 %.3f P95 %.3f P99 %.3f max %.3f\n", label, values[frames / 2 - 1],
                values[frames * 95 / 100 - 1], values[frames * 99 / 100 - 1], values.back());
}

struct Result {
    size_t count = 0;
    double cx = 0, cy = 0;
};

int run(bool camera) {
    using S = GraphStep;
    const ImageGraphPlan graph(size, std::array{S::gray(), S::gaussian3(0), S::binary(1, 100),
                                               S::erode3(2), S::dilate3(3)}, {4});
    ComponentOptions options;
    options.mode = ComponentMode::Centroid;
    auto bytes = graph.streamRequirements().workspaceBytes;
    const auto cc = componentStreamWorkspaceBytes(size, options);
    if (bytes > poolBytes || cc > poolBytes - bytes) return 1;
    Workspace graphWork(storage + stackBytes, bytes), componentWork(storage + stackBytes + bytes, cc);
    Result result;
    auto collect = [](const ComponentStats &stats, void *context) {
        auto &out = *static_cast<Result *>(context);
        ++out.count;
        out.cx = stats.cx;
        out.cy = stats.cy;
    };
    ComponentStream components(size, componentWork, collect, &result, options);
    auto forward = [](size_t, int, const uint8_t *row, size_t width, void *context) {
        static_cast<ComponentStream *>(context)->pushRow(row, width);
    };
    auto stream = graph.makeGraphStream(graphWork, forward, &components);
    std::printf("workspace graph %zu/%zu components %zu/%zu (peak/budget B)\n",
                graphWork.peakBytes(), bytes, componentWork.peakBytes(), cc);
    if (!camera) {
        std::array<uint8_t, 640 * 3> lines[2]{};
        const auto start = allocation_counter::calls.load();
        for (int i = 0; i < 1000; ++i) {
            result = {};
            stream.reset();
            components.reset();
            const int x = 10 + i % 480;
            for (int y = 0; y < size.height; ++y) {
                auto &line = lines[y % 2];
                line.fill(0);
                if (y >= 120 && y < 200) std::memset(line.data() + x * 3, 255, 120 * 3);
                stream.pushRow(line.data(), line.size());
            }
            stream.finish();
            components.finish();
            if (result.count != 1 || result.cx != x + 59.5 || result.cy != 159.5) return 2;
        }
        const auto calls = allocation_counter::calls.load() - start;
        std::printf("1000 moving rectangles, exact centroids, execution new calls %zu\n", calls);
        return calls ? 3 : 0;
    }

    // Camera capture owns a full BGR frame and timing arrays outside the synthetic budget.
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    VideoCapture cap(0, size.width, size.height, 30);
    if (!cap.isOpened() || cap.width() != size.width || cap.height() != size.height) return 4;
    Samples gaps(frames), work(frames);
    Mat frame;
    Clock::time_point previous{};
    double elapsed = 0;
    size_t slow = 0, allocations = 0, count = 0;
    for (int i = -10; i < frames; ++i) {
        if (!cap.read(frame)) return 5;
        const auto received = Clock::now();
        const auto start = allocation_counter::calls.load();
        result = {};
        stream.reset();
        components.reset();
        stream.pushRows(ConstImageView(frame));
        stream.finish();
        components.finish();
        const auto done = Clock::now();
        if (i >= 0) {
            allocations += allocation_counter::calls.load() - start;
            count += result.count;
            elapsed += gaps[i] = Ms(received - previous).count();
            work[i] = Ms(done - received).count();
            if (cap.fps() > 0 && gaps[i] > 1500 / cap.fps()) ++slow;
        }
        previous = received;
    }
    std::printf("%d frames, %.3f s, nominal %.3f measured %.3f FPS, gaps >1.5 periods %zu, "
                "processing new calls %zu, components %zu\n",
                frames, elapsed / 1000, cap.fps(), frames * 1000 / elapsed, slow, allocations, count);
    report("interval", gaps);
    report("processing", work);
    return 0;
}

int status = 8;
void worker() {
    try {
        status = run(false);
    } catch (...) {
        status = 6;
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--camera")) return run(true);
    if (argc != 1) return 7;
    std::memset(storage, 0xa5, stackBytes);
    // The Pi Linux pthread minimum alone can reach 128 KiB. Use a dedicated execution
    // stack instead. The host context and test harness stay outside the worker budget.
    ucontext_t host{}, task{};
    if (getcontext(&task)) return 8;
    task.uc_stack.ss_sp = storage;
    task.uc_stack.ss_size = stackBytes;
    task.uc_stack.ss_flags = 0;
    task.uc_link = &host;
    makecontext(&task, worker, 0);
    if (swapcontext(&host, &task)) return 8;
    size_t clean = 0;
    while (clean < stackBytes && storage[clean] == std::byte{0xa5}) ++clean;
    std::printf("pool %zu B, execution stack %zu B, touched stack region ~%zu B\n",
                poolBytes, stackBytes, stackBytes - clean);
    return clean ? status : 9;
}
