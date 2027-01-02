#include "../tests/allocation_counter.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mycv/graph/image_graph.hpp>
#include <vector>

using namespace mycv;
using Step = GraphStep;
using Clock = std::chrono::steady_clock;
constexpr Size size{320, 240};
constexpr size_t capacity = 64 * 1024;
constexpr auto policy = GraphRowPolicy::MIN_COST;
constexpr auto source = GraySource::BGR888;
constexpr int trials = 200, warmup = 20;

static double micros(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

// 以一级高斯为基线，比较追加普通高斯与追加融合阈值的高斯所增加的耗时。
// 三条流水线均逐行交付单个输出，回调不拷贝数据。
static GraphCostModel calibrate(const Mat &input, std::vector<uint8_t> &arena) {
    const ImageGraphPlan base(size, std::array{Step::gray(), Step::gaussian3(0)}, {1});
    const ImageGraphPlan plain(size, std::array{Step::gray(), Step::gaussian3(0),
                                                Step::gaussian3(1)}, {2});
    const ImageGraphPlan fused(size, std::array{Step::gray(), Step::gaussian3(0),
                                                Step::gaussian3(1), Step::binary(2, 110)}, {3});
    std::array<std::array<double, trials>, 3> times{};
    auto discard = [](size_t, int, const uint8_t *, size_t, void *) {};
    auto run = [&](const auto &graph) {
        graph.runRows(input, arena.data(), capacity, discard, nullptr, source,
                      GraphRowPolicy::STREAM_ONLY);
    };
    for (int i = -warmup; i < trials; ++i)
        for (int j = 0; j < 3; ++j) {
            const int k = (i + warmup + j) % 3;
            auto start = Clock::now();
            if (k == 0) run(base);
            if (k == 1) run(plain);
            if (k == 2) run(fused);
            if (i >= 0) times[k][i] = micros(start);
        }
    for (auto &t : times)
        std::sort(t.begin(), t.end());
    GraphCostModel model;
    const double a = times[0][99], b = times[1][99], c = times[2][99];
    if (b > a && c > a) model.gaussianBinary = model.gaussian * (c - a) / (b - a);
    std::printf("calibration p50_us base=%.2f plain=%.2f fused=%.2f gaussianBinary=%.3f %s\n",
                a, b, c, model.gaussianBinary, b > a && c > a ? "local" : "fallback");
    return model;
}

int main() {
    Mat input(size.height, size.width, U8C3);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width * 3; ++x)
            input.ptr(y)[x] = uint8_t(x * 13 + y * 31);
    std::vector<uint8_t> arena(capacity);
    const auto model = calibrate(input, arena);
    const std::array steps{Step::gray(), Step::gaussian3(0), Step::binary(1, 100),
                           Step::gray(), Step::gaussian3(3), Step::binary(4, 150)};
    using Graph = ImageGraphPlan<6>;
    const auto outputs = {size_t{2}, size_t{5}};
    const Graph original(size, steps, outputs);
    const Graph shared(size, Graph::eliminateCommonSubexpressions(steps, outputs), outputs);
    const auto fusion = Graph::optimizeFusion(size, steps, outputs, capacity, source, model,
                                              PlanningStrategy::FirstFit, false);
    const auto start = Clock::now();
    const auto selected = Graph::optimizeFusion(size, steps, outputs, capacity, source, model);
    const double planning = micros(start);
    const std::array graphs{original, fusion, shared, selected};
    const char *names[]{"original", "fusion", "cse", "optimized"};
    auto smooth = gaussianBlur(cvtColor(input, COLOR_BGR2GRAY), {3, 3});
    const Mat ref[]{threshold(smooth, 100, 255, THRESH_BINARY),
                    threshold(smooth, 150, 255, THRESH_BINARY)};
    struct Sink {
        Mat images[2]{Mat(size.height, size.width, U8C1), Mat(size.height, size.width, U8C1)};
        int rows[2]{};
    } sink;
    auto copy = [](size_t id, int y, const uint8_t *row, size_t bytes, void *ctx) {
        auto &s = *static_cast<Sink *>(ctx);
        const int k = id == 2 ? 0 : 1;
        MYCV_ASSERT((id == 2 || id == 5) && bytes == size.width && y == s.rows[k]);
        ++s.rows[k];
        std::memcpy(s.images[k].ptr(y), row, bytes);
    };
    std::array<std::array<double, trials>, 4> times{};
    size_t allocations[4]{};
    for (int i = -warmup; i < trials; ++i)
        for (int j = 0; j < 4; ++j) {
            const int k = (i + warmup + j) % 4;
            sink.rows[0] = sink.rows[1] = 0;
            const auto before = allocation_counter::calls.load();
            const auto begin = Clock::now();
            graphs[k].runRows(input, arena.data(), capacity, copy, &sink, source, policy, model);
            const auto elapsed = micros(begin);
            allocations[k] += allocation_counter::calls.load() - before;
            if (i >= 0) times[k][i] = elapsed;
            for (int n = 0; n < 2; ++n) {
                if (sink.rows[n] != size.height) return 1;
                for (int y = 0; y < size.height; ++y)
                    if (std::memcmp(ref[n].ptr(y), sink.images[n].ptr(y), size.width)) return 1;
            }
        }
    for (int k = 0; k < 4; ++k) {
        auto &t = times[k];
        std::sort(t.begin(), t.end());
        const auto p = graphs[k].planRows(capacity, source, policy, model);
        std::printf("%s score=%.0f arena=%zu new=%zu error=0 us p50=%.2f p95=%.2f p99=%.2f\n",
                    names[k], p.cost.total(), p.resources.arenaBytes, allocations[k], t[99],
                    t[189], t[197]);
    }
    const double best = std::min({times[0][99], times[1][99], times[2][99], times[3][99]});
    std::printf("planning_us=%.2f p50_reduction=%.2f%% tested_regret=%.2f%%\n", planning,
                100 * (1 - times[3][99] / times[0][99]), 100 * (times[3][99] / best - 1));
}
