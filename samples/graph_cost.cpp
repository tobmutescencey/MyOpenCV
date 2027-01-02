#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mycv/graph/image_graph.hpp>
#include <vector>

using namespace mycv;
using Mode = GraphRowMode;
using Policy = GraphRowPolicy;
using Step = GraphStep;
constexpr auto source = GraySource::BGR888;

static const char *name(Mode mode) {
    switch (mode) {
    case Mode::FRAME: return "frame";
    case Mode::LINEAR_STREAM: return "linear";
    case Mode::GRAPH_STREAM: return "graph";
    case Mode::TILED: return "tiled";
    default: return "unsupported";
    }
}

static void report(const GraphRowPlan &plan, void *) {
    const auto &c = plan.cost;
    std::printf("%-6s %s arena=%6zu rows=%3zu tiles=%3zu compute=%.0f repeat=%.0f "
                "transfer=%.0f dispatch=%.0f cache=%.0f score=%.0f\n",
                name(plan.mode), plan.fits ? "fits" : "over", plan.resources.arenaBytes,
                plan.tileRows, c.tiles, c.compute, c.repeated, c.transfer, c.dispatch, c.cache,
                c.total());
}

template <size_t N>
static bool compare(const ImageGraphPlan<N> &graph, const Mat &input, size_t capacity) {
    const auto size = graph.outputSize(N - 1);
    std::vector<uint8_t> arena(capacity);
    std::array<Mat, 2> output{Mat(size.height, size.width, U8C1),
                              Mat(size.height, size.width, U8C1)};
    auto store = [](size_t, int y, const uint8_t *row, size_t bytes, void *ctx) {
        std::memcpy(static_cast<Mat *>(ctx)->ptr(y), row, bytes);
    };

    // 两种策略的计时均包含规划和相同的输出拷贝。
    constexpr int warmup = 20, trials = 200;
    std::array<std::array<double, trials>, 2> times{};
    constexpr Policy policies[]{Policy::PREFER_FRAME, Policy::MIN_COST};
    const auto baseline = graph.planRows(capacity, source, policies[0]);
    const auto selected = graph.planRows(capacity, source, policies[1], {}, report);
    if (!baseline.fits || !selected.fits) return false;
    const GraphRowPlan plans[]{baseline, selected};
    using Clock = std::chrono::steady_clock;
    for (int i = -warmup; i < trials; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int k = (i + warmup + j) % 2;
            const auto start = Clock::now();
            const auto plan = graph.runRows(input, arena.data(), capacity, store, &output[k],
                                            source, policies[k]);
            const auto elapsed = Clock::now() - start;
            if (plan.mode != plans[k].mode || plan.tileRows != plans[k].tileRows) return false;
            if (i >= 0) times[k][i] = std::chrono::duration<double, std::micro>(elapsed).count();
        }
        for (int y = 0; y < size.height; ++y)
            if (std::memcmp(output[0].ptr(y), output[1].ptr(y), size.width)) return false;
    }
    for (int k = 0; k < 2; ++k) {
        auto &t = times[k];
        std::sort(t.begin(), t.end());
        std::printf("%s %s rows=%zu measured us: p50=%.2f p95=%.2f p99=%.2f\n",
                    k ? "min_cost" : "prefer_frame", name(plans[k].mode), plans[k].tileRows,
                    t[99], t[189], t[197]);
    }

    return true;
}

int main() {
    constexpr Size size{320, 240};
    const ImageGraphPlan graph(size, std::array{Step::gray(), Step::gaussian3(0),
                                                Step::binary(1, 110), Step::erode3(2),
                                                Step::dilate3(3)}, {4});
    Mat input(size.height, size.width, U8C3);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width * 3; ++x)
            input.ptr(y)[x] = uint8_t(x * 13 + y * 31);
    if (!compare(graph, input, graph.layout().bytes())) return 1;

    const ImageGraphPlan pyramid(size, std::array{Step::pyrDownGray(), Step::blur(0, {5, 5})},
                                 {1});
    return compare(pyramid, input, 24 * 1024) ? 0 : 1;
}
