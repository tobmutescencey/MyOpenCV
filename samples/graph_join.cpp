#include <array>
#include <cstdio>
#include <mycv/graph/image_graph.hpp>

int main() {
    using namespace mycv;
    using Step = GraphStep;
    constexpr Size size{640, 480};
    enum Node { Gray, Smooth, Difference, Count };
    const std::array steps{Step::gray(), Step::gaussian3(Gray), Step::subtract(Gray, Smooth)};
    const ImageGraphPlan graph(size, steps, {Difference});
    if (!graph.canStreamGraph()) return 1;
    const auto plan = graph.streamPlan();
    std::printf("%zu segments, full outputs arena %zu B, streaming workspace budget %zu B\n",
                plan.segments, graph.layout().bytes(), plan.workspaceBytes);

    alignas(64) static std::array<std::byte, 4096> storage;
    if (plan.workspaceBytes > storage.size()) return 1;
    Workspace work(storage.data(), storage.size());
    struct Stats {
        size_t rows = 0, sum = 0;
    };
    std::array<Stats, Count> stats{};
    auto collect = [](size_t node, int, const uint8_t *row, size_t width, void *context) {
        auto &out = static_cast<Stats *>(context)[node];
        ++out.rows;
        for (size_t x = 0; x < width; ++x)
            out.sum += row[x];
    };
    auto stream = graph.makeGraphStream(work, collect, stats.data());
    std::array<uint8_t, 3 * size.width> line;
    for (int y = 0; y < size.height; ++y) {
        for (size_t x = 0; x < line.size(); ++x)
            line[x] = uint8_t(x * 13 + y * 31);
        stream.pushRow(line.data(), line.size());
    }
    stream.finish();
    std::printf("workspace peak %zu B, graph object %zu B, stream object %zu B, input %zu B\n",
                work.peakBytes(), sizeof graph, sizeof stream, line.size());
    const auto &out = stats[Difference];
    std::printf("difference: delay %zu, waiting slots %zu, rows %zu, sum %zu\n",
                plan.delayRows[Difference], plan.waitingRows[Difference], out.rows, out.sum);
    return out.rows == size.height && work.peakBytes() <= plan.workspaceBytes ? 0 : 1;
}
