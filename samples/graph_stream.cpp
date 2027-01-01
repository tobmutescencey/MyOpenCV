#include <array>
#include <cstdio>
#include <mycv/graph/image_graph.hpp>

int main() {
    using namespace mycv;
    using Step = GraphStep;
    constexpr Size size{640, 480};
    enum Node { Gray, Smooth, Mask, Eroded, Bright, Wide, Count };
    const std::array steps{Step::gray(),       Step::gaussian3(Gray),     Step::binary(Smooth, 110),
                           Step::erode3(Mask), Step::binary(Smooth, 180), Step::dilate3(Mask)};
    const ImageGraphPlan graph(size, steps, {Smooth, Eroded, Bright, Wide});
    if (!graph.canStreamGraph()) return 1;
    const auto plan = graph.streamPlan();
    std::printf("%zu segments, full outputs arena %zu B, streaming workspace budget %zu B\n",
                plan.segments, graph.layout().bytes(), plan.workspaceBytes);

    std::printf("shared rows save %zu B compared with private rows\n", plan.reusedBytes);
    const auto frame = graph.frameRequirements();
    const auto rows = graph.streamRequirements();
    const auto statsLayout = graph.layout().stats();
    std::printf("frame outputs %zu B, intermediate peak %zu B, scratch peak %zu B, "
                "lower bound %zu B, efficiency %.2f%%\n",
                frame.materializedOutputBytes, frame.intermediatePeakBytes, frame.workspaceBytes,
                statsLayout.lowerBoundBytes, 100 * statsLayout.efficiency);
    std::printf("history %zu B, current %zu B, waiting %zu B, tables %zu B, padding <= %zu B, "
                "dispatch depth %zu\n",
                rows.historyBytes, rows.currentRowBytes, rows.waitingBytes, rows.executionTableBytes,
                rows.alignmentPaddingBytes, rows.maxDispatchDepth);

    alignas(64) static std::array<std::byte, 8192> storage;
    if (!rows.fitsArena(storage.size())) return 1;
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
    for (size_t node : {Smooth, Eroded, Bright, Wide}) {
        std::printf("node %zu: delay %zu, rows %zu, sum %zu\n", node, plan.delayRows[node],
                    stats[node].rows, stats[node].sum);
        if (stats[node].rows != size.height) return 1;
    }
}
