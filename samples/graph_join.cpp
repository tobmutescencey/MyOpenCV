#include <array>
#include <cstdio>
#include <mycv/graph/image_graph.hpp>

using namespace mycv;
using Step = GraphStep;
constexpr Size size{640, 480};

template <size_t N, size_t Capacity>
bool run(const ImageGraphPlan<N> &graph, std::array<std::byte, Capacity> &storage) {
    constexpr size_t difference = N - 1;
    if (!graph.canStreamGraph()) return false;
    const auto plan = graph.streamPlan();
    std::printf("%zu segments, full outputs arena %zu B, streaming workspace budget %zu B\n",
                plan.segments, graph.layout().bytes(), plan.workspaceBytes);

    if (plan.workspaceBytes > storage.size()) return false;
    Workspace work(storage.data(), storage.size());
    struct Stats {
        size_t rows = 0, sum = 0;
    };
    std::array<Stats, N> stats{};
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
    const auto &out = stats[difference];
    std::printf("difference: delay %zu, waiting slots %zu, rows %zu, sum %zu\n",
                plan.delayRows[difference], plan.waitingRows[difference], out.rows, out.sum);
    return out.rows == size.height && work.peakBytes() <= plan.workspaceBytes;
}

int main() {
    alignas(64) static std::array<std::byte, 8192> storage;
    const std::array direct{Step::gray(), Step::gaussian3(0), Step::subtract(0, 1)};
    if (!run(ImageGraphPlan(size, direct, {2}), storage)) return 1;

    // 两次平滑后分支，用膨胀减腐蚀得到形态学梯度。
    const std::array fork{Step::gray(), Step::gaussian3(0), Step::gaussian3(1),
                          Step::erode3(2), Step::dilate3(2), Step::subtract(4, 3)};
    return run(ImageGraphPlan(size, fork, {5}), storage) ? 0 : 1;
}
