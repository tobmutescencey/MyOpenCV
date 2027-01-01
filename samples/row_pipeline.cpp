#include <algorithm>
#include <array>
#include <cstdio>
#include <mycv/graph/image_graph.hpp>
#include <mycv/imgproc/components.hpp>
#include <mycv/imgproc/row_pipeline.hpp>

int main() {
    using namespace mycv;
    constexpr Size size{640, 480};
    using Step = GraphStep;
    const std::array steps{Step::gray(), Step::gaussian3(0), Step::binary(1, 100),
                           Step::erode3(2), Step::dilate3(3)};
    const ImageGraphPlan graph(size, steps, {4});
    if (!graph.canStream()) return 1;
    auto plan = graph.rowPlan(4);
    std::printf("graph with full mask %zu B, row callback %zu B\n", graph.layout().bytes(),
                plan.workspaceBytes);
    ComponentOptions options;
    options.mode = ComponentMode::Centroid;
    std::printf("%zu steps -> %zu stages, %zu rows delay, %zu rows buffered, %zu B budget\n",
                steps.size(), plan.stages, plan.delayRows, plan.bufferedRows, plan.workspaceBytes);
    std::printf("halo top/bottom/left/right %zu/%zu/%zu/%zu, fused steps %zu\n",
                plan.halo.top, plan.halo.bottom, plan.halo.left, plan.halo.right, plan.fusedSteps);
    // 输入行在 pushRow 期间有效，下游回调也可能同时访问两级工作区。
    const MemoryPlan<3> layout({BufferLifetime::scratch(plan.memoryRequirement(), 0, 1),
                                BufferLifetime::scratch(componentStreamMemory(size, options), 0, 1),
                                BufferLifetime{plan.inputRowBytes, 1, 0, 1}});
    alignas(64) static std::array<std::byte, 32 * 1024> storage;
    Workspace arena(storage.data(), storage.size());
    if (layout.bytes() > storage.size()) return 1;
    Workspace::Scope scope(arena);
    auto *base = scope.allocate(layout.bytes(), layout.alignment());
    auto filterSpace = layout.workspace(0, base, layout.bytes());
    auto regionSpace = layout.workspace(1, base, layout.bytes());
    auto *line = reinterpret_cast<uint8_t *>(layout.address(2, base, layout.bytes()));
    std::printf("arena %zu / %zu B including input row\n", arena.usedBytes(), storage.size());
    int received = 0;
    auto report = [](const ComponentStats &s, void *ctx) {
        std::printf("after %d input rows: %zu pixels at (%.1f, %.1f)\n", *static_cast<int *>(ctx),
                    s.pixels, s.cx, s.cy);
    };
    ComponentStream components(size, regionSpace, report, &received, options);
    auto forward = [](int, const uint8_t *row, size_t bytes, void *ctx) {
        static_cast<ComponentStream *>(ctx)->pushRow(row, bytes);
    };
    auto pipeline = graph.makeStream(filterSpace, forward, &components, {RowBackend::Auto, true});
    for (int frame = 0; frame < 2; ++frame) {
        components.reset();
        pipeline.reset();
        for (int y = 0; y < size.height; ++y) {
            std::fill_n(line, plan.inputRowBytes, 20);
            if ((y >= 30 && y < 70) || y >= 460)
                for (int x = 100 + frame; x < 160 + frame; ++x) {
                    line[3 * x] = 80;
                    line[3 * x + 1] = 240;
                    line[3 * x + 2] = 160;
                }
            line[3 * 20 + 1] = y == 90 ? 255 : 20;
            received = y + 1;
            pipeline.pushRow(line, plan.inputRowBytes);
        }
        pipeline.finish();
        components.finish();
        const auto &stats = pipeline.stats();
        std::printf("%zu in, %zu out, %.3f ms including callbacks\n", stats.inputRows,
                    stats.outputRows, stats.elapsedNs / 1e6);
    }
    std::printf("filter %zu B, components %zu B, input %zu B, workspace heap blocks %zu\n",
                filterSpace.peakBytes(), regionSpace.peakBytes(), plan.inputRowBytes,
                filterSpace.allocations() + regionSpace.allocations());
}
