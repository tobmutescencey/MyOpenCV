#include <array>
#include <cstdio>
#include <mycv/imgproc/components.hpp>
#include <mycv/imgproc/row_pipeline.hpp>

int main() {
    using namespace mycv;
    constexpr Size size{640, 480};
    const std::initializer_list<RowStep> steps{{RowOp::BgrToGray},
                                               {RowOp::Gaussian3},
                                               {RowOp::Binary, 100},
                                               {RowOp::Erode3},
                                               {RowOp::Dilate3}};
    ComponentOptions options;
    options.mode = ComponentMode::Centroid;
    auto plan = planRowPipeline(size, steps);
    std::printf("%zu steps -> %zu stages, %zu rows delay, %zu rows buffered, %zu B budget\n",
                steps.size(), plan.stages, plan.delayRows, plan.bufferedRows, plan.workspaceBytes);
    std::vector<uint8_t> filters(plan.workspaceBytes);
    std::vector<uint8_t> regions(componentStreamWorkspaceBytes(size, options));
    Workspace filterSpace(filters.data(), filters.size());
    Workspace regionSpace(regions.data(), regions.size());
    int received = 0;
    auto report = [](const ComponentStats &s, void *ctx) {
        std::printf("after %d input rows: %zu pixels at (%.1f, %.1f)\n", *static_cast<int *>(ctx),
                    s.pixels, s.cx, s.cy);
    };
    ComponentStream components(size, regionSpace, report, &received, options);
    auto forward = [](int, const uint8_t *row, size_t bytes, void *ctx) {
        static_cast<ComponentStream *>(ctx)->pushRow(row, bytes);
    };
    RowPipeline pipeline(size, steps, filterSpace, forward, &components, {RowBackend::Auto, true});
    std::array<uint8_t, 3 * size.width> line{};
    for (int frame = 0; frame < 2; ++frame) {
        components.reset();
        pipeline.reset();
        for (int y = 0; y < size.height; ++y) {
            line.fill(20);
            if ((y >= 30 && y < 70) || y >= 460)
                for (int x = 100 + frame; x < 160 + frame; ++x) {
                    line[3 * x] = 80;
                    line[3 * x + 1] = 240;
                    line[3 * x + 2] = 160;
                }
            line[3 * 20 + 1] = y == 90 ? 255 : 20;
            received = y + 1;
            pipeline.pushRow(line.data(), line.size());
        }
        pipeline.finish();
        components.finish();
        const auto &stats = pipeline.stats();
        std::printf("%zu in, %zu out, %.3f ms including callbacks\n", stats.inputRows,
                    stats.outputRows, stats.elapsedNs / 1e6);
    }
    std::printf("filter %zu B, components %zu B, input %zu B, workspace heap blocks %zu\n",
                filterSpace.peakBytes(), regionSpace.peakBytes(), line.size(),
                filterSpace.allocations() + regionSpace.allocations());
}
