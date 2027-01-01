#include "allocation_counter.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <array>
#include <mycv/imgproc/components.hpp>
#include <mycv/imgproc/row_pipeline.hpp>

using namespace mycv;

static void checkFrames(RowBackend backend) {
    constexpr Size size{640, 480};
    const std::initializer_list<RowStep> steps{
        {RowOp::BgrToGray}, {RowOp::Gaussian3}, {RowOp::Binary, 100},
        {RowOp::Erode3}, {RowOp::Dilate3}};
    ComponentOptions options;
    options.mode = ComponentMode::Centroid;
    const auto plan = planRowPipeline(size, steps, {backend});
    const auto regions = componentStreamMemory(size, options);
    std::vector<uint8_t> scratch(plan.workspaceBytes + regions.workspaceBytes);
    Workspace filter(scratch.data(), plan.workspaceBytes);
    Workspace scanner(scratch.data() + plan.workspaceBytes, regions.workspaceBytes);
    struct Result {
        size_t count, pixels;
        double cx;
    } result{};
    auto collect = [](const ComponentStats &s, void *context) {
        auto &r = *static_cast<Result *>(context);
        ++r.count;
        r.pixels += s.pixels;
        r.cx = s.cx;
    };
    ComponentStream stream(size, scanner, collect, &result, options);
    auto forward = [](int, const uint8_t *row, size_t bytes, void *context) {
        static_cast<ComponentStream *>(context)->pushRow(row, bytes);
    };
    RowPipeline pipeline(size, steps, filter, forward, &stream, {backend});
    const auto filterBytes = filter.usedBytes(), scannerBytes = scanner.usedBytes();
    std::array<uint8_t, size.width * 3 + 7> input{};
    constexpr int frames = 12;
    const auto initial = allocation_counter::calls.load();
    for (int frame = 0; frame < frames; ++frame) {
        const auto start = allocation_counter::calls.load();
        result = {};
        stream.reset();
        pipeline.reset();
        // 交替测试空帧、正常闭合和帧尾闭合，输入行在每次提交后立即复用。
        const int top = frame % 3 == 2 ? size.height - 40 : 30;
        const int left = 100 + frame;
        for (int y = 0; y < size.height; ++y) {
            input.fill(0);
            if (frame % 3 && y >= top && y < top + 40)
                std::fill_n(input.data() + 3 * left, 3 * 60, 255);
            pipeline.pushRow(input.data(), input.size());
        }
        pipeline.finish();
        stream.finish();
        CHECK(allocation_counter::calls.load() == start);
        CHECK(pipeline.stats().outputRows == size.height);
        CHECK(result.count == (frame % 3 ? 1u : 0u));
        if (frame % 3) CHECK(result.pixels == 2400 && result.cx == left + 29.5);
        CHECK(filter.usedBytes() == filterBytes && scanner.usedBytes() == scannerBytes);
        CHECK(filter.peakBytes() <= plan.workspaceBytes && scanner.peakBytes() <= regions.workspaceBytes);
    }
    std::printf("%s: %d frames, %zu C++ allocations, filter %zu B, scanner %zu B\n",
                backend == RowBackend::Scalar ? "scalar" : "auto", frames,
                allocation_counter::calls.load() - initial, filter.peakBytes(), scanner.peakBytes());
}

int main() {
    // 正对照，确认当前可执行文件确实链接了计数器。
    auto before = allocation_counter::calls.load();
    void *probe = ::operator new(32);
    CHECK(allocation_counter::calls.load() == before + 1);
    ::operator delete(probe);
    checkFrames(RowBackend::Scalar);
    checkFrames(RowBackend::Auto);
    return testResult("row_allocations");
}
