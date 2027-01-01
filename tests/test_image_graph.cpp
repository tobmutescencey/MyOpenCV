#include "allocation_counter.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <cstring>
#include <mycv/core/arithm.hpp>
#include <mycv/imgproc/morph.hpp>
#include <mycv/graph/image_graph.hpp>
#include <mycv/core/stat.hpp>

using namespace mycv;
using Step = GraphStep;

static void checkBranches(Size size) {
    const std::array steps{Step::pyrDownGray(), Step::blur(0, {5, 5}), Step::binary(1, 127),
                           Step::binary(0, 127)};
    const ImageGraphPlan graph(size, steps, {2, 3});
    const auto &plan = graph.layout();
    CHECK(plan.lifetime(0).end == 4 && plan.lifetime(1).end == 3);
    CHECK(plan.lifetime(2).end == 5 && plan.lifetime(3).end == 5);
    CHECK(plan.offset(3) == plan.offset(1));
    CHECK(graph.outputSize(2).width == (size.width + 1) / 2);
    CHECK(graph.outputSize(3).height == (size.height + 1) / 2);
    CHECK(throwsAs<std::bad_alloc>([&] { ImageGraphPlan g(size, steps, {2, 3}, plan.bytes() - 1); }));
    std::vector<uint8_t> storage(plan.bytes() + 1, 0xab);
    for (int frame = 0; frame < 4; ++frame) {
        auto input = makeRandomBGR(size.height, size.width + 4, frame + 10)
                         .roi({1, 0, size.width, size.height});
        auto gray = pyrDownGray(input);
        auto smooth = blur(gray, {5, 5});
        CHECK(throwsAs<std::bad_alloc>([&] { graph.run(input, storage.data(), plan.bytes() - 1); }));
        CHECK(throwsAs<std::invalid_argument>([&] { graph.run(input, storage.data() + 1, plan.bytes()); }));
        const auto start = allocation_counter::calls.load();
        auto outputs = graph.run(input, storage.data(), plan.bytes());
        CHECK(allocation_counter::calls.load() == start);
        CHECK(outputs[0].empty() && outputs[1].empty());
        CHECK(outputs[2].data == storage.data() + plan.offset(2));
        CHECK(outputs[3].data == storage.data() + plan.offset(3));
        CHECK(norm(outputs[2], threshold(smooth, 127, 255, THRESH_BINARY), NORM_INF) == 0);
        CHECK(norm(outputs[3], threshold(gray, 127, 255, THRESH_BINARY), NORM_INF) == 0);
        CHECK(storage.back() == 0xab);
    }
}

static void checkFusion() {
    constexpr Size size{35, 7};
    auto src = makeRandomBGR(7, 35, 99);
    auto gray = cvtColor(src, COLOR_BGR2GRAY);
    auto expected = threshold(gray, 93, 255, THRESH_BINARY);
    const std::array steps{Step::gray(), Step::binary(0, 93)};
    const ImageGraphPlan fused(size, steps, {1});
    const ImageGraphPlan retained(size, steps, {0, 1});
    const ImageGraphPlan branch(size, std::array{steps[0], steps[1], Step::binary(0, 200)}, {1, 2});
    CHECK(fused.fused(0) && !retained.fused(0) && !branch.fused(0));
    CHECK(fused.layout().bytes() == 245 && retained.layout().bytes() == 490);
    CHECK_THROWS(fused.run(src, src.data, 245));
    CHECK_THROWS(fused.run(gray, src.data, 245));
    std::array<uint8_t, 735> storage{};
    auto a = fused.run(src, storage.data(), 245);
    CHECK(a[0].empty() && norm(a[1], expected, NORM_INF) == 0);
    auto b = retained.run(src, storage.data(), 490);
    CHECK(norm(b[0], gray, NORM_INF) == 0 && norm(b[1], expected, NORM_INF) == 0);
    auto c = branch.run(src, storage.data(), storage.size());
    CHECK(norm(c[1], expected, NORM_INF) == 0);
    CHECK(norm(c[2], threshold(gray, 200, 255, THRESH_BINARY), NORM_INF) == 0);
    CHECK_THROWS(ImageGraphPlan(size, steps, {}));
    CHECK_THROWS(ImageGraphPlan(size, std::array{Step::binary(0, 1)}, {0}));
    CHECK_THROWS(ImageGraphPlan(size, std::array{Step::gray(), Step::blur(0, {2, 3})}, {1}));
    CHECK(throwsAs<std::out_of_range>([&] { ImageGraphPlan g(size, steps, {2}); }));
}

static void checkRows(Size size) {
    const std::array steps{Step::gray(), Step::gaussian3(0), Step::binary(1, 100),
                           Step::erode3(2), Step::dilate3(3)};
    const ImageGraphPlan graph(size, steps, {4});
    CHECK(graph.canStream() && graph.streamsAt(4));
    auto rows = graph.rowPlan(4);
    CHECK(rows.bufferedRows == 7 && rows.delayRows == 3 && rows.stages == 4);
    const ImageGraphPlan shortGraph(Size{size.width, 1}, steps, {4});
    CHECK(rows.workspaceBytes == shortGraph.rowPlan(4).workspaceBytes);
    for (size_t i = 0; i < 4; ++i)
        CHECK(graph.fused(i) && graph.layout().lifetime(i).bytes == 0);
    CHECK(graph.layout().bytes() == rows.workspaceBytes + size_t(size.width) * size.height);
    std::vector<uint8_t> arena(graph.layout().bytes());
    std::vector<uint8_t> memory(rows.workspaceBytes + 1);
    Workspace work(memory.data() + 1, rows.workspaceBytes);
    struct Sink {
        Mat image;
        int next;
    } sink{Mat(size.height, size.width, U8C1), 0};
    auto collect = [](int y, const uint8_t *row, size_t bytes, void *context) {
        auto &out = *static_cast<Sink *>(context);
        CHECK(y == out.next && bytes == size_t(out.image.cols));
        ++out.next;
        std::memcpy(out.image.ptr(y), row, bytes);
    };
    Workspace tiny(nullptr, 0);
    CHECK(throwsAs<std::bad_alloc>([&] { graph.makeStream(tiny, collect, &sink); }));
    auto stream = graph.makeStream(work, collect, &sink);
    for (int frame = 0; frame < 2; ++frame) {
        auto src = makeRandomBGR(size.height, size.width + 3, frame + 71)
                       .roi({1, 0, size.width, size.height});
        auto gray = cvtColor(src, COLOR_BGR2GRAY);
        auto mask = threshold(gaussianBlur(gray, {3, 3}), 100, 255, THRESH_BINARY);
        auto kernel = getStructuringElement(MORPH_RECT, {3, 3});
        auto expected = dilate(erode(mask, kernel), kernel);
        const auto start = allocation_counter::calls.load();
        auto result = graph.run(src, arena.data(), arena.size());
        stream.reset();
        sink.next = 0;
        stream.pushRows(ConstImageView(src));
        CHECK(sink.next == std::max(0, size.height - 3));
        stream.finish();
        CHECK(allocation_counter::calls.load() == start);
        CHECK(sink.next == size.height && work.peakBytes() <= rows.workspaceBytes);
        CHECK(norm(result[4], expected, NORM_INF) == 0);
        CHECK(norm(sink.image, expected, NORM_INF) == 0);
    }
}

static void checkRowBoundaries() {
    constexpr Size size{37, 21};
    auto src = makeRandomBGR(21, 37, 41);
    const std::array steps{Step::gray(), Step::gaussian3(0), Step::binary(1, 80),
                           Step::binary(0, 120)};
    const ImageGraphPlan branch(size, steps, {2, 3});
    CHECK(!branch.canStream() && !branch.fused(0) && branch.fused(1));
    CHECK(branch.streamsAt(2) && branch.layout().lifetime(0).end == 4);
    Workspace work;
    CHECK_THROWS(branch.makeStream(work, nullptr));
    CHECK_THROWS(branch.rowPlan(0));
    std::vector<uint8_t> arena(branch.layout().bytes());
    auto result = branch.run(src, arena.data(), arena.size());
    auto gray = cvtColor(src, COLOR_BGR2GRAY);
    auto gauss = gaussianBlur(gray, {3, 3});
    CHECK(norm(result[2], threshold(gauss, 80, 255, THRESH_BINARY), NORM_INF) == 0);
    CHECK(norm(result[3], threshold(gray, 120, 255, THRESH_BINARY), NORM_INF) == 0);

    const ImageGraphPlan kept(size, std::array{steps[0], steps[1], steps[2]}, {1, 2});
    CHECK(!kept.canStream() && kept.streamsAt(1) && !kept.fused(1));
    arena.resize(kept.layout().bytes());
    auto retained = kept.run(src, arena.data(), arena.size());
    CHECK(norm(retained[1], gauss, NORM_INF) == 0);
    CHECK(norm(retained[2], threshold(gauss, 80, 255, THRESH_BINARY), NORM_INF) == 0);

    const ImageGraphPlan down(size, std::array{Step::pyrDownGray(), Step::gaussian3(0),
                                               Step::binary(1, 80), Step::blur(2, {5, 5})}, {3});
    CHECK(!down.canStream() && down.streamsAt(2) && down.rowPlan(2).inputRowBytes == 19);
    arena.resize(down.layout().bytes());
    result = down.run(src, arena.data(), arena.size());
    auto small = gaussianBlur(pyrDownGray(src), {3, 3});
    CHECK(norm(result[3], blur(threshold(small, 80, 255, THRESH_BINARY), {5, 5}), NORM_INF) == 0);
}

static void checkBorrowedOutputs() {
    constexpr Size size{8, 3};
    const ImageGraphPlan gray(size, std::array{Step::gray()}, {0});
    const ImageGraphPlan mask(size, std::array{Step::gray(), Step::binary(0, 100)}, {1});
    std::array<uint8_t, 24> arena{};
    Mat input(3, 8, U8C3, Scalar(80, 80, 80));
    const auto output = gray.run(input, arena.data(), arena.size());
    auto alias = output[0];
    auto roi = alias.roi({1, 1, 2, 1});
    auto saved = alias.clone();
    CHECK(!alias.owner && alias.data == arena.data() && saved.ptr(1)[1] == 80);
    input.setTo(Scalar(140, 140, 140));
    gray.run(input, arena.data(), arena.size());
    CHECK(roi.ptr(0)[0] == 140);
    mask.run(input, arena.data(), arena.size());
    CHECK(alias.ptr(1)[1] == 255 && saved.ptr(1)[1] == 80);
}

static void checkResources() {
    constexpr Size size{640, 480};
    const std::array nodes{Step::gray(), Step::gaussian3(0), Step::subtract(0, 1),
                           Step::blur(0, {5, 5}), Step::pyrDownGray()};
    const ImageGraphPlan graph(size, nodes, {2});
    CHECK(graph.pruned(3) && graph.pruned(4) && !graph.pruned(0));
    CHECK(graph.layout().lifetime(3).bytes == 0 && graph.layout().lifetime(8).bytes == 0);
    CHECK(graph.canStreamGraph());
    const auto frame = graph.frameRequirements();
    const auto stream = graph.streamRequirements();
    CHECK(!frame.fitsArena(128 * 1024) && stream.fitsArena(128 * 1024));
    CHECK(frame.inputBytes == 640 * 480 * 3 && stream.inputBytes == 640 * 3);
    CHECK(frame.materializedOutputBytes == 640 * 480 && stream.materializedOutputBytes == 0);
    CHECK(frame.intermediatePeakBytes == 2 * 640 * 480);
    CHECK(frame.workspaceBytes == graph.rowPlan(1).workspaceBytes);
    CHECK(frame.arenaBytes == graph.layout().bytes() && frame.alignment == graph.layout().alignment());
    CHECK(stream.waitingBytes == 640 && stream.historyBytes == 1280);
    CHECK(stream.currentRowBytes == 1280 && stream.maxDispatchDepth == 3);
    CHECK(stream.planObjectBytes == sizeof graph);
    CHECK(stream.executorObjectBytes == sizeof(ImageGraphStream<5>));
    CHECK(stream.workspaceBytes == graph.streamPlan().workspaceBytes);
    CHECK(stream.workspaceBytes == stream.waitingBytes + stream.currentRowBytes +
                                       stream.historyBytes + stream.executionTableBytes +
                                       stream.alignmentPaddingBytes);
    CHECK(!stream.fitsArena(stream.workspaceBytes - 1));
    CHECK(throwsAs<std::bad_alloc>([&] { ImageGraphPlan g(size, nodes, {2}, 128 * 1024); }));
    const ImageGraphPlan chain(size, std::array{Step::gray(), Step::gaussian3(0),
                                               Step::binary(1, 120), Step::binary(0, 10)}, {2});
    CHECK(chain.streamRequirements().maxDispatchDepth == 1 && chain.pruned(3));
}

int main() {
    checkBorrowedOutputs();
    checkResources();
    checkRows({1, 1});
    checkRows({129, 2});
    checkRows({35, 17});
    checkRows({640, 480});
    checkRowBoundaries();
    checkBranches({128, 72});
    checkBranches({33, 17});
    checkBranches({1, 1});
    checkFusion();
    return testResult("image_graph");
}
