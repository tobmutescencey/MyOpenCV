#include "allocation_counter.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <mycv/core/stat.hpp>
#include <mycv/graph/image_graph.hpp>
#include <mycv/imgproc/morph.hpp>

using namespace mycv;
using Step = GraphStep;

namespace {
enum Node { Gray, Smooth, Mask, Eroded, Bright, Wide, Count };
const std::array steps{Step::gray(), Step::gaussian3(Gray), Step::binary(Smooth, 110),
                       Step::erode3(Mask), Step::binary(Smooth, 180), Step::dilate3(Mask)};

struct Sink {
    std::array<Mat, Count> images;
    std::array<int, Count> next{};
    size_t failAt = Count;
};

void collect(size_t node, int y, const uint8_t *row, size_t bytes, void *context) {
    auto &sink = *static_cast<Sink *>(context);
    if (sink.failAt == node) throw std::runtime_error("visitor failed");
    auto &image = sink.images.at(node);
    CHECK(!image.empty() && y == sink.next[node] && bytes == size_t(image.cols));
    std::memcpy(image.ptr(y), row, bytes);
    ++sink.next[node];
}

void checkBranches(Size size, RowBackend backend) {
    const ImageGraphPlan graph(size, steps, {Smooth, Eroded, Bright, Wide});
    CHECK(graph.canStreamGraph() && !graph.canStream());
    const auto plan = graph.streamPlan({backend});
    CHECK(plan.segments == 5);
    CHECK(plan.reusedBytes == 3 * size_t(size.width));
    CHECK(plan.historyOwner[Eroded] == Wide && plan.historyOwner[Wide] == Wide);
    CHECK(plan.historyOwner[Bright] == Count);
    CHECK(plan.rowOwner[Mask] == Bright && plan.rowOwner[Bright] == Bright);
    CHECK(plan.rowOwner[Eroded] == Eroded && plan.rowOwner[Wide] == Wide);
    const auto resources = graph.streamRequirements({backend});
    CHECK(resources.currentRowBytes == 4 * size_t(size.width));
    CHECK(resources.historyBytes == 4 * size_t(size.width));
    CHECK(resources.workspaceBytes == resources.currentRowBytes + resources.historyBytes +
                                          resources.executionTableBytes +
                                          resources.alignmentPaddingBytes);
    CHECK(plan.delayRows[Smooth] == 1 && plan.delayRows[Bright] == 1);
    CHECK(plan.delayRows[Eroded] == 2 && plan.delayRows[Wide] == 2);
    const ImageGraphPlan shortGraph(Size{size.width, 1}, steps, {Smooth, Eroded, Bright, Wide});
    CHECK(plan.workspaceBytes == shortGraph.streamPlan({backend}).workspaceBytes);
    std::vector<uint8_t> arena(plan.workspaceBytes + 2, 0xa5);
    Workspace work(arena.data() + 1, plan.workspaceBytes);
    Sink sink;
    for (size_t i : {Smooth, Eroded, Bright, Wide})
        sink.images[i].create(size.height, size.width, U8C1);
    Workspace small(arena.data() + 1, plan.workspaceBytes / 2);
    CHECK(throwsAs<std::bad_alloc>([&] { graph.makeGraphStream(small, collect, &sink); }));
    CHECK(small.usedBytes() == 0);
    {
        auto stream = graph.makeGraphStream(work, collect, &sink, {backend});
        CHECK(work.usedBytes() <= plan.workspaceBytes);
        CHECK_THROWS(stream.finish());
        CHECK_THROWS(stream.pushRow(nullptr, 0));
        // 在借用者回调中断，拥有者尚未轮换。短图会在排空阶段触发。
        auto partial = makeRandomBGR(size.height, size.width, 36);
        sink.failAt = Eroded;
        CHECK(throwsAs<std::runtime_error>([&] {
            stream.pushRows(ConstImageView(partial));
            stream.finish();
        }));
        CHECK_THROWS(stream.finish());
        sink.failAt = Count;
        auto kernel = getStructuringElement(MORPH_RECT, {3, 3});
        for (int frame = 0; frame < 2; ++frame) {
            auto input = makeRandomBGR(size.height, size.width + 2, frame + 70)
                             .roi({1, 0, size.width, size.height});
            auto smooth = gaussianBlur(cvtColor(input, COLOR_BGR2GRAY), {3, 3});
            auto mask = threshold(smooth, 110, 255, THRESH_BINARY);
            auto bright = threshold(smooth, 180, 255, THRESH_BINARY);
            auto eroded = erode(mask, kernel), wide = dilate(mask, kernel);
            sink.next.fill(0);
            const auto start = allocation_counter::calls.load();
            stream.reset();
            if (frame) {
                stream.pushRows(ConstImageView(input));
            } else {
                for (int y = 0; y < size.height; ++y) {
                    stream.pushRow(input.ptr(y), 3 * size.width);
                    std::memset(input.ptr(y), 0, 3 * size.width);
                    for (size_t i : {Smooth, Eroded, Bright, Wide})
                        CHECK(sink.next[i] == std::max(0, y + 1 - int(plan.delayRows[i])));
                }
            }
            stream.finish();
            CHECK(allocation_counter::calls.load() == start);
            CHECK_THROWS(stream.finish());
            for (size_t i : {Smooth, Eroded, Bright, Wide})
                CHECK(sink.next[i] == size.height);
            CHECK(norm(sink.images[Smooth], smooth, NORM_INF) == 0);
            CHECK(norm(sink.images[Eroded], eroded, NORM_INF) == 0);
            CHECK(norm(sink.images[Bright], bright, NORM_INF) == 0);
            CHECK(norm(sink.images[Wide], wide, NORM_INF) == 0);
        }
    }
    CHECK(work.usedBytes() == 0 && work.allocations() == 0);
    CHECK(arena.front() == 0xa5 && arena.back() == 0xa5);
}

template <size_t N>
void compareJoin(Size size, const std::array<Step, N> &nodes, size_t expectedDelay) {
    const ImageGraphPlan graph(size, nodes, {N - 1});
    const auto plan = graph.streamPlan();
    CHECK(plan.delayRows.back() == expectedDelay);
    std::vector<uint8_t> arena(graph.layout().bytes()), memory(plan.workspaceBytes + 2, 0xa5);
    Workspace work(memory.data() + 1, plan.workspaceBytes);
    struct Output {
        Mat image;
        int next;
    } out{Mat(size.height, size.width, U8C1), 0};
    auto visit = [](size_t node, int y, const uint8_t *row, size_t n, void *context) {
        auto &dst = *static_cast<Output *>(context);
        CHECK(node == N - 1 && dst.next == y && n == size_t(dst.image.cols));
        ++dst.next;
        std::memcpy(dst.image.ptr(y), row, n);
    };
    auto stream = graph.makeGraphStream(work, visit, &out);
    for (int frame = 0; frame < 2; ++frame) {
        auto src = makeRandomBGR(size.height, size.width + 3, 15 + frame)
                       .roi({1, 0, size.width, size.height});
        auto expected = graph.run(src, arena.data(), arena.size());
        stream.reset();
        out.next = 0;
        auto start = allocation_counter::calls.load();
        for (int y = 0; y < size.height; ++y) {
            stream.pushRow(src.ptr(y), 3 * size.width);
            std::memset(src.ptr(y), 0, 3 * size.width);
            CHECK(out.next == std::max(0, y + 1 - int(expectedDelay)));
        }
        stream.finish();
        CHECK(allocation_counter::calls.load() == start);
        CHECK(out.next == size.height && work.peakBytes() <= plan.workspaceBytes);
        CHECK(norm(out.image, expected.back(), NORM_INF) == 0);
    }
    CHECK(memory.front() == 0xa5 && memory.back() == 0xa5);
}

// 两条分支的末端均只送往该汇合点，回调顺序就是输入到达顺序。
void checkWaitingPeak(Size size, const std::array<Step, 6> &nodes, size_t left, size_t right,
                      size_t expected) {
    const ImageGraphPlan graph(size, nodes, {left, right, 5});
    const auto plan = graph.streamPlan();
    CHECK(plan.waitingRows[5] == expected);
    CHECK(graph.streamRequirements().waitingBytes == expected * size.width);
    struct Trace {
        size_t left;
        int balance = 0, peak = 0;
    } trace{left};
    auto count = [](size_t node, int, const uint8_t *, size_t, void *context) {
        if (node == 5) return;
        auto &t = *static_cast<Trace *>(context);
        t.balance += node == t.left ? 1 : -1;
        t.peak = std::max(t.peak, std::abs(t.balance));
    };
    std::vector<uint8_t> storage(plan.workspaceBytes);
    Workspace work(storage.data(), storage.size());
    auto stream = graph.makeGraphStream(work, count, &trace);
    auto input = makeRandomBGR(size.height, size.width, 91);
    stream.pushRows(ConstImageView(input));
    stream.finish();
    CHECK(trace.balance == 0 && size_t(trace.peak) == plan.waitingRows[5]);
}

void checkJoins() {
    const std::array direct{Step::gray(), Step::gaussian3(0), Step::subtract(0, 1)};
    constexpr Size size{640, 480};
    const ImageGraphPlan graph(size, direct, {2});
    CHECK(graph.streamPlan().waitingRows[2] == 1);
    CHECK(graph.layout().lifetime(0).end == 3);
    auto src = makeRandomBGR(480, 640, 17);
    auto gray = cvtColor(src, COLOR_BGR2GRAY);
    auto smooth = gaussianBlur(gray, {3, 3});
    std::vector<uint8_t> arena(graph.layout().bytes());
    auto expected = graph.run(src, arena.data(), arena.size());
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x)
            CHECK(expected[2].ptr(y)[x] == std::max(0, int(gray.ptr(y)[x]) - smooth.ptr(y)[x]));
    compareJoin(size, direct, 1);
    for (int h : {1, 2, 3, 4, 5, 13, 23}) {
        const Size frame{35, h};
        compareJoin(frame, direct, 1);
        // 两个阈值段共用一行。先到的一路须在另一段覆盖前复制到等待槽。
        const std::array fork{Step::gray(), Step::gaussian3(0), Step::binary(1, 85),
                              Step::binary(1, 165), Step::subtract(2, 3)};
        const auto shared = ImageGraphPlan(frame, fork, {4}).streamPlan();
        CHECK(shared.rowOwner[2] == shared.rowOwner[3] && shared.reusedBytes == 35);
        CHECK(shared.waitingRows[4] && shared.dispatchDepth[4] == 3);
        compareJoin(frame, fork, 1);
        // 三个首级共享同一输入。借用段内部的第二级仍单独轮换。
        const std::array fan{Step::gray(), Step::gaussian3(0), Step::erode3(1),
                             Step::erode3(0), Step::dilate3(0), Step::subtract(4, 3),
                             Step::subtract(5, 2)};
        const ImageGraphPlan fanGraph(frame, fan, {6});
        const auto fanPlan = fanGraph.streamPlan();
        CHECK(fanPlan.historyOwner[2] == 4 && fanPlan.historyOwner[3] == 4);
        CHECK(fanGraph.streamRequirements().historyBytes == 4 * size_t(frame.width));
        compareJoin(frame, fan, 2);
        compareJoin(frame, std::array{Step::gray(), Step::subtract(0, 0)}, 0);
        compareJoin(frame, std::array{Step::gray(), Step::gaussian3(0), Step::subtract(1, 0),
                                      Step::binary(2, 15)}, 1);
        // 两条等延迟分支。排空第一段时，另一段尚未提交尾部两行。
        const std::array separate{Step::gray(), Step::gaussian3(0), Step::erode3(1),
                                  Step::erode3(0), Step::gaussian3(3), Step::subtract(2, 4)};
        checkWaitingPeak(frame, separate, 2, 4, std::min(h, 2));
        compareJoin(frame, separate, 2);
        // 共享的两级平滑延迟不造成两侧的行差。
        const std::array gradient{Step::gray(), Step::gaussian3(0), Step::gaussian3(1),
                                  Step::erode3(2), Step::dilate3(2), Step::subtract(4, 3)};
        checkWaitingPeak(frame, gradient, 4, 3, 1);
        compareJoin(frame, gradient, 3);
        // 先发的阈值分支可比三级滤波多领先一行。
        const std::array skew{Step::gray(), Step::binary(0, 80), Step::gaussian3(0),
                              Step::erode3(2), Step::dilate3(3), Step::subtract(1, 4)};
        checkWaitingPeak(frame, skew, 1, 4, std::min(h, 4));
        compareJoin(frame, skew, 3);
        // 先汇合，再进入下游邻域核，与另一条路径再次汇合。
        compareJoin(frame, std::array{Step::gray(), Step::binary(0, 120), Step::gaussian3(0),
                                      Step::erode3(2), Step::subtract(1, 3), Step::dilate3(4),
                                      Step::subtract(5, 2)}, 3);
    }
    CHECK_THROWS(ImageGraphPlan(size, std::array{Step::gray(), Step::subtract(0, 1)}, {1}));
    CHECK_THROWS(ImageGraphPlan(size, std::array{Step::gray(), Step::pyrDownGray(),
                                                Step::subtract(0, 1)}, {2}));
}

void checkFaults() {
    constexpr Size size{17, 4};
    const ImageGraphPlan graph(size, std::array{Step::gray(), Step::gaussian3(0),
                                               Step::subtract(0, 1)}, {2});
    const auto bytes = graph.streamRequirements().arenaBytes;
    std::vector<uint8_t> storage(bytes + 1);
    auto input = makeRandomBGR(size.height, size.width, 2026);
    struct Context {
        ImageGraphStream<3> *stream = nullptr;
        int rows = 0;
        bool inject = true;
    } ctx;
    auto visitor = [](size_t, int y, const uint8_t *, size_t, void *context) {
        auto &state = *static_cast<Context *>(context);
        if (state.inject) {
            CHECK_THROWS(state.stream->reset());
            uint8_t inputRow[51]{};
            CHECK_THROWS(state.stream->pushRow(inputRow, sizeof inputRow));
            CHECK_THROWS(state.stream->finish());
            throw std::logic_error("callback injection");
        }
        CHECK(state.rows++ == y);
    };
    Workspace work(storage.data() + 1, bytes);
    {
        auto stream = graph.makeGraphStream(work, visitor, &ctx);
        ctx.stream = &stream;
        CHECK(throwsAs<std::logic_error>([&] { stream.pushRows(ConstImageView(input)); }));
        CHECK_THROWS(stream.pushRows(ConstImageView(input)));
        stream.reset();
        ctx.inject = false;
        stream.pushRows(ConstImageView(input));
        stream.finish();
        CHECK(ctx.rows == size.height);
    }
    CHECK(work.usedBytes() == 0 && work.peakBytes() <= bytes);
    // 同一首地址下，逐字节截断实际用量，在不同分配阶段触发构造失败。
    for (size_t capacity = 0; capacity < work.peakBytes(); ++capacity) {
        Workspace small(storage.data() + 1, capacity);
        CHECK(throwsAs<std::bad_alloc>([&] { graph.makeGraphStream(small, visitor, &ctx); }));
        CHECK(small.usedBytes() == 0 && small.peakBytes() <= capacity);
        Workspace::Scope recovered(small);
        if (capacity) CHECK(recovered.allocate(capacity, 1) == storage.data() + 1);
    }
}

void checkRecovery() {
    constexpr Size size{11, 1};
    const ImageGraphPlan graph(size, steps, {Bright});
    auto input = makeRandomBGR(1, 11, 1);
    Sink sink;
    sink.images[Bright].create(1, 11, U8C1);
    Workspace work;
    auto stream = graph.makeGraphStream(work, collect, &sink);
    sink.failAt = Bright;
    stream.pushRows(ConstImageView(input));
    CHECK_THROWS(stream.finish());
    CHECK_THROWS(stream.pushRows(ConstImageView(input)));
    sink.failAt = Count;
    stream.reset();
    stream.pushRows(ConstImageView(input));
    stream.finish();
    CHECK(sink.next[Bright] == 1);
    const ImageGraphPlan unsupported(size, std::array{Step::pyrDownGray()}, {0});
    CHECK(!unsupported.canStreamGraph());
    CHECK_THROWS(unsupported.streamPlan());
    CHECK_THROWS(unsupported.makeGraphStream(work, collect, &sink));
}
} // namespace

int main() {
    checkFaults();
    for (auto backend : {RowBackend::Scalar, RowBackend::Auto})
        for (auto size : {Size{1, 1}, Size{13, 2}, Size{65, 17}, Size{640, 480}})
            checkBranches(size, backend);
    checkJoins();
    checkRecovery();
    return testResult("graph_stream");
}
