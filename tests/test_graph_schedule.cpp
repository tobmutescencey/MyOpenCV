#include "allocation_counter.hpp"
#include "test_utils.hpp"
#include <mycv/graph/image_graph.hpp>

using namespace mycv;
using Step = GraphStep;
using Mode = GraphRowMode;
using Policy = GraphRowPolicy;

struct Output {
    size_t node;
    Mat expected;
    int next = 0;
    static void check(size_t node, int y, const uint8_t *row, size_t width, void *ctx) {
        auto &out = *static_cast<Output *>(ctx);
        CHECK(node == out.node && y == out.next && width == size_t(out.expected.cols));
        CHECK(std::memcmp(row, out.expected.ptr(y), width) == 0);
        ++out.next;
    }
};

static void checkTiles() {
    for (int h : {1, 2, 29, 30, 31, 49, 80, 127, 240, 241}) {
        const Size size{h % 3 ? 65 : 64, h};
        const auto input = makeRandomBGR(h + 2, size.width + 7, 500 + h)
                               .roi({3, 1, size.width, h});
        const std::array steps{Step::pyrDownGray(), Step::blur(0, {5, 7}), Step::gaussian3(1),
                               Step::binary(2, 120), Step::subtract(0, 3), Step::gray(),
                               Step::blur(5, {3, 9}), Step::blur(5, {3, 99})};
        const ImageGraphPlan graph(size, steps, {0, 2, 4, 6});
        CHECK(graph.pruned(7));
        auto down = pyrDownGray(input);
        auto smooth = gaussianBlur(blur(down, {5, 7}), {3, 3});
        auto mask = threshold(smooth, 120, 255, THRESH_BINARY);
        auto full = blur(cvtColor(input, COLOR_BGR2GRAY), {3, 9});
        std::array<Output, 8> refs{};
        refs[0] = {0, down};
        refs[2] = {2, smooth};
        refs[4] = {4, subtract(down, mask)};
        refs[6] = {6, full};
        auto visit = [](size_t node, int y, const uint8_t *row, size_t width, void *ctx) {
            Output::check(node, y, row, width, static_cast<Output *>(ctx) + node);
        };
        auto minimum = graph.planRows(0);
        CHECK(!minimum.fits);
        if (h <= 2) {
            CHECK(minimum.mode == Mode::FRAME);
            continue;
        }
        CHECK(minimum.mode == Mode::TILED && minimum.haloRows == 10);
        const size_t bytes = minimum.resources.arenaBytes;
        const size_t frame = graph.layout().bytes();
        CHECK(bytes < frame);
        std::vector<uint8_t> storage(frame + 1, 0xab);
        CHECK(throwsAs<std::bad_alloc>([&] {
            graph.runRows(input, storage.data(), bytes - 1, visit, refs.data());
        }));
        CHECK(throwsAs<std::invalid_argument>([&] {
            graph.runRows(input, storage.data() + 1, bytes, visit, refs.data());
        }));
        CHECK_THROWS(graph.runRows(input, input.data, bytes, visit, refs.data()));
        CHECK(refs[0].next == 0 && storage.front() == 0xab);
        auto fail = [](size_t, int y, const uint8_t *, size_t, void *) {
            if (y == 13) throw 1;
        };
        CHECK(throwsAs<int>([&] { graph.runRows(input, storage.data(), bytes, fail); }));
        for (auto capacity : {bytes, (frame + bytes) / 2, frame - 1, frame}) {
            for (auto &ref : refs) ref.next = 0;
            storage[capacity] = 0xab;
            auto before = allocation_counter::calls.load();
            const auto plan = graph.runRows(input, storage.data(), capacity, visit, refs.data(),
                                            GraySource::BGR888, Policy::PREFER_FRAME);
            CHECK(allocation_counter::calls.load() == before);
            CHECK(plan.mode == (capacity == frame ? Mode::FRAME : Mode::TILED));
            CHECK(plan.fits && plan.resources.arenaBytes <= capacity);
            CHECK(storage[capacity] == 0xab);
            for (const auto &ref : refs) CHECK(ref.next == ref.expected.rows);
        }
    }
}

static void checkBlurTiles() {
    for (int height : {47, 48, 191}) {
        const Size size{37, height};
        auto input = makeRandomBGR(height, size.width + 2, height).roi({1, 0, size.width, height});
        auto gray = cvtColor(input, COLOR_BGR2GRAY);
        for (int radius : {0, 1, 2, 5, 11}) {
            const Size kernel{3, 2 * radius + 1};
            const ImageGraphPlan graph(size, std::array{Step::gray(), Step::blur(0, kernel)}, {1});
            auto minimum = graph.planRows(SIZE_MAX);
            CHECK(minimum.mode == Mode::TILED);
            Output out{1, blur(gray, kernel)};
            std::vector<uint8_t> arena(minimum.resources.arenaBytes);
            const auto used = graph.runRows(input, arena.data(), arena.size(), Output::check, &out);
            CHECK(used.mode == Mode::TILED && out.next == height);
        }
    }
}

int main() {
    checkBlurTiles();
    checkTiles();
    const ImageGraphPlan odd({65, 53}, std::array{Step::gray()}, {0});
    CHECK(odd.planRows(SIZE_MAX, GraySource::YUYV).mode == Mode::UNSUPPORTED);
    CHECK(odd.planRows(SIZE_MAX, GraySource::UYVY).mode == Mode::UNSUPPORTED);
    constexpr Size size{64, 53};
    auto input = makeRandomBGR(55, 72, 407).roi({2, 1, size.width, size.height});
    const ImageGraphPlan chain(size, std::array{Step::gray(), Step::gaussian3(0)}, {1});
    const auto frame = chain.frameRequirements().arenaBytes;
    const auto rows = chain.rowPlan(1).workspaceBytes;
    CHECK(rows < frame);
    auto small = chain.planRows(rows - 1);
    CHECK(!small.fits && small.resources.arenaBytes == rows);
    CHECK(chain.planRows(frame).mode == Mode::LINEAR_STREAM);
    constexpr auto bgr = GraySource::BGR888;
    CHECK(chain.planRows(frame, bgr, Policy::PREFER_FRAME).mode == Mode::FRAME);
    CHECK(chain.planRows(frame - 1, bgr, Policy::PREFER_FRAME).mode == Mode::LINEAR_STREAM);
    Output out{1, gaussianBlur(cvtColor(input, COLOR_BGR2GRAY), {3, 3})};
    std::vector<uint8_t> arena(frame + 1, 0xab);
    CHECK(throwsAs<std::bad_alloc>([&] {
        chain.runRows(input, arena.data(), rows - 1, Output::check, &out);
    }));
    CHECK_THROWS(chain.runRows(input, input.data, rows, Output::check, &out));
    CHECK_THROWS(chain.runRows(input, arena.data(), rows, nullptr));
    CHECK_THROWS(chain.runRows(input, arena.data(), rows, Output::check, &out, GraySource::YUYV));
    CHECK(out.next == 0 && arena.front() == 0xab);
    auto fail = [](size_t, int, const uint8_t *, size_t, void *) { throw 1; };
    CHECK(throwsAs<int>([&] { chain.runRows(input, arena.data(), rows, fail); }));
    for (auto capacity : {rows, frame}) {
        out.next = 0;
        auto before = allocation_counter::calls.load();
        auto plan = chain.runRows(input, arena.data(), capacity, Output::check, &out, bgr,
                                  Policy::PREFER_FRAME);
        CHECK(allocation_counter::calls.load() == before);
        CHECK(plan.fits && plan.mode == (capacity == rows ? Mode::LINEAR_STREAM : Mode::FRAME));
        CHECK(out.next == size.height && arena.back() == 0xab);
    }

    const ImageGraphPlan down(size, std::array{Step::pyrDownGray()}, {0});
    CHECK(down.planRows(SIZE_MAX, bgr, Policy::STREAM_ONLY).mode == Mode::UNSUPPORTED);
    CHECK(!down.planRows(SIZE_MAX, GraySource::GRAY8).fits);
    auto gray = cvtColor(input, COLOR_BGR2GRAY);
    CHECK(throwsAs<std::invalid_argument>([&] {
        down.runRows(gray, arena.data(), frame, Output::check, &out, GraySource::GRAY8);
    }));
    out = {0, pyrDownGray(input)};
    arena.resize(down.layout().bytes());
    auto selected = down.runRows(input, arena.data(), arena.size(), Output::check, &out,
                                 bgr, Policy::PREFER_FRAME);
    CHECK(selected.mode == Mode::FRAME && out.next == out.expected.rows);

    const ImageGraphPlan single(size, std::array{Step::gray()}, {0});
    auto yuyv = Mat::zeros(55, 72, U8C2).roi({1, 1, size.width, size.height});
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
            yuyv.ptr(y)[2 * x] = gray.ptr(y)[x];
    out = {0, gray};
    auto plan = single.planRows(SIZE_MAX, GraySource::YUYV, Policy::PREFER_FRAME);
    CHECK(plan.mode == Mode::GRAPH_STREAM && plan.resources.inputBytes == 2 * size.width * size.height);
    arena.resize(plan.resources.arenaBytes + 1);
    single.runRows(yuyv, arena.data() + 1, arena.size() - 1, Output::check, &out,
                   GraySource::YUYV, Policy::PREFER_FRAME);
    CHECK(out.next == size.height);
    return testResult("graph_schedule");
}
