#include "allocation_counter.hpp"
#include "test_utils.hpp"
#include <mycv/core/stat.hpp>
#include <mycv/graph/image_graph.hpp>

using namespace mycv;
using Step = GraphStep;
using Mode = GraphRowMode;
constexpr auto policy = GraphRowPolicy::MIN_COST;
constexpr auto bgr = GraySource::BGR888;

struct Candidates {
    std::array<GraphRowPlan, 32> plans{};
    size_t count = 0;

    static void collect(const GraphRowPlan &plan, void *context) {
        auto &self = *static_cast<Candidates *>(context);
        self.plans.at(self.count++) = plan;
    }
};

static void checkRanking() {
    const ImageGraphPlan graph({64, 48}, std::array{Step::gray(), Step::binary(0, 17)}, {1});
    GraphCostModel model;
    Candidates trace;
    auto best = graph.planRows(SIZE_MAX, bgr, policy, model, Candidates::collect, &trace);
    CHECK(trace.count == 2 && trace.plans[0].mode == Mode::FRAME);
    CHECK(best.mode == Mode::GRAPH_STREAM && best.fits);
    CHECK(best.cost.compute == 64 * 48 * model.bgr); // 阈值操作已融合。
    CHECK(best.cost.transferBytes == 64 * 48 * 4);
    CHECK(best.cost.dispatch == 48 * model.dispatchRow);
    const size_t minimum = best.resources.arenaBytes;
    CHECK(minimum < graph.layout().bytes());

    model.dispatchRow = 10000;
    CHECK(graph.planRows(SIZE_MAX, bgr, policy, model).mode == Mode::FRAME);
    CHECK(graph.planRows(minimum, bgr, policy, model).mode == Mode::GRAPH_STREAM);
    auto failed = graph.planRows(minimum - 1, bgr, policy, model);
    CHECK(!failed.fits && failed.resources.arenaBytes == minimum);
    model.transferByte = model.dispatchRow = 0;
    CHECK(graph.planRows(SIZE_MAX, bgr, policy, model).mode == Mode::GRAPH_STREAM);
    CHECK(graph.planRows(SIZE_MAX).cost.tiles == 0);
    CHECK(graph.planRows(SIZE_MAX, GraySource::GRAY8, policy).mode == Mode::GRAPH_STREAM);
    for (double invalid : {-1., std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
        model.cacheBytes = 0;
        model.spillByte = invalid;
        CHECK(throwsAs<std::invalid_argument>([&] { graph.planRows(SIZE_MAX, bgr, policy, model); }));
    }
    model.spillByte = 0;
    model.bgr = std::numeric_limits<double>::max();
    CHECK(throwsAs<std::overflow_error>([&] { graph.planRows(SIZE_MAX, bgr, policy, model); }));
}

static void checkCalibration() {
    const ImageGraphPlan graph({640, 480},
                               std::array{Step::gray(), Step::gaussian3(0), Step::binary(1, 110),
                                          Step::erode3(2), Step::dilate3(3), Step::blur(0, {7, 7})},
                               {4});
    const auto plan = graph.planRows(SIZE_MAX, GraySource::YUYV, policy, GraphCostModel::f407Vga());
    CHECK(graph.pruned(5) && plan.mode == Mode::GRAPH_STREAM);
    // 每个实测内核各做一次除法和乘法，容许不足一个周期的舍入误差。
    CHECK(std::abs(plan.cost.compute - (993079 + 3682080 + 704745 + 1508637)) < 1e-6);
    CHECK(plan.cost.repeated == 0 && plan.cost.tiles == 1);
}

static void checkTiling() {
    const ImageGraphPlan graph({320, 241}, std::array{Step::pyrDownGray(), Step::blur(0, {5, 5})},
                               {1});
    GraphCostModel model;
    Candidates trace;
    const auto limited = graph.planRows(24 * 1024, bgr, policy, model);
    CHECK(limited.mode == Mode::TILED && limited.tileRows == 89 && limited.cost.tiles == 3);
    const auto frame = graph.planRows(SIZE_MAX, bgr, policy, model);
    CHECK(frame.mode == Mode::FRAME && frame.cost.repeated == 0);
    model.cacheBytes = 13000;
    model.spillByte = 50;
    const auto best = graph.planRows(SIZE_MAX, bgr, policy, model, Candidates::collect, &trace);
    CHECK(best.mode == Mode::TILED && best.cost.cache == 0 && best.cost.repeated > 0);
    CHECK(trace.count > 3 && trace.plans[0].cost.cache > 0);
    CHECK(best.resources.arenaBytes > graph.planRows(SIZE_MAX).resources.arenaBytes);
    // 穷举合法的偶数推进量，核对跳过等价区间后的搜索结果。
    size_t index = 1, previous = 0;
    for (size_t advance = 2; advance < 228; advance += 2) {
        const auto tiles = (228 + advance - 1) / advance;
        if (tiles == previous) continue;
        CHECK(trace.plans.at(index).tileRows == advance + 13);
        CHECK(trace.plans.at(index).cost.tiles == tiles);
        previous = tiles;
        ++index;
    }
    CHECK(index == trace.count);
    for (size_t i = 1; i < trace.count; ++i) {
        const auto &p = trace.plans[i];
        CHECK(p.cost.total() >= best.cost.total());
        size_t top = 0, tiles = 1;
        while (top + p.tileRows < 241) {
            top += p.tileRows - 2 * p.haloRows - 1;
            ++tiles;
        }
        CHECK(p.cost.tiles == tiles);
    }
    auto input = makeRandomBGR(243, 328, 771).roi({3, 1, 320, 241});
    auto ref = blur(pyrDownGray(input), {5, 5});
    struct Sink {
        const Mat &ref;
        int next = 0;
    } sink{ref};
    auto check = [](size_t node, int y, const uint8_t *row, size_t width, void *ctx) {
        auto &s = *static_cast<Sink *>(ctx);
        CHECK(node == 1 && y == s.next++ && width == size_t(s.ref.cols));
        CHECK(std::memcmp(s.ref.ptr(y), row, width) == 0);
    };
    std::vector<uint8_t> arena(best.resources.arenaBytes + 1, 0xab);
    const auto before = allocation_counter::calls.load();
    auto actual = graph.runRows(input, arena.data(), arena.size() - 1, check, &sink, bgr, policy,
                                model);
    CHECK(allocation_counter::calls.load() == before);
    CHECK(actual.tileRows == best.tileRows && actual.cost.total() == best.cost.total());
    CHECK(sink.next == ref.rows && arena.back() == 0xab);
}

static void checkFusion() {
    const std::array steps{Step::gray(), Step::gaussian3(0), Step::binary(1, 120),
                           Step::gaussian3(2), Step::binary(3, 95)};
    using Graph = ImageGraphPlan<5>;
    const Size size{64, 48};
    const Graph baseline(size, steps, {4});
    GraphCostModel model;
    CHECK(Graph::optimizeFusion(size, steps, {4}, SIZE_MAX).canStream());
    // 提高高斯与阈值融合的代价，验证搜索能同时选中两个切点。
    model.gaussianBinary = 100;
    const auto before = allocation_counter::calls.load();
    auto graph = Graph::optimizeFusion(size, steps, {4}, SIZE_MAX, bgr, model);
    CHECK(allocation_counter::calls.load() == before);
    auto plan = graph.planRows(SIZE_MAX, bgr, policy, model);
    CHECK(plan.cost.total() < baseline.planRows(SIZE_MAX, bgr, policy, model).cost.total());
    CHECK(plan.cost.compute == 64 * 48 * (model.bgr + 2 * (model.gaussian + model.binary)));
    CHECK(graph.streamPlan().segments == 3);
    CHECK(throwsAs<std::bad_alloc>([&] { Graph::optimizeFusion(size, steps, {4}, 0); }));

    auto input = makeRandomBGR(50, 70, 151).roi({3, 1, 64, 48});
    auto gray = cvtColor(input, COLOR_BGR2GRAY);
    auto mask = threshold(gaussianBlur(gray, {3, 3}), 120, 255, THRESH_BINARY);
    auto ref = threshold(gaussianBlur(mask, {3, 3}), 95, 255, THRESH_BINARY);
    std::vector<uint8_t> frame(graph.layout().bytes());
    auto images = graph.run(input, frame.data(), frame.size());
    CHECK(norm(images[4], ref, NORM_INF) == 0);
    Mat result(48, 64, U8C1);
    auto copy = [](size_t i, int y, const uint8_t *row, size_t bytes, void *ctx) {
        CHECK(i == 4 && bytes == 64);
        std::memcpy(static_cast<Mat *>(ctx)->ptr(y), row, bytes);
    };
    std::vector<uint8_t> arena(plan.resources.arenaBytes);
    graph.runRows(input, arena.data(), arena.size(), copy, &result, bgr, policy, model);
    CHECK(norm(result, ref, NORM_INF) == 0);
}

static void checkCse() {
    const Size size{64, 48};
    const std::array steps{Step::gray(), Step::gaussian3(0), Step::binary(1, 90),
                           Step::gray(), Step::gaussian3(3), Step::binary(4, 160),
                           Step::subtract(2, 5), Step::subtract(5, 2)};
    using Graph = ImageGraphPlan<8>;
    const auto outputs = {size_t{6}, size_t{7}};
    const auto rewritten = Graph::eliminateCommonSubexpressions(steps, outputs);
    const Graph shared(size, rewritten, outputs);
    CHECK(shared.pruned(3) && shared.pruned(4));
    CHECK(!shared.pruned(2) && !shared.pruned(5));
    const auto input = makeRandomBGR(50, 69, 357).roi({2, 1, 64, 48});
    auto smooth = gaussianBlur(cvtColor(input, COLOR_BGR2GRAY), {3, 3});
    auto lo = threshold(smooth, 90, 255, THRESH_BINARY);
    auto hi = threshold(smooth, 160, 255, THRESH_BINARY);
    std::vector<uint8_t> arena(shared.layout().bytes());
    auto images = shared.run(input, arena.data(), arena.size());
    CHECK(norm(images[6], subtract(lo, hi), NORM_INF) == 0);
    CHECK(norm(images[7], subtract(hi, lo), NORM_INF) == 0);

    const auto before = allocation_counter::calls.load();
    const auto chosen = Graph::optimizeFusion(size, steps, {2, 5}, SIZE_MAX);
    CHECK(chosen.pruned(3) && chosen.pruned(4));
    CHECK(allocation_counter::calls.load() == before);
    const Graph retained(size, Graph::eliminateCommonSubexpressions(steps, {1, 4}), {1, 4});
    arena.resize(retained.layout().bytes());
    auto pair = retained.run(input, arena.data(), arena.size());
    CHECK(pair[1].ptr(0) != pair[4].ptr(0));
    CHECK(norm(pair[1], pair[4], NORM_INF) == 0);
    auto invalid = steps;
    invalid[3] = Step::binary(4, 11);
    CHECK(throwsAs<std::runtime_error>([&] { Graph::eliminateCommonSubexpressions(invalid, outputs); }));
}

int main() {
    checkCse();
    checkFusion();
    checkRanking();
    checkCalibration();
    checkTiling();
    return testResult("graph_cost");
}
