#include "allocation_counter.hpp"
#include "test_utils.hpp"
#include <cstring>
#include <mycv/graph/image_graph.hpp>
#include <mycv/imgproc/morph.hpp>

using namespace mycv;
namespace {
constexpr size_t N = 10;
using Step = GraphStep;
struct Reference {
    std::array<Mat, N> images;
    std::array<int, N> rows{};
    void compare(size_t node, int y, const uint8_t *row, size_t width) {
        const auto &img = images.at(node);
        CHECK(width == size_t(img.cols) && y >= 0 && y < img.rows &&
              std::memcmp(img.ptr(y), row, width) == 0);
    }
};

void visit(size_t node, int y, const uint8_t *row, size_t width, void *context) {
    auto &ref = *static_cast<Reference *>(context);
    CHECK(ref.rows.at(node)++ == y);
    ref.compare(node, y, row, width);
}

struct Spec {
    size_t op, a, b;
    uint8_t threshold;
};

bool trial(unsigned seed) {
    std::mt19937 rng(seed);
    const Size size{1 + int(rng() % 67), 1 + int(rng() % 13)};
    const auto input = makeRandomBGR(size.height, size.width + 2, seed)
                           .roi({1, 0, size.width, size.height});
    std::array<Spec, N> spec{};
    std::array steps{Step::gray(), Step::gray(), Step::gray(), Step::gray(), Step::gray(),
                     Step::gray(), Step::gray(), Step::gray(), Step::gray(), Step::gray()};
    Reference ref;
    auto &img = ref.images;
    img[0] = cvtColor(input, COLOR_BGR2GRAY);
    const auto kernel = getStructuringElement(MORPH_RECT, {3, 3});
    for (size_t i = 1; i < N; ++i) {
        // 优先生成连续链，也允许从任意前序节点分支或汇合。
        spec[i] = {size_t(rng() % 7), rng() % 2 ? i - 1 : rng() % i, rng() % i, uint8_t(rng())};
        auto [op, a, b, t] = spec[i];
        switch (op) {
        case 0:
            steps[i] = Step::binary(a, t);
            img[i] = threshold(img[a], t, 255, THRESH_BINARY);
            break;
        case 1:
            steps[i] = Step::erode3(a);
            img[i] = erode(img[a], kernel);
            break;
        case 2:
            steps[i] = Step::dilate3(a);
            img[i] = dilate(img[a], kernel);
            break;
        case 3:
        case 4:
            steps[i] = Step::gaussian3(a);
            img[i] = gaussianBlur(img[a], {3, 3});
            break;
        default:
            steps[i] = Step::subtract(a, b);
            img[i] = subtract(img[a], img[b]);
        }
    }
    const size_t mid = rng() % (N - 1);
    try {
        const ImageGraphPlan graph(size, steps, {mid, N - 1}, SIZE_MAX,
                                   PlanningStrategy::BestOfHeuristics);
        const auto bytes = graph.streamPlan().workspaceBytes;
        std::vector<uint8_t> frame(graph.layout().bytes()), storage(bytes + 2, 0xab);
        Workspace work(storage.data() + 1, bytes);
        auto stream = graph.makeGraphStream(work, visit, &ref);
        auto calls = allocation_counter::calls.load();
        auto out = graph.run(input, frame.data(), frame.size());
        stream.pushRows(ConstImageView(input));
        stream.finish();
        CHECK(allocation_counter::calls.load() == calls);
        CHECK(storage.front() == 0xab && storage.back() == 0xab && work.peakBytes() <= bytes);
        for (size_t i = 0; i < N; ++i) {
            bool keep = i == mid || i == N - 1;
            CHECK(out[i].empty() == !keep);
            CHECK(ref.rows[i] == (keep ? size.height : 0));
            if (keep)
                for (int y = 0; y < size.height; ++y)
                    ref.compare(i, y, out[i].ptr(y), out[i].cols);
        }
        ref.rows.fill(0);
        const auto budget = std::min(frame.size(), bytes);
        const auto chosen = graph.runRows(input, frame.data(), budget, visit, &ref);
        CHECK(chosen.fits && chosen.resources.arenaBytes == budget);
        CHECK(chosen.mode == (frame.size() <= bytes ? GraphRowMode::FRAME
                                                     : GraphRowMode::GRAPH_STREAM));
        CHECK(allocation_counter::calls.load() == calls);
        for (size_t i = 0; i < N; ++i)
            CHECK(ref.rows[i] == (i == mid || i == N - 1 ? size.height : 0));
        ref.rows.fill(0);
        const auto costPlan = graph.runRows(input, frame.data(), frame.size(), visit, &ref,
                                            GraySource::BGR888, GraphRowPolicy::MIN_COST);
        CHECK(costPlan.fits && costPlan.cost.total() > 0);
        CHECK(allocation_counter::calls.load() == calls);
        for (size_t i = 0; i < N; ++i)
            CHECK(ref.rows[i] == (i == mid || i == N - 1 ? size.height : 0));
        if (seed < 512) {
            GraphCostModel model;
            model.gaussianBinary = 100;
            constexpr auto source = GraySource::BGR888;
            constexpr auto policy = GraphRowPolicy::MIN_COST;
            const auto optimized = ImageGraphPlan<N>::optimizeFusion(
                size, steps, {mid, N - 1}, budget, source, model,
                PlanningStrategy::BestOfHeuristics);
            ref.rows.fill(0);
            const auto plan = optimized.runRows(input, frame.data(), budget, visit, &ref, source,
                                                policy, model);
            CHECK(plan.cost.total() <= graph.planRows(budget, source, policy, model).cost.total());
            for (size_t i = 0; i < N; ++i)
                CHECK(ref.rows[i] == (i == mid || i == N - 1 ? size.height : 0));
            CHECK(allocation_counter::calls.load() == calls);
        }
        if (!g_failed) return true;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    std::fprintf(stderr, "seed=%u size=%dx%d outputs=%zu,9 gray", seed, size.width, size.height, mid);
    for (size_t i = 1; i < N; ++i) {
        auto [op, a, b, t] = spec[i];
        std::fprintf(stderr, " op%zu(%zu,%zu,%u)", op, a, b, unsigned(t));
    }
    std::fprintf(stderr, "\n");
    return false;
}
} // namespace

int main() {
    for (unsigned seed = 0; seed < 10000; ++seed)
        if (!trial(seed)) return 1;
    return 0;
}
