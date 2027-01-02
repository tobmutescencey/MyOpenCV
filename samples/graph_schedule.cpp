#include <array>
#include <cstdio>
#include <mycv/graph/image_graph.hpp>

int main() {
    using namespace mycv;
    using Step = GraphStep;
    constexpr Size size{320, 240};
    const ImageGraphPlan graph(size, std::array{Step::gray(), Step::gaussian3(0),
                                                Step::binary(1, 110), Step::erode3(2),
                                                Step::dilate3(3)}, {4});
    Mat input(size.height, size.width, U8C3);
    for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width * 3; ++x)
            input.ptr(y)[x] = uint8_t(x * 13 + y * 31);

    // 桌面示例只分配一次大块内存，通过限制可用的前缀长度模拟不同预算。
    alignas(64) static std::array<std::byte, 128 * 1024> arena;
    constexpr auto policy = GraphRowPolicy::PREFER_FRAME;
    constexpr auto source = GraySource::BGR888;
    auto collect = [](size_t, int, const uint8_t *row, size_t width, void *ctx) {
        auto &sum = *static_cast<size_t *>(ctx);
        for (size_t x = 0; x < width; ++x)
            sum += row[x];
    };
    size_t expected = 0;
    for (size_t budget : {128 * 1024, 8 * 1024, 1024}) {
        const auto plan = graph.planRows(budget, source, policy);
        if (!plan.fits) {
            std::printf("%zu B: insufficient, need %zu B\n", budget, plan.resources.arenaBytes);
            if (budget != 1024) return 1;
            continue;
        }
        size_t sum = 0;
        const auto result = graph.runRows(input, arena.data(), budget, collect, &sum, source, policy);
        const bool frame = result.mode == GraphRowMode::FRAME;
        std::printf("%zu B: %s, arena %zu B, sum %zu\n", budget, frame ? "frame" : "linear stream",
                    result.resources.arenaBytes, sum);
        if (budget == arena.size()) {
            if (!frame) return 1;
            expected = sum;
        } else if (result.mode != GraphRowMode::LINEAR_STREAM || sum != expected) {
            return 1;
        }
    }

    const ImageGraphPlan pyramid(size, std::array{Step::pyrDownGray(), Step::blur(0, {5, 5})},
                                 {1});
    size_t frameSum = 0;
    const auto frame = pyramid.runRows(input, arena.data(), arena.size(), collect, &frameSum,
                                       source, policy);
    if (frame.mode != GraphRowMode::FRAME) return 1;
    std::printf("pyramid frame: arena %zu B, sum %zu\n", frame.resources.arenaBytes, frameSum);
    for (size_t budget : {12 * 1024, 24 * 1024}) {
        size_t sum = 0;
        const auto result = pyramid.runRows(input, arena.data(), budget, collect, &sum, source,
                                            policy);
        if (result.mode != GraphRowMode::TILED || sum != frameSum) return 1;
        std::printf("%zu B: tile %zu rows, halo %zu per side, arena %zu B, sum %zu\n", budget,
                    result.tileRows, result.haloRows, result.resources.arenaBytes, sum);
    }
}
