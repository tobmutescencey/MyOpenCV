#include <cstdio>
#include <mycv/graph/image_graph.hpp>

int main() {
    using namespace mycv;
    using Step = GraphStep;
    constexpr Size size{128, 72};
    enum Node { Gray, Smooth, SmoothMask, RawMask };
    const std::array steps{Step::pyrDownGray(), Step::blur(Gray, {5, 5}), Step::binary(Smooth, 127),
                           Step::binary(Gray, 127)};
    alignas(64) static std::byte arena[8192];
    const ImageGraphPlan graph(size, steps, {SmoothMask, RawMask}, sizeof arena);
    const auto &layout = graph.layout();
    std::printf("arena %zu / %zu B, alignment %zu\n", layout.bytes(), sizeof arena,
                layout.alignment());
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto range = layout.lifetime(i);
        const auto work = layout.lifetime(i + steps.size());
        std::printf("node %zu [%zu,%zu) output %zu B at %zu, scratch %zu B at %zu\n", i,
                    range.begin, range.end, range.bytes, layout.offset(i), work.bytes,
                    layout.offset(i + steps.size()));
    }
    Mat input(size.height, size.width, U8C3);
    for (int frame = 0; frame < 2; ++frame) {
        for (int y = 0; y < size.height; ++y)
            for (int x = 0; x < 3 * size.width; ++x)
                input.ptr(y)[x] = uint8_t(37 * x + 13 * y + x * y + frame);
        auto result = graph.run(input, arena, sizeof arena);
        size_t different = 0;
        for (int y = 0; y < result[RawMask].rows; ++y)
            for (int x = 0; x < result[RawMask].cols; ++x)
                different += result[RawMask].ptr(y)[x] != result[SmoothMask].ptr(y)[x];
        std::printf("frame %d: masks differ at %zu pixels\n", frame, different);
    }
}
