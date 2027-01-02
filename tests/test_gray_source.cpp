#include "test_utils.hpp"
#include <array>
#include <mycv/graph/image_graph.hpp>
#include <vector>

using namespace mycv;
using Source = GraySource;
using Step = GraphStep;

namespace {
struct Expected {
    std::vector<uint8_t> pixels;
    int rows[2]{};
};

void verify(size_t node, int y, const uint8_t *row, size_t width, void *ctx) {
    auto &ref = *static_cast<Expected *>(ctx);
    CHECK(y == ref.rows[node]++);
    for (size_t x = 0; x < width; ++x) {
        auto gray = ref.pixels[y * width + x];
        CHECK(row[x] == (node ? (gray > 127 ? 255 : 0) : gray));
    }
}

void check(Source source) {
    const bool rgb = source == Source::RGB565_LE || source == Source::RGB565_BE;
    const int w = rgb ? 257 : 66, h = rgb ? 256 : 3;
    const int type = source == Source::GRAY8 ? U8C1 : U8C2;
    const size_t bytes = w * elemSize(type), stride = bytes + 5;
    std::vector<uint8_t> buffer(1 + stride * h, 0xa5);
    Expected expected;
    for (int y = 0; y < h; ++y) {
        auto *p = buffer.data() + 1 + y * stride;
        for (int x = 0; x < w; ++x) {
            uint16_t v = uint16_t(y * w + x);
            if (rgb) {
                const bool le = source == Source::RGB565_LE;
                p[2 * x + le] = uint8_t(v >> 8);
                p[2 * x + !le] = uint8_t(v);
                const int r = (v >> 11) * 8 + (v >> 13);
                const int g = ((v >> 5) & 63) * 4 + ((v >> 9) & 3);
                const int b = (v & 31) * 8 + ((v >> 2) & 7);
                expected.pixels.push_back((9798 * r + 19235 * g + 3735 * b + 16384) / 32768);
            } else {
                p[source == Source::GRAY8 ? x : 2 * x + (source == Source::UYVY)] = uint8_t(v);
                expected.pixels.push_back(uint8_t(v));
            }
        }
    }
    const auto saved = buffer;
    const auto view =
        ConstImageView::wrap(h, w, type, buffer.data() + 1, buffer.size() - 1, stride);
    RowPipelineOptions options;
    options.graySource = source;
    const ImageGraphPlan graph(Size{w, h}, std::array{Step::gray(), Step::binary(0, 127)}, {0, 1});
    const auto req = graph.streamRequirements(options);
    CHECK(req.inputBytes == bytes);
    CHECK(req.workspaceBytes == graph.streamRequirements().workspaceBytes);
    std::vector<uint8_t> storage(req.workspaceBytes);
    Workspace work(storage.data(), storage.size());
    auto stream = graph.makeGraphStream(work, verify, &expected, options);
    CHECK_THROWS(stream.pushRow(view.ptr(0), bytes - 1));
    CHECK_THROWS(stream.pushRows(ConstImageView::wrap(1, w, U8C3, saved.data(), saved.size())));
    for (int frame = 0; frame < 2; ++frame) {
        if (frame) stream.reset();
        expected.rows[0] = expected.rows[1] = 0;
        stream.pushRows(view);
        stream.finish();
        CHECK(expected.rows[0] == h && expected.rows[1] == h);
    }
    CHECK(work.allocations() == 0 && buffer == saved);

    const auto fused = [](int y, const uint8_t *row, size_t n, void *ctx) {
        verify(1, y, row, n, ctx);
    };
    expected.rows[1] = 0;
    std::vector<uint8_t> scratch(req.workspaceBytes);
    Workspace ws(scratch.data(), scratch.size());
    RowPipeline pipe({w, h}, {{RowOp::BgrToGray}, {RowOp::Binary, 127}}, ws, fused, &expected,
                     options);
    CHECK(pipe.plan().inputRowBytes == bytes);
    pipe.pushRows(view);
    pipe.finish();
    CHECK(expected.rows[1] == h && buffer == saved);
}
} // namespace

int main() {
    for (auto source :
         {Source::GRAY8, Source::YUYV, Source::UYVY, Source::RGB565_LE, Source::RGB565_BE})
        check(source);
    const ImageGraphPlan graph(Size{3, 1}, std::array{Step::gray()}, {0});
    for (auto source : {Source::YUYV, Source::UYVY, static_cast<Source>(255)}) {
        RowPipelineOptions options;
        options.graySource = source;
        CHECK_THROWS(graph.streamRequirements(options));
    }
    return testResult("gray_source");
}
