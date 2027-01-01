#include "test_utils.hpp"
#include <algorithm>
#include <mycv/mycv.hpp>
#include <random>

using namespace mycv;
using Results = std::vector<ComponentStats>;

static void collect(const ComponentStats &s, void *data) {
    static_cast<Results *>(data)->push_back(s);
}

static Mat thresholdReference(const Mat &src, const ComponentOptions &opt) {
    Mat mask(src.rows, src.cols, U8C1);
    int r = opt.localRadius;
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x) {
            int value = src.ptr(y)[x];
            bool hit = (value > opt.threshold) != opt.dark;
            if (r) {
                int sum = 0, n = 0;
                for (int j = std::max(0, y - r); j <= std::min(src.rows - 1, y + r); ++j)
                    for (int i = std::max(0, x - r); i <= std::min(src.cols - 1, x + r); ++i) {
                        sum += src.ptr(j)[i];
                        ++n;
                    }
                int delta = n * value - sum;
                hit = (opt.dark ? -delta : delta) > opt.minContrast * n;
            }
            mask.ptr(y)[x] = hit ? 255 : 0;
        }
    return mask;
}

static void compare(const Results &actual, const Results &expected) {
    CHECK(actual.size() == expected.size());
    for (size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
        auto &a = actual[i], &b = expected[i];
        CHECK(a.pixels == b.pixels && a.touchesBorder == b.touchesBorder);
        CHECK(a.bounds.x == b.bounds.x && a.bounds.y == b.bounds.y);
        CHECK(a.bounds.width == b.bounds.width && a.bounds.height == b.bounds.height);
        CHECK(a.cx == b.cx && a.cy == b.cy && a.spread == b.spread);
        CHECK(a.anisotropy == b.anisotropy && a.h3 == b.h3 && a.h4 == b.h4);
    }
}

static void checkStream(Size size, ComponentOptions opt, std::mt19937 &rng) {
    std::vector<uint8_t> storage(componentStreamWorkspaceBytes(size, opt) + 1);
    Workspace ws(storage.data() + 1, storage.size() - 1);
    Results results;
    ComponentStream stream(size, ws, collect, &results, opt);
    std::vector<uint8_t> line(size.width + 7);
    Mat frame(size.height, size.width, U8C1);
    for (int iteration = 0; iteration < 2; ++iteration) {
        stream.reset();
        results.clear();
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x)
                frame.ptr(y)[x] = line[x] = uint8_t(rng());
            stream.pushRow(line.data(), line.size());
            std::fill(line.begin(), line.end(), 0);
        }
        stream.finish();
        auto binary = opt;
        binary.localRadius = binary.threshold = 0;
        binary.dark = false;
        auto expected = analyzeComponents(thresholdReference(frame, opt), binary);
        compare(results, expected);
        compare(analyzeComponents(frame, opt), expected);
        CHECK(ws.allocations() == 0 && ws.peakBytes() <= storage.size() - 1);
    }
}

static void checkRequiredPixel() {
    // 点击最右分量。左侧分量先闭合，右侧分量压紧后再并入较大的中间分量。
    uint8_t data[][9] = {{1, 0, 0, 1, 1, 0, 0, 0, 1},
                         {0, 0, 0, 1, 1, 0, 0, 0, 1},
                         {0, 0, 0, 1, 1, 1, 1, 1, 1},
                         {1, 0, 0, 0, 0, 0, 0, 0, 0}};
    Mat image = Mat::wrap(4, 9, U8C1, data, sizeof(data), 9);
    ComponentOptions options;
    options.requiredPixel = {8, 0};
    auto components = analyzeComponents(image, options);
    CHECK(components.size() == 1 && components[0].pixels == 12);
    options.requiredPixel = {6, 1}; // 位于外接框内的背景
    CHECK(analyzeComponents(image, options).empty());
    options.requiredPixel = {0, 3};
    components = analyzeComponents(image, options);
    CHECK(components.size() == 1 && components[0].bounds.y == 3);
    options.requiredPixel = {9, 0};
    CHECK_THROWS(analyzeComponents(image, options));
    CHECK_THROWS(componentStreamWorkspaceBytes({9, 4}, options));
}

int main() {
    checkRequiredPixel();
    std::mt19937 rng(12);
    ComponentOptions opt;
    for (int radius : {1, 2, 4}) {
        opt.localRadius = radius;
        const auto base = componentStreamWorkspaceBytes({13, 1}, opt);
        for (int h = 1; h <= 4 * radius + 3; ++h) {
            const auto bytes = componentStreamMemory({13, h}, opt).workspaceBytes;
            CHECK(bytes == base + 13u * std::min(h - 1, 2 * radius));
            checkStream({13, h}, opt, rng);
        }
    }
    opt.threshold = 127;
    for (auto mode : {ComponentMode::Basic, ComponentMode::Centroid, ComponentMode::Geometry,
                      ComponentMode::Full})
        for (int connectivity : {4, 8})
            for (int radius : {0, 1, 3, 9, 32767})
                for (bool dark : {false, true}) {
                    opt.mode = mode;
                    opt.connectivity = connectivity;
                    opt.localRadius = radius;
                    opt.dark = dark;
                    checkStream({19, 27}, opt, rng);
                    checkStream({1, 1}, opt, rng);
                    checkStream({1, 15}, opt, rng);
                    checkStream({12, 1}, opt, rng);
                }

    Workspace ws;
    Results results;
    ComponentStream stream({2, 3}, ws, collect, &results);
    uint8_t on[]{1, 1}, off[]{0, 0};
    CHECK_THROWS(stream.pushRow(nullptr, 2));
    CHECK_THROWS(stream.pushRow(on, 1));
    stream.pushRow(on, 2);
    CHECK_THROWS(stream.finish());
    stream.reset();
    stream.pushRow(on, 2);
    stream.pushRow(off, 2);
    CHECK(results.size() == 1 && results.front().pixels == 2);
    stream.pushRow(on, 2);
    CHECK_THROWS(stream.pushRow(off, 2));
    stream.finish();
    CHECK(results.size() == 2 && results.back().bounds.y == 2);
    CHECK_THROWS(stream.finish());
    CHECK_THROWS(componentStreamWorkspaceBytes({1, 0}));

    uint8_t tiny[512]{};
    Workspace small(tiny, sizeof(tiny));
    CHECK(
        throwsAs<std::bad_alloc>([&] { ComponentStream s({640, 480}, small, collect, &results); }));
    Workspace other;
    auto fail = [](const ComponentStats &, void *) { throw std::runtime_error("visitor"); };
    ComponentStream interrupted({2, 1}, other, fail);
    interrupted.pushRow(on, 2);
    CHECK_THROWS(interrupted.finish());
    interrupted.reset();
    interrupted.pushRow(off, 2);
    interrupted.finish();
    return testResult("test_component_stream");
}
