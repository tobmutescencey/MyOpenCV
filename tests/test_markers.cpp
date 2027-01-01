#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/mycv.hpp>

using namespace mycv;

static void render(Mat &image, double radius, double angle, int bg, int fg) {
    double c = std::cos(angle), s = std::sin(angle);
    for (int y = 0; y < image.rows; ++y) {
        auto row = image.ptr(y);
        for (int x = 0; x < image.cols; ++x) {
            double dx = (x % 80 - 40) / radius, dy = (y - 40) / radius;
            double u = dx * c + dy * s, v = dy * c - dx * s;
            bool hit = x < 80    ? u * u + v * v <= 1
                       : x < 160 ? std::max(std::abs(u), std::abs(v)) <= .70710678
                                 : v >= -.5 && v + std::sqrt(3.) * std::abs(u) <= 1;
            row[x] = hit ? fg : bg;
        }
    }
}

static void checkLocal() {
    auto image = Mat::zeros(50, 100, U8C1).roi({4, 3, 91, 43});
    Mat reference = Mat::zeros(image.rows, image.cols, U8C1);
    MarkerOptions options;
    options.localRadius = 20;
    options.minContrast = 18;
    std::vector<uint8_t> storage(markerWorkspaceBytes(image.cols, options) + 1);
    Workspace workspace(storage.data() + 1, storage.size() - 1);
    std::vector<GeometricMarker> actual;
    for (bool dark : {false, true}) {
        options.dark = dark;
        for (int y = 0; y < image.rows; ++y)
            for (int x = 0; x < image.cols; ++x) {
                int bg = 20 + x + (x * 13 + y * 7) % 9;
                bool square = x >= 2 && x < 18 && y >= 2 && y < 18;
                bool disk = (x - 71) * (x - 71) + (y - 31) * (y - 31) <= 81;
                int gray = bg + (square || disk ? 110 : 0);
                image.ptr(y)[x] = uint8_t(dark ? 255 - gray : gray);
            }
        for (int r : {1, 20, 46, 32767}) {
            options.localRadius = r;
            for (int y = 0; y < image.rows; ++y)
                for (int x = 0; x < image.cols; ++x) {
                    int sum = 0, n = 0;
                    for (int j = std::max(0, y - r); j <= std::min(image.rows - 1, y + r); ++j) {
                        auto row = image.ptr(j);
                        for (int i = std::max(0, x - r); i <= std::min(image.cols - 1, x + r);
                             ++i) {
                            sum += row[i];
                            ++n;
                        }
                    }
                    int delta = n * image.ptr(y)[x] - sum;
                    reference.ptr(y)[x] =
                        (dark ? -delta : delta) > options.minContrast * n ? 255 : 0;
                }
            auto expected = detectGeometricMarkers(reference);
            detectGeometricMarkers(image, actual, workspace, options);
            CHECK(actual.size() == expected.size());
            if (r == 20) CHECK(actual.size() == 2);
            for (size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
                CHECK(actual[i].shape == expected[i].shape &&
                      actual[i].pixels == expected[i].pixels);
                CHECK(actual[i].center.x == expected[i].center.x &&
                      actual[i].center.y == expected[i].center.y);
            }
        }
    }
    CHECK(workspace.allocations() == 0 && workspace.peakBytes() <= storage.size() - 1);
    options.localRadius = -1;
    CHECK_THROWS(markerWorkspaceBytes(image.cols, options));
    options.localRadius = 10;
    options.minContrast = 256;
    CHECK_THROWS(detectGeometricMarkers(image, options));
}

static void checkQuality() {
    auto frame = Mat::zeros(80, 300, U8C1);
    frame.roi({10, 20, 40, 40}).setTo(255);
    frame.roi({70, 20, 38, 40}).setTo(255);
    frame.roi({130, 20, 32, 40}).setTo(255);
    circle(frame, {210, 40}, 16, 255, -1);
    circle(frame, {242, 40}, 16, 255, -1);
    auto all = detectGeometricMarkers(frame);
    CHECK(all.size() == 2);
    if (all.size() != 2) return;
    CHECK(all[0].quality > .99 && all[1].quality > 0 && all[1].quality < .5);
    MarkerOptions options;
    const auto req = markerMemory({frame.cols, frame.rows}, options, 1);
    CHECK(req.workspaceBytes == markerWorkspaceBytes(frame.cols, options));
    CHECK(req.outputBytes == sizeof(GeometricMarker) && req.bound == MemoryBound::CapacityBound);
    std::vector<uint8_t> storage(req.workspaceBytes);
    Workspace ws(storage.data(), storage.size());
    std::vector<GeometricMarker> limited;
    limited.reserve(1);
    CHECK(detectGeometricMarkers(frame, limited, ws, options, 1) == all.size());
    CHECK(limited.size() == 1 && limited.front().bounds.x == all.front().bounds.x);
    options.minQuality = all[1].quality;
    CHECK(detectGeometricMarkers(frame, options).size() == 2);
    options.minQuality = .5;
    auto kept = detectGeometricMarkers(frame, options);
    CHECK(kept.size() == 1 && kept[0].bounds.x == 10);
    options.minQuality = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(detectGeometricMarkers(frame, options));
    options.minQuality = 1.01;
    CHECK_THROWS(detectGeometricMarkers(frame, options));
}

static void checkColor() {
    auto frame = Mat::zeros(92, 250, U8C3).roi({2, 1, 240, 80});
    Mat pattern(80, 240, U8C1);
    render(pattern, 20, .3, 0, 255);
    for (int y = 0; y < frame.rows; ++y)
        for (int x = 0; x < frame.cols; ++x)
            if (pattern.ptr(y)[x]) frame.ptr(y)[3 * x + 2] = 50;
    ColorMarkerOptions o;
    o.range = {170, 10, 100, 255, 80, 255};
    CHECK(detectColorMarkers(frame, o).empty());
    o.lighting = {16, 20, 3};
    auto expected = detectGeometricMarkers(hsvMask(frame, o.range, o.lighting));
    Size size{frame.cols, frame.rows};
    std::vector<uint8_t> memory(colorMarkerWorkspaceBytes(size, o) + 1);
    Workspace ws(memory.data() + 1, memory.size() - 1);
    std::vector<GeometricMarker> result;
    auto req = colorMarkerMemory(size, o, 0);
    CHECK(req.workspaceBytes == memory.size() - 1 && req.outputBytes == 0);
    CHECK(detectColorMarkers(frame, result, ws, o, 0) == expected.size());
    CHECK(result.empty() && ws.usedBytes() == 0);
    detectColorMarkers(frame, result, ws, o);
    CHECK(result.size() == 3 && result.size() == expected.size());
    for (size_t i = 0; i < std::min(result.size(), expected.size()); ++i) {
        CHECK(result[i].shape == expected[i].shape && result[i].pixels == expected[i].pixels);
        CHECK(result[i].quality == expected[i].quality);
    }
    o.shape = MarkerShape::Circle;
    detectColorMarkers(frame, result, ws, o);
    CHECK(result.size() == 1 && result[0].center.x == 40);
    o.maxPixels = 500;
    detectColorMarkers(frame, result, ws, o);
    CHECK(result.empty());
    o.maxPixels = 2000;
    circle(frame, {40, 40}, 21, Scalar(255, 0, 0), -1);
    CHECK(detectColorMarkers(frame, o).empty());
    circle(frame, {40, 40}, 10, Scalar(0, 0, 255), -1);
    CHECK(detectColorMarkers(frame, o).empty());
    o.circleAnisotropyLimit = .013;
    CHECK(detectColorMarkers(frame, o).size() == 1);
    CHECK_THROWS(detectColorMarkers(pattern, o));
    o.maxAspect = .9;
    CHECK_THROWS(colorMarkerWorkspaceBytes(size, o));
    o.maxAspect = 1;
    o.maxPixels = 0;
    CHECK_THROWS(detectColorMarkers(frame, o));
}

int main() {
    checkColor();
    checkQuality();
    checkLocal();
    auto image = Mat::zeros(90, 255, U8C1).roi({3, 4, 241, 81});
    std::vector<uint8_t> bytes(markerWorkspaceBytes(image.cols) + 1);
    Workspace ws(bytes.data() + 1, bytes.size() - 1);
    std::vector<GeometricMarker> out;
    out.reserve(3);
    MarkerOptions opt;
    int kept[3]{};
    for (int i = 0; i < 36; ++i) {
        for (double radius : {12., 20., 32.}) {
            int lo = 15 + i * 2, hi = 250 - i * 2;
            opt.dark = i % 2;
            render(image, radius, i * std::acos(-1.) / 36, opt.dark ? hi : lo, opt.dark ? lo : hi);
            detectGeometricMarkers(image, out, ws, opt);
            CHECK(out.size() == 3);
            int seen = 0;
            for (auto &m : out) {
                int index = static_cast<int>(m.shape);
                seen |= 1 << index;
                CHECK(m.quality >= 0 && m.quality <= 1);
                if (m.quality >= .5) ++kept[index];
                CHECK(std::abs(m.center.x - (40 + 80 * index)) < .6);
                CHECK(std::abs(m.center.y - 40) < .6);
            }
            CHECK(seen == 7);
        }
    }
    std::printf("quality >= 0.5: %d/108 circles, %d/108 squares, %d/108 triangles\n", kept[0],
                kept[1], kept[2]);
    CHECK(ws.allocations() == 0 && ws.peakBytes() <= bytes.size() - 1);
    image.setTo(0);
    image.roi({0, 10, 30, 30}).setTo(255);
    image.roi({42, 61, 20, 20}).setTo(255);
    image.roi({85, 5, 60, 20}).setTo(255);
    image.roi({160, 5, 5, 5}).setTo(255);
    image.roi({180, 10, 42, 42}).setTo(255);
    image.roi({185, 15, 32, 32}).setTo(0);
    CHECK(detectGeometricMarkers(image).empty());

    // 奇数宽度每行最多交替前景段，8 连通使它们反复分裂与合并。
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
            image.ptr(y)[x] = (x + y) % 2 ? 0 : 255;
    detectGeometricMarkers(image, out, ws);
    CHECK(out.empty());
    // 两行互不相邻的区间合计恰好占满 ceil(width/2) 个槽位。
    image.setTo(0);
    for (int x = 0; x < image.cols; x += 2)
        image.ptr(10 + (x / 2) % 2)[x] = 255;
    detectGeometricMarkers(image, out, ws);
    CHECK(out.empty() && ws.allocations() == 0);
    image.setTo(0);
    image.roi({5, 5, 20, 20}).setTo(200);
    image.roi({9, 5, 1, 2}).setTo(0);
    image.roi({60, 5, 20, 20}).setTo(200);
    image.roi({100, 7, 14, 14}).setTo(200);
    detectGeometricMarkers(image, out, ws);
    CHECK(out.size() == 3);
    size_t total = 0;
    for (auto &m : out)
        total += m.pixels;
    CHECK(total == 994);
    opt = {199, false, 400};
    detectGeometricMarkers(image, out, ws, opt);
    CHECK(out.size() == 1 && out[0].bounds.x == 60 && out[0].pixels == 400);
    Workspace tiny(bytes.data(), 8);
    CHECK(throwsAs<std::bad_alloc>([&] { detectGeometricMarkers(image, out, tiny); }));
    CHECK(out.size() == 1);
    CHECK_THROWS(detectGeometricMarkers(image, {-1}));
    CHECK_THROWS(detectGeometricMarkers(Mat::zeros(3, 4, U8C3)));
    CHECK_THROWS(markerWorkspaceBytes(0));
    return testResult("test_markers");
}
