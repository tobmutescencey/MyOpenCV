#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mycv/mycv.hpp>
#include <random>
#include <stdexcept>

using namespace mycv;

template <class F> static void timePath(const char *name, F run) {
    std::vector<double> ms;
    for (int i = -5; i < 60; ++i) {
        auto start = std::chrono::steady_clock::now();
        run();
        auto duration = std::chrono::steady_clock::now() - start;
        if (i >= 0) ms.push_back(std::chrono::duration<double, std::milli>(duration).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%s P50 %.3f ms, P95 %.3f ms\n", name, ms[29], ms[56]);
}

int main() {
    constexpr Size size{640, 480};
    Mat bgr(size.height, size.width, U8C3), hsv, reference, fused;
    std::mt19937 rng(17);
    for (int y = 0; y < size.height; ++y) {
        auto row = bgr.ptr(y);
        for (int x = 0; x < 3 * size.width; ++x)
            row[x] = uint8_t(rng());
    }
    const HsvRange range{35, 85, 90, 255, 50, 255};
    timePath("HSV + inRange", [&] {
        cvtColor(bgr, hsv, COLOR_BGR2HSV);
        inRange(hsv, reference, {35, 90, 50}, {85, 255, 255});
    });
    timePath("hsvMask", [&] { hsvMask(bgr, fused, range); });

    const std::initializer_list<RowStep> steps{RowStep::hsvMask(range)};
    std::vector<uint8_t> storage(rowPipelineWorkspaceBytes(size, steps));
    Workspace workspace(storage.data(), storage.size());
    auto verify = [](int y, const uint8_t *row, size_t bytes, void *ctx) {
        auto &expected = *static_cast<const Mat *>(ctx);
        if (std::memcmp(row, expected.ptr(y), bytes))
            throw std::runtime_error("RowPipeline mask mismatch");
    };
    RowPipeline pipeline(size, steps, workspace, verify, &reference);
    for (int y = 0; y < size.height; ++y)
        pipeline.pushRow(bgr.ptr(y), 3 * size.width);
    pipeline.finish();
    std::printf("HSV intermediate %zu B, pipeline workspace %zu B, rows checked %zu\n",
                size_t(size.width) * size.height * 3, workspace.peakBytes(),
                pipeline.stats().outputRows);
    return norm(reference, fused, NORM_INF) == 0 && pipeline.stats().outputRows == size.height ? 0
                                                                                               : 1;
}
