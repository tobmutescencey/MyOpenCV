#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mycv/imgproc/row_pipeline.hpp>
#include <random>

static unsigned long long benchmark(mycv::RowBackend backend,
                                    std::initializer_list<mycv::RowStep> steps) {
    using namespace mycv;
    constexpr Size size{640, 480};
    Workspace workspace;
    unsigned long long checksum = 0;
    auto sample = [](int, const uint8_t *row, size_t width, void *ctx) {
        for (size_t x = 0; x < width; x += 31)
            *static_cast<unsigned long long *>(ctx) += row[x];
    };
    RowPipeline pipeline(size, steps, workspace, sample, &checksum, {backend});
    constexpr size_t stride = size.width * 3;
    std::vector<uint8_t> input(stride * size.height);
    std::mt19937 rng(100);
    for (auto &value : input)
        value = uint8_t(rng());
    std::vector<double> times;
    for (int i = -10; i < 120; ++i) {
        auto start = std::chrono::steady_clock::now();
        pipeline.reset();
        for (int y = 0; y < size.height; ++y)
            pipeline.pushRow(input.data() + y * stride, stride);
        pipeline.finish();
        auto elapsed = std::chrono::steady_clock::now() - start;
        if (i >= 0) times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
    }
    std::sort(times.begin(), times.end());
    auto selected = pipeline.plan().backend;
    const char *name = selected == RowBackend::AVX2   ? "AVX2"
                       : selected == RowBackend::NEON ? "NEON"
                                                      : "Scalar";
    std::printf("%s %zu B, P50 %.3f ms, P95 %.3f ms, P99 %.3f ms, checksum %llu\n", name,
                workspace.peakBytes(), times[59], times[113], times[118], checksum);
    return checksum;
}

int main(int argc, char **argv) {
    using namespace mycv;
    const std::initializer_list<RowStep> standard{{RowOp::BgrToGray},
                                                  {RowOp::Gaussian3},
                                                  {RowOp::Binary, 100},
                                                  {RowOp::Erode3},
                                                  {RowOp::Dilate3}};
    const std::initializer_list<RowStep> sobel{
        {RowOp::BgrToGray}, {RowOp::SobelX}, {RowOp::Binary, 100}};
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--sobel") != 0)) {
        std::fprintf(stderr, "usage: %s [--sobel]\n", argv[0]);
        return 2;
    }
    auto steps = argc == 2 ? sobel : standard;
    auto scalar = benchmark(RowBackend::Scalar, steps);
    return scalar == benchmark(RowBackend::Auto, steps) ? 0 : 1;
}
