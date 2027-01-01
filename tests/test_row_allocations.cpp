#include "allocation_counter.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <array>
#include <mycv/imgproc/components.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/morph.hpp>
#include <mycv/imgproc/row_pipeline.hpp>

using namespace mycv;

static void checkFrames(RowBackend backend) {
    constexpr Size size{640, 480};
    const std::initializer_list<RowStep> steps{
        {RowOp::BgrToGray}, {RowOp::Gaussian3}, {RowOp::Binary, 100},
        {RowOp::Erode3}, {RowOp::Dilate3}};
    ComponentOptions options;
    options.mode = ComponentMode::Centroid;
    const auto plan = planRowPipeline(size, steps, {backend});
    const auto regions = componentStreamMemory(size, options);
    std::vector<uint8_t> scratch(plan.workspaceBytes + regions.workspaceBytes);
    Workspace filter(scratch.data(), plan.workspaceBytes);
    Workspace scanner(scratch.data() + plan.workspaceBytes, regions.workspaceBytes);
    struct Result {
        size_t count, pixels;
        double cx;
    } result{};
    auto collect = [](const ComponentStats &s, void *context) {
        auto &r = *static_cast<Result *>(context);
        ++r.count;
        r.pixels += s.pixels;
        r.cx = s.cx;
    };
    ComponentStream stream(size, scanner, collect, &result, options);
    auto forward = [](int, const uint8_t *row, size_t bytes, void *context) {
        static_cast<ComponentStream *>(context)->pushRow(row, bytes);
    };
    RowPipeline pipeline(size, steps, filter, forward, &stream, {backend});
    const auto filterBytes = filter.usedBytes(), scannerBytes = scanner.usedBytes();
    std::array<uint8_t, size.width * 3 + 7> input{};
    constexpr int frames = 12;
    const auto initial = allocation_counter::calls.load();
    for (int frame = 0; frame < frames; ++frame) {
        const auto start = allocation_counter::calls.load();
        result = {};
        stream.reset();
        pipeline.reset();
        // 交替测试空帧、正常闭合和帧尾闭合，输入行在每次提交后立即复用。
        const int top = frame % 3 == 2 ? size.height - 40 : 30;
        const int left = 100 + frame;
        for (int y = 0; y < size.height; ++y) {
            input.fill(0);
            if (frame % 3 && y >= top && y < top + 40)
                std::fill_n(input.data() + 3 * left, 3 * 60, 255);
            pipeline.pushRow(input.data(), input.size());
        }
        pipeline.finish();
        stream.finish();
        CHECK(allocation_counter::calls.load() == start);
        CHECK(pipeline.stats().outputRows == size.height);
        CHECK(result.count == (frame % 3 ? 1u : 0u));
        if (frame % 3) CHECK(result.pixels == 2400 && result.cx == left + 29.5);
        CHECK(filter.usedBytes() == filterBytes && scanner.usedBytes() == scannerBytes);
        CHECK(filter.peakBytes() <= plan.workspaceBytes && scanner.peakBytes() <= regions.workspaceBytes);
    }
    std::printf("%s: %d frames, %zu C++ allocations, filter %zu B, scanner %zu B\n",
                backend == RowBackend::Scalar ? "scalar" : "auto", frames,
                allocation_counter::calls.load() - initial, filter.peakBytes(), scanner.peakBytes());
}

// 独立按 9 个邻点求值，避免分步与流式共享行内核后互相掩盖错误。
static void checkFilter3(int width, int height) {
    Mat backing(height, width + 5, U8C1);
    auto src = backing.roi({1, 0, width, height});
    std::mt19937 rng(734);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            src.ptr(y)[x] = uint8_t(rng());
    Mat kernel(3, 3, U8C1, Scalar(255));
    Mat padded(height, width + 4, U8C1, Scalar(91));
    auto dst = padded.roi({2, 0, width, height});
    auto reflect = [](int p, int size) {
        if (size == 1) return 0;
        return p < 0 ? 1 : (p == size ? size - 2 : p);
    };
    for (auto op : {RowOp::Gaussian3, RowOp::Erode3, RowOp::Dilate3}) {
        auto run = [&](const Mat &in, Mat &out) {
            if (op == RowOp::Gaussian3)
                gaussianBlur(in, out, {3, 3});
            else if (op == RowOp::Erode3)
                erode(in, out, kernel);
            else
                dilate(in, out, kernel);
        };
        const auto calls = allocation_counter::calls.load();
        run(src, dst);
        CHECK(allocation_counter::calls.load() == calls);
        auto inplace = src.clone();
        run(inplace, inplace);
        for (int y = 0; y < height; ++y) {
            CHECK(padded.ptr(y)[1] == 91 && padded.ptr(y)[width + 2] == 91);
            for (int x = 0; x < width; ++x) {
                int sum = 0, lo = 255, hi = 0;
                for (int j = -1; j <= 1; ++j) {
                    const auto *row = src.ptr(reflect(y + j, height));
                    for (int i = -1; i <= 1; ++i) {
                        const int value = row[reflect(x + i, width)];
                        sum += value * (j ? 1 : 2) * (i ? 1 : 2);
                        if (x + i >= 0 && x + i < width && y + j >= 0 && y + j < height) {
                            lo = std::min(lo, value);
                            hi = std::max(hi, value);
                        }
                    }
                }
                const int expected = op == RowOp::Gaussian3 ? (sum + 8) / 16
                                     : op == RowOp::Erode3  ? lo
                                                            : hi;
                CHECK(dst.ptr(y)[x] == expected && inplace.ptr(y)[x] == expected);
            }
        }
    }
}

static void checkFilterStorage() {
    // 跨越 256 字节块时不能混合邻近通道，原地结果仍由重叠快照保护。
    for (int cn : {1, 2, 3, 4}) {
        for (int w : {1, 4, 86, 129, 257}) {
            const int type = makeType(DEPTH_8U, cn);
            Mat input(9, w, type), output(9, w, type);
            for (int y = 0; y < input.rows; ++y)
                for (int i = 0; i < w * cn; ++i)
                    input.ptr(y)[i] = uint8_t((i % cn) * 53 + y);
            for (int k : {3, 5, 7}) {
                const auto rect = getStructuringElement(MORPH_RECT, {k, k});
                const auto start = allocation_counter::calls.load();
                erode(input, output, rect);
                dilate(output, input, rect);
                gaussianBlur(input, output, {k, k});
                CHECK(allocation_counter::calls.load() == start);
                for (int i = 0; i < w * cn; ++i)
                    CHECK(output.ptr(0)[i] >= (i % cn) * 53 &&
                          output.ptr(0)[i] <= (i % cn) * 53 + 8);
            }
        }
    }

    // 加宽图像不能增加已达到条带上限的环形缓冲。调用前预分配输出。
    Mat coeff(1, 7, F32C1, Scalar(0.125));
    size_t previous = 0;
    for (int w : {640, 1281, 4097}) {
        Mat input(9, w, U8C3, Scalar(32, 64, 96));
        Mat output(9, w, makeType(DEPTH_32F, 3));
        const auto live = allocation_counter::live.load();
        allocation_counter::peak = live;
        sepFilter2D(input, output, DEPTH_32F, coeff, coeff);
        const size_t extra = allocation_counter::peak.load() - live;
        CHECK(extra <= 32 * 1024 && (!previous || previous == extra));
        previous = extra;
        for (int i = 0; i < 3 * w; ++i)
            CHECK(output.ptr<float>(8)[i] == (i % 3 + 1) * 24.5f);
    }
}

int main() {
    // 正对照，确认当前可执行文件确实链接了计数器。
    auto before = allocation_counter::calls.load();
    void *probe = ::operator new(32);
    CHECK(allocation_counter::calls.load() == before + 1);
    ::operator delete(probe);
    for (int width : {1, 2, 3, 63, 64, 65, 127, 128, 129, 640})
        for (int height : {1, 2, 7})
            checkFilter3(width, height);
    checkFilterStorage();
    checkFrames(RowBackend::Scalar);
    checkFrames(RowBackend::Auto);
    return testResult("row_allocations");
}
