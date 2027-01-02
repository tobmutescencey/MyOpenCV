#include "../src/imgproc/mask_row.hpp"
#include "test_utils.hpp"
#include <algorithm>
#include <cstring>
#include <mycv/mycv.hpp>

using namespace mycv;

static Mat reference(Mat image, std::initializer_list<RowStep> steps) {
    auto kernel = getStructuringElement(MORPH_RECT, {3, 3});
    for (auto step : steps) {
        switch (step.op) {
        case RowOp::Custom:
            image = image.clone();
            for (int y = 0; y < image.rows; ++y)
                step.transform(y, image.ptr(y), image.cols, step.context);
            break;
        case RowOp::HsvMask:
            image = hsvMask(image, step.range, step.lighting);
            break;
        case RowOp::BgrToGray:
            image = cvtColor(image, COLOR_BGR2GRAY);
            break;
        case RowOp::Binary:
            image = threshold(image, step.threshold, 255, THRESH_BINARY);
            break;
        case RowOp::BinaryInv:
            image = threshold(image, step.threshold, 255, THRESH_BINARY_INV);
            break;
        case RowOp::Gaussian3:
            image = gaussianBlur(image, {3, 3});
            break;
        case RowOp::Erode3:
            image = erode(image, kernel);
            break;
        case RowOp::Dilate3:
            image = dilate(image, kernel);
            break;
        case RowOp::SobelX:
            image = sobel(image, 1, 0);
            break;
        case RowOp::SobelY:
            image = sobel(image, 0, 1);
            break;
        }
    }
    return image;
}

struct Output {
    Mat image;
    int next = 0;
};

static void collect(int y, const uint8_t *row, size_t width, void *ctx) {
    auto &out = *static_cast<Output *>(ctx);
    CHECK(width == size_t(out.image.cols) && y == out.next);
    ++out.next;
    std::memcpy(out.image.ptr(y), row, width);
}

static void check(Size size, std::initializer_list<RowStep> steps, int delay) {
    int w = size.width, h = size.height;
    std::vector<uint8_t> storage(rowPipelineWorkspaceBytes(size, steps) + 1);
    Workspace ws(storage.data() + 1, storage.size() - 1);
    Output out{Mat::zeros(h, w, U8C1)};
    RowPipeline pipe(size, steps, ws, collect, &out);
    CHECK(pipe.plan().delayRows == size_t(delay));
    CHECK(pipe.plan().workspaceBytes == storage.size() - 1);
    for (int i = 0; i < 2; ++i) {
        auto image = makeRandomBGR(h + 3, w + 5, 125 + i).roi({1, 2, w, h});
        bool bgr = steps.begin()->op == RowOp::BgrToGray || steps.begin()->op == RowOp::HsvMask;
        if (!bgr) image = cvtColor(image, COLOR_BGR2GRAY);
        auto expected = reference(image, steps);
        pipe.reset();
        out.next = 0;
        std::vector<uint8_t> line(w * (bgr ? 3 : 1) + 3);
        for (int y = 0; y < h; ++y) {
            std::memcpy(line.data(), image.ptr(y), line.size() - 3);
            pipe.pushRow(line.data(), line.size());
            std::fill(line.begin(), line.end(), 0);
            CHECK(out.next == std::max(0, y + 1 - delay));
        }
        pipe.finish();
        CHECK(out.next == h);
        CHECK(pipe.stats().elapsedNs == 0);
        CHECK(norm(out.image, expected, NORM_INF) == 0);
        CHECK(ws.peakBytes() < storage.size() && ws.allocations() == 0);
    }
}

static void checkBorrowedPipeline() {
    const std::initializer_list<RowStep> steps{{RowOp::BgrToGray},
                                               {RowOp::Gaussian3},
                                               {RowOp::Binary, 100},
                                               {RowOp::Erode3},
                                               {RowOp::Dilate3}};
    for (int w : {1, 17, 640}) {
        const auto req = planRowPipeline({w, 1}, steps).memoryRequirement();
        CHECK(req.bound == MemoryBound::UpperBound && req.outputBytes == 0);
        std::vector<uint8_t> scratch(req.workspaceBytes);
        Workspace ws(scratch.data(), scratch.size());
        for (int h : {1, 2, 37, 480}) {
            CHECK(rowPipelineWorkspaceBytes({w, h}, steps) == req.workspaceBytes);
            const size_t stride = (w + 2) * 3 + 7;
            std::vector<uint8_t> pixels(stride * h, 0xa5);
            auto src =
                Mat::wrap(h, w + 2, U8C3, pixels.data(), pixels.size(), stride).roi({1, 0, w, h});
            CHECK(src.data == pixels.data() + 3);
            Output out{Mat::zeros(h, w, U8C1)};
            RowPipeline pipe({w, h}, steps, ws, collect, &out);
            CHECK(throwsAs<std::logic_error>([&] { Workspace::Scope invalid(ws); }));
            for (int frame = 0; frame < 2; ++frame) {
                auto input = makeRandomBGR(h, w, 42 + frame);
                for (int y = 0; y < h; ++y)
                    std::memcpy(src.ptr(y), input.ptr(y), 3 * w);
                const auto original = pixels;
                auto expected = reference(input, steps);
                pipe.reset();
                out.next = 0;
                for (int y = 0; y < h; ++y) {
                    pipe.pushRow(src.ptr(y), 3 * w);
                    CHECK(out.next == std::max(0, y - 2));
                }
                pipe.finish();
                CHECK(out.next == h && pixels == original);
                CHECK(norm(expected, out.image, NORM_INF) == 0);
                CHECK(ws.usedBytes() == ws.peakBytes() && ws.peakBytes() <= req.workspaceBytes);
            }
        }
        CHECK(ws.usedBytes() == 0 && ws.allocations() == 0);
    }
}

static void checkTraits() {
    using Op = RowOp;
    for (auto op : {Op::Gaussian3, Op::SobelX, Op::SobelY, Op::Erode3, Op::Dilate3}) {
        const auto t = rowOperatorTraits(op);
        CHECK(t.access == AccessPattern::Neighborhood && t.canFuseThreshold);
        CHECK(t.halo.top == 1 && t.halo.bottom == 1 && t.halo.left == 1 && t.halo.right == 1);
        CHECK(t.inputType == U8C1 && t.outputType == U8C1 && !t.supportsInplace);
        CHECK(t.supportsStreaming && !t.requiresFullFrame && !t.requiresSecondPass);
    }
    CHECK(rowOperatorTraits(Op::BgrToGray).inputType == U8C3);
    CHECK(rowOperatorTraits(Op::Binary).supportsInplace);
    CHECK(!rowOperatorTraits(Op::HsvMask).canFuseThreshold);
    CHECK_THROWS(rowOperatorTraits(static_cast<Op>(-1)));
    auto custom = RowStep::custom([](int, uint8_t *, size_t, void *) {});
    auto plan = planRowPipeline({13, 7}, {{Op::BgrToGray}, custom, {Op::Binary}});
    CHECK(plan.hasCustom && plan.stages == 3 && plan.fusedSteps == 0);
    CHECK(plan.bufferedRows == 1 && plan.delayRows == 0);
    check({13, 7}, {{Op::BgrToGray}, custom, {Op::Binary}}, 0);
}

static void checkGrayThreshold() {
    using Op = RowOp;
    // 全部灰阶、随机彩色像素、未对齐行首与 SIMD 尾部。
    constexpr int width = 513;
    auto bgr = makeRandomBGR(1, width + 1, 76).roi({1, 0, width, 1});
    for (int x = 0; x < 256; ++x)
        std::memset(bgr.ptr(0) + 3 * x, x, 3);
    const auto gray = cvtColor(bgr, COLOR_BGR2GRAY);
    const auto bytes = rowPipelineWorkspaceBytes({width, 1}, {{Op::BgrToGray}});
    std::vector<uint8_t> storage(bytes + 1);
    Workspace ws(storage.data() + 1, bytes);
    Output out{Mat::zeros(1, width, U8C1)};
    for (auto backend : {RowBackend::Scalar, RowBackend::Auto}) {
        for (int t = 0; t <= 255; ++t) {
            for (auto op : {Op::Binary, Op::BinaryInv}) {
                out.next = 0;
                RowPipeline pipe({width, 1}, {{Op::BgrToGray}, {op, uint8_t(t)}}, ws, collect, &out,
                                 {backend});
                CHECK(pipe.plan().stages == 1 && pipe.plan().fusedSteps == 1);
                CHECK(pipe.plan().workspaceBytes == bytes &&
                      pipe.plan().inputRowBytes == 3 * width);
                pipe.pushRow(bgr.ptr(0), 3 * width);
                pipe.finish();
                CHECK(out.next == 1);
                for (int x = 0; x < width; ++x) {
                    const bool hit = (gray.ptr(0)[x] > t) != (op == Op::BinaryInv);
                    CHECK(out.image.ptr(0)[x] == (hit ? 255 : 0));
                }
            }
        }
    }
    CHECK(ws.usedBytes() == 0 && ws.allocations() == 0);
}

static void checkBackends() {
    for (int width :
         {1, 7, 8, 9, 10, 15, 16, 17, 18, 31, 32, 33, 65, 127, 128, 129, 255, 256, 257, 641}) {
        Size size{width, 15};
        auto bgr = makeRandomBGR(size.height, width, width);
        for (auto op : {RowOp::BgrToGray, RowOp::SobelX, RowOp::SobelY}) {
            auto src = op == RowOp::BgrToGray ? bgr : cvtColor(bgr, COLOR_BGR2GRAY);
            Output baseline{Mat::zeros(size.height, width, U8C1)};
            for (auto backend :
                 {RowBackend::Scalar, RowBackend::Auto, RowBackend::AVX2, RowBackend::NEON}) {
                if (!rowBackendAvailable(backend)) {
                    CHECK_THROWS(planRowPipeline(size, {{op}}, {backend}));
                    continue;
                }
                Workspace ws;
                Output out{Mat::zeros(size.height, width, U8C1)};
                RowPipeline pipeline(size, {{op}}, ws, collect, &out, {backend, true});
                CHECK(pipeline.plan().backend != RowBackend::Auto);
                if (backend != RowBackend::Auto) CHECK(pipeline.plan().backend == backend);
                for (int y = 0; y < size.height; ++y)
                    pipeline.pushRow(src.ptr(y), pipeline.plan().inputRowBytes);
                CHECK(pipeline.stats().inputRows == 15);
                CHECK(pipeline.stats().outputRows == 15 - pipeline.plan().delayRows);
                pipeline.finish();
                CHECK(pipeline.stats().outputRows == 15);
                if (backend == RowBackend::Scalar)
                    baseline.image = out.image;
                else
                    CHECK(norm(baseline.image, out.image, NORM_INF) == 0);
                pipeline.reset();
                CHECK(pipeline.stats().inputRows == 0 && pipeline.stats().outputRows == 0);
                CHECK(pipeline.stats().elapsedNs == 0);
                if (op == RowOp::BgrToGray) continue;
                const std::initializer_list<RowStep> steps{
                    {op}, {RowOp::BinaryInv, 100}, {RowOp::Binary, 127}};
                Workspace fusedSpace;
                Output fused{Mat::zeros(size.height, width, U8C1)};
                RowPipeline chain(size, steps, fusedSpace, collect, &fused, {backend});
                CHECK(chain.plan().stages == 1);
                for (int y = 0; y < size.height; ++y)
                    chain.pushRow(src.ptr(y), width);
                chain.finish();
                CHECK(fused.next == size.height);
                CHECK(norm(fused.image, reference(src, steps), NORM_INF) == 0);
            }
        }
    }
    CHECK_THROWS(planRowPipeline({8, 1}, {RowStep::custom(nullptr)}));
    uint8_t bias = 37;
    auto transform = [](int y, uint8_t *row, size_t width, void *ctx) {
        auto b = *static_cast<uint8_t *>(ctx);
        for (size_t x = 0; x < width; ++x)
            row[x] = uint8_t(row[x] + b + y);
    };
    auto custom = RowStep::custom(transform, &bias);
    check({67, 13}, {custom, {RowOp::Gaussian3}, custom, {RowOp::Binary, 128}}, 1);
    check({35, 9}, {{RowOp::BgrToGray}, {RowOp::SobelX}, custom, {RowOp::Erode3}, custom}, 2);
}

static void checkComponents() {
    Size size{43, 21};
    const std::initializer_list<RowStep> steps{
        {RowOp::BgrToGray}, {RowOp::Gaussian3}, {RowOp::Binary, 145}, {RowOp::Dilate3}};
    Workspace filters, regions;
    std::vector<ComponentStats> actual;
    ComponentStream stream(
        size, regions,
        [](const ComponentStats &s, void *ctx) {
            static_cast<std::vector<ComponentStats> *>(ctx)->push_back(s);
        },
        &actual);
    RowPipeline pipeline(
        size, steps, filters,
        [](int, const uint8_t *row, size_t bytes, void *ctx) {
            static_cast<ComponentStream *>(ctx)->pushRow(row, bytes);
        },
        &stream);
    for (int i = 0; i < 3; ++i) {
        Mat input = makeRandomBGR(size.height, size.width, 123 + i);
        input.roi({0, 18, 5, 3}).setTo(Scalar::all(255));
        auto expected = analyzeComponents(reference(input, steps));
        actual.clear();
        stream.reset();
        pipeline.reset();
        for (int y = 0; y < size.height; ++y)
            pipeline.pushRow(input.ptr(y), 3 * size.width);
        CHECK_THROWS(stream.finish());
        pipeline.finish();
        stream.finish();
        CHECK(!actual.empty() && actual.size() == expected.size());
        for (size_t j = 0; j < std::min(actual.size(), expected.size()); ++j) {
            CHECK(actual[j].pixels == expected[j].pixels && actual[j].h4 == expected[j].h4);
            CHECK(actual[j].cx == expected[j].cx && actual[j].cy == expected[j].cy);
        }
    }
}

static void checkPackedGaussianMask() {
    uint32_t seed = 37;
    for (int w : {1, 2, 3, 4, 5, 6, 7, 8, 9, 63, 64, 65, 640, 641}) {
        std::vector<uint8_t> rows[3];
        for (auto &row : rows) {
            row.resize(w + 2);
            for (auto &pixel : row) {
                seed = seed * 1664525u + 1013904223u;
                pixel = uint8_t(seed >> 24);
            }
        }
        for (bool reflected : {false, true}) {
            for (int t = 0; t <= 255; ++t)
                for (bool inverse : {false, true}) {
                    auto out = rows[0];
                    auto *dst = out.data() + 1;
                    const auto *bottom = reflected ? dst : rows[2].data() + 1;
                    detail::gaussianMaskRow(dst, rows[1].data() + 1, bottom, w, dst,
                                            uint8_t(t), inverse);
                    CHECK(out.front() == rows[0].front() && out.back() == rows[0].back());
                    for (int x = 0; x < w; ++x) {
                        int sum = 0;
                        for (int y = 0; y < 3; ++y) {
                            const auto *r = rows[reflected && y == 2 ? 0 : y].data() + 1;
                            const int l = x ? x - 1 : std::min(1, w - 1);
                            const int h = x + 1 < w ? x + 1 : std::max(0, w - 2);
                            sum += (y == 1 ? 2 : 1) * (r[l] + 2 * r[x] + r[h]);
                        }
                        CHECK(dst[x] == ((((sum + 8) / 16 > t) != inverse) ? 255 : 0));
                    }
                }
        }
    }
}

static void checkErosionPrefix() {
    for (int w : {16, 19, 20, 21, 32, 35, 36, 64, 640, 641}) {
        std::vector<uint8_t> mid(w), bottom(w, 255);
        for (int start = 0; start <= w; ++start) {
            std::fill(mid.begin(), mid.begin() + start, 0);
            std::fill(mid.begin() + start, mid.end(), 255);
            std::vector<uint8_t> top(w + 2, 255);
            auto *dst = top.data() + 1;
            detail::maskMorphRow<true>(dst, mid.data(), bottom.data(), w, dst);
            CHECK(top.front() == 255 && top.back() == 255);
            for (int x = 0; x < w; ++x)
                CHECK(dst[x] == (start == 0 || x > start ? 255 : 0));
        }
    }
}

int main() {
    checkErosionPrefix();
    checkPackedGaussianMask();
    checkTraits();
    checkGrayThreshold();
    checkBorrowedPipeline();
    checkComponents();
    checkBackends();
    using Op = RowOp;
    for (int w : {1, 2, 3, 17, 18, 33, 63, 64, 65, 127, 128, 129, 130, 255, 256, 257, 641})
        for (int h : {1, 2, 3, 5, 13}) {
            Size size{w, h};
            check(size, {{Op::BgrToGray}}, 0);
            check(size, {{Op::BgrToGray}, {Op::BinaryInv, 70}, {Op::Binary, 128}, {Op::Gaussian3}},
                  1);
            check(size, {RowStep::hsvMask({170, 10, 70, 255, 50, 240})}, 0);
            check(size, {RowStep::hsvMask({170, 10, 100, 255, 80, 255}, {7, 20, 4}), {Op::Erode3}},
                  1);
            check(size, {RowStep::hsvMask({30, 80}), {Op::Dilate3}, {Op::Erode3}}, 2);
            check(size, {{Op::BinaryInv, 128}}, 0);
            for (auto op : {Op::Binary, Op::BinaryInv}) {
                for (uint8_t t : {0, 55, 128, 200, 255})
                    check(size, {{op, t}, {Op::Erode3}, {Op::Dilate3}}, 2);
                check(size, {{op, 128}, {Op::Dilate3}, {Op::Gaussian3}, {Op::Erode3}}, 3);
            }
            for (auto op : {Op::Gaussian3, Op::Erode3, Op::Dilate3, Op::SobelX, Op::SobelY})
                check(size, {{op}}, 1);
            for (auto op : {Op::SobelX, Op::SobelY}) {
                check(size, {{op}, {Op::Binary, 0}}, 1);
                check(size, {{op}, {Op::BinaryInv, 254}}, 1);
                check(size, {{op}, {Op::Binary, 100}, {Op::BinaryInv, 255}}, 1);
            }
            check(size, {{Op::Gaussian3}, {Op::SobelY}, {Op::BinaryInv, 32}}, 2);
            check(size,
                  {{Op::BgrToGray},
                   {Op::Gaussian3},
                   {Op::Binary, 127},
                   {Op::Dilate3},
                   {Op::Erode3},
                   {Op::SobelX}},
                  4);
        }
    const std::initializer_list<RowStep> example{
        {Op::BgrToGray}, {Op::Gaussian3}, {Op::Binary, 100}, {Op::Erode3}, {Op::Dilate3}};
    auto plan = planRowPipeline({640, 480}, example);
    CHECK(plan.stages == 4 && plan.delayRows == 3 && plan.bufferedRows == 7);
    CHECK(plan.halo.top == 3 && plan.halo.bottom == 3);
    CHECK(plan.halo.left == 3 && plan.halo.right == 3 && !plan.hasCustom && plan.fusedSteps == 1);
    CHECK(plan.inputRowBytes == 1920 && plan.workspaceBytes < 8 * 640);
    CHECK(planRowPipeline({640, 1}, example).workspaceBytes == plan.workspaceBytes);
    for (int h : {1, 2, 3, 17}) {
        Size frame{129, h};
        check(frame, example, 3);
        check(frame, {{Op::BinaryInv, 4}, {Op::Binary, 255}, {Op::BinaryInv, 0}}, 0);
        check(frame, {{Op::Binary, 100}, {Op::BinaryInv, 254}, {Op::BinaryInv, 127}}, 0);
        check(frame, {{Op::Erode3}, {Op::BinaryInv, 65}, {Op::Binary, 127}}, 1);
        check(frame, {{Op::Dilate3}, {Op::Binary, 170}, {Op::BinaryInv, 127}}, 1);
        check(frame,
              {{Op::Gaussian3},
               {Op::BinaryInv, 131},
               {Op::SobelX},
               {Op::SobelY},
               {Op::Gaussian3},
               {Op::BinaryInv, 255}},
              4);
        check(frame, {{Op::SobelX}, {Op::SobelY}, {Op::SobelX}}, 3);
    }
    CHECK(planRowPipeline({20, 4}, {{Op::SobelX}, {Op::SobelY}}).bufferedRows == 5);
    const auto fused = planRowPipeline({640, 480}, {{Op::SobelX}, {Op::Binary, 100}});
    CHECK(fused.stages == 1 && fused.bufferedRows == 3 && fused.delayRows == 1);
    CHECK(fused.workspaceBytes == rowPipelineWorkspaceBytes({640, 1}, {{Op::SobelX}}));
    CHECK(planRowPipeline({20, 4}, {{Op::Binary}, {Op::BinaryInv}}).stages == 1);
    Workspace ws;
    Size size{2, 1};
    CHECK_THROWS(rowPipelineWorkspaceBytes(size, {}));
    CHECK_THROWS(planRowPipeline(size, {{Op::Binary}, RowStep::hsvMask({})}));
    CHECK_THROWS(planRowPipeline(size, {RowStep::hsvMask({0, 180})}));
    CHECK_THROWS(rowPipelineWorkspaceBytes(size, {{Op::Binary}, {Op::BgrToGray}}));
    CHECK_THROWS(rowPipelineWorkspaceBytes(size, {{static_cast<Op>(88)}}));
    Output out{Mat::zeros(1, 2, U8C1)};
    uint8_t line[6]{};
    Workspace tiny(line, 1);
    CHECK(throwsAs<std::bad_alloc>([&] { RowPipeline p(size, {{Op::Gaussian3}}, tiny, collect); }));
    RowPipeline pipe(size, {{Op::BgrToGray}}, ws, collect, &out);
    CHECK_THROWS(pipe.pushRow(line, 5));
    CHECK_THROWS(pipe.finish());
    pipe.pushRow(line, 6);
    CHECK_THROWS(pipe.pushRow(line, 6));
    pipe.finish();
    CHECK_THROWS(pipe.finish());
    Workspace other;
    bool fail = true;
    RowPipeline interrupted(
        size, {{Op::Gaussian3}}, other,
        [](int, const uint8_t *, size_t, void *ctx) {
            if (*static_cast<bool *>(ctx)) throw std::runtime_error("stop");
        },
        &fail);
    interrupted.pushRow(line, 2);
    CHECK_THROWS(interrupted.finish());
    CHECK_THROWS(interrupted.finish());
    fail = false;
    interrupted.reset();
    interrupted.pushRow(line, 2);
    interrupted.finish();
    return testResult("test_row_pipeline");
}
