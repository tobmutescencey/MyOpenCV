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

static void checkBackends() {
    for (int width : {1, 7, 8, 9, 10, 15, 16, 17, 18, 31, 32, 33, 65, 641}) {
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

int main() {
    checkComponents();
    checkBackends();
    using Op = RowOp;
    for (int w : {1, 2, 3, 17, 18, 33, 63, 64, 65, 127, 128, 129, 641})
        for (int h : {1, 2, 3, 5, 13}) {
            Size size{w, h};
            check(size, {{Op::BgrToGray}}, 0);
            check(size, {RowStep::hsvMask({170, 10, 70, 255, 50, 240})}, 0);
            check(size, {RowStep::hsvMask({170, 10, 100, 255, 80, 255}, {7, 20, 4}), {Op::Erode3}},
                  1);
            check(size, {RowStep::hsvMask({30, 80}), {Op::Dilate3}, {Op::Erode3}}, 2);
            check(size, {{Op::BinaryInv, 128}}, 0);
            for (auto op : {Op::Gaussian3, Op::Erode3, Op::Dilate3, Op::SobelX, Op::SobelY})
                check(size, {{op}}, 1);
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
    CHECK(planRowPipeline({20, 4}, {{Op::SobelX}, {Op::SobelY}}).bufferedRows == 6);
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
