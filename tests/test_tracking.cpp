#include "test_utils.hpp"
#include <cmath>
#include <limits>
#include <mycv/mycv.hpp>

using namespace mycv;
using Points = std::vector<Point2f>;

static void testFused() {
    Workspace work;
    for (Size size : {Size{1, 1}, {1, 19}, {16, 1}, {2, 2}, {35, 26}, {641, 481}}) {
        auto bgr = makeRandomBGR(size.height + 2, size.width + 4, 19)
                       .roi({1, 1, size.width, size.height});
        auto expected = pyrDown(cvtColor(bgr, COLOR_BGR2GRAY));
        Mat parent(expected.rows + 2, expected.cols + 2, U8C1, 77);
        auto dst = parent.roi({1, 1, expected.cols, expected.rows});
        pyrDownGray(bgr, dst, work);
        auto count = work.allocations();
        pyrDownGray(bgr, dst, work);
        CHECK(count == work.allocations());
        CHECK(dst.owner == parent.owner && parent.ptr(0)[0] == 77);
        CHECK(norm(expected, dst, NORM_INF) == 0);
        CHECK(norm(expected, pyrDownGray(bgr), NORM_INF) == 0);
        pyrDownGray(bgr, bgr);
        CHECK(norm(expected, bgr, NORM_INF) == 0);
    }
    CHECK_THROWS(pyrDownGray(Mat()));
    CHECK_THROWS(pyrDownGray(Mat::zeros(10, 10, U8C1)));
}

int main() {
    testFused();
    auto src = cvtColor(makeRandomBGR(323, 427, 123), COLOR_BGR2GRAY).roi({4, 2, 419, 319});
    auto levels = buildOpticalFlowPyramid(src);
    CHECK(levels.size() == 4 && levels[0].data == src.data);
    CHECK(levels[1].cols == 210 && levels[1].rows == 160);
    CHECK(levels[3].cols == 53 && levels[3].rows == 40);
    auto tiny = Mat(1, 1, U8C3, Scalar(10, 99, 200));
    pyrDown(tiny, tiny);
    CHECK(tiny.data[0] == 10 && tiny.data[1] == 99 && tiny.data[2] == 200);
    Mat impulse = Mat::zeros(9, 9, U8C1);
    impulse.ptr(4)[4] = 255;
    pyrDown(impulse, impulse);
    CHECK(impulse.ptr(2)[2] == 36 && impulse.ptr(1)[2] == 6);

    Points initial, tracked;
    for (int y = 96; y <= 224; y += 32)
        for (int x = 96; x <= 320; x += 32)
            initial.push_back({float(x), float(y)});
    std::vector<uint8_t> status;
    std::vector<float> errors;
    calcOpticalFlowPyrLK(src, src, initial, tracked, status, errors);
    for (size_t i = 0; i < initial.size(); ++i)
        CHECK(status[i] && tracked[i].x == initial[i].x && tracked[i].y == initial[i].y &&
              !errors[i]);

    Mat shift = Mat::eye(2, 3, F64C1);
    shift.at<double>(0, 2) = 16;
    shift.at<double>(1, 2) = -8;
    auto moved = warpAffine(src, shift, {src.cols, src.rows}, INTER_LINEAR, BORDER_REFLECT_101);
    tracked = initial;
    calcOpticalFlowPyrLK(src, moved, tracked, tracked, status, errors);
    int correct = 0;
    for (size_t i = 0; i < tracked.size(); ++i) {
        auto p = tracked[i];
        if (status[i] && std::hypot(p.x - initial[i].x - 16, p.y - initial[i].y + 8) < .05 &&
            errors[i] < 2)
            ++correct;
    }
    std::printf("Translation (16,-8): %d/%zu within 0.05 px\n", correct, initial.size());
    CHECK(correct >= 38);

    // 奇数尺寸逐层向上取半。缓存只持有两帧的降采样像素。
    constexpr size_t bytes = 2 * (210 * 160 + 105 * 80 + 53 * 40);
    LKCache cache(bytes), small(bytes - 1), zero(0);
    Workspace work, empty(nullptr, 0);
    auto owners = src.owner.use_count();
    auto run = [&](LKCache &storage, Workspace &pool, int level = 3) {
        Points result = initial;
        std::vector<uint8_t> valid;
        std::vector<float> residual;
        calcOpticalFlowPyrLK(src, moved, result, result, valid, residual, pool, storage,
                             {21, 21}, level);
        if (level == 3) {
            CHECK(valid == status && residual == errors);
            for (size_t i = 0; i < result.size(); ++i)
                CHECK(result[i].x == tracked[i].x && result[i].y == tracked[i].y);
        }
    };
    run(zero, work, 0);
    CHECK(zero.pixelBytes() == 0);
    run(small, work, 1);
    CHECK(throwsAs<std::bad_alloc>([&] { run(small, work); }));
    CHECK(small.pixelBytes() == 2 * 210 * 160);
    run(small, work, 1);
    CHECK(throwsAs<std::bad_alloc>([&] { run(cache, empty); }));
    CHECK(src.owner.use_count() == owners && moved.owner.use_count() == 1);
    run(cache, work);
    CHECK(cache.pixelBytes() == bytes && src.owner.use_count() == owners);
    run(cache, work, 0);
    CHECK(cache.pixelBytes() == 0);
    run(cache, work);
    cache.release();
    CHECK(cache.pixelBytes() == 0);
    run(cache, work);

    std::vector<uint8_t> pixels(bytes + 2, 77);
    LKCache external(pixels.data() + 1, bytes), shortBuffer(pixels.data() + 1, bytes - 1);
    CHECK_THROWS(LKCache(nullptr, 1));
    CHECK(throwsAs<std::bad_alloc>([&] { run(shortBuffer, work); }));
    CHECK(throwsAs<std::bad_alloc>([&] { run(external, empty); }));
    run(external, work);
    CHECK(external.pixelBytes() == bytes && pixels.front() == 77 && pixels.back() == 77);
    external.release();
    CHECK(external.pixelBytes() == 0);
    run(external, work, 1);
    run(external, work);
    run(external, work, 0);
    CHECK(external.pixelBytes() == 0);
    run(external, work);
    // 窗口高度限制实际层数，即使请求更多层也不应越界。
    run(external, work, std::numeric_limits<int>::max());
    CHECK(external.pixelBytes() == bytes);
    LKCache alias(moved.data, bytes);
    CHECK_THROWS(run(alias, work));

    // 769 向上取半八次为 4，配合 3×3 窗口最多得到含原图的九层。
    auto large = cvtColor(makeRandomBGR(769, 769, 93), COLOR_BGR2GRAY);
    auto shifted = warpAffine(large, shift, {769, 769}, INTER_LINEAR, BORDER_REFLECT_101);
    std::vector<uint8_t> area(769 * 769);
    LKCache deep(area.data(), area.size());
    for (int level : {4, 7, 8, 9, 3}) {
        Points reference, result;
        std::vector<uint8_t> valid, actual;
        std::vector<float> residual, measured;
        calcOpticalFlowPyrLK(large, shifted, initial, reference, valid, residual, {3, 3}, level);
        calcOpticalFlowPyrLK(large, shifted, initial, result, actual, measured, work, deep,
                             {3, 3}, level);
        size_t expected = 0;
        for (int side = 385, i = 1; i <= level && side > 3; ++i, side = (side + 1) / 2)
            expected += 2 * side * side;
        CHECK(deep.pixelBytes() == expected && actual == valid && measured == residual);
        for (size_t i = 0; i < result.size(); ++i)
            CHECK(result[i].x == reference[i].x && result[i].y == reference[i].y);
    }

    // 连续裁剪同一张图形成 12 步运动，逐帧传递结果，再反向追踪回初始帧。
    auto sequence = [&](int frame) { return src.roi({40 - 2 * frame, 10 + frame, 360, 280}); };
    tracked = initial;
    int last = 0;
    for (int step = 1; step <= 24; ++step) {
        int frame = step <= 12 ? step : 24 - step;
        calcOpticalFlowPyrLK(sequence(last), sequence(frame), tracked, tracked, status, errors,
                             work, external);
        for (size_t i = 0; i < tracked.size(); ++i) {
            CHECK(status[i]);
            CHECK(std::hypot(tracked[i].x - initial[i].x - 2 * frame,
                             tracked[i].y - initial[i].y + frame) < .25);
        }
        last = frame;
    }

    auto flat = Mat::zeros(60, 60, U8C1);
    calcOpticalFlowPyrLK(flat, flat, {{20, 20}}, tracked, status, errors);
    CHECK(!status[0] && std::isinf(errors[0]) && tracked[0].x == 20);
    calcOpticalFlowPyrLK(src, src, {{-1, 0}, {0, 319}, {NAN, 0}, {0, 0}}, tracked, status, errors);
    CHECK(!status[0] && !status[1] && !status[2] && status[3]);
    calcOpticalFlowPyrLK(src, src, {}, tracked, status, errors);
    CHECK(tracked.empty() && status.empty() && errors.empty());
    CHECK_THROWS(calcOpticalFlowPyrLK(src, flat, initial, tracked, status, errors));
    CHECK_THROWS(buildOpticalFlowPyramid(tiny));
    CHECK_THROWS(buildOpticalFlowPyramid(src, {8, 9}));
    CHECK_THROWS(buildOpticalFlowPyramid(src, {9, 9}, -1));
    CHECK_THROWS(pyrDown(Mat(10, 10, F32C1)));
    return testResult("test_tracking");
}
