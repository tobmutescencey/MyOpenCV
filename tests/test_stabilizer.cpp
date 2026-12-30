#include "test_utils.hpp"
#include <cmath>
#include <utility>
#include <mycv/mycv.hpp>

using namespace mycv;

static void testSimilarity() {
    std::vector<Point2f> src, dst;
    for (int i = 0; i < 60; ++i) {
        float x = i % 10, y = i / 10;
        src.push_back({x, y});
        dst.push_back({1.2f * x - .4f * y + 5, .4f * x + 1.2f * y - 3});
        if (i % 3 == 0) dst.back().x += 100;
    }
    Mat mask;
    auto h = estimateAffinePartial2D(src, dst, mask, .1);
    CHECK(!h.empty() && h.rows == 2 && h.cols == 3 && h.type == F64C1);
    if (h.empty()) return;
    double expected[] = {1.2, -.4, 5, .4, 1.2, -3};
    for (int j = 0; j < 6; ++j)
        CHECK(std::abs(h.at<double>(j / 3, j % 3) - expected[j]) < 1e-5);
    for (int i = 0; i < 60; ++i)
        CHECK(mask.ptr(i)[0] == (i % 3 != 0));
    // 两份内点表都需要扩容。交替的误匹配应被排除，重估后掩码仍按输入顺序。
    src.clear();
    dst.clear();
    for (int i = 0; i < 800; ++i) {
        float x = i % 40, y = i / 40;
        src.push_back({x, y});
        dst.push_back({x + (i % 2 ? 7.f : 100.f + i), y - 3});
    }
    h = estimateAffinePartial2D(src, dst, mask, .1);
    CHECK(!h.empty() && mask.rows == 800);
    if (!h.empty()) {
        CHECK(std::abs(h.at<double>(0, 2) - 7) < 1e-8);
        CHECK(std::abs(h.at<double>(1, 2) + 3) < 1e-8);
    }
    for (int i = 0; i < mask.rows; ++i)
        CHECK(mask.ptr(i)[0] == i % 2);

    CHECK(!estimateAffinePartial2D({{0, 0}, {1, 0}}, {{0, 0}, {0, 1}}).empty());
    CHECK(estimateAffinePartial2D({{1, 1}, {1, 1}}, {{0, 0}, {2, 2}}, mask).empty());
    CHECK(sum(mask)[0] == 0);
    CHECK(estimateAffinePartial2D({{1, 1}, {1, 2}}, {{0, 0}, {0, 0}}).empty());
    CHECK(estimateAffinePartial2D({}, {}, mask).empty() && mask.empty());
    CHECK_THROWS(estimateAffinePartial2D(src, {}));
    CHECK_THROWS(estimateAffinePartial2D(src, dst, mask, -1));
    CHECK_THROWS(estimateAffinePartial2D(src, dst, mask, 1, 10, 1));
}

static double centerX(const Mat &h, double x, double y) {
    auto a = h.ptr<double>(0);
    return a[0] * x + a[1] * y + a[2];
}

static void testOutputReuse(const Mat &first, const Mat &next) {
    VideoStabilizer reference, reuse;
    Mat parent(first.rows, first.cols + 2, first.type, Scalar::all(77));
    auto dst = parent.colRange(1, first.cols + 1);
    auto blank = Mat::zeros(first.rows, first.cols, first.type);
    for (const auto &frame : {first, next, first, blank, blank}) {
        auto expected = reference.process(frame);
        reuse.process(frame, dst);
        CHECK(dst.data == parent.data + elemSize(first.type));
        CHECK(norm(expected, dst, NORM_INF) == 0);
        CHECK(reference.correction().empty() == reuse.correction().empty());
    }
    for (int y = 0; y < first.rows; ++y)
        for (size_t i = 0; i < elemSize(first.type); ++i) {
            CHECK(parent.ptr(y)[i] == 77);
            CHECK(parent.ptr(y)[parent.step - 1 - i] == 77);
        }

    // 原地写回与偏移交叠均不能污染下一帧的历史。
    reference.reset();
    reuse.reset();
    auto inPlace = first.clone();
    reuse.process(inPlace, inPlace);
    CHECK(norm(inPlace, reference.process(first), NORM_INF) == 0);
    auto shifted = parent.colRange(0, first.cols);
    next.copyTo(shifted);
    reuse.process(shifted, dst);
    CHECK(!reuse.correction().empty());
    CHECK(norm(dst, reference.process(next), NORM_INF) == 0);
    reuse.process(inPlace, inPlace);
    CHECK(norm(inPlace, reference.process(first), NORM_INF) == 0);
    auto small = Mat::zeros(5, 7, U8C1);
    reuse.process(small, dst);
    CHECK(dst.type == U8C1 && dst.rows == 5 && dst.cols == 7 && reuse.correction().empty());
}

static void testExternal() {
    constexpr size_t bytes = 2 * (419 * 319 + 210 * 160 + 105 * 80 + 53 * 40);
    CHECK(VideoStabilizer::requiredPixelBytes({419, 319}) == bytes);
    CHECK(VideoStabilizer::requiredPixelBytes({21, 19}) == 2 * 21 * 19);
    CHECK(VideoStabilizer::requiredPixelBytes({1280, 720}) == 2448000);
    CHECK_THROWS(VideoStabilizer::requiredPixelBytes({0, 1}));
    CHECK_THROWS(VideoStabilizer(nullptr, bytes));
    auto src = gaussianBlur(makeRandomBGR(319, 422, 317), {5, 5}, 1.2);
    auto a = src.colRange(0, 419), b = src.colRange(3, 422);
    auto gray = cvtColor(a, COLOR_BGR2GRAY);
    std::vector<uint8_t> memory(bytes + 2, 77);
    auto data = memory.data() + 1;
    VideoStabilizer external(data, bytes), shortPixels(data, bytes - 1), reference;
    alignas(std::max_align_t) std::byte scratch[8400];
    Workspace work(scratch, sizeof scratch), small(scratch, sizeof scratch - 1);
    Mat dst;
    CHECK(throwsAs<std::bad_alloc>([&] { shortPixels.process(a, dst, work); }));
    Mat overlap = Mat::wrap(319, 419, U8C1, data, bytes);
    CHECK_THROWS(external.process(overlap, dst, work));
    CHECK_THROWS(external.process(a, overlap, work));

    auto check = [&](const Mat &frame) {
        external.process(frame, dst, work);
        CHECK(norm(dst, reference.process(frame), NORM_INF) == 0);
        auto got = external.correction(), expected = reference.correction();
        CHECK(got.empty() == expected.empty());
        if (!expected.empty()) CHECK(norm(got, expected, NORM_INF) == 0);
        CHECK(memory.front() == 77 && memory.back() == 77);
    };
    check(a);
    // 首次建塔中途失败，重试时必须从上次成功的原图重新建塔。
    CHECK(throwsAs<std::bad_alloc>([&] { external.process(b, dst, small); }));
    check(b);
    CHECK(!external.correction().empty());
    CHECK(work.peakBytes() == sizeof scratch && external.workspace().allocations() == 0);
    auto before = external.correction();
    auto larger = Mat::zeros(320, 420, U8C1);
    CHECK(throwsAs<std::bad_alloc>([&] { external.process(larger, dst, work); }));
    CHECK(throwsAs<std::bad_alloc>([&] { external.process(gray, dst, small); }));
    CHECK(norm(external.correction(), before, NORM_INF) == 0);
    check(gray);

    auto copy = external;
    VideoStabilizer assigned;
    assigned = external;
    auto moved = std::move(external);
    external = std::move(moved);
    check(b);
    auto expected = dst.clone();
    auto blank = Mat::zeros(319, 419, U8C1);
    check(blank);
    check(blank);
    CHECK(norm(copy.process(b), expected, NORM_INF) == 0);
    CHECK(norm(assigned.process(b), expected, NORM_INF) == 0);
    check(Mat::zeros(12, 12, U8C1));
    external.reset();
    reference.reset();
    check(a);
    check(b);
    CHECK(throwsAs<std::bad_alloc>([&] { external.process(larger, dst, work); }));
}

int main() {
    testSimilarity();
    testExternal();
    auto texture = gaussianBlur(makeRandomBGR(300, 460, 317), {5, 5}, 1.2);
    auto view = [&](int dx) { return texture.roi({70 - dx, 30, 320, 240}); };
    auto first = view(0);
    auto transform = getRotationMatrix2D({159.5f, 119.5f}, 1.4, 1.01);
    transform.at<double>(0, 2) += 3;
    auto next = warpAffine(first, transform, {320, 240}, INTER_LINEAR, BORDER_REFLECT_101);
    testOutputReuse(first, next);
    testOutputReuse(cvtColor(first, COLOR_BGR2GRAY), cvtColor(next, COLOR_BGR2GRAY));
    auto motion = estimateGlobalMotion(first, next);
    CHECK(!motion.empty());
    if (!motion.empty()) CHECK(norm(motion, transform, NORM_INF) < .25);

    // 验证旋转、缩放和平移组合后的补偿方向。以原图中心和四角的投影误差评估。
    VideoStabilizer combined(.85);
    combined.process(first);
    auto stableNext = combined.process(next);
    auto correction = combined.correction();
    CHECK(!correction.empty());
    if (!correction.empty()) {
        for (int y : {20, 120, 220}) {
            for (int x : {20, 160, 300}) {
                auto map = [](const Mat &m, double x, double y) {
                    auto u = m.ptr<double>(0), v = m.ptr<double>(1);
                    return Point2f{float(u[0] * x + u[1] * y + u[2]),
                                   float(v[0] * x + v[1] * y + v[2])};
                };
                auto q = map(transform, x, y);
                auto p = map(correction, q.x, q.y);
                CHECK(std::hypot(p.x - x, p.y - y) < .25 * std::hypot(q.x - x, q.y - y) + .1);
            }
        }
    }
    CHECK(stableNext.type == U8C3 && stableNext.rows == first.rows &&
          stableNext.cols == first.cols);
    auto cut = makeRandomBGR(240, 320, 601);
    auto afterCut = combined.process(cut);
    CHECK(combined.correction().empty() && norm(afterCut, cut, NORM_INF) == 0);

    VideoStabilizer stabilizer(.8);
    auto initial = stabilizer.process(first);
    CHECK(initial.data != first.data && norm(initial, first, NORM_INF) == 0);
    CHECK(stabilizer.correction().empty());
    double raw = 0, corrected = 0, previous = 0, prevSmooth = 0;
    double pixelRaw = 0, pixelSmooth = 0;
    Rect middle{25, 25, 270, 190};
    Mat last = initial;
    for (int i = 1; i <= 30; ++i) {
        int dx = i % 2 ? 3 : -3;
        auto frame = view(dx);
        auto stable = stabilizer.process(frame);
        auto h = stabilizer.correction();
        CHECK(!h.empty());
        if (h.empty()) return 1;
        double smooth = centerX(h, 159.5 + dx, 119.5) - 159.5;
        raw += std::pow(dx - previous, 2);
        corrected += std::pow(smooth - prevSmooth, 2);
        pixelRaw += norm(frame.roi(middle), view(int(previous)).roi(middle), NORM_L1);
        pixelSmooth += norm(stable.roi(middle), last.roi(middle), NORM_L1);
        last = stable;
        previous = dx;
        prevSmooth = smooth;
    }
    std::printf("Frame displacement RMS %.3f -> %.3f px, pixel L1 ratio %.3f\n",
                std::sqrt(raw / 30), std::sqrt(corrected / 30), pixelSmooth / pixelRaw);
    CHECK(corrected < raw * .04 && pixelSmooth < pixelRaw * .55);

    stabilizer.reset();
    CHECK(stabilizer.correction().empty());
    for (int i = 0; i <= 25; ++i)
        stabilizer.process(view(i));
    auto h = stabilizer.correction();
    CHECK(!h.empty());
    if (!h.empty()) {
        double pan = centerX(h, 159.5 + 25, 119.5) - 159.5;
        std::printf("Pan 25 px -> %.3f px\n", pan);
        CHECK(std::abs(pan - 21) < .4);
    }
    // 调用者可改写灰度输入。复制防抖器后，两条轨迹仍须独立。
    VideoStabilizer original, reference;
    Mat gray = cvtColor(first, COLOR_BGR2GRAY);
    original.process(gray);
    reference.process(gray);
    gray.setTo(0);
    original.process(view(1));
    reference.process(view(1));
    auto branch = original;
    branch.process(view(-3));
    branch.process(view(-2));
    auto actual = original.process(view(2));
    auto expected = reference.process(view(2));
    CHECK(!original.correction().empty());
    CHECK(norm(actual, expected, NORM_INF) == 0);
    Mat blank = Mat::zeros(240, 320, U8C1);
    auto reset = stabilizer.process(blank);
    CHECK(stabilizer.correction().empty() && norm(reset, NORM_INF) == 0);
    CHECK(stabilizer.process(Mat::zeros(12, 12, U8C1)).cols == 12);
    CHECK_THROWS(VideoStabilizer(1.0));
    CHECK_THROWS(stabilizer.process(Mat()));
    CHECK_THROWS(estimateGlobalMotion(first, texture));
    return testResult("test_stabilizer");
}
