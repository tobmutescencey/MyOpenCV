#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/mycv.hpp>

// 用完整响应图和朴素两两距离做参照，独立检查行缓存、阈值、并列顺序与间距。
static void checkSelection(const mycv::Mat &src, const mycv::Mat &mask, int block, bool harris,
                           double quality, double distance, int limit) {
    using namespace mycv;
    auto scores = harris ? cornerHarris(src, block, 3, .04) : cornerMinEigenVal(src, block);
    auto valid = [&](int x, int y) { return mask.empty() || mask.ptr(y)[x]; };
    float best = 0;
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x)
            if (valid(x, y)) best = std::max(best, scores.at<float>(y, x));

    // 从右下向左上枚举，稳定排序后同分时仍按行、列降序。
    std::vector<Point> peaks;
    for (int y = src.rows - 2; y > 0; --y)
        for (int x = src.cols - 2; x > 0; --x) {
            float center = scores.at<float>(y, x);
            if (!valid(x, y) || center <= best * quality) continue;
            bool peak = true;
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i)
                    if (scores.at<float>(y + j, x + i) > center) peak = false;
            if (peak) peaks.push_back({x, y});
        }
    std::stable_sort(peaks.begin(), peaks.end(), [&](Point a, Point b) {
        return scores.at<float>(a.y, a.x) > scores.at<float>(b.y, b.x);
    });
    std::vector<Point> expected;
    for (auto p : peaks) {
        bool close = false;
        for (auto q : expected)
            if (std::hypot(p.x - q.x, p.y - q.y) < distance) close = true;
        if (!close) expected.push_back(p);
        if (limit && int(expected.size()) == limit) break;
    }
    auto points = goodFeaturesToTrack(src, limit, quality, distance, mask, block, harris);
    CHECK(points.size() == expected.size());
    for (size_t i = 0; i < std::min(points.size(), expected.size()); ++i)
        CHECK(points[i].x == expected[i].x && points[i].y == expected[i].y);
}

static void testStreamingSelection() {
    using namespace mycv;
    auto gray = cvtColor(makeRandomBGR(37, 57, 31), COLOR_BGR2GRAY).roi({1, 2, 53, 33});
    auto mask = Mat::zeros(34, 55, U8C1).roi({1, 0, 53, 33});
    for (int y = 0; y < mask.rows; ++y)
        for (int x = 0; x < mask.cols; ++x)
            mask.ptr(y)[x] = (x + 2 * y) % 3;
    // 弱角点先出现，强角点在末尾提高整图阈值。
    auto late = Mat::zeros(33, 53, U8C1);
    late.roi({3, 2, 8, 8}).setTo(32);
    late.roi({22, 26, 9, 7}).setTo(255);
    for (bool harris : {false, true}) {
        checkSelection(late, {}, 3, harris, .2, 0, 0);
        checkSelection(late, mask, 2, harris, .01, 1, 0);
        for (int block : {2, 3, 7}) {
            checkSelection(gray, mask, block, harris, .15, 3.5, 17);
            checkSelection(gray, {}, block, harris, .01, 0, 0);
            checkSelection(gray, {}, block, harris, 1, 0, 0);
        }
    }
    for (int n : {1, 2, 3, 4}) {
        checkSelection(gray.rowRange(0, n), {}, 5, false, .01, 2, 0);
        checkSelection(gray.colRange(0, n), {}, 5, false, .01, 2, 0);
    }
}

static void testBoundedSelection() {
    using namespace mycv;
    auto board = Mat::zeros(45, 72, U8C1).colRange(1, 70);
    auto mask = Mat::zeros(45, 72, U8C1).colRange(2, 71);
    for (int y = 0; y < board.rows; ++y)
        for (int x = 0; x < board.cols; ++x) {
            board.ptr(y)[x] = ((x / 2 + y / 2) % 2) * 255;
            mask.ptr(y)[x] = (x + 3 * y) % 5;
        }
    // 同分平台触发多次分批筛选。按分数直接截取前 7 名无法满足间距。
    for (bool harris : {false, true}) {
        for (double distance : {0., 1., 1.01, 2., 2.5, 5.}) {
            checkSelection(board, {}, 3, harris, .01, distance, 7);
            checkSelection(board, mask, 3, harris, .01, distance, 7);
        }
        checkSelection(board, {}, 3, harris, .01, 4, 1);
        checkSelection(board, {}, 3, harris, .01, 5, 0);
        // 超过初始容量后，扩容前写入的网格索引仍需指向正确的点。
        checkSelection(board, {}, 3, harris, .01, 2, 0);
        checkSelection(board, {}, 3, harris, .01, 2, 350);
        checkSelection(board, {}, 3, harris, .01, 1e100, std::numeric_limits<int>::max());
    }
    // 多批弱候选之后才出现强响应，部分先前保留的点也会被最终阈值淘汰。
    for (int y = 0; y < 39; ++y)
        for (int x = 0; x < board.cols; ++x)
            board.ptr(y)[x] /= 16;
    checkSelection(board, mask, 3, false, .01, 2, 10);
    checkSelection(board, {}, 3, true, .1, 2, 10);
    auto random = cvtColor(makeRandomBGR(99, 129, 32), COLOR_BGR2GRAY);
    for (bool harris : {false, true})
        checkSelection(random, {}, 3, harris, .01, 2, 13);
}

static void testSpatialSelection() {
    using namespace mycv;
    auto gray = cvtColor(makeRandomBGR(247, 329, 317), COLOR_BGR2GRAY).roi({3, 1, 321, 241});
    auto mask = Mat::ones(241, 321, U8C1);
    mask.roi({80, 40, 100, 101}).setTo(0);
    for (bool harris : {false, true}) {
        checkSelection(gray, {}, 3, harris, .01, 5, 180);
        checkSelection(gray, mask, 3, harris, .01, 6.25, 32);
        // 响应集中在窄条中，试探可能失败，不能把数量当成间距保证。
        checkSelection(gray.rowRange(0, 60), {}, 3, harris, .01, 16, 180);
        checkSelection(gray, {}, 3, harris, .01, 4, 257);
    }

    // 同分的新点必须优先。最后若干行的强响应还能改变最终质量阈值。
    for (int y = 0; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            gray.ptr(y)[x] = (x / 2 + y / 2) % 2 ? 30 : 0;
    checkSelection(gray, {}, 3, false, .01, 6, 20);
    for (int y = 221; y < gray.rows; ++y)
        for (int x = 0; x < gray.cols; ++x)
            gray.ptr(y)[x] *= 8;
    checkSelection(gray, mask, 3, false, .1, 6, 20);
    checkSelection(gray, {}, 3, true, .1, 6, 20);
}

static void testPeakRuns() {
    using namespace mycv;
    auto fill = [](Mat &board) {
        for (int y = 0; y < board.rows; ++y)
            for (int x = 0; x < board.cols; ++x)
                board.ptr(y)[x] = ((x / 2 + y / 2) % 2) * 255;
    };
    auto board = Mat::zeros(85, 203, U8C1).colRange(1, 202);
    fill(board);
    auto mask = Mat::ones(board.rows, board.cols, U8C1);
    for (int y = 0; y < board.rows; ++y)
        for (int x = 0; x < board.cols; ++x)
            mask.ptr(y)[x] = x % 2;
    for (bool harris : {false, true}) {
        // 同行连续峰可贡献多个输出，隔列掩码又会把每一段切成单点。
        checkSelection(board, {}, 3, harris, .01, 0, 300);
        checkSelection(board, mask, 3, harris, .01, 4, 13);
        checkSelection(board, mask, 3, harris, .01, 6.5, 75);
    }
    // 只允许一行通过，输出数可远大于堆中记录数。
    mask.setTo(0);
    mask.row(41).setTo(1);
    mask.roi({80, 41, 3, 1}).setTo(0);
    checkSelection(board, mask, 3, false, .01, 3, 0);
    // 对比紧凑端点和超宽图路径，覆盖超过 16 位的真实列号。
    for (int width : {65535, 65543}) {
        auto wide = Mat::zeros(7, width, U8C1);
        fill(wide);
        auto valid = Mat::zeros(7, width, U8C1);
        valid.colRange(width - 30, width).setTo(1);
        checkSelection(wide, valid, 3, false, .01, 2, 12);
    }
}

int main() {
    testPeakRuns();
    testSpatialSelection();
    testStreamingSelection();
    testBoundedSelection();
    using namespace mycv;
    Mat src = Mat::zeros(24, 24, U8C1);
    CHECK(goodFeaturesToTrack(src, 0, .01, 1).empty());
    CHECK(fast(src, 0).empty());
    CHECK(cornerMinEigenVal(src.roi({0, 0, 1, 1}), 5).at<float>(0, 0) == 0);
    src.roi({5, 5, 12, 12}).setTo(255);
    for (bool harris : {false, true}) {
        auto pts = goodFeaturesToTrack(src, 0, .01, 3, {}, 3, harris);
        CHECK(pts.size() == 4);
        for (auto p : pts)
            CHECK((p.x == 5 || p.x == 16) && (p.y == 5 || p.y == 16));
        CHECK(goodFeaturesToTrack(src, 2, .01, 3, {}, 3, harris).size() == 2);
        CHECK(goodFeaturesToTrack(src, 0, .01, 20, {}, 3, harris).size() == 1);
    }
    Mat mask = Mat::zeros(24, 24, U8C1);
    mask.ptr(5)[5] = 1;
    auto one = goodFeaturesToTrack(src, 0, .01, 3, mask);
    CHECK(one.size() == 1 && one[0].x == 5 && one[0].y == 5);
    auto copy = src.clone();
    cornerMinEigenVal(copy, copy, 3);
    CHECK(copy.type == F32C1 && std::abs(copy.at<float>(5, 5) - .25f) < 1e-6);
    Mat dot = Mat::zeros(7, 7, U8C1);
    dot.ptr(3)[3] = 30;
    CHECK(fast(dot, 29).size() == 1 && fast(dot, 30).empty());
    CHECK(fast(src.roi({0, 0, 6, 6}), 1).empty());
    CHECK_THROWS(cornerHarris(src, 0, 3, .04));
    CHECK_THROWS(cornerMinEigenVal(src, 3, 5));
    CHECK_THROWS(goodFeaturesToTrack(src, 0, 0, 3));
    CHECK_THROWS(goodFeaturesToTrack(src, 0, .01, 3, dot));
    CHECK_THROWS(fast(copy, 20));
    CHECK_THROWS(fast(src, -1));
    return testResult("test_corners");
}
