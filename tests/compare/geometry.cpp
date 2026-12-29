#include "compare_utils.hpp"
#include <opencv2/calib3d.hpp>

// 5. resize：OpenCV 内部走两阶段定点 + SIMD，逐位对齐不现实，容差 1
static void testResize() {
    mycv::Mat mine = makeRandomBGR(48, 64, 11u);
    cv::Mat ref(mine.rows, mine.cols, CV_8UC3, mine.data, mine.step);

    const int sizes[][2] = {{32, 24}, {128, 96}, {96, 72}, {17, 13}, {200, 150}, {1, 1}};
    for (const auto &s : sizes) {
        mycv::Mat m = mycv::resize(mine, {s[0], s[1]}, mycv::INTER_LINEAR);
        cv::Mat r;
        cv::resize(ref, r, cv::Size(s[0], s[1]), 0, 0, cv::INTER_LINEAR);
        CHECK(m.rows == s[1] && m.cols == s[0]);
        CHECK(m.isContinuous());
        CHECK(maxDiff(m, r) <= 1);
    }

    // 恒等变换必须逐字节一致
    mycv::Mat same = mycv::resize(mine, {64, 48}, mycv::INTER_LINEAR);
    cv::Mat r;
    cv::resize(ref, r, cv::Size(64, 48), 0, 0, cv::INTER_LINEAR);
    CHECK(maxDiff(same, r) == 0);

    // 不连续输入：ROI 直接 resize
    mycv::Mat sub = mine.roi({7, 5, 40, 30});
    CHECK(!sub.isContinuous());
    mycv::Mat up = mycv::resize(sub, {80, 60}, mycv::INTER_LINEAR);
    cv::Mat upRef;
    cv::resize(ref(cv::Rect(7, 5, 40, 30)), upRef, cv::Size(80, 60), 0, 0, cv::INTER_LINEAR);
    CHECK(maxDiff(up, upRef) <= 1);
}

static void testWarp() {
    auto src = makeRandomBGR(51, 67, 17u).roi({2, 1, 60, 48});
    auto rot = mycv::getRotationMatrix2D({29, 23}, 27, 0.85);
    auto refRot = cv::getRotationMatrix2D({29, 23}, 27, 0.85);
    CHECK(maxDiff(rot, refRot) < 1e-10);
    mycv::Point2f a[] = {{0, 0}, {59, 0}, {59, 47}, {0, 47}};
    mycv::Point2f b[] = {{3, 2}, {52, 7}, {60, 44}, {0, 46}};
    auto h = mycv::getPerspectiveTransform(a, b);
    cv::Point2f ca[4], cb[4];
    for (int i = 0; i < 4; ++i) {
        ca[i] = {a[i].x, a[i].y};
        cb[i] = {b[i].x, b[i].y};
    }
    auto refH = cv::getPerspectiveTransform(ca, cb);
    CHECK(maxDiff(h, refH) < 1e-10);
    mycv::Mat mx(48, 60, mycv::F32C1), my(48, 60, mycv::F32C1);
    for (int y = 0; y < 48; ++y)
        for (int x = 0; x < 60; ++x) {
            mx.at<float>(y, x) = x * 1.13f - 5;
            my.at<float>(y, x) = y * 0.92f + 6;
        }
    cv::Mat ref;
    for (auto border : {mycv::BORDER_CONSTANT, mycv::BORDER_REPLICATE, mycv::BORDER_REFLECT_101}) {
        for (int mode : {mycv::INTER_LINEAR, mycv::INTER_NEAREST}) {
            cv::warpAffine(cvView(src), ref, refRot, {60, 48}, mode, border, {7, 12, 25});
            CHECK(maxDiff(mycv::warpAffine(src, rot, {60, 48}, mode, border, {7, 12, 25}), ref) <=
                  1);
            cv::warpPerspective(cvView(src), ref, refH, {60, 48}, mode, border);
            CHECK(maxDiff(mycv::warpPerspective(src, h, {60, 48}, mode, border), ref) <= 1);
            cv::remap(cvView(src), ref, cvView(mx), cvView(my), mode, border);
            CHECK(maxDiff(mycv::remap(src, mx, my, mode, border), ref) <= 1);
        }
    }
}

static void testHomography() {
    std::vector<mycv::Point2f> src, dst;
    std::vector<cv::Point2f> a, b;
    for (int i = 0; i < 48; ++i) {
        float x = (i % 8) * 40, y = (i / 8) * 30;
        float w = 1 + .001f * x + .002f * y;
        float u = (x + .1f * y + 8) / w, v = (.2f * x + y - 5) / w;
        src.push_back({x, y});
        dst.push_back({u, v});
        a.emplace_back(x, y);
        b.emplace_back(u, v);
    }
    CHECK(maxDiff(mycv::findHomography(src, dst), cv::findHomography(a, b)) < 1e-4);
    for (int i = 0; i < 48; i += 4) {
        dst[i].x += 50;
        b[i].x += 50;
    }
    cv::Mat expected;
    mycv::Mat mask;
    auto ref = cv::findHomography(a, b, cv::RANSAC, 1, expected);
    auto h = mycv::findHomography(src, dst, mycv::RANSAC, 1, mask);
    CHECK(maxDiff(h, ref) < 1e-4);
    CHECK(maxDiff(mask, expected) == 0);
}

static void testSimilarity() {
    std::vector<mycv::Point2f> src, dst;
    std::vector<cv::Point2f> a, b;
    for (int i = 0; i < 80; ++i) {
        float x = 23 * (i % 10), y = 21 * (i / 10);
        float u = .95f * x + .12f * y - 5 + .15f * std::sin(float(i));
        float v = .95f * y - .12f * x + 12 + .15f * std::cos(float(i));
        if (i % 4 == 0) v -= 50;
        src.push_back({x, y});
        dst.push_back({u, v});
        a.emplace_back(x, y);
        b.emplace_back(u, v);
    }
    mycv::Mat mask;
    cv::Mat expected;
    auto h = mycv::estimateAffinePartial2D(src, dst, mask, 1);
    auto ref = cv::estimateAffinePartial2D(a, b, expected, cv::RANSAC, 1);
    CHECK(maxDiff(mask, expected) == 0);
    CHECK(maxDiff(h, ref) < 1e-5);
}

int main() {
    testSimilarity();
    testHomography();
    testResize();
    testWarp();
    return testResult("test_compare_opencv_geometry");
}
