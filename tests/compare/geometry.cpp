#include "compare_utils.hpp"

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
            CHECK(maxDiff(mycv::warpAffine(src, rot, {60, 48}, mode, border, {7, 12, 25}), ref) <= 1);
            cv::warpPerspective(cvView(src), ref, refH, {60, 48}, mode, border);
            CHECK(maxDiff(mycv::warpPerspective(src, h, {60, 48}, mode, border), ref) <= 1);
            cv::remap(cvView(src), ref, cvView(mx), cvView(my), mode, border);
            CHECK(maxDiff(mycv::remap(src, mx, my, mode, border), ref) <= 1);
        }
    }
}

int main() {
    testResize();
    testWarp();
    return testResult("test_compare_opencv_geometry");
}
