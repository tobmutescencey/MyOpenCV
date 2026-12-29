#include "compare_utils.hpp"
#include <opencv2/features2d.hpp>

int main() {
    auto gray = mycv::cvtColor(makeRandomBGR(87, 112, 93), mycv::COLOR_BGR2GRAY);
    auto src = gray.roi({3, 2, 101, 81});
    auto image = cvView(src);
    cv::Mat ref;
    for (auto border : {mycv::BORDER_REFLECT_101, mycv::BORDER_REPLICATE}) {
        for (int block : {2, 3, 7}) {
            cv::cornerHarris(image, ref, block, 3, .04, border);
            CHECK(maxDiff(mycv::cornerHarris(src, block, 3, .04, border), ref) < 1e-6);
            cv::cornerMinEigenVal(image, ref, block, 3, border);
            CHECK(maxDiff(mycv::cornerMinEigenVal(src, block, 3, border), ref) < 1e-6);
        }
    }
    for (bool harris : {true, false}) {
        std::vector<cv::Point2f> expected;
        cv::goodFeaturesToTrack(image, expected, 60, .02, 5, cv::noArray(), 3, harris);
        auto pts = mycv::goodFeaturesToTrack(src, 60, .02, 5, {}, 3, harris);
        CHECK(pts.size() == expected.size());
        for (size_t i = 0; i < std::min(pts.size(), expected.size()); ++i)
            CHECK(pts[i].x == expected[i].x && pts[i].y == expected[i].y);
    }
    for (bool suppress : {false, true}) {
        for (int threshold : {0, 20, 70}) {
            std::vector<cv::KeyPoint> expected;
            cv::FAST(image, expected, threshold, suppress);
            auto pts = mycv::fast(src, threshold, suppress);
            CHECK(pts.size() == expected.size());
            for (size_t i = 0; i < std::min(pts.size(), expected.size()); ++i)
                CHECK(pts[i].x == expected[i].pt.x && pts[i].y == expected[i].pt.y);
        }
    }
    return testResult("test_compare_opencv_corners");
}
