#include "compare_utils.hpp"
#include <opencv2/features2d.hpp>

static void compare(const std::vector<mycv::DMatch> &a, const std::vector<cv::DMatch> &b) {
    CHECK(a.size() == b.size());
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        CHECK(a[i].queryIdx == b[i].queryIdx);
        CHECK(a[i].trainIdx == b[i].trainIdx);
        CHECK(a[i].distance == b[i].distance);
    }
}

int main() {
    auto descriptors = [](unsigned seed) {
        auto image = mycv::cvtColor(makeRandomBGR(128, 160, seed), mycv::COLOR_BGR2GRAY);
        return mycv::brief(image, mycv::goodFeaturesToTrack(image, 120, .01, 5)).descriptors;
    };
    auto query = descriptors(17), train = descriptors(51);
    for (int width : {7, 32}) {
        auto a = query.colRange(0, width), b = train.colRange(0, width);
        auto x = cvView(a), y = cvView(b);
        CHECK(mycv::norm(a, mycv::NORM_HAMMING) == cv::norm(x, cv::NORM_HAMMING));
        CHECK(mycv::norm(a.row(0), b.row(0), mycv::NORM_HAMMING) ==
              cv::norm(x.row(0), y.row(0), cv::NORM_HAMMING));
        for (bool cross : {false, true}) {
            cv::BFMatcher ref(cv::NORM_HAMMING, cross);
            std::vector<cv::DMatch> expected;
            ref.match(x, y, expected);
            compare(mycv::BFMatcher(mycv::NORM_HAMMING, cross).match(a, b), expected);
        }
        std::vector<std::vector<cv::DMatch>> expected;
        cv::BFMatcher(cv::NORM_HAMMING).knnMatch(x, y, expected, 3);
        auto result = mycv::BFMatcher().knnMatch(a, b, 3);
        CHECK(result.size() == expected.size());
        for (size_t i = 0; i < std::min(result.size(), expected.size()); ++i)
            compare(result[i], expected[i]);
    }
    return testResult("test_compare_opencv_features2d");
}
