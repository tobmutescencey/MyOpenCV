#include "test_utils.hpp"
#include <mycv/mycv.hpp>
#include <cmath>

int main() {
    using namespace mycv;
    Mat src = Mat::zeros(24, 24, U8C1);
    CHECK(goodFeaturesToTrack(src, 0, .01, 1).empty());
    CHECK(fast(src, 0).empty());
    CHECK(cornerMinEigenVal(src.roi({0, 0, 1, 1}), 5).at<float>(0, 0) == 0);
    src.roi({5, 5, 12, 12}).setTo(255);
    for (bool harris : {false, true}) {
        auto pts = goodFeaturesToTrack(src, 0, .01, 3, {}, 3, harris);
        CHECK(pts.size() == 4);
        for (auto p : pts) CHECK((p.x == 5 || p.x == 16) && (p.y == 5 || p.y == 16));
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
