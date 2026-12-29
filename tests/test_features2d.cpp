#include "test_utils.hpp"
#include <mycv/mycv.hpp>
#include <cmath>

int main() {
    using namespace mycv;
    Mat a = Mat::zeros(2, 4, U8C1).roi({1, 0, 1, 2});
    a.ptr(1)[0] = 3;
    Mat b = Mat::zeros(2, 1, U8C1);
    b.ptr(0)[0] = 1;
    b.ptr(1)[0] = 255;
    CHECK(norm(b, NORM_HAMMING) == 9);
    CHECK(norm(a, b, NORM_HAMMING) == 7);
    BFMatcher matcher, mutual(NORM_HAMMING, true);
    auto nearest = matcher.knnMatch(a, b, 5);
    CHECK(nearest.size() == 2 && nearest[1].size() == 2);
    CHECK(nearest[1][0].distance == 1 && nearest[1][1].distance == 6);
    auto both = mutual.match(a, b);
    CHECK(both.size() == 1 && both[0].queryIdx == 0 && both[0].trainIdx == 0);
    CHECK(matcher.match(a, {}).empty() && matcher.match({}, b).empty());
    CHECK(matcher.knnMatch(a, {}, 2).size() == 2);
    CHECK_THROWS(mutual.knnMatch(a, b, 2));
    CHECK_THROWS(matcher.knnMatch(a, b, 0));
    CHECK_THROWS(matcher.match(a, Mat(1, 2, U8C1)));
    CHECK_THROWS(matcher.match(a, Mat(1, 1, F32C1)));
    CHECK_THROWS(norm(Mat(1, 1, U8C3), NORM_HAMMING));
    CHECK_THROWS(brief(Mat(1, 1, U8C3), {}));

    auto flat = brief(Mat::zeros(31, 31, U8C1), {{14, 15}, {15, 15}, {16, 15}, {NAN, 2}});
    CHECK(flat.points.size() == 1 && flat.points[0].x == 15);
    CHECK(norm(flat.descriptors, NORM_HAMMING) == 0);
    CHECK(brief(a, {{0, 0}}).descriptors.empty());

    // 同一随机图上偏移 (7,4) 的两个非连续视图，改变点的排列验证行号映射。
    auto image = cvtColor(makeRandomBGR(120, 160, 77), COLOR_BGR2GRAY);
    auto src = image.roi({7, 4, 140, 110}), dst = image.roi({0, 0, 140, 110});
    auto first = brief(src, {{1, 1}, {20, 24}, {48, 70}, {103, 45}});
    auto second = brief(dst, {{110, 49}, {27, 28}, {55, 74}});
    CHECK(first.descriptors.rows == 3 && first.descriptors.cols == 32);
    auto matches = mutual.match(first.descriptors, second.descriptors);
    CHECK(matches.size() == 3);
    for (auto m : matches) {
        CHECK(m.distance == 0 && m.trainIdx == (m.queryIdx + 1) % 3);
        CHECK(second.points[m.trainIdx].x - first.points[m.queryIdx].x == 7);
        CHECK(second.points[m.trainIdx].y - first.points[m.queryIdx].y == 4);
    }
    auto detect = [](const Mat &img) {
        return brief(img, goodFeaturesToTrack(img, 100, .01, 6));
    };
    auto left = detect(src), right = detect(dst);
    int correct = 0;
    for (auto m : mutual.match(left.descriptors, right.descriptors)) {
        if (m.distance != 0) continue;
        auto p = left.points[m.queryIdx], q = right.points[m.trainIdx];
        CHECK(q.x - p.x == 7 && q.y - p.y == 4);
        ++correct;
    }
    CHECK(correct >= 20);
    std::printf("Exact translated matches: %d\n", correct);
    return testResult("test_features2d");
}
