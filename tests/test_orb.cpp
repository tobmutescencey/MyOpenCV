#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/mycv.hpp>

using namespace mycv;

// 用完整 Harris 图和全排序核对单层选点，覆盖跳行、堆替换和同分顺序。
static void checkRanking(const Mat &src, int threshold) {
    auto score = cornerHarris(src, 7, 3, .04);
    std::vector<Point> ref;
    for (auto p : fast(src, threshold)) {
        int x = int(p.x), y = int(p.y);
        if (x >= 20 && y >= 20 && x < src.cols - 20 && y < src.rows - 20)
            ref.push_back({x, y});
    }
    std::sort(ref.begin(), ref.end(), [&](Point a, Point b) {
        float sa = score.at<float>(a.y, a.x), sb = score.at<float>(b.y, b.x);
        if (sa != sb) return sa > sb;
        return a.y != b.y ? a.y < b.y : a.x < b.x;
    });
    for (int limit : {1, 7, 100, std::numeric_limits<int>::max()}) {
        auto got = orb(src, limit, 1.2, 1, threshold);
        CHECK(got.points.size() == std::min(ref.size(), size_t(limit)));
        for (size_t i = 0; i < std::min(ref.size(), got.points.size()); ++i)
            CHECK(got.points[i].x == ref[i].x && got.points[i].y == ref[i].y);
    }
}

int main() {
    auto dots = Mat::zeros(103, 123, U8C1);
    for (int y : {19, 20, 47, 81, 82})
        for (int x : {20, 42, 64, 86, 102, 103})
            dots.ptr(y)[x] = 255;
    checkRanking(dots, 20);
    checkRanking(dots, 255);
    auto tied = Mat::zeros(103, 123, U8C1);
    for (int y : {20, 47, 82})
        for (int x : {20, 42, 64, 86, 102})
            tied.ptr(y)[x] = 255;
    auto first = orb(tied, 7, 1.2, 1);
    CHECK(first.points.size() == 7);
    if (first.points.size() == 7) {
        CHECK(first.points[0].x == 20 && first.points[0].y == 20);
        CHECK(first.points[6].x == 42 && first.points[6].y == 47);
    }
    checkRanking(tied, 0);
    auto gray = cvtColor(makeRandomBGR(270, 280, 37), COLOR_BGR2GRAY);
    auto src = gray.roi({4, 6, 256, 256});
    checkRanking(src, 12);
    auto a = orb(src, 400, 1.25, 4, 12);
    CHECK(!a.points.empty() && a.points.size() <= 400);
    CHECK(a.points.size() == a.angles.size() && a.points.size() == a.octaves.size());
    CHECK(a.descriptors.type == U8C1 && a.descriptors.cols == 32);
    CHECK(a.descriptors.rows == int(a.points.size()));
    CHECK(norm(a.descriptors, orb(src.clone(), 400, 1.25, 4, 12).descriptors, NORM_HAMMING) == 0);
    for (size_t i = 0; i < a.points.size(); ++i) {
        CHECK(a.angles[i] >= 0 && a.angles[i] < 360);
        CHECK(a.octaves[i] >= 0 && a.octaves[i] < 4);
    }

    BFMatcher matcher(NORM_HAMMING, true);
    auto rotation = getRotationMatrix2D({127.5f, 127.5f}, 90, 1);
    auto rotated = warpAffine(src, rotation, {256, 256});
    auto b = orb(rotated, 400, 1.25, 4, 12);
    int aligned = 0;
    for (auto m : matcher.match(a.descriptors, b.descriptors)) {
        if (m.distance > 8) continue;
        auto p = a.points[m.queryIdx], q = b.points[m.trainIdx];
        CHECK(std::hypot(q.x - p.y, q.y - (255 - p.x)) < .01);
        CHECK(std::abs(std::remainder(b.angles[m.trainIdx] - a.angles[m.queryIdx] + 90, 360)) < .1);
        ++aligned;
    }
    CHECK(aligned > 100);

    auto small = resize(src, {205, 205});
    auto c = orb(small, 400, 1.25, 4, 12);
    int scaled = 0;
    for (auto m : matcher.match(a.descriptors, c.descriptors)) {
        if (m.distance != 0) continue;
        auto p = a.points[m.queryIdx], q = c.points[m.trainIdx];
        CHECK(a.octaves[m.queryIdx] == c.octaves[m.trainIdx] + 1);
        CHECK(std::hypot((q.x + .5) * 256 / 205 - .5 - p.x, (q.y + .5) * 256 / 205 - .5 - p.y) <
              .01);
        ++scaled;
    }
    CHECK(scaled > 50);
    std::printf("90-degree matches: %d, scale matches: %d\n", aligned, scaled);
    // 非直角旋转会引入插值误差，用已知变换检查重投影距离。
    auto transform = getRotationMatrix2D({127.5f, 127.5f}, 27, 1);
    auto tilted = warpAffine(src, transform, {256, 256});
    auto d = orb(tilted, 400, 1.25, 4, 12);
    std::vector<Point2f> from, to;
    int inliers = 0, accepted = 0;
    for (auto m : matcher.match(a.descriptors, d.descriptors)) {
        if (m.distance > 48) continue;
        ++accepted;
        auto p = a.points[m.queryIdx], q = d.points[m.trainIdx];
        from.push_back(p);
        to.push_back(q);
        auto project = [&](int row) {
            auto r = transform.ptr<double>(row);
            return r[0] * p.x + r[1] * p.y + r[2];
        };
        if (std::hypot(q.x - project(0), q.y - project(1)) < 3) ++inliers;
    }
    std::printf("27-degree matches within 3 px: %d/%d\n", inliers, accepted);
    CHECK(inliers >= 5 && inliers * 10 >= accepted * 9);
    Mat mask;
    auto h = findHomography(from, to, RANSAC, 3, mask);
    CHECK(!h.empty() && sum(mask)[0] >= 0.9 * accepted);
    if (!h.empty()) {
        auto center = [&](int i) {
            auto r = h.ptr<double>(i);
            return (r[0] + r[1]) * 127.5 + r[2];
        };
        CHECK(std::hypot(center(0) / center(2) - 127.5, center(1) / center(2) - 127.5) < 2);
    }
    CHECK(orb(src, 0).descriptors.empty());
    CHECK(orb(src, 1).points.size() == 1);
    CHECK(orb(src.roi({0, 0, 40, 40})).points.empty());
    CHECK(orb(Mat::zeros(64, 64, U8C1)).points.empty());
    CHECK_THROWS(orb(Mat()));
    CHECK_THROWS(orb(Mat(64, 64, U8C3)));
    CHECK_THROWS(orb(src, -1));
    CHECK_THROWS(orb(src, 1, 1));
    CHECK_THROWS(orb(src, 1, 1.2, 0));
    CHECK_THROWS(orb(src, 1, 1.2, 1, 256));
    return testResult("test_orb");
}
