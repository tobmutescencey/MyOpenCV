#include "test_utils.hpp"
#include <cmath>
#include <mycv/mycv.hpp>

using namespace mycv;
using Points = std::vector<Point2f>;

static Point2f project(const Mat &h, Point2f p) {
    auto dot = [&](int i) {
        auto r = h.ptr<double>(i);
        return r[0] * p.x + r[1] * p.y + r[2];
    };
    return {float(dot(0) / dot(2)), float(dot(1) / dot(2))};
}

int main() {
    Points box{{0, 0}, {100, 0}, {100, 100}, {0, 100}};
    Points quad{{1, 3}, {92, 8}, {80, 90}, {6, 110}};
    Mat mask;
    auto h = findHomography(box, quad, 0, 3, mask);
    CHECK(!h.empty() && h.type == F64C1 && h.rows == 3 && h.cols == 3);
    if (h.empty()) return 1;
    CHECK(sum(mask)[0] == 4);
    for (int i = 0; i < 4; ++i) {
        auto p = project(h, box[i]);
        CHECK(std::hypot(p.x - quad[i].x, p.y - quad[i].y) < 1e-4);
    }
    CHECK(!findHomography(box, quad, RANSAC).empty());
    Points src, dst;
    for (int i = 0; i < 100; ++i) {
        Point2f p{float(i % 10 * 10), float(i / 10 * 10)};
        auto q = project(h, p);
        q.x += .1f * std::sin(i);
        q.y += .1f * std::cos(i);
        if (i % 10 < 3) q = {float(200 + i), float(-i * i)};
        src.push_back(p);
        dst.push_back(q);
    }
    auto robust = findHomography(src, dst, RANSAC, 1, mask);
    CHECK(!robust.empty() && mask.rows == 100 && mask.cols == 1 && mask.type == U8C1);
    if (robust.empty()) return 1;
    for (int i = 0; i < 100; ++i) {
        CHECK(mask.ptr(i)[0] == (i % 10 >= 3));
        auto p = project(robust, src[i]);
        CHECK((std::hypot(p.x - dst[i].x, p.y - dst[i].y) <= 1) == bool(mask.ptr(i)[0]));
    }
    CHECK(norm(robust, findHomography(src, dst, RANSAC, 1), NORM_INF) == 0);
    Points line{{0, 0}, {1, 0}, {2, 0}, {3, 0}};
    CHECK(findHomography(line, box, RANSAC, 1, mask).empty() && sum(mask)[0] == 0);
    CHECK(findHomography(box, line).empty());
    CHECK(findHomography(Points(4), box).empty());
    CHECK(findHomography(Points(3), Points(3), 0, 1, mask).empty() && mask.rows == 3);
    CHECK(findHomography({}, {}, 0, 1, mask).empty() && mask.empty());
    CHECK_THROWS(findHomography(box, src));
    CHECK_THROWS(findHomography(box, quad, RANSAC, 0));
    CHECK_THROWS(findHomography(box, quad, RANSAC, 1, mask, 0));
    CHECK_THROWS(findHomography(box, quad, RANSAC, 1, mask, 10, 1));
    box[0].x = NAN;
    CHECK_THROWS(findHomography(box, quad));
    return testResult("test_homography");
}
