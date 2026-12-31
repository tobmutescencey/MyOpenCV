#include "test_utils.hpp"
#include <algorithm>
#include <climits>
#include <cmath>
#include <mycv/mycv.hpp>

using namespace mycv;
using Polygon = std::vector<Point>;

static bool near(double a, double b) { return std::abs(a - b) < 1e-11; }

int main() {
    Polygon box{{0, 0}, {6, 0}, {6, 4}, {0, 4}};
    auto stats = analyzeContour(box);
    CHECK(stats.bounds.width == 7 && stats.bounds.height == 5);
    CHECK(stats.area == 24 && stats.perimeter == 20 && stats.convex);
    CHECK(stats.cx == 3 && stats.cy == 2);
    CHECK(arcLength(box, false) == 16 && arcLength(box, true) == 20);
    CHECK(arcLength({}, true) == 0 && !analyzeContour({}).convex);
    CHECK(!isContourConvex({{0, 0}, {1, 0}, {2, 0}, {1, 2}}));
    CHECK(isContourConvex({{INT_MIN, INT_MIN}, {INT_MAX, INT_MIN}, {0, INT_MAX}}));
    CHECK_THROWS(analyzeContour({{INT_MIN, 0}, {INT_MAX, 0}}));
    CHECK(pointPolygonTest(box, {3, 2}, true) == 2);
    CHECK(pointPolygonTest(box, {9, 8}, true) == -5);
    CHECK(pointPolygonTest(box, {0, 4}) == 0);
    CHECK(pointPolygonTest(box, {6, 2}) == 0);
    CHECK(pointPolygonTest(box, {2, 1}) == 1);
    CHECK_THROWS(pointPolygonTest({}, {0, 0}));
    Polygon concave{{0, 0}, {7, 0}, {7, 2}, {2, 2}, {2, 5}, {0, 5}};
    CHECK(pointPolygonTest(concave, {3, 3}) == -1);
    CHECK(pointPolygonTest(concave, {1, 2}) == 1);
    CHECK(!isContourConvex(concave) && !analyzeContour(concave).convex);
    CHECK(near(analyzeContour(concave).cx, 2.75));
    for (auto &p : concave) {
        p.x += 2000000000;
        p.y -= 2000000000;
    }
    CHECK(analyzeContour(concave).cx == 2000000002.75);

    Polygon dense{{0, 0}, {3, 0}, {6, 0}, {6, 2}, {6, 4}, {3, 4}, {0, 4}, {0, 2}};
    size_t buffer[8];
    Workspace ws(buffer, sizeof(buffer));
    Polygon out;
    out.reserve(dense.size());
    auto base = out.data();
    for (int i = 0; i < 100; ++i) {
        approxPolyDP(dense, out, 0, true, ws);
        CHECK(out.size() == 4 && contourArea(out) == 24 && out.data() == base);
    }
    CHECK(ws.peakBytes() == sizeof(buffer) && ws.allocations() == 0);
    Workspace small(buffer, 1);
    CHECK(throwsAs<std::bad_alloc>([&] { approxPolyDP(dense, out, 0, true, small); }));
    CHECK(out.size() == 4);
    CHECK_THROWS(approxPolyDP(out, out, 1, true, ws));
    CHECK_THROWS(approxPolyDP(box, -1, true));
    CHECK(approxPolyDP(box, 10, true).size() == 1);
    CHECK(approxPolyDP({{0, 0}, {2, 1}, {4, 0}}, 1, false).size() == 2);
    CHECK(approxPolyDP({{0, 0}, {5, 0}, {3, 0}}, 1, false).size() == 3);

    ShapeMoments m{};
    CHECK(shapeMoments(box, m));
    CHECK(near(m.n20, 1. / 8) && near(m.n02, 1. / 18) && near(m.n11, 0));
    CHECK(!shapeMoments(Polygon(3), m) && near(m.n20, 1. / 8));
    CHECK(shapeMoments(concave, m));
    auto shifted = huMoments(m);
    for (auto &p : concave) {
        p.x -= 2000000000;
        p.y += 2000000000;
    }
    CHECK(shapeMoments(concave, m));
    CHECK(huMoments(m) == shifted);
    Polygon triangle{{0, 0}, {6, 0}, {0, 3}};
    CHECK(shapeMoments(triangle, m));
    CHECK(near(m.n30, 1.6 / 27) && near(m.n21, -.4 / 27));
    auto hu = huMoments(m);
    CHECK(std::abs(hu[6]) > 1e-10);
    std::reverse(triangle.begin(), triangle.end());
    for (auto &p : triangle)
        p = {100 - 3 * p.y, 55 + 3 * p.x};
    CHECK(shapeMoments(triangle, m));
    auto rotated = huMoments(m);
    for (int i = 0; i < 7; ++i)
        CHECK(near(hu[i], rotated[i]));
    for (auto &p : triangle)
        p.x = -p.x;
    CHECK(shapeMoments(triangle, m));
    auto mirrored = huMoments(m);
    for (int i = 0; i < 7; ++i)
        CHECK(near(hu[i], i == 6 ? -mirrored[i] : mirrored[i]));
    auto mask = Mat::zeros(6, 8, U8C1).roi({2, 1, 4, 4});
    CHECK(!shapeMoments(mask, m));
    mask.ptr<uint8_t>(1)[0] = 1;
    mask.ptr<uint8_t>(1)[2] = 255;
    CHECK(shapeMoments(mask, m));
    CHECK(m.n20 == .5 && m.n02 == 0 && m.n30 == 0);
    return testResult("test_polygon");
}
