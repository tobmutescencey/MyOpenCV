#include "test_utils.hpp"
#include <limits>
#include <mycv/mycv.hpp>

using namespace mycv;

static void checkRange(const Mat &bgr, const Mat &hsv, HsvRange t) {
    auto mask = hsvMask(bgr, t);
    for (int y = 0; y < hsv.rows; ++y) {
        auto p = hsv.ptr(y);
        for (int x = 0; x < hsv.cols; ++x, p += 3) {
            bool hue = t.hMin <= t.hMax ? p[0] >= t.hMin && p[0] <= t.hMax
                                        : p[0] >= t.hMin || p[0] <= t.hMax;
            bool hit = hue && p[1] >= t.sMin && p[1] <= t.sMax && p[2] >= t.vMin && p[2] <= t.vMax;
            CHECK(mask.ptr(y)[x] == (hit ? 255 : 0));
        }
    }
    if (t.hMin <= t.hMax) {
        auto split = inRange(hsv, {double(t.hMin), double(t.sMin), double(t.vMin)},
                             {double(t.hMax), double(t.sMax), double(t.vMax)});
        CHECK(norm(split, mask, NORM_INF) == 0);
    }
}

int main() {
    Mat cast(2, 3, U8C3, Scalar(30, 60, 90));
    CHECK(norm(normalizeBrightness(cast, 131), Mat(2, 3, U8C3, Scalar(60, 120, 180)), NORM_INF) ==
          0);
    CHECK(normalizeBrightness(Mat::zeros(1, 1, U8C1)).ptr(0)[0] == 0);
    grayWorld(cast, cast);
    CHECK(norm(cast, Mat(2, 3, U8C3, Scalar::all(60)), NORM_INF) == 0);
    cast.setTo(Scalar(0, 50, 100));
    CHECK(norm(grayWorld(cast), cast, NORM_INF) == 0);
    Mat colors(1, 10, U8C3);
    const uint8_t values[][3]{{0, 0, 255}, {0, 255, 255}, {0, 255, 0}, {255, 255, 0},
                              {255, 0, 0}, {255, 0, 255}, {0, 0, 0},   {92, 92, 92},
                              {1, 0, 255}, {8, 0, 255}};
    for (int x = 0; x < 10; ++x)
        for (int c = 0; c < 3; ++c)
            colors.ptr(0)[3 * x + c] = values[x][c];
    auto adaptive = adaptHsvRange(colors, {179, 0}, .5);
    CHECK(adaptive.sMin == 255 && adaptive.vMin == 255);
    CHECK(adaptHsvRange(colors, {41, 45, 25, 200}).sMin == 25);
    CHECK_THROWS(adaptHsvRange(colors, {}, 1.1));
    auto hsv = cvtColor(colors, COLOR_BGR2HSV);
    for (int x = 0; x < 6; ++x) {
        CHECK(hsv.ptr(0)[3 * x] == 30 * x);
        CHECK(hsv.ptr(0)[3 * x + 1] == 255 && hsv.ptr(0)[3 * x + 2] == 255);
    }
    CHECK(hsv.ptr(0)[18] == 0 && hsv.ptr(0)[19] == 0 && hsv.ptr(0)[20] == 0);
    CHECK(hsv.ptr(0)[21] == 0 && hsv.ptr(0)[22] == 0 && hsv.ptr(0)[23] == 92);
    CHECK(hsv.ptr(0)[24] == 0 && hsv.ptr(0)[27] == 179);
    checkRange(colors, hsv, {179, 0, 255, 255, 255, 255});
    checkRange(colors, hsv, {0, 0, 0, 0, 0, 92});
    auto bgr = makeRandomBGR(61, 137, 14).roi({1, 2, 129, 55});
    hsv = cvtColor(bgr, COLOR_BGR2HSV);
    checkRange(bgr, hsv, {});
    checkRange(bgr, hsv, {160, 15, 10, 250, 45, 230});
    checkRange(bgr, hsv, {30, 70, 100, 255, 50, 255});
    checkRange(bgr, hsv, {6, 6, 0, 255, 0, 255});
    auto alias = bgr.clone();
    cvtColor(alias, alias, COLOR_BGR2HSV);
    CHECK(norm(alias, hsv, NORM_INF) == 0);
    auto expected = hsvMask(bgr, {170, 8});
    hsvMask(bgr, bgr, {170, 8});
    CHECK(norm(bgr, expected, NORM_INF) == 0);
    Mat gray(1, 1, U8C1, Scalar(10));
    CHECK(inRange(gray, 9.1, 10.9).ptr(0)[0] == 255);
    CHECK(inRange(gray, 10.1, 11).ptr(0)[0] == 0);
    CHECK(inRange(gray, 12, 2).ptr(0)[0] == 0);
    Mat four(2, 3, makeType(DEPTH_8U, 4), Scalar(1, 2, 3, 4));
    inRange(four, four, {1, 2, 3, 4}, {1, 2, 3, 4});
    CHECK(four.type == U8C1 && four.ptr(1)[2] == 255);
    CHECK_THROWS(inRange(gray, std::numeric_limits<double>::infinity(), 255));
    CHECK_THROWS(hsvMask(gray, {}));
    CHECK_THROWS(hsvMask(colors, {180, 10}));
    CHECK_THROWS(hsvMask(colors, {0, 179, 30, 20}));
    const HsvRange red{170, 10, 100, 255, 80, 255};
    Mat strip(1, 9, U8C3, Scalar(255, 255, 255));
    for (int x : {1, 4, 8})
        strip.ptr(0)[3 * x] = strip.ptr(0)[3 * x + 1] = 0;
    auto bridged = hsvMask(strip, red, {3, 20, 2});
    for (int x = 0; x < 9; ++x)
        CHECK(bridged.ptr(0)[x] == ((x >= 1 && x <= 4) || x == 8 ? 255 : 0));
    strip.ptr(0)[6] = strip.ptr(0)[7] = strip.ptr(0)[8] = 200;
    CHECK(hsvMask(strip, red, {0, 0, 2}).ptr(0)[3] == 0);
    Mat dark(1, 5, U8C3, Scalar(0, 0, 40));
    dark.ptr(0)[2] = 255;
    dark.ptr(0)[8] = 19;
    auto local = hsvMask(dark, red, {2, 20, 0});
    CHECK(local.ptr(0)[0] && !local.ptr(0)[1] && !local.ptr(0)[2]);
    CHECK(local.ptr(0)[3] && local.ptr(0)[4]);
    hsvMask(dark, dark, red, {2, 20, 0});
    CHECK(norm(dark, local, NORM_INF) == 0);
    CHECK_THROWS(hsvMask(strip, red, {-1, 0, 0}));
    CHECK_THROWS(hsvMask(strip, red, {2, 81, 0}));
    CHECK_THROWS(hsvMask(strip, red, {0, 0, -1}));
    return testResult("test_hsv");
}
