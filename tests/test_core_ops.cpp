#include "test_utils.hpp"
#include <cmath>
#include <mycv/mycv.hpp>
using namespace mycv;

static void testArithmetic() {
    Mat a(2, 2, U8C1, 9), b(2, 2, U8C1, 2);
    b.ptr(1)[1] = 0;
    Mat ratio = divide(a, b, 2);
    CHECK(ratio.data[0] == 9 && ratio.ptr(1)[1] == 0);
    addWeighted(a, 2, b, -1, 3, a);
    CHECK(a.data[0] == 19 && a.ptr(1)[1] == 21);
    absdiff(b, a, b);
    CHECK(b.data[0] == 17);
    CHECK(absdiff(Mat(1, 1, S16C1, INT16_MIN), Mat(1, 1, S16C1, 1)).at<int16_t>(0, 0) == INT16_MAX);
    CHECK_THROWS(divide(a, Mat()));
    CHECK_THROWS(addWeighted(a, 1, b.row(0), 1, 0));
}

static void testChannels() {
    Mat a = makeRandomBGR(4, 9, 42).colRange(2, 7);
    auto planes = split(a);
    CHECK(planes.size() == 3 && norm(merge(planes), a) == 0);
    CHECK(norm(planes[1], extractChannel(a, 1)) == 0);
    merge(planes, planes[0]);
    CHECK(norm(planes[0], a) == 0);
    extractChannel(a, a, 2);
    CHECK(norm(a, planes[2]) == 0);
    CHECK_THROWS(extractChannel(a, 1));
    CHECK_THROWS(merge({}));
    CHECK_THROWS(merge({a, a.row(0)}));
    Mat five(2, 3, makeType(DEPTH_64F, 5), Scalar::all(2));
    CHECK(norm(merge(split(five)), five) == 0);
    CHECK_THROWS(sum(five));
}

static void testStats() {
    Mat a(2, 3, U8C3, Scalar(1, 2, 3));
    CHECK(sum(a)[2] == 18 && mean(a)[1] == 2);
    CHECK(norm(a, NORM_INF) == 3 && norm(a, NORM_L1) == 36);
    CHECK(std::abs(norm(a) - std::sqrt(84.0)) < 1e-12);
    CHECK_THROWS(minMaxLoc(a, nullptr, nullptr));
    Mat roi = Mat(2, 5, F64C1, 3).colRange(1, 4);
    roi.at<double>(0, 2) = -1;
    roi.at<double>(1, 1) = -1;
    double low, high;
    Point p, q;
    minMaxLoc(roi, &low, &high, &p, &q);
    CHECK(low == -1 && high == 3 && p.x == 2 && p.y == 0 && q.x == 0 && q.y == 0);
    CHECK_THROWS(norm(roi, 99));
    CHECK_THROWS(mean(Mat()));
}

static void testMath() {
    Mat parent(2, 5, F32C1, 4);
    Mat out = parent.colRange(1, 4);
    sqrt(parent.colRange(0, 3), out);
    CHECK(parent.at<float>(1, 3) == 2 && parent.at<float>(0, 4) == 4);
    exp(out, out);
    CHECK(std::abs(log(out).at<float>(1, 1) - 2) < 1e-6);
    Mat negative(1, 1, F64C1, -4);
    CHECK(pow(negative, 3).at<double>(0, 0) == -64);
    CHECK(pow(negative, 0.5).at<double>(0, 0) == 2);
    CHECK(std::isnan(sqrt(negative).at<double>(0, 0)));
    CHECK_THROWS(exp(Mat(1, 1, U8C1)));
}
int main() {
    testArithmetic();
    testChannels();
    testStats();
    testMath();
    return testResult("core_ops");
}
