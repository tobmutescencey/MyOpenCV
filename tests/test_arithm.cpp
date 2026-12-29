#include "test_utils.hpp"
#include <mycv/core/arithm.hpp>

using namespace mycv;

static void testAdd() {
    Mat a(2, 3, U8C1, 200), b(2, 3, U8C1, 100);
    a.ptr(0)[0] = 10;
    Mat c = add(a, b);
    CHECK(c.ptr(0)[0] == 110 && c.ptr(1)[2] == 255);
    CHECK(a.ptr(1)[2] == 200);
    auto *data = a.data;
    add(a, b, a);
    CHECK(a.data == data && a.ptr(0)[0] == 110 && a.ptr(1)[2] == 255);

    Mat parent(2, 5, U8C1, 0);
    parent.col(0).setTo(10);
    Mat dst = parent.colRange(1, 4);
    add(b, parent.colRange(0, 3), dst);
    CHECK(parent.ptr(1)[1] == 110 && parent.ptr(1)[2] == 100);
    CHECK(parent.ptr(0)[0] == 10 && parent.ptr(0)[4] == 0);

    Mat color = add(Mat(1, 2, U8C3, Scalar(200, 10, 30)), Mat(1, 2, U8C3, Scalar(60, 20, 40)));
    const auto pixel = color.at<Vec3b>(0, 1);
    CHECK(pixel[0] == 255 && pixel[1] == 30 && pixel[2] == 70);

    Mat limits(1, 2, DEPTH_32S), delta(1, 2, DEPTH_32S);
    limits.ptr<int32_t>(0)[0] = INT32_MAX;
    limits.ptr<int32_t>(0)[1] = INT32_MIN;
    delta.ptr<int32_t>(0)[0] = 1;
    delta.ptr<int32_t>(0)[1] = -1;
    add(limits, delta, delta);
    CHECK(delta.ptr<int32_t>(0)[0] == INT32_MIN);
    CHECK(delta.ptr<int32_t>(0)[1] == INT32_MAX);
    CHECK_THROWS(add(a, Mat(2, 3, F32C1)));
    CHECK_THROWS(add(Mat(), b));
    CHECK_THROWS(add(a, b.row(0)));
    CHECK_THROWS(add(a, Mat(2, 3, U8C3)));
}

static void testSubtract() {
    Mat a(2, 3, U8C3, Scalar(10, 50, 255)), b(2, 3, U8C3, Scalar(20, 30, 1));
    const Mat diff = subtract(a, b);
    const auto pixel = diff.at<Vec3b>(1, 2);
    CHECK(pixel[0] == 0 && pixel[1] == 20 && pixel[2] == 254);
    CHECK(a.data[0] == 10 && b.data[0] == 20);

    Mat parent(2, 5, S16C1, -100);
    parent.col(0).setTo(INT16_MIN);
    Mat dst = parent.colRange(1, 4);
    subtract(parent.colRange(0, 3), Mat(2, 3, S16C1, 1), dst);
    CHECK(parent.ptr<int16_t>(1)[1] == INT16_MIN && parent.ptr<int16_t>(1)[2] == -101);
    CHECK(parent.ptr<int16_t>(0)[4] == -100);

    Mat x(1, 1, makeType(DEPTH_32S, 2), Scalar(INT32_MIN, INT32_MAX));
    Mat y(1, 1, x.type, Scalar(1, -1));
    auto *data = y.data;
    subtract(x, y, y);
    CHECK(y.data == data && y.ptr<int32_t>(0)[0] == INT32_MAX && y.ptr<int32_t>(0)[1] == INT32_MIN);
    CHECK(subtract(Mat(1, 1, F32C1, 0.5), Mat(1, 1, F32C1, 1.25)).at<float>(0, 0) == -0.75f);

    CHECK_THROWS(subtract(Mat(), b));
    CHECK_THROWS(subtract(a, b.row(0)));
    CHECK_THROWS(subtract(a, Mat(2, 3, U8C1)));
}

static void testMultiply() {
    Mat a(2, 3, U8C3, Scalar(10, 0, 100)), b(2, 3, U8C3, Scalar(2, 4, 3));
    auto *data = a.data;
    multiply(a, b, a);
    const auto pixel = a.at<Vec3b>(1, 2);
    CHECK(a.data == data && pixel[0] == 20 && pixel[1] == 0 && pixel[2] == 255);
    Mat large(1, 1, DEPTH_16U, UINT16_MAX);
    CHECK(multiply(large, large).at<uint16_t>(0, 0) == UINT16_MAX);
    Mat signed16(1, 1, S16C1, INT16_MIN);
    CHECK(multiply(signed16, Mat(1, 1, S16C1, -1)).at<int16_t>(0, 0) == INT16_MAX);

    Mat limits(1, 1, makeType(DEPTH_32S, 3), Scalar(INT32_MAX, INT32_MIN, INT32_MAX));
    Mat factors(1, 1, limits.type, Scalar(2, -1, INT32_MAX));
    Mat product = multiply(limits, factors);
    const auto *p = product.ptr<int32_t>(0);
    CHECK(p[0] == -2 && p[1] == INT32_MIN && p[2] == 1);

    Mat parent(2, 5, F64C1, 0.25);
    parent.col(0).setTo(1.5);
    Mat dst = parent.colRange(1, 4);
    multiply(Mat(2, 3, F64C1, -2), parent.colRange(0, 3), dst);
    CHECK(parent.at<double>(1, 1) == -3 && parent.at<double>(1, 2) == -0.5);
    CHECK(parent.at<double>(0, 0) == 1.5 && parent.at<double>(0, 4) == 0.25);

    CHECK_THROWS(multiply(a, Mat()));
    CHECK_THROWS(multiply(a, b.col(0)));
    CHECK_THROWS(multiply(a, Mat(2, 3, makeType(DEPTH_32F, 3))));
}

int main() {
    testAdd();
    testSubtract();
    testMultiply();
    return testResult("arithm");
}
