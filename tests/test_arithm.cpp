#include "test_utils.hpp"
#include <mycv/core/arithm.hpp>

using namespace mycv;

int main() {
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
    return testResult("arithm");
}
