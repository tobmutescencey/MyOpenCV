#include "test_utils.hpp"
#include <mycv/mycv.hpp>

using namespace mycv;

int main() {
    static_assert(sizeof(Vec3b) == 3);
    constexpr Matx33d k(800, 0, 320, 0, 800, 240, 0, 0, 1);
    static_assert(k(1, 2) == 240);
    Mat color(2, 3, U8C3, Scalar(300, -1, 42));
    CHECK(color.at<Vec3b>(1, 2)[0] == 255);
    CHECK(color.at<Vec3b>(1, 2)[1] == 0);
    color.at<Vec3b>(0, 0) = Vec3b(3, 4, 5);
    CHECK(color.ptr(0)[2] == 5);

    Mat a = Mat::zeros(4, 6, U8C1);
    Mat view = a.rowRange({1, 4}).colRange(1, 5);
    view.diag(-1).setTo(7);
    CHECK(a.ptr(2)[1] == 7 && a.ptr(3)[2] == 7);
    CHECK(view.reshape(2).step == a.step);
    CHECK(view.row(0).reshape(1, 2).step == 2);
    CHECK_THROWS(view.reshape(1, 2));
    CHECK_THROWS(view.reshape(5));
    CHECK_THROWS(view.diag(4));
    CHECK_THROWS(a.rowRange(-1, 1));
    CHECK_THROWS(a.col(6));
    CHECK_THROWS(a.setTo(0, color));
    CHECK_THROWS(hconcat(a, view));
    CHECK_THROWS(repeat(a, 0, 1));

    for (int i = 0; i < 6; ++i)
        a.col(i).setTo(i);
    Mat right = a.colRange(1, 6);
    a.colRange(0, 5).copyTo(right);
    CHECK(a.ptr(3)[5] == 4 && a.ptr(0)[1] == 0);
    Mat mask = Mat::eye(4, 6, U8C1);
    a.copyTo(mask, mask);
    CHECK(mask.ptr(3)[3] == 2 && mask.ptr(2)[3] == 0);
    transpose(a, a);
    CHECK(a.rows == 6 && a.cols == 4 && a.ptr(5)[3] == 4);
    hconcat({a.col(3), a.col(2), a.col(1), a.col(0)}, a);
    repeat(a, 2, 3, a);
    CHECK(a.rows == 12 && a.cols == 12 && a.ptr(11)[11] == 4);
    return testResult("matrix");
}
