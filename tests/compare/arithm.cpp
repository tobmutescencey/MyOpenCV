#include "compare_utils.hpp"

static void compareArithmetic(const mycv::Mat &a, const mycv::Mat &b) {
    cv::Mat expected;
    cv::add(cvView(a), cvView(b), expected);
    CHECK(maxDiff(mycv::add(a, b), expected) == 0);
    cv::subtract(cvView(a), cvView(b), expected);
    CHECK(maxDiff(mycv::subtract(a, b), expected) == 0);
    cv::multiply(cvView(a), cvView(b), expected);
    CHECK(maxDiff(mycv::multiply(a, b), expected) == 0);
}

int main() {
    // 穷举 8 位灰度的全部输入组合。
    mycv::Mat a(256, 256, mycv::U8C1), b(256, 256, mycv::U8C1);
    for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 256; ++x) {
            a.ptr(y)[x] = x;
            b.ptr(y)[x] = y;
        }
    }
    compareArithmetic(a, b);
    mycv::Mat left = makeRandomBGR(9, 19, 42).colRange(2, 15);
    mycv::Mat right = makeRandomBGR(9, 17, 43).colRange(1, 14);
    compareArithmetic(left, right);
    cv::Mat expected;
    cv::add(cvView(left), cvView(right), expected);
    mycv::add(left, right, left);
    CHECK(maxDiff(left, expected) == 0);
    for (int depth = mycv::DEPTH_8U; depth <= mycv::DEPTH_64F; ++depth) {
        for (int cn : {1, 2, 3, 4}) {
            const int type = mycv::makeType(depth, cn);
            mycv::Mat x(3, 7, type, mycv::Scalar(40000, -30000, 0.25, INT32_MAX));
            mycv::Mat y(3, 7, type, mycv::Scalar(30000, -20000, -1.5, 1));
            compareArithmetic(x, y);
        }
    }
    return testResult("compare_arithm");
}
