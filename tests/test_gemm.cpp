#include "test_utils.hpp"
#include <mycv/core/linalg.hpp>

using namespace mycv;

static void testProduct() {
    Mat a(2, 3, F32C1), b(3, 2, F32C1);
    for (int i = 0; i < 6; ++i) {
        a.ptr<float>(i / 3)[i % 3] = float(i + 1);
        b.ptr<float>(i / 2)[i % 2] = float(i + 7);
    }
    Mat product = a * b;
    CHECK(product.rows == 2 && product.cols == 2 && product.type == F32C1);
    CHECK(product.at<float>(0, 0) == 58 && product.at<float>(0, 1) == 64);
    CHECK(product.at<float>(1, 0) == 139 && product.at<float>(1, 1) == 154);
    CHECK((a.row(0) * b.col(0)).at<float>(0, 0) == 58);
    CHECK((a * a.t()).at<float>(0, 1) == 32);

    Mat c(2, 2, F32C1, 4);
    auto *data = c.data;
    gemm(a.t(), b.t(), 0.5, c, -2, c, GEMM_1_T | GEMM_2_T);
    CHECK(c.data == data && c.at<float>(0, 0) == 21 && c.at<float>(1, 1) == 69);
    gemm(a, b, b);
    CHECK(b.rows == 2 && b.cols == 2 && b.at<float>(1, 0) == 139);
}

static void testOverlap() {
    Mat parent(2, 5, F64C1, -1);
    Mat a = parent.colRange(0, 2), dst = parent.colRange(1, 3);
    a.at<double>(0, 0) = 1;
    a.at<double>(0, 1) = 2;
    a.at<double>(1, 0) = 3;
    a.at<double>(1, 1) = 4;
    auto *data = dst.data;
    gemm(a, a, dst);
    CHECK(dst.data == data && dst.step == parent.step);
    CHECK(parent.at<double>(0, 1) == 7 && parent.at<double>(0, 2) == 10);
    CHECK(parent.at<double>(1, 1) == 15 && parent.at<double>(1, 2) == 22);
    CHECK(parent.at<double>(0, 0) == 1 && parent.at<double>(1, 3) == -1);
    gemm(dst, dst, dst);
    CHECK(dst.data == data && dst.at<double>(0, 0) == 199 && dst.at<double>(1, 1) == 634);
}

static void testComplex() {
    // (1 + 2i) * (3 - 4i) = 11 + 2i
    Mat a(1, 1, F64C2, Scalar(1, 2)), b(1, 1, F64C2, Scalar(3, -4));
    Mat result = gemm(a, b);
    CHECK(result.type == F64C2 && result.ptr<double>(0)[0] == 11 && result.ptr<double>(0)[1] == 2);
}

static void testInvalid() {
    Mat a(2, 3, F32C1), b(3, 4, F32C1);
    CHECK_THROWS(gemm(Mat(), b));
    CHECK_THROWS(a * a);
    CHECK_THROWS(a * Mat(3, 4, F64C1));
    CHECK_THROWS(Mat(2, 2, U8C1) * Mat(2, 2, U8C1));
    CHECK_THROWS(gemm(a, b, 1, a, 1));
    CHECK_THROWS(gemm(a, b, 1, Mat(2, 4, F64C1), 1));
    CHECK_THROWS(gemm(a, b, 1, Mat(), 0, GEMM_1_T));
    CHECK_THROWS(gemm(a, b, 1, Mat(), 0, 8));
}

int main() {
    // 验证分块的最后一行和最后一列，覆盖无 OpenCV 的构建。
    Mat blocked = Mat(17, 1021, F32C1, 2) * Mat(1021, 257, F32C1, 0.5);
    CHECK(blocked.at<float>(16, 256) == 1021);
    testProduct();
    testOverlap();
    testComplex();
    testInvalid();
    return testResult("gemm");
}
