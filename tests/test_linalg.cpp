#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/mycv.hpp>
using namespace mycv;
static void checkDecompositions(const Mat &a) {
    Mat q, r, w, u, vt;
    const int n = std::min(a.rows, a.cols);
    const Mat eye = Mat::eye(n, n, a.type);
    const double tolerance = a.type == F32C1 ? 1e-4 : 1e-10;
    qr(a, q, r);
    CHECK(norm(q * r, a) < tolerance);
    CHECK(norm(q.t() * q, eye) < tolerance);
    svd(a, w, u, vt);
    CHECK(w.rows == n && w.cols == 1);
    Mat diag = Mat::zeros(n, n, a.type);
    Mat diagonal = diag.diag();
    w.copyTo(diagonal);
    CHECK(norm(u * diag * vt, a) < tolerance);
    CHECK(norm(u.t() * u, eye) < tolerance);
    CHECK(norm(vt * vt.t(), eye) < tolerance);
    Mat values = w.convertTo(DEPTH_64F);
    for (int i = 1; i < n; ++i)
        CHECK(values.at<double>(i - 1, 0) >= values.at<double>(i, 0));
}

int main() {
    Mat a = Mat::zeros(3, 3, F64C1);
    a.at<double>(0, 1) = 2;
    a.at<double>(1, 0) = 1;
    a.at<double>(1, 1) = 1;
    a.at<double>(2, 2) = 3;
    Mat l, u, p, x;
    CHECK(lu(a, l, u, p));
    CHECK(norm(p * a, l * u) < 1e-12 && determinant(a) == -6);
    CHECK(norm(a * invert(a), Mat::eye(3, 3, F64C1)) < 1e-12);
    Mat b(3, 2, F64C1, 4);
    CHECK(solve(a, b, x) && norm(a * x, b) < 1e-12);
    CHECK(solve(a, b, b) && norm(x, b) < 1e-12);
    Mat singular(3, 3, F64C1, 1);
    CHECK(!solve(singular, b, x) && !invert(singular, x) && determinant(singular) == 0);
    CHECK_THROWS(invert(singular));
    CHECK_THROWS(determinant(b));
    CHECK_THROWS(qr(a, x, x));
    CHECK_THROWS(svd(Mat(3, 3, U8C1), l, u, p));
    checkDecompositions(a);
    checkDecompositions(singular);
    checkDecompositions(Mat::zeros(2, 5, F32C1));
    checkDecompositions(Mat(1, 1, F64C1, -3));
    Mat input = makeRandomBGR(8, 5, 44).reshape(1).convertTo(DEPTH_64F, 0.01).colRange(1, 7);
    checkDecompositions(input);
    checkDecompositions(input.t());
    Mat dependent = input.clone();
    Mat second = dependent.col(1);
    dependent.col(0).copyTo(second);
    checkDecompositions(dependent);
    checkDecompositions(input.convertTo(DEPTH_32F));
    return testResult("linalg");
}
