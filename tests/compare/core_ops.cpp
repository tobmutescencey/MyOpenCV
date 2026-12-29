#include "compare_utils.hpp"
#include <cmath>

int main() {
    cv::Mat expected;
    for (int depth = 0; depth <= mycv::DEPTH_64F; ++depth) {
        auto a = makeRandomBGR(8, 11, 1).convertTo(depth, 0.25).colRange(1, 9);
        auto b = makeRandomBGR(8, 10, 2).convertTo(depth, 0.25, 1).colRange(0, 8);
        const auto left = cvView(a), right = cvView(b);
        cv::absdiff(left, right, expected);
        CHECK(maxDiff(mycv::absdiff(a, b), expected) == 0);
        cv::addWeighted(left, 0.5, right, 0.25, 2, expected);
        CHECK(maxDiff(mycv::addWeighted(a, 0.5, b, 0.25, 2), expected) == 0);
        cv::divide(left, right, expected);
        CHECK(maxDiff(mycv::divide(a, b), expected) < 1e-5);
        cv::extractChannel(left, expected, 2);
        CHECK(maxDiff(mycv::extractChannel(a, 2), expected) == 0);
        CHECK(maxDiff(mycv::merge(mycv::split(a)), left) == 0);
        CHECK(mycv::sum(a)[1] == cv::sum(left)[1]);
        CHECK(std::abs(mycv::mean(a)[2] - cv::mean(left)[2]) < 1e-10);
        CHECK(std::abs(mycv::norm(a, b) - cv::norm(left, right)) < 1e-9);
    }
    for (int depth : {mycv::DEPTH_32F, mycv::DEPTH_64F}) {
        auto a = makeRandomBGR(7, 5, 3).reshape(1).convertTo(depth, 0.01, 1).colRange(1, 7);
        auto view = cvView(a);
        const double eps = depth == mycv::DEPTH_32F ? 1e-5 : 1e-11;
        cv::sqrt(view, expected);
        CHECK(maxDiff(mycv::sqrt(a), expected) < eps);
        cv::pow(view, 2.5, expected);
        CHECK(maxDiff(mycv::pow(a, 2.5), expected) < eps);
        cv::log(view, expected);
        CHECK(maxDiff(mycv::log(a), expected) < eps);
        cv::exp(view, expected);
        CHECK(maxDiff(mycv::exp(a), expected) < eps);
        mycv::Mat w, u, vt;
        mycv::svd(a, w, u, vt);
        cv::SVD::compute(view, expected);
        CHECK(maxDiff(w, expected) < eps);
        auto square = a.rowRange(0, 6);
        cv::invert(cvView(square), expected);
        CHECK(maxDiff(mycv::invert(square), expected) < eps);
        CHECK(std::abs(mycv::determinant(square) - cv::determinant(cvView(square))) < eps * 100);
    }
    return testResult("compare_core_ops");
}
