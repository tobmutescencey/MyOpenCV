#include "compare_utils.hpp"

using namespace mycv;

int main() {
    for (int depth = DEPTH_8U; depth <= DEPTH_64F; ++depth) {
        for (int cn : {1, 2, 3, 4}) {
            const int t = makeType(depth, cn);
            CHECK(maxDiff(Mat::ones(3, 4, t), cv::Mat::ones(3, 4, t)) == 0);
            CHECK(maxDiff(Mat::eye(3, 4, t), cv::Mat::eye(3, 4, t)) == 0);
            Mat a = Mat(5, 7, t, Scalar::all(8)).roi({1, 1, 4, 3});
            cv::Mat b = cvView(a).clone();
            for (int mc : {1, cn}) {
                Mat mask(3, 4, makeType(DEPTH_8U, mc));
                for (int y = 0; y < 3; ++y)
                    for (int x = 0; x < 4 * mc; ++x) mask.ptr(y)[x] = (x + y) % 3;
                a.setTo({-3, 8.5, 260, 7}, mask);
                b.setTo(cv::Scalar(-3, 8.5, 260, 7), cvView(mask));
                CHECK(maxDiff(a, b) == 0);
                Mat out;
                cv::Mat ref;
                a.copyTo(out, mask);
                b.copyTo(ref, cvView(mask));
                CHECK(maxDiff(out, ref) == 0);
                out.setTo(Scalar::all(12));
                ref.setTo(cv::Scalar::all(12));
                a.copyTo(out, mask);
                b.copyTo(ref, cvView(mask));
                CHECK(maxDiff(out, ref) == 0);
            }
            CHECK(maxDiff(a.diag(1), b.diag(1)) == 0);
            CHECK(maxDiff(a.reshape(1), b.reshape(1)) == 0);
            CHECK(maxDiff(a.t(), b.t()) == 0);
            CHECK(maxDiff(repeat(a, 2, 3), cv::repeat(b, 2, 3)) == 0);
            cv::Mat ref;
            cv::hconcat(b, b.col(1), ref);
            CHECK(maxDiff(hconcat(a, a.col(1)), ref) == 0);
            cv::vconcat(b.row(1), b, ref);
            CHECK(maxDiff(vconcat(a.row(1), a), ref) == 0);
        }
    }
    return testResult("compare_matrix");
}
