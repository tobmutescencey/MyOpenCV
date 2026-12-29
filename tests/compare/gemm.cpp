#include "compare_utils.hpp"

int main() {
    cv::RNG rng(42);
    for (int type : {mycv::F32C1, mycv::F64C1, mycv::F32C2, mycv::F64C2}) {
        const double tolerance = mycv::depthOf(type) == mycv::DEPTH_32F ? 1e-5 : 1e-12;
        auto randomRoi = [&](int rows, int cols) {
            mycv::Mat m = mycv::Mat(rows, cols + 3, type).colRange(1, cols + 1);
            cv::Mat view = cvView(m);
            rng.fill(view, cv::RNG::UNIFORM, -1.0, 1.0);
            return m;
        };
        const mycv::Mat a = randomRoi(5, 11), b = randomRoi(11, 7), c = randomRoi(5, 7);
        cv::Mat expected = cvView(a) * cvView(b);
        CHECK(maxDiff(a * b, expected) <= tolerance);

        if (mycv::channels(type) == 1) {
            // 行列均有尾块，且工作量足以走 OpenMP 并行路径。
            const auto x = randomRoi(137, 129), y = randomRoi(129, 267), z = randomRoi(137, 267);
            cv::gemm(cvView(x), cvView(y), 0.75, cvView(z), -0.5, expected);
            CHECK(maxDiff(mycv::gemm(x, y, 0.75, z, -0.5), expected) <= tolerance);
        }
        for (int flags = 0; flags < 8; ++flags) {
            const mycv::Mat left = flags & mycv::GEMM_1_T ? a.t() : a;
            const mycv::Mat right = flags & mycv::GEMM_2_T ? b.t() : b;
            const mycv::Mat addend = flags & mycv::GEMM_3_T ? c.t() : c;
            cv::gemm(cvView(left), cvView(right), 1.25, cvView(addend), -0.75, expected, flags);
            auto actual = mycv::gemm(left, right, 1.25, addend, -0.75, flags);
            CHECK(maxDiff(actual, expected) <= tolerance);
        }
    }
    return testResult("compare_gemm");
}
