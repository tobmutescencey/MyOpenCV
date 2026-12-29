#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>

#include <algorithm>
#include <vector>

namespace mycv {
namespace {
// 按行累加 A 的每个系数乘以 B 对应的整行，内层连续访问 B。
template <class T, int cn>
void gemmImpl(const Mat &a, const Mat &b, double alpha, const Mat &c, double beta, Mat &dst) {
    const size_t width = size_t(b.cols) * cn;
    std::vector<double> sum(width);
    for (int i = 0; i < a.rows; ++i) {
        std::fill(sum.begin(), sum.end(), 0.0);
        const T *left = a.ptr<T>(i);
        for (int k = 0; k < a.cols; ++k) {
            const T *right = b.ptr<T>(k);
            const double re = left[size_t(k) * cn];
            if constexpr (cn == 1) {
                for (size_t j = 0; j < width; ++j)
                    sum[j] += re * right[j];
            } else {
                const double im = left[size_t(k) * cn + 1];
                for (size_t j = 0; j < width; j += 2) {
                    sum[j] += re * right[j] - im * right[j + 1];
                    sum[j + 1] += re * right[j + 1] + im * right[j];
                }
            }
        }
        const T *addend = c.empty() ? nullptr : c.ptr<T>(i);
        T *out = dst.ptr<T>(i);
        for (size_t j = 0; j < width; ++j)
            out[j] = static_cast<T>(alpha * sum[j] + (addend ? beta * addend[j] : 0.0));
    }
}
} // namespace

void gemm(const Mat &a, const Mat &b, double alpha, const Mat &c, double beta, Mat &dst,
          int flags) {
    MYCV_ASSERT((flags & ~(GEMM_1_T | GEMM_2_T | GEMM_3_T)) == 0);
    MYCV_ASSERT(!a.empty() && !b.empty() && a.type == b.type);
    MYCV_ASSERT(a.type == F32C1 || a.type == F64C1 || a.type == F32C2 || a.type == F64C2);
    const bool ta = flags & GEMM_1_T, tb = flags & GEMM_2_T, tc = flags & GEMM_3_T;
    const int rows = ta ? a.cols : a.rows, cols = tb ? b.rows : b.cols;
    MYCV_ASSERT((ta ? a.rows : a.cols) == (tb ? b.cols : b.rows));
    const bool useC = beta != 0 && !c.empty();
    if (useC) {
        MYCV_ASSERT(c.type == a.type);
        MYCV_ASSERT((tc ? c.cols : c.rows) == rows && (tc ? c.rows : c.cols) == cols);
    }

    const Mat left = ta ? a.t() : a;
    const Mat right = tb ? b.t() : b;
    const Mat addend = useC ? (tc ? c.t() : c) : Mat();
    // 矩阵乘法跨行读取。共享存储时先算完整结果，再写回原矩阵或 ROI。
    const bool overlap =
        dst.owner == left.owner || dst.owner == right.owner || (useC && dst.owner == addend.owner);
    Mat temp;
    Mat &out = overlap ? temp : dst;
    out.create(rows, cols, left.type);
    switch (left.type) {
    case F32C1:
        gemmImpl<float, 1>(left, right, alpha, addend, beta, out);
        break;
    case F64C1:
        gemmImpl<double, 1>(left, right, alpha, addend, beta, out);
        break;
    case F32C2:
        gemmImpl<float, 2>(left, right, alpha, addend, beta, out);
        break;
    case F64C2:
        gemmImpl<double, 2>(left, right, alpha, addend, beta, out);
        break;
    }
    if (overlap) temp.copyTo(dst);
}

Mat gemm(const Mat &a, const Mat &b, double alpha, const Mat &c, double beta, int flags) {
    Mat dst;
    gemm(a, b, alpha, c, beta, dst, flags);
    return dst;
}

void gemm(const Mat &a, const Mat &b, Mat &dst) { gemm(a, b, 1, Mat(), 0, dst); }

Mat operator*(const Mat &a, const Mat &b) { return gemm(a, b); }
} // namespace mycv
