#include "overlap.hpp"
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>

#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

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

// 多行复用 B 的同一段，累加块保持在缓存中。每个元素仍按 k 递增的顺序求和。
template <class T>
void realProduct(const Mat &a, const Mat &b, double alpha, const Mat &c, double beta, Mat &dst) {
    constexpr int blockRows = 8, blockCols = 256;
    const int blocks = 1 + (a.rows - 1) / blockRows;
    bool parallel = false;
#ifdef _OPENMP
    const int threads = std::min({4, blocks, omp_get_max_threads()});
    parallel = threads > 1 && double(a.rows) * a.cols * b.cols >= 2000000;
#endif
    // 串行时小工作集直接逐行计算，避免分块、清零和尾块处理的开销。
    const bool smallRight = size_t(b.rows) * b.cols * sizeof(T) <= 1024 * 1024;
    if (a.rows < blockRows || a.cols < 32 || b.cols < 64 || (!parallel && smallRight))
        return gemmImpl<T, 1>(a, b, alpha, c, beta, dst);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (parallel)
#endif
    for (int block = 0; block < blocks; ++block) {
        const int first = block * blockRows;
        const int rows = std::min(blockRows, a.rows - first);
        const T *left[blockRows];
        for (int i = 0; i < rows; ++i)
            left[i] = a.ptr<T>(first + i);
        for (size_t col = 0; col < size_t(b.cols); col += blockCols) {
            const int cols = std::min(blockCols, b.cols - int(col));
            alignas(64) double sums[blockRows][blockCols]{};
            for (int k = 0; k < a.cols; ++k) {
                const T *right = b.ptr<T>(k) + col;
                for (int i = 0; i < rows; ++i) {
                    const double value = left[i][k];
#ifdef _OPENMP
#pragma omp simd
#endif
                    for (int j = 0; j < cols; ++j)
                        sums[i][j] += value * right[j];
                }
            }
            for (int i = 0; i < rows; ++i) {
                const T *addend = c.empty() ? nullptr : c.ptr<T>(first + i) + col;
                T *out = dst.ptr<T>(first + i) + col;
                for (int j = 0; j < cols; ++j)
                    out[j] = static_cast<T>(alpha * sums[i][j] + (addend ? beta * addend[j] : 0.0));
            }
        }
    }
}

void computeProduct(const Mat &left, const Mat &right, double alpha, const Mat &addend, double beta,
                    Mat &out) {
    switch (left.type) {
    case F32C1:
        realProduct<float>(left, right, alpha, addend, beta, out);
        break;
    case F64C1:
        realProduct<double>(left, right, alpha, addend, beta, out);
        break;
    case F32C2:
        gemmImpl<float, 2>(left, right, alpha, addend, beta, out);
        break;
    case F64C2:
        gemmImpl<double, 2>(left, right, alpha, addend, beta, out);
        break;
    }
}
} // namespace

void gemm(const Mat &a, const Mat &b, double alpha, const Mat &c, double beta, Mat &dst,
          int flags) {
    MYCV_ASSERT((flags & ~(GEMM_1_T | GEMM_2_T | GEMM_3_T)) == 0);
    MYCV_ASSERT(!a.empty() && !b.empty() && a.type == b.type);
    MYCV_ASSERT(a.type == F32C1 || a.type == F64C1 || a.type == F32C2 || a.type == F64C2);
    const bool transposeA = flags & GEMM_1_T, transposeB = flags & GEMM_2_T,
               transposeC = flags & GEMM_3_T;
    const int rows = transposeA ? a.cols : a.rows, cols = transposeB ? b.rows : b.cols;
    MYCV_ASSERT((transposeA ? a.rows : a.cols) == (transposeB ? b.cols : b.rows));
    const bool useAddend = beta != 0 && !c.empty();
    if (useAddend) {
        MYCV_ASSERT(c.type == a.type);
        MYCV_ASSERT((transposeC ? c.cols : c.rows) == rows &&
                    (transposeC ? c.rows : c.cols) == cols);
    }

    const Mat left = transposeA ? a.t() : a;
    const Mat right = transposeB ? b.t() : b;
    Mat addend;
    if (useAddend) addend = transposeC ? c.t() : c;
    // 矩阵乘法跨行读取。共享存储时先算完整结果，再写回原矩阵或 ROI。
    const bool overlap = detail::overlaps(dst, left) || detail::overlaps(dst, right) ||
                         (useAddend && detail::overlaps(dst, addend));
    Mat temp;
    Mat &out = overlap ? temp : dst;
    out.create(rows, cols, left.type);
    computeProduct(left, right, alpha, addend, beta, out);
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
