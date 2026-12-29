#pragma once
#include <mycv/core/mat.hpp>

namespace mycv {
enum GemmFlags { GEMM_1_T = 1, GEMM_2_T = 2, GEMM_3_T = 4 };

// dst = alpha * op(a) * op(b) + beta * op(c)，标志位分别对 a、b、c 做普通转置。
// 支持同类型的 F32C1、F64C1 实矩阵和 F32C2、F64C2 复矩阵（实部、虚部）。
// c 为空或 beta 为零时忽略加数。输出允许与输入共享存储。
void gemm(const Mat &a, const Mat &b, double alpha, const Mat &c, double beta, Mat &dst,
          int flags = 0);
Mat gemm(const Mat &a, const Mat &b, double alpha = 1, const Mat &c = Mat(), double beta = 0,
         int flags = 0);
void gemm(const Mat &a, const Mat &b, Mat &dst);
} // namespace mycv
