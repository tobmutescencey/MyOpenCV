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

// 以下接口接受单通道 32F/64F 实矩阵，内部使用 double。
// LU 分解对方阵做行置换，得到下三角 L、上三角 U 和置换矩阵 P，满足 P*A = L*U。
// lu、solve 和双参数 invert 遇到零主元时返回 false，原输出保持不变。
// solve 与 invert 在解非有限或超出目标深度范围时也按求解失败处理。
bool lu(const Mat &a, Mat &lower, Mat &upper, Mat &permutation);

// 求方阵的行列式，等于 U 对角线元素的乘积乘以行置换符号。
double determinant(const Mat &a);

// 解 A*X=B。A 为 n×n 方阵，B 的每一列是一组右端项，X 与 B 同尺寸。
bool solve(const Mat &a, const Mat &b, Mat &x);

// 解 A*X=I 得到逆矩阵。只需要解方程时可直接调用 solve。
bool invert(const Mat &a, Mat &inverse);
// 返回值版本在遇到零主元时抛出 std::runtime_error。
Mat invert(const Mat &a);

// 经济型分解，r = min(m,n)。不同输出必须使用不同对象。
// QR 分解 A = Q*R。Q 为 m×r 的列正交归一基，R 为 r×n 的上梯形矩阵。
void qr(const Mat &a, Mat &q, Mat &r);

// 奇异值分解 A = U*diag(w)*Vt。U 的列为左奇异向量，Vt 的行为右奇异向量。
// w 为 r×1，奇异值从大到小排列，可用于估计数值秩或构造低秩近似。
void svd(const Mat &a, Mat &w, Mat &u, Mat &vt);
} // namespace mycv
