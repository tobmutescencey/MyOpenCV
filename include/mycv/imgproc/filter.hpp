#pragma once

#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>

namespace mycv {
enum BorderType { BORDER_REPLICATE = 1, BORDER_REFLECT_101 = 4 };

int borderInterpolate(int64_t p, int length, BorderType border);
// filter2D 与 convolve2D 均为互相关，核不翻转。输入 8U，输出 -1/8U/16S/32F/64F。
// sepFilter2D 接受 F32C1 行向量或列向量。
Mat filter2D(const Mat &src, int ddepth, const Mat &kernel, Point anchor = {-1, -1},
             double delta = 0, BorderType border = BORDER_REFLECT_101);
void filter2D(const Mat &input, Mat &dst, int ddepth, const Mat &kernel, Point anchor = {-1, -1},
              double delta = 0, BorderType border = BORDER_REFLECT_101);
Mat sepFilter2D(const Mat &src, int ddepth, const Mat &kernelX, const Mat &kernelY,
                Point anchor = {-1, -1}, double delta = 0, BorderType border = BORDER_REFLECT_101);
void sepFilter2D(const Mat &input, Mat &dst, int ddepth, const Mat &kernelX, const Mat &kernelY,
                 Point anchor = {-1, -1}, double delta = 0, BorderType border = BORDER_REFLECT_101);
Mat copyMakeBorder(const Mat &src, int top, int bottom, int left, int right,
                   BorderType border = BORDER_REFLECT_101);
void copyMakeBorder(const Mat &input, Mat &dst, int top, int bottom, int left, int right,
                    BorderType border = BORDER_REFLECT_101);

// 通用二维卷积。kernel 必须是 F32C1；anchor 给 {-1,-1} 表示取核中心
Mat convolve2D(const Mat &src, const Mat &kernel, Point anchor = {-1, -1}, int ddepth = -1,
               BorderType border = BORDER_REFLECT_101);
void convolve2D(const Mat &input, Mat &dst, const Mat &kernel, Point anchor = {-1, -1},
                int ddepth = -1, BorderType border = BORDER_REFLECT_101);

// 方框均值滤波，ksize 必须是正的奇数
Mat blur(const Mat &src, Size ksize, BorderType border = BORDER_REFLECT_101);
void blur(const Mat &input, Mat &dst, Size ksize, BorderType border = BORDER_REFLECT_101);

// 一阶 Sobel，目前只支持 ksize=3 且 dx+dy==1
Mat sobel(const Mat &src, int dx, int dy, int ksize = 3, int ddepth = -1,
          BorderType border = BORDER_REFLECT_101);
void sobel(const Mat &input, Mat &dst, int dx, int dy, int ksize = 3, int ddepth = -1,
           BorderType border = BORDER_REFLECT_101);

// 高斯滤波，ksize 必须是正的奇数；sigmaX/sigmaY <= 0 时按 ksize 自动取
Mat gaussianBlur(const Mat &src, Size ksize, double sigmaX = 0, double sigmaY = 0,
                 BorderType border = BORDER_REFLECT_101);
void gaussianBlur(const Mat &input, Mat &dst, Size ksize, double sigmaX = 0, double sigmaY = 0,
                  BorderType border = BORDER_REFLECT_101);

// 中值滤波，ksize 必须是不小于 1 的奇数
Mat medianBlur(const Mat &src, int ksize);
void medianBlur(const Mat &input, Mat &dst, int ksize);

// 3x3 Scharr 一阶导，核比 Sobel 准（[-3,0,3;-10,0,10;-3,0,3]），不归一化
Mat scharr(const Mat &src, int dx, int dy, int ddepth = -1, BorderType border = BORDER_REFLECT_101);
void scharr(const Mat &input, Mat &dst, int dx, int dy, int ddepth = -1,
            BorderType border = BORDER_REFLECT_101);

// 二阶导。ksize=1 用 4 邻域核，ksize=3 用 8 邻域核；8U 输出会饱和
Mat laplacian(const Mat &src, int ksize = 1, int ddepth = -1,
              BorderType border = BORDER_REFLECT_101);
void laplacian(const Mat &input, Mat &dst, int ksize = 1, int ddepth = -1,
               BorderType border = BORDER_REFLECT_101);

// Sobel 3x3 的 dx/dy 一次出，输出 16 位不饱和
void spatialGradient(const Mat &src, Mat &dx, Mat &dy);

} // namespace mycv
