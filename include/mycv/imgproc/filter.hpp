#pragma once
#include <mycv/core/workspace.hpp>

#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>

namespace mycv {
enum BorderType { BORDER_CONSTANT = 0, BORDER_REPLICATE = 1, BORDER_REFLECT_101 = 4 };

// 将越界坐标映射回长度为 length 的轴。REPLICATE 复制端点，REFLECT_101 镜像且不重复端点。
int borderInterpolate(int64_t p, int length, BorderType border);
// filter2D 与 convolve2D 均为互相关，核不翻转。输入 8U，输出 -1/8U/16S/32F/64F。
// filter2D 对邻域与 F32C1 核逐项乘加，再加 delta。ddepth=-1 保持输入深度。
Mat filter2D(const Mat &src, int ddepth, const Mat &kernel, Point anchor = {-1, -1},
             double delta = 0, BorderType border = BORDER_REFLECT_101);
void filter2D(const Mat &input, Mat &dst, int ddepth, const Mat &kernel, Point anchor = {-1, -1},
              double delta = 0, BorderType border = BORDER_REFLECT_101);

// 分离滤波先沿行应用 kernelX，再沿列应用 kernelY。两个核均为 F32C1 行向量或列向量。
Mat sepFilter2D(const Mat &src, int ddepth, const Mat &kernelX, const Mat &kernelY,
                Point anchor = {-1, -1}, double delta = 0, BorderType border = BORDER_REFLECT_101);
void sepFilter2D(const Mat &input, Mat &dst, int ddepth, const Mat &kernelX, const Mat &kernelY,
                 Point anchor = {-1, -1}, double delta = 0, BorderType border = BORDER_REFLECT_101);

// 在图像四侧按指定边界规则补像素，原图放在输出的 (left, top) 位置。
Mat copyMakeBorder(const Mat &src, int top, int bottom, int left, int right,
                   BorderType border = BORDER_REFLECT_101);
void copyMakeBorder(const Mat &input, Mat &dst, int top, int bottom, int left, int right,
                    BorderType border = BORDER_REFLECT_101);

// 等价于 delta=0 的 filter2D，核不翻转。anchor={-1,-1} 表示取核中心。
Mat convolve2D(const Mat &src, const Mat &kernel, Point anchor = {-1, -1}, int ddepth = -1,
               BorderType border = BORDER_REFLECT_101);
void convolve2D(const Mat &input, Mat &dst, const Mat &kernel, Point anchor = {-1, -1},
                int ddepth = -1, BorderType border = BORDER_REFLECT_101);

// 方框均值滤波，ksize 必须是正的奇数
MemoryRequirement blurMemory(Size size, int type, Size ksize,
                             BorderType border = BORDER_REFLECT_101);
Mat blur(const Mat &src, Size ksize, BorderType border = BORDER_REFLECT_101);
void blur(const Mat &input, Mat &dst, Size ksize, BorderType border = BORDER_REFLECT_101);
void blur(const Mat &input, Mat &dst, Size ksize, Workspace &workspace,
          BorderType border = BORDER_REFLECT_101);

// Sobel 求一阶梯度，(dx,dy) 为 (1,0) 时沿 x 求导，(0,1) 时沿 y 求导。
// 仅支持 ksize=3。需要保留负梯度时可选 DEPTH_16S 或浮点深度。
Mat sobel(const Mat &src, int dx, int dy, int ksize = 3, int ddepth = -1,
          BorderType border = BORDER_REFLECT_101);
void sobel(const Mat &input, Mat &dst, int dx, int dy, int ksize = 3, int ddepth = -1,
           BorderType border = BORDER_REFLECT_101);

// 高斯加权平滑，sigmaX 和 sigmaY 必须有限。核宽高为正奇数。sigmaY<=0 时沿用
// sigmaX，仍非正时按核尺寸选权重。
Mat gaussianBlur(const Mat &src, Size ksize, double sigmaX = 0, double sigmaY = 0,
                 BorderType border = BORDER_REFLECT_101);
void gaussianBlur(const Mat &input, Mat &dst, Size ksize, double sigmaX = 0, double sigmaY = 0,
                  BorderType border = BORDER_REFLECT_101);

// 取邻域中值，常用于去除椒盐噪声。ksize 必须为正奇数。
Mat medianBlur(const Mat &src, int ksize);
void medianBlur(const Mat &input, Mat &dst, int ksize);

// Scharr 求一阶梯度，方向参数与 Sobel 相同，使用 3×3 核且不归一化。
Mat scharr(const Mat &src, int dx, int dy, int ddepth = -1, BorderType border = BORDER_REFLECT_101);
void scharr(const Mat &input, Mat &dst, int dx, int dy, int ddepth = -1,
            BorderType border = BORDER_REFLECT_101);

// 拉普拉斯算子计算两个方向的二阶导数之和。ksize=1 用上下左右，ksize=3 用四个对角邻点。
Mat laplacian(const Mat &src, int ksize = 1, int ddepth = -1,
              BorderType border = BORDER_REFLECT_101);
void laplacian(const Mat &input, Mat &dst, int ksize = 1, int ddepth = -1,
               BorderType border = BORDER_REFLECT_101);

// 对 U8C1 同时计算 3×3 Sobel 水平和垂直梯度，输出为两个不同的 S16C1 矩阵。
// 输出视图交叠时为 dy 分配独立存储。
void spatialGradient(const Mat &src, Mat &dx, Mat &dy);

} // namespace mycv
