#pragma once
#include <mycv/imgproc/filter.hpp>
#include <vector>

namespace mycv {
// U8C1 灰度图，3×3 Sobel，返回 F32C1 响应图。M 为窗口内梯度外积之和。
// Harris 响应为 det(M) - k * trace(M)^2，Shi-Tomasi 响应为 M 的最小特征值。
Mat cornerHarris(const Mat &src, int blockSize, int ksize, double k,
                 BorderType border = BORDER_REFLECT_101);
void cornerHarris(const Mat &src, Mat &dst, int blockSize, int ksize, double k,
                  BorderType border = BORDER_REFLECT_101);
Mat cornerMinEigenVal(const Mat &src, int blockSize, int ksize = 3,
                      BorderType border = BORDER_REFLECT_101);
void cornerMinEigenVal(const Mat &src, Mat &dst, int blockSize, int ksize = 3,
                       BorderType border = BORDER_REFLECT_101);

// 按响应从高到低选取局部极大值。maxCorners 为 0 时不限数量，mask 非零处可选。
// 只缓存三行响应。限制点数时按最小间距推算候选上限，同分时按行、列降序。
std::vector<Point2f> goodFeaturesToTrack(const Mat &src, int maxCorners, double qualityLevel,
                                         double minDistance, const Mat &mask = {},
                                         int blockSize = 3, bool useHarrisDetector = false,
                                         double k = 0.04);

// FAST-9：半径 3 的圆周上连续 9 点与中心的亮度差同号且绝对值严格超过阈值。
std::vector<Point2f> fast(const Mat &src, int threshold, bool nonmaxSuppression = true);

// 迭代求解局部梯度约束，window 为半窗口大小。平坦区域保留初始位置。
void cornerSubPix(const Mat &gray, std::vector<Point2f> &corners, Size window = {5, 5},
                  int maxIterations = 30, double epsilon = 0.001);
} // namespace mycv
