#pragma once

#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>
#include <mycv/imgproc/filter.hpp>
#include <vector>
namespace mycv {

enum InterpFlag { INTER_NEAREST = 0, INTER_LINEAR = 1 };
// 将 U8C1 或 U8C3 缩放到指定宽高。目前仅实现双线性插值，INTER_NEAREST 会抛出异常。
MemoryRequirement resizeMemory(Size srcSize, int type, Size dstSize,
                               int interpolation = INTER_LINEAR);
Mat resize(const Mat &src, Size dstSize, int interpolation = INTER_LINEAR);
void resize(const Mat &input, Mat &dst, Size dstSize, int interpolation = INTER_LINEAR);
void resize(const Mat &input, Mat &dst, Size size, Workspace &workspace,
            int interpolation = INTER_LINEAR);

// 返回 F64C1 正向变换。角度单位为度，正角在图像上逆时针旋转。
Mat getRotationMatrix2D(Point2f center, double angle, double scale);
Mat getAffineTransform(const Point2f (&src)[3], const Point2f (&dst)[3]);
Mat getPerspectiveTransform(const Point2f (&src)[4], const Point2f (&dst)[4]);

// 用 RANSAC 估计平移、旋转和等比缩放，返回从 src 到 dst 的 2×3 F64C1 矩阵。
// 内点掩码为 N×1 U8C1。无解时返回空矩阵并清零掩码。
Mat estimateAffinePartial2D(const std::vector<Point2f> &src, const std::vector<Point2f> &dst,
                            Mat &mask, double threshold = 3, int maxIters = 1000,
                            double confidence = .99);
Mat estimateAffinePartial2D(const std::vector<Point2f> &src, const std::vector<Point2f> &dst,
                            double threshold = 3);

constexpr int RANSAC = 8;
// 估计从 src 到 dst 的 3×3 F64C1 单应矩阵。method=0 使用全部点，RANSAC 按目标像素误差筛选。
// mask 为 N×1 U8C1，内点为 1。点数不足或退化时返回空矩阵和全零掩码。
Mat findHomography(const std::vector<Point2f> &src, const std::vector<Point2f> &dst, int method = 0,
                   double threshold = 3.0);
Mat findHomography(const std::vector<Point2f> &src, const std::vector<Point2f> &dst, int method,
                   double threshold, Mat &mask, int maxIters = 2000, double confidence = 0.995);

// 默认传入源到目标的矩阵。插值标志按位或 WARP_INVERSE_MAP 时直接使用目标到源矩阵。
constexpr int WARP_INVERSE_MAP = 16;
Mat warpAffine(const Mat &src, const Mat &matrix, Size size, int flags = INTER_LINEAR,
               BorderType border = BORDER_CONSTANT, Scalar value = {});
void warpAffine(const Mat &src, Mat &dst, const Mat &matrix, Size size, int flags = INTER_LINEAR,
                BorderType border = BORDER_CONSTANT, Scalar value = {});
Mat warpPerspective(const Mat &src, const Mat &matrix, Size size, int flags = INTER_LINEAR,
                    BorderType border = BORDER_CONSTANT, Scalar value = {});
void warpPerspective(const Mat &src, Mat &dst, const Mat &matrix, Size size,
                     int flags = INTER_LINEAR, BorderType border = BORDER_CONSTANT,
                     Scalar value = {});

// mapX、mapY 是等大的 F32C1 矩阵，每个目标像素对应一个源坐标。
Mat remap(const Mat &src, const Mat &mapX, const Mat &mapY, int interpolation = INTER_LINEAR,
          BorderType border = BORDER_CONSTANT, Scalar value = {});
void remap(const Mat &src, Mat &dst, const Mat &mapX, const Mat &mapY,
           int interpolation = INTER_LINEAR, BorderType border = BORDER_CONSTANT,
           Scalar value = {});

} // namespace mycv
