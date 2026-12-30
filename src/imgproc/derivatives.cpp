#include "detail.hpp"
#include <cstdint>
#include <stdexcept>

#include <mycv/core/check.hpp>
#include <mycv/core/types.hpp>
#include <mycv/imgproc/filter.hpp>

namespace mycv {
Mat sobel(const Mat &src, int dx, int dy, int ksize, int ddepth, BorderType border) {
    Mat dst;
    sobel(src, dst, dx, dy, ksize, ddepth, border);
    return dst;
}

void sobel(const Mat &input, Mat &dst, int dx, int dy, int ksize, int ddepth, BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    if (ksize != 3) throw std::runtime_error("sobel: 目前只支持 ksize=3");
    if (!((dx == 1 && dy == 0) || (dx == 0 && dy == 1)))
        throw std::runtime_error("sobel: 只支持 dx+dy==1");

    if (src.type == U8C1) {
        detail::sobelGray(src, dst, dx == 1, ddepth, border);
        return;
    }
    static const float kx[9] = {-1, 0, 1, -2, 0, 2, -1, 0, 1};
    static const float ky[9] = {-1, -2, -1, 0, 0, 0, 1, 2, 1};
    const float *src9 = (dx == 1) ? kx : ky;

    Mat k;
    k.create(3, 3, F32C1);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            k.at<float>(r, c) = src9[r * 3 + c];

    filter2D(src, dst, ddepth, k, {-1, -1}, 0, border);
}

Mat scharr(const Mat &src, int dx, int dy, int ddepth, BorderType border) {
    Mat dst;
    scharr(src, dst, dx, dy, ddepth, border);
    return dst;
}

void scharr(const Mat &input, Mat &dst, int dx, int dy, int ddepth, BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    if (!((dx == 1 && dy == 0) || (dx == 0 && dy == 1)))
        throw std::runtime_error("scharr: 只支持 dx+dy==1");

    // 核和是 0，不归一化；8U 输出一样会大量饱和
    static const float kx[9] = {-3, 0, 3, -10, 0, 10, -3, 0, 3};
    static const float ky[9] = {-3, -10, -3, 0, 0, 0, 3, 10, 3};
    const float *src9 = (dx == 1) ? kx : ky;

    Mat k;
    k.create(3, 3, F32C1);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            k.at<float>(r, c) = src9[r * 3 + c];

    filter2D(src, dst, ddepth, k, {-1, -1}, 0, border);
}

Mat laplacian(const Mat &src, int ksize, int ddepth, BorderType border) {
    Mat dst;
    laplacian(src, dst, ksize, ddepth, border);
    return dst;
}

void laplacian(const Mat &input, Mat &dst, int ksize, int ddepth, BorderType border) {
    const Mat src = detail::readable(input, dst);
    MYCV_ASSERT(!src.empty());
    if (ksize != 1 && ksize != 3) throw std::runtime_error("laplacian: 只支持 ksize=1 或 3");

    // ksize=1 是 4 邻域（只有上下左右），ksize=3 是 8 邻域（含对角，中心 -8）。
    static const float k1[9] = {0, 1, 0, 1, -4, 1, 0, 1, 0};
    static const float k3[9] = {2, 0, 2, 0, -8, 0, 2, 0, 2};
    const float *src9 = (ksize == 1) ? k1 : k3;

    Mat k;
    k.create(3, 3, F32C1);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            k.at<float>(r, c) = src9[r * 3 + c];

    filter2D(src, dst, ddepth, k, {-1, -1}, 0, border);
}

void spatialGradient(const Mat &input, Mat &dx, Mat &dy) {
    const Mat src = input;
    MYCV_ASSERT(!src.empty());
    if (depthOf(src.type) != DEPTH_8U || channels(src.type) != 1)
        throw std::runtime_error("spatialGradient: 只支持 U8C1");

    MYCV_ASSERT(&dx != &dy);
    const int H = src.rows, W = src.cols;
    dx.create(H, W, S16C1);
    dy.create(H, W, S16C1);
    if (detail::overlaps(dx, dy)) dy = Mat(H, W, S16C1);
    // 3x3 Sobel 核直接展开，省掉 convolve2D 的核循环。
    // 输出 16 位装得下 ±1020，不饱和
    for (int y = 0; y < H; ++y)
        detail::gradientRow(src, y, dx.ptr<int16_t>(y), dy.ptr<int16_t>(y), BORDER_REFLECT_101);
}
} // namespace mycv
