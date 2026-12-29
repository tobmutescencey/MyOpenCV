#include "detail.hpp"
#include <cmath>
#include <mycv/core/linalg.hpp>
#include <mycv/imgproc/geom.hpp>
#include <stdexcept>

namespace mycv {
namespace {
void require(bool valid, const char *message) {
    if (!valid) throw std::invalid_argument(message);
}

void checkFinite(const Mat &matrix) {
    for (int y = 0; y < matrix.rows; ++y)
        for (int x = 0; x < matrix.cols; ++x)
            require(std::isfinite(matrix.at<double>(y, x)), "transform: non-finite coefficient");
}

// 每个对应点提供两行方程。透视变换令 h22=1，交叉相乘后多出 -u*x、-u*y 两项。
Mat fit(const Point2f *src, const Point2f *dst, int count) {
    int n = count * 2;
    Mat a = Mat::zeros(n, n, F64C1), b(n, 1, F64C1), coefficients;
    for (int i = 0; i < count; ++i) {
        double x = src[i].x, y = src[i].y;
        for (int j = 0; j < 2; ++j) {
            double u = j ? dst[i].y : dst[i].x;
            auto row = a.ptr<double>(2 * i + j);
            row[3 * j] = x;
            row[3 * j + 1] = y;
            row[3 * j + 2] = 1;
            if (count == 4) {
                row[6] = -u * x;
                row[7] = -u * y;
            }
            b.at<double>(2 * i + j, 0) = u;
        }
    }
    checkFinite(a);
    checkFinite(b);
    require(solve(a, b, coefficients), "transform: degenerate point configuration");
    Mat result(count - 1, 3, F64C1);
    for (int i = 0; i < n; ++i)
        result.at<double>(i / 3, i % 3) = coefficients.at<double>(i, 0);
    if (count == 4) result.at<double>(2, 2) = 1;
    checkFinite(result);
    return result;
}

struct Coordinate {
    double x, y;
};

// 插值表每轴 32 档。使用整数权重，四个邻点的权重和为 1024。
template <class Map>
void sample(const Mat &input, Mat &dst, Size size, int mode, BorderType border, Scalar value,
            Map map) {
    require(!input.empty() && (input.type == U8C1 || input.type == U8C3),
            "warp: expected U8C1/U8C3");
    require(size.width > 0 && size.height > 0, "warp: invalid size");
    require(mode == INTER_LINEAR || mode == INTER_NEAREST, "warp: invalid interpolation");
    require(border == BORDER_CONSTANT || border == BORDER_REPLICATE || border == BORDER_REFLECT_101,
            "warp: invalid border");
    Mat src = detail::readable(input, dst);
    dst.create(size.height, size.width, src.type);
    const int cn = channels(src.type);
    uint8_t fill[3]{};
    for (int c = 0; c < cn; ++c)
        fill[c] = saturate_cast<uint8_t>(value[c]);
    auto pixel = [&](int64_t x, int64_t y) -> const uint8_t * {
        if (x < 0 || x >= src.cols || y < 0 || y >= src.rows) {
            if (border == BORDER_CONSTANT) return fill;
            x = borderInterpolate(x, src.cols, border);
            y = borderInterpolate(y, src.rows, border);
        }
        return src.ptr(int(y)) + size_t(x) * cn;
    };
    detail::parallelRows(dst, [&](int y) {
        auto out = dst.ptr(y);
        for (int x = 0; x < size.width; ++x, out += cn) {
            auto p = map(x, y);
            // 无效投影和超出安全整数范围的坐标统一填充，避免浮点转整数溢出。
            if (!(std::abs(p.x) < 0x1p52 && std::abs(p.y) < 0x1p52)) {
                std::copy_n(fill, cn, out);
                continue;
            }
            if (mode == INTER_NEAREST) {
                std::copy_n(pixel(std::llrint(p.x), std::llrint(p.y)), cn, out);
                continue;
            }
            double sx = std::nearbyint(p.x * 32) / 32, sy = std::nearbyint(p.y * 32) / 32;
            int64_t ix = std::floor(sx), iy = std::floor(sy);
            int fx = int((sx - ix) * 32), fy = int((sy - iy) * 32);
            auto a = pixel(ix, iy), b = pixel(ix + 1, iy);
            auto c = pixel(ix, iy + 1), d = pixel(ix + 1, iy + 1);
            for (int k = 0; k < cn; ++k) {
                int top = a[k] * (32 - fx) + b[k] * fx;
                int bottom = c[k] * (32 - fx) + d[k] * fx;
                out[k] = (top * (32 - fy) + bottom * fy + 512) / 1024;
            }
        }
    });
}

void warp(const Mat &src, Mat &dst, const Mat &matrix, Size size, int flags, BorderType border,
          Scalar value, bool perspective) {
    require(matrix.rows == (perspective ? 3 : 2) && matrix.cols == 3 &&
                (matrix.type == F32C1 || matrix.type == F64C1),
            "warp: invalid matrix");
    Mat h = Mat::eye(3, 3, F64C1);
    Mat rows = h.rowRange(0, matrix.rows);
    matrix.convertTo(rows, DEPTH_64F);
    checkFinite(h);
    if (!(flags & WARP_INVERSE_MAP)) h = invert(h);
    checkFinite(h);
    auto a = h.ptr<double>(0), b = h.ptr<double>(1), c = h.ptr<double>(2);
    sample(src, dst, size, flags & ~WARP_INVERSE_MAP, border, value, [=](int x, int y) {
        if (!perspective) {
            // 仿射路径按 OpenCV 的 10 位定点规则分别舍入列项和行项。
            int levels = (flags & INTER_LINEAR) ? 32 : 1;
            auto axis = [&](const double *row) {
                double sum = std::nearbyint(row[0] * x * 1024) +
                             std::nearbyint((row[1] * y + row[2]) * 1024);
                return std::floor(sum * (levels / 1024.0) + 0.5) / levels;
            };
            return Coordinate{axis(a), axis(b)};
        }
        double u = a[0] * x + a[1] * y + a[2], v = b[0] * x + b[1] * y + b[2];
        double w = c[0] * x + c[1] * y + c[2];
        if (!w || !std::isfinite(w)) return Coordinate{NAN, NAN};
        return Coordinate{u / w, v / w};
    });
}
} // namespace

Mat getRotationMatrix2D(Point2f center, double angle, double scale) {
    double radians = angle * (std::acos(-1.0) / 180);
    double a = scale * std::cos(radians), b = scale * std::sin(radians);
    Mat m(2, 3, F64C1);
    auto u = m.ptr<double>(0), v = m.ptr<double>(1);
    u[0] = v[1] = a;
    u[1] = b;
    v[0] = -b;
    u[2] = (1 - a) * center.x - b * center.y;
    v[2] = b * center.x + (1 - a) * center.y;
    checkFinite(m);
    return m;
}

Mat getAffineTransform(const Point2f (&src)[3], const Point2f (&dst)[3]) {
    return fit(src, dst, 3);
}

Mat getPerspectiveTransform(const Point2f (&src)[4], const Point2f (&dst)[4]) {
    return fit(src, dst, 4);
}

void remap(const Mat &src, Mat &dst, const Mat &mapX, const Mat &mapY, int mode, BorderType border,
           Scalar value) {
    require(mapX.type == F32C1 && mapY.type == F32C1 && mapX.rows == mapY.rows &&
                mapX.cols == mapY.cols,
            "remap: expected equal F32C1 maps");
    Mat mx = detail::readable(mapX, dst), my = detail::readable(mapY, dst);
    sample(src, dst, {mx.cols, mx.rows}, mode, border, value,
           [&](int x, int y) { return Coordinate{mx.at<float>(y, x), my.at<float>(y, x)}; });
}

Mat remap(const Mat &src, const Mat &mx, const Mat &my, int mode, BorderType border, Scalar value) {
    Mat dst;
    remap(src, dst, mx, my, mode, border, value);
    return dst;
}

void warpAffine(const Mat &src, Mat &dst, const Mat &matrix, Size size, int flags,
                BorderType border, Scalar value) {
    warp(src, dst, matrix, size, flags, border, value, false);
}

Mat warpAffine(const Mat &src, const Mat &matrix, Size size, int flags, BorderType border,
               Scalar value) {
    Mat dst;
    warpAffine(src, dst, matrix, size, flags, border, value);
    return dst;
}

void warpPerspective(const Mat &src, Mat &dst, const Mat &matrix, Size size, int flags,
                     BorderType border, Scalar value) {
    warp(src, dst, matrix, size, flags, border, value, true);
}

Mat warpPerspective(const Mat &src, const Mat &matrix, Size size, int flags, BorderType border,
                    Scalar value) {
    Mat dst;
    warpPerspective(src, dst, matrix, size, flags, border, value);
    return dst;
}
} // namespace mycv
