#include <mycv/imgproc/draw.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include <mycv/core/check.hpp>
#include <mycv/core/types.hpp>

namespace mycv {
namespace {

int drawingChannels(const Mat &img) {
    MYCV_ASSERT(!img.empty());
    MYCV_ASSERT(depthOf(img.type) == DEPTH_8U);
    const int cn = channels(img.type);
    MYCV_ASSERT(cn >= 1 && cn <= 4);
    return cn;
}

uint8_t toByte(double v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

// 越界直接丢弃，等于对图形做了裁剪
void setPixel(Mat &img, int64_t x, int64_t y, const Scalar &c, int cn) {
    if (x < 0 || x >= img.cols || y < 0 || y >= img.rows) return;
    uint8_t *p = img.ptr(static_cast<int>(y)) + static_cast<std::size_t>(x) * cn;
    for (int k = 0; k < cn; ++k)
        p[k] = toByte(c.v[k]);
}

void fillSpan(Mat &img, int64_t y, int64_t xa, int64_t xb, const Scalar &c, int cn) {
    if (y < 0 || y >= img.rows) return;
    if (xa < 0) xa = 0;
    if (xb >= img.cols) xb = img.cols - 1;
    for (int64_t x = xa; x <= xb; ++x)
        setPixel(img, x, y, c, cn);
}

void drawLine(Mat &img, Point a, Point b, int thickness, const Scalar &c, int cn) {
    const int64_t r = thickness / 2;
    // 沿变化较大的轴扫描，直接求出可见位置的 Bresenham 像素。
    const bool steep = std::abs(int64_t(b.y) - a.y) > std::abs(int64_t(b.x) - a.x);
    if (steep) {
        std::swap(a.x, a.y);
        std::swap(b.x, b.y);
    }
    const int64_t width = steep ? img.rows : img.cols;
    const int64_t height = steep ? img.cols : img.rows;
    if (std::max(a.y, b.y) + r < 0 || std::min(a.y, b.y) - r >= height) return;
    const int64_t dx = std::abs(int64_t(b.x) - a.x);
    const int64_t dy = std::abs(int64_t(b.y) - a.y);
    // 走过 step 列后，理想纵向位移为 step * dy / dx。
    // 直接求最近整数，保留裁剪前的误差相位，无需从图外端点逐步推进。
    auto yAt = [&](int64_t x) -> int64_t {
        if (dx == 0) return a.y;
        // 恰好半格时向起点取整。步数和 dy 都不超过 UINT32_MAX。
        const uint64_t step = std::abs(x - a.x);
        const int64_t offset = (step * dy + (dx - 1) / 2) / dx;
        return b.y < a.y ? a.y - offset : a.y + offset;
    };

    const int64_t left = std::min(a.x, b.x), right = std::max(a.x, b.x);
    const int64_t last = std::min(width - 1, right + r);
    for (int64_t x = std::max<int64_t>(0, left - r); x <= last; ++x) {
        // 方形笔刷在同一列覆盖连续区间，取两端的中心位置即可。
        const int64_t firstY = yAt(std::max(left, x - r));
        const int64_t lastY = r ? yAt(std::min(right, x + r)) : firstY;
        const int64_t lo = std::max<int64_t>(0, std::min(firstY, lastY) - r);
        const int64_t hi = std::min(height - 1, std::max(firstY, lastY) + r);
        for (int64_t y = lo; y <= hi; ++y)
            setPixel(img, steep ? y : x, steep ? x : y, c, cn);
    }
}

enum class EllipseScan { Fill, Rows, Columns };

// 在可见行上求椭圆两端。大半轴描边时再交换两轴扫描，补齐近水平部分。
void scanEllipse(Mat &img, int64_t cx, int64_t cy, int64_t rx, int64_t ry, const Scalar &c, int cn,
                 EllipseScan mode) {
    const bool transpose = mode == EllipseScan::Columns;
    if (transpose) {
        std::swap(cx, cy);
        std::swap(rx, ry);
    }
    const int64_t rows = transpose ? img.cols : img.rows;
    const int64_t last = std::min(rows - 1, cy + ry);
    for (int64_t y = std::max<int64_t>(0, cy - ry); y <= last; ++y) {
        const int64_t dy = y - cy;
        const double t = double(ry * ry - dy * dy) / double(ry * ry);
        const int64_t dx = std::llround(rx * std::sqrt(t));
        if (mode == EllipseScan::Fill) {
            fillSpan(img, y, cx - dx, cx + dx, c, cn);
        } else if (transpose) {
            setPixel(img, y, cx - dx, c, cn);
            setPixel(img, y, cx + dx, c, cn);
        } else {
            setPixel(img, cx - dx, y, c, cn);
            setPixel(img, cx + dx, y, c, cn);
        }
    }
}

// Zingl 的整数椭圆算法。以整数点为中心，两个直径都为偶数。
void ellipseOutline(Mat &img, int64_t cx, int64_t cy, int64_t rx, int64_t ry, const Scalar &c,
                    int cn) {
    // 更大的半轴可能使初始误差项超过 double 的精确整数范围。
    if (std::max(rx, ry) > (1 << 16)) {
        scanEllipse(img, cx, cy, rx, ry, c, cn, EllipseScan::Rows);
        scanEllipse(img, cx, cy, rx, ry, c, cn, EllipseScan::Columns);
        return;
    }
    int64_t x0 = cx - rx, x1 = cx + rx;
    int64_t y0 = cy, y1 = cy;
    const int64_t A = 2 * rx, B = 2 * ry;
    double dx = 4.0 * (1.0 - A) * B * B;
    double dy = 4.0 * A * A;
    double err = dx + dy;
    const double aInc = 8.0 * A * A;
    const double bInc = 8.0 * B * B;

    for (;;) {
        setPixel(img, x1, y0, c, cn);
        setPixel(img, x0, y0, c, cn);
        setPixel(img, x0, y1, c, cn);
        setPixel(img, x1, y1, c, cn);

        const double e2 = 2 * err;
        if (e2 <= dy) {
            ++y0;
            --y1;
            dy += aInc;
            err += dy;
        }
        if (e2 >= dx || 2 * err > dy) {
            ++x0;
            --x1;
            dx += bInc;
            err += dx;
        }
        if (x0 > x1) break;
    }

    // 扁椭圆（rx 很小）提前停，补齐两端尖角
    while (y0 - y1 <= B) {
        setPixel(img, x0 - 1, y0, c, cn);
        setPixel(img, x1 + 1, y0, c, cn);
        setPixel(img, x0 - 1, y1, c, cn);
        setPixel(img, x1 + 1, y1, c, cn);
        ++y0;
        --y1;
    }
}

} // namespace

void line(Mat &img, Point pt1, Point pt2, const Scalar &color, int thickness) {
    const int cn = drawingChannels(img);
    if (thickness == 0 || thickness < -1)
        throw std::runtime_error("line: thickness 必须 >= 1 或等于 -1");

    drawLine(img, pt1, pt2, thickness > 0 ? thickness : 1, color, cn);
}

void rectangle(Mat &img, Point pt1, Point pt2, const Scalar &color, int thickness) {
    const int cn = drawingChannels(img);

    const int xmin = std::min(pt1.x, pt2.x), xmax = std::max(pt1.x, pt2.x);
    const int ymin = std::min(pt1.y, pt2.y), ymax = std::max(pt1.y, pt2.y);

    if (thickness == -1) {
        for (int y = std::max(0, ymin); y <= std::min(img.rows - 1, ymax); ++y)
            fillSpan(img, y, xmin, xmax, color, cn);
        return;
    }
    if (thickness == 0 || thickness < -1)
        throw std::runtime_error("rectangle: thickness 必须 >= 1 或等于 -1");

    const int th = thickness > 0 ? thickness : 1;
    drawLine(img, {xmin, ymin}, {xmax, ymin}, th, color, cn);
    drawLine(img, {xmin, ymax}, {xmax, ymax}, th, color, cn);
    drawLine(img, {xmin, ymin}, {xmin, ymax}, th, color, cn);
    drawLine(img, {xmax, ymin}, {xmax, ymax}, th, color, cn);
}

void ellipse(Mat &img, Point center, Size axes, const Scalar &color, int thickness) {
    const int cn = drawingChannels(img);
    MYCV_ASSERT(axes.width > 0 && axes.height > 0);
    if (thickness != 1 && thickness != -1)
        throw std::runtime_error("ellipse: thickness 只支持 1 和 -1");

    const int64_t cx = center.x, cy = center.y;
    if (cx + axes.width < 0 || cx - axes.width >= img.cols || cy + axes.height < 0 ||
        cy - axes.height >= img.rows)
        return;
    if (thickness == -1) {
        scanEllipse(img, cx, cy, axes.width, axes.height, color, cn, EllipseScan::Fill);
    } else {
        ellipseOutline(img, center.x, center.y, axes.width, axes.height, color, cn);
    }
}

void circle(Mat &img, Point center, int radius, const Scalar &color, int thickness) {
    MYCV_ASSERT(radius > 0);
    ellipse(img, center, {radius, radius}, color, thickness); // 圆是轴长相等的椭圆
}

} // namespace mycv
