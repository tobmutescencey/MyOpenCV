#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/shape_match.hpp>

namespace mycv {
namespace {
struct Gradients {
    Mat dx, dy;
    double peak = 0;

    explicit Gradients(const Mat &image) {
        spatialGradient(image, dx, dy);
        for (int y = 0; y < image.rows; ++y)
            for (int x = 0; x < image.cols; ++x)
                peak = std::max(peak, magnitude(x, y));
    }
    double magnitude(int x, int y) const {
        return std::hypot(dx.ptr<int16_t>(y)[x], dy.ptr<int16_t>(y)[x]);
    }
};

// 三点抛物线极值，限制在当前采样点对应的半像素区间。
double offset(double a, double b, double c) {
    double curvature = 2 * b - a - c;
    return curvature > 0 ? std::clamp(.5 * (c - a) / curvature, -.5, .5) : 0;
}

struct Tap {
    int x, y;
    double fx, fy, nx, ny;
};

// 每个候选共享相同的小数偏移，双线性插值后取梯度沿模板法向的分量。
double response(const Mat &field, const std::vector<Tap> &taps, int x, int y) {
    double sum = 0;
    for (auto &t : taps) {
        auto row = field.data + size_t(y + t.y) * field.step;
        auto a = reinterpret_cast<const float *>(row) + 2 * size_t(x + t.x);
        auto b = reinterpret_cast<const float *>(row + field.step) + 2 * size_t(x + t.x);
        auto dot = [&](const float *p) { return p[0] * t.nx + p[1] * t.ny; };
        double top = (1 - t.fx) * dot(a) + t.fx * dot(a + 2);
        double bottom = (1 - t.fx) * dot(b) + t.fx * dot(b + 2);
        sum += (1 - t.fy) * top + t.fy * bottom;
    }
    return sum / taps.size();
}
} // namespace

ShapeTemplate::ShapeTemplate(const Mat &pattern, double relativeThreshold) {
    MYCV_ASSERT(pattern.type == U8C1 && pattern.rows >= 3 && pattern.cols >= 3);
    MYCV_ASSERT(relativeThreshold > 0 && relativeThreshold <= 1);
    Gradients g(pattern);
    MYCV_ASSERT(g.peak > 0);
    for (int y = 1; y < pattern.rows - 1; ++y)
        for (int x = 1; x < pattern.cols - 1; ++x) {
            double m = g.magnitude(x, y);
            if (m < relativeThreshold * g.peak) continue;
            double nx = g.dx.ptr<int16_t>(y)[x] / m, ny = g.dy.ptr<int16_t>(y)[x] / m;
            int ix = std::abs(nx) >= std::abs(ny), iy = 1 - ix;
            double a = g.magnitude(x - ix, y - iy), b = g.magnitude(x + ix, y + iy);
            if (m <= a || m < b) continue;
            double shift = offset(a, m, b);
            edges.push_back({x + shift * ix - .5 * (pattern.cols - 1),
                             y + shift * iy - .5 * (pattern.rows - 1), nx, ny});
        }
    MYCV_ASSERT(!edges.empty());
}

bool ShapeTemplate::match(const Mat &image, const std::vector<double> &angles,
                          const std::vector<double> &scales, ShapeMatch &result) const {
    MYCV_ASSERT(image.type == U8C1 && image.rows >= 3 && image.cols >= 3);
    MYCV_ASSERT(!angles.empty() && !scales.empty());
    for (double angle : angles)
        MYCV_ASSERT(std::isfinite(angle));
    for (double scale : scales)
        MYCV_ASSERT(scale > 0 && std::isfinite(scale));
    MYCV_ASSERT(!edges.empty());
    Gradients g(image);
    if (!g.peak) return false;
    Mat field(image.rows, image.cols, F32C2);
    for (int y = 0; y < image.rows; ++y) {
        auto row = field.ptr<float>(y);
        for (int x = 0; x < image.cols; ++x) {
            *row++ = float(g.dx.ptr<int16_t>(y)[x] / g.peak);
            *row++ = float(g.dy.ptr<int16_t>(y)[x] / g.peak);
        }
    }
    ShapeMatch best{};
    std::vector<Tap> taps;
    taps.reserve(edges.size());
    for (double angle : angles) {
        double rad = std::remainder(angle, 360.) * (std::acos(-1.) / 180.);
        double c = std::cos(rad), s = std::sin(rad);
        for (double scale : scales) {
            taps.clear();
            int left = 0, top = 0, right = image.cols - 1, bottom = image.rows - 1;
            for (auto &e : edges) {
                double x = scale * (c * e.x + s * e.y), y = scale * (c * e.y - s * e.x);
                if (std::abs(x) >= image.cols || std::abs(y) >= image.rows) break;
                int ix = int(std::floor(x)), iy = int(std::floor(y));
                left = std::max(left, -ix);
                top = std::max(top, -iy);
                right = std::min<int64_t>(right, int64_t(image.cols) - 2 - ix);
                bottom = std::min<int64_t>(bottom, int64_t(image.rows) - 2 - iy);
                taps.push_back({ix, iy, x - ix, y - iy, c * e.nx + s * e.ny, c * e.ny - s * e.nx});
            }
            if (taps.size() != edges.size()) continue;
            Point peak{-1, -1};
            for (int y = top; y <= bottom; ++y)
                for (int x = left; x <= right; ++x) {
                    double score = response(field, taps, x, y);
                    if (score > best.score) {
                        best.score = score;
                        peak = {x, y};
                    }
                }
            if (peak.x < 0) continue;
            int x = peak.x, y = peak.y;
            double dx = 0, dy = 0;
            if (x > left && x < right)
                dx = offset(response(field, taps, x - 1, y), best.score,
                            response(field, taps, x + 1, y));
            if (y > top && y < bottom)
                dy = offset(response(field, taps, x, y - 1), best.score,
                            response(field, taps, x, y + 1));
            best.center = {float(x + dx), float(y + dy)};
            best.angle = angle;
            best.scale = scale;
        }
    }
    if (!(best.score > 0)) return false;
    result = best;
    return true;
}
} // namespace mycv
