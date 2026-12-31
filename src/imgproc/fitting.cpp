#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/contours.hpp>

namespace mycv {
namespace {
struct Moments {
    double x = 0, y = 0, xx = 0, xy = 0, yy = 0;
};

template <class P> Moments moments(const std::vector<P> &points) {
    Moments m;
    for (auto p : points) {
        MYCV_ASSERT(std::isfinite(p.x) && std::isfinite(p.y));
        m.x += p.x;
        m.y += p.y;
    }
    if (points.empty()) return m;
    m.x /= points.size();
    m.y /= points.size();
    for (auto p : points) {
        double x = p.x - m.x, y = p.y - m.y;
        m.xx += x * x;
        m.xy += x * y;
        m.yy += y * y;
    }
    return m;
}

template <class P> bool lineFit(const std::vector<P> &points, Line2d &line) {
    auto m = moments(points);
    double delta = m.xx - m.yy;
    if (points.size() < 2 || std::hypot(delta, 2 * m.xy) <= 1e-12 * (m.xx + m.yy)) return false;
    double angle = .5 * std::atan2(2 * m.xy, delta);
    line = {m.x, m.y, std::cos(angle), std::sin(angle)};
    if (m.xy == 0 && delta < 0) line = {m.x, m.y, 0, 1};
    return true;
}

template <class P> bool ellipseFit(const std::vector<P> &points, RotatedRect &ellipse) {
    auto m = moments(points);
    if (points.size() < 5 || m.xx + m.yy == 0) return false;
    double scale = std::sqrt((m.xx + m.yy) / points.size());

    // 固定二次项矩阵的迹为 2。逐行 Givens 旋转消元，避免存储 N×5 设计矩阵。
    double r[5][6]{};
    for (auto p : points) {
        double x = (p.x - m.x) / scale, y = (p.y - m.y) / scale;
        double row[]{x * x - y * y, 2 * x * y, x, y, 1, -x * x - y * y};
        for (int i = 0; i < 5; ++i) {
            if (row[i] == 0) continue;
            double length = std::hypot(r[i][i], row[i]);
            double c = r[i][i] / length, s = row[i] / length;
            r[i][i] = length;
            for (int j = i + 1; j < 6; ++j) {
                double old = r[i][j];
                r[i][j] = c * old + s * row[j];
                row[j] = c * row[j] - s * old;
            }
        }
    }
    double q[5]{};
    for (int i = 4; i >= 0; --i) {
        if (r[i][i] <= 1e-12 * std::sqrt(double(points.size()))) return false;
        double v = r[i][5];
        for (int j = i + 1; j < 5; ++j)
            v -= r[i][j] * q[j];
        q[i] = v / r[i][i];
    }

    // 二次项矩阵 [[1+a,b],[b,1-a]] 的特征值为 1±d，长轴对应较小值。
    double a = q[0], b = q[1], d = std::hypot(a, b);
    if (!(d < 1 - 1e-12)) return false;
    double denom = 2 * (1 - d * d);
    double x = (b * q[3] - (1 - a) * q[2]) / denom;
    double y = (b * q[2] - (1 + a) * q[3]) / denom;
    double level = -q[4] - .5 * (q[2] * x + q[3] * y);
    if (!(level > 0)) return false;
    double width = 2 * scale * std::sqrt(level / (1 - d));
    double height = 2 * scale * std::sqrt(level / (1 + d));
    double cx = m.x + scale * x, cy = m.y + scale * y;
    if (std::max({std::abs(cx), std::abs(cy), width}) > std::numeric_limits<float>::max())
        return false;
    double angle = d < 1e-12 ? 0 : std::atan2(-b, -a) * 90 / std::acos(-1.);
    if (angle < 0) angle += 180;
    if (float(height) == 0) return false;
    ellipse = {{float(cx), float(cy)},
               {float(width), float(height)},
               float(angle) >= 180 ? 0.f : float(angle)};
    return true;
}
} // namespace

bool fitLine(const std::vector<Point> &points, Line2d &line) { return lineFit(points, line); }
bool fitLine(const std::vector<Point2f> &points, Line2d &line) { return lineFit(points, line); }
bool fitEllipse(const std::vector<Point> &points, RotatedRect &ellipse) {
    return ellipseFit(points, ellipse);
}
bool fitEllipse(const std::vector<Point2f> &points, RotatedRect &ellipse) {
    return ellipseFit(points, ellipse);
}
} // namespace mycv
