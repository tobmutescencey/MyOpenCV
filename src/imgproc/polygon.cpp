#include "../core/workspace.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/contours.hpp>

namespace mycv {
namespace {
double distanceSquared(Point a, Point b, double x, double y) {
    double dx = double(b.x) - a.x, dy = double(b.y) - a.y;
    x -= a.x;
    y -= a.y;
    double dot = dx * x + dy * y, length = dx * dx + dy * dy;
    if (dot <= 0) return x * x + y * y;
    if (dot >= length) return (x - dx) * (x - dx) + (y - dy) * (y - dy);
    double cross = dx * y - dy * x;
    return cross * cross / length;
}
} // namespace

double pointPolygonTest(const std::vector<Point> &points, Point2f p, bool distance) {
    MYCV_ASSERT(!points.empty() && std::isfinite(p.x) && std::isfinite(p.y));
    bool inside = false;
    double best = std::numeric_limits<double>::infinity();
    Point a = points.back();
    double x = p.x, y = p.y;
    for (Point b : points) {
        if (distance) best = std::min(best, distanceSquared(a, b, x, y));
        double cross = (double(b.x) - a.x) * (y - a.y) - (double(b.y) - a.y) * (x - a.x);
        if (cross == 0 && x >= std::min(a.x, b.x) && x <= std::max(a.x, b.x) &&
            y >= std::min(a.y, b.y) && y <= std::max(a.y, b.y))
            return 0;
        if ((a.y > y) != (b.y > y) && (cross > 0) == (b.y > a.y)) inside = !inside;
        a = b;
    }
    double value = distance ? std::sqrt(best) : 1;
    return inside ? value : -value;
}

void approxPolyDP(const std::vector<Point> &p, std::vector<Point> &out, double epsilon, bool closed,
                  Workspace &workspace) {
    MYCV_ASSERT(&p != &out && epsilon >= 0 && std::isfinite(epsilon));
    if (p.size() < 2) {
        out = p;
        return;
    }
    // 左子段优先，仅保存未处理区间的右端点。闭合曲线用虚拟终点 p[n] = p[0]。
    std::pmr::vector<size_t> ends(WorkspaceAccess::get(workspace));
    ends.reserve(p.size());
    ends.push_back(closed ? p.size() : p.size() - 1);
    out.clear();
    size_t begin = 0;
    while (!ends.empty()) {
        size_t end = ends.back(), split = begin;
        Point b = p[end == p.size() ? 0 : end];
        double best = epsilon * epsilon;
        for (size_t i = begin + 1; i < end; ++i) {
            double d = distanceSquared(p[begin], b, p[i].x, p[i].y);
            if (d > best) {
                best = d;
                split = i;
            }
        }
        if (split != begin) {
            ends.push_back(split);
        } else {
            out.push_back(p[begin]);
            ends.pop_back();
            begin = end;
        }
    }
    if (!closed) out.push_back(p.back());
}

std::vector<Point> approxPolyDP(const std::vector<Point> &points, double epsilon, bool closed) {
    Workspace workspace;
    std::vector<Point> out;
    approxPolyDP(points, out, epsilon, closed, workspace);
    return out;
}

namespace {
struct Central {
    double xx = 0, xy = 0, yy = 0, xxx = 0, xxy = 0, xyy = 0, yyy = 0;

    ShapeMoments normalize(double mass) const {
        double s = 1 / (mass * mass), t = s / std::sqrt(mass);
        return {xx * s, xy * s, yy * s, xxx * t, xxy * t, xyy * t, yyy * t};
    }
};
} // namespace

bool shapeMoments(const std::vector<Point> &points, ShapeMoments &out) {
    if (points.size() < 3) return false;
    // 两次积分都使用局部坐标，避免将亚像素质心加回大坐标时丢失精度。
    Point origin = points.front();
    double twice = 0, mx = 0, my = 0;
    double x = 0, y = 0;
    for (Point p : points) {
        double u = double(p.x) - origin.x, v = double(p.y) - origin.y;
        double k = x * v - y * u;
        twice += k;
        mx += k * (x + u);
        my += k * (y + v);
        x = u;
        y = v;
    }
    if (twice == 0) return false;
    double cx = mx / (3 * twice), cy = my / (3 * twice);
    Central m;
    x -= cx;
    y -= cy;
    // 以质心为原点，累加有向三角形上二、三次单项式的精确积分。
    for (Point p : points) {
        double u = (double(p.x) - origin.x) - cx, v = (double(p.y) - origin.y) - cy;
        double k = x * v - y * u;
        m.xx += k * (x * x + x * u + u * u) / 12;
        m.yy += k * (y * y + y * v + v * v) / 12;
        m.xy += k * (2 * x * y + x * v + u * y + 2 * u * v) / 24;
        m.xxx += k * (x + u) * (x * x + u * u) / 20;
        m.yyy += k * (y + v) * (y * y + v * v) / 20;
        m.xxy += k * (x * x * (3 * y + v) + 2 * x * u * (y + v) + u * u * (y + 3 * v)) / 60;
        m.xyy += k * (y * y * (3 * x + u) + 2 * y * v * (x + u) + v * v * (x + 3 * u)) / 60;
        x = u;
        y = v;
    }
    out = m.normalize(std::abs(twice) / 2);
    if (twice < 0) out = {-out.n20, -out.n11, -out.n02, -out.n30, -out.n21, -out.n12, -out.n03};
    return true;
}

bool shapeMoments(const Mat &mask, ShapeMoments &out) {
    MYCV_ASSERT(mask.type == U8C1 && !mask.empty());
    double n = 0, cx = 0, cy = 0;
    for (int y = 0; y < mask.rows; ++y) {
        auto row = mask.ptr<uint8_t>(y);
        for (int x = 0; x < mask.cols; ++x)
            if (row[x]) {
                ++n;
                cx += x;
                cy += y;
            }
    }
    if (!n) return false;
    cx /= n;
    cy /= n;
    Central m;
    for (int i = 0; i < mask.rows; ++i) {
        auto row = mask.ptr<uint8_t>(i);
        double y = i - cy;
        for (int j = 0; j < mask.cols; ++j) {
            if (!row[j]) continue;
            double x = j - cx;
            m.xx += x * x;
            m.xy += x * y;
            m.yy += y * y;
            m.xxx += x * x * x;
            m.xxy += x * x * y;
            m.xyy += x * y * y;
            m.yyy += y * y * y;
        }
    }
    out = m.normalize(n);
    return true;
}

std::array<double, 7> huMoments(const ShapeMoments &m) {
    double a = m.n30 - 3 * m.n12, b = 3 * m.n21 - m.n03;
    double c = m.n30 + m.n12, d = m.n21 + m.n03;
    double e = m.n20 - m.n02, f = 2 * m.n11;
    double u = c * (c * c - 3 * d * d), v = d * (3 * c * c - d * d);
    return {m.n20 + m.n02, e * e + f * f, a * a + b * b,
            c * c + d * d, a * u + b * v, e * (c * c - d * d) + 2 * f * c * d,
            b * u - a * v};
}
} // namespace mycv
