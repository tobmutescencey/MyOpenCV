#include <algorithm>
#include <cmath>
#include <mycv/calib3d/camera.hpp>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/corners.hpp>
#include <mycv/imgproc/geom.hpp>
#include <stdexcept>

namespace mycv {
namespace {
double sample(const Mat &gray, double x, double y) {
    x = std::clamp(x, 0., double(gray.cols - 1));
    y = std::clamp(y, 0., double(gray.rows - 1));
    int ix = int(x), iy = int(y), next = std::min(ix + 1, gray.cols - 1);
    auto a = gray.ptr(iy), b = gray.ptr(std::min(iy + 1, gray.rows - 1));
    double fx = x - ix, fy = y - iy;
    return (1 - fy) * (a[ix] + fx * (a[next] - a[ix])) + fy * (b[ix] + fx * (b[next] - b[ix]));
}
} // namespace

void cornerSubPix(const Mat &gray, std::vector<Point2f> &corners, Size window, int maxIterations,
                  double epsilon) {
    MYCV_ASSERT(!gray.empty() && gray.type == U8C1);
    int w = window.width, h = window.height;
    MYCV_ASSERT(w > 0 && h > 0 && w <= gray.cols / 2 && h <= gray.rows / 2);
    MYCV_ASSERT(maxIterations > 0 && epsilon >= 0 && std::isfinite(epsilon));
    for (auto p : corners)
        MYCV_ASSERT(p.x >= 0 && p.x < gray.cols && p.y >= 0 && p.y < gray.rows);
    std::vector<double> wx(2 * w + 1), wy(2 * h + 1);
    for (int j = -w; j <= w; ++j)
        wx[j + w] = std::exp(-double(j) * j / w / w);
    for (int i = -h; i <= h; ++i)
        wy[i + h] = std::exp(-double(i) * i / h / h);
    for (auto &p : corners) {
        double x = p.x, y = p.y;
        for (int iter = 0; iter < maxIterations; ++iter) {
            double a = 0, b = 0, c = 0, u = 0, v = 0;
            // 每个邻点的梯度与其到角点的向量近似正交，累加加权最小二乘方程。
            for (int i = -h; i <= h; ++i) {
                for (int j = -w; j <= w; ++j) {
                    double gx = sample(gray, x + j + 1, y + i) - sample(gray, x + j - 1, y + i);
                    double gy = sample(gray, x + j, y + i + 1) - sample(gray, x + j, y + i - 1);
                    double weight = wx[j + w] * wy[i + h];
                    a += weight * gx * gx;
                    b += weight * gx * gy;
                    c += weight * gy * gy;
                    u += weight * gx * (gx * j + gy * i);
                    v += weight * gy * (gx * j + gy * i);
                }
            }
            double det = a * c - b * b;
            if (det <= 1e-12 * (a + c) * (a + c)) break;
            double dx = (c * u - b * v) / det, dy = (a * v - b * u) / det;
            x += dx;
            y += dy;
            if (x < 0 || y < 0 || x >= gray.cols || y >= gray.rows || std::abs(x - p.x) > w ||
                std::abs(y - p.y) > h) {
                x = p.x;
                y = p.y;
                break;
            }
            if (std::hypot(dx, dy) <= epsilon) break;
        }
        p = {float(x), float(y)};
    }
}

namespace {
using Points = std::vector<Point2f>;

double distance(Point2f a, Point2f b) { return std::hypot(a.x - b.x, a.y - b.y); }

// 棋盘内角点的对角象限亮度相近，邻接象限亮度相反。尝试不同方向。
double contrast(const Mat &gray, Point2f p) {
    double best = 0;
    for (int i = 0; i < 8; ++i) {
        double angle = i * std::acos(-1.) / 16;
        double x = 4 * std::cos(angle), y = 4 * std::sin(angle);
        double a = sample(gray, p.x + x, p.y + y), b = sample(gray, p.x - x, p.y - y);
        double c = sample(gray, p.x - y, p.y + x), d = sample(gray, p.x + y, p.y - x);
        best = std::max(best, std::abs(a + b - c - d) - std::abs(a - b) - std::abs(c - d));
    }
    return best;
}

Point2f project(const Mat &h, double x, double y) {
    auto row = [&](int i) {
        auto a = h.ptr<double>(i);
        return a[0] * x + a[1] * y + a[2];
    };
    double w = row(2);
    if (std::abs(w) < 1e-10) return {-1, -1};
    return {float(row(0) / w), float(row(1) / w)};
}

bool orderGrid(const Mat &gray, const Points &points, Size size, Points &ordered) {
    // 最远点对构成一条对角线，在两侧各找距该直线最远的点。
    Point2f q[4]{};
    double longest = 0;
    for (auto a : points)
        for (auto b : points) {
            double d = distance(a, b);
            if (d > longest) {
                longest = d;
                q[0] = a;
                q[2] = b;
            }
        }
    double lo = 0, hi = 0;
    for (auto p : points) {
        double area = (q[2].x - q[0].x) * (p.y - q[0].y) - (q[2].y - q[0].y) * (p.x - q[0].x);
        if (area < lo) {
            lo = area;
            q[1] = p;
        }
        if (area > hi) {
            hi = area;
            q[3] = p;
        }
    }
    if (lo == 0 || hi == 0) return false;
    int w = size.width, h = size.height;
    Point2f grid[] = {{0, 0}, {float(w - 1), 0}, {float(w - 1), float(h - 1)}, {0, float(h - 1)}};
    for (int turn = 0; turn < 4; ++turn) {
        std::rotate(q, q + 1, q + 4);
        if (q[0].x + q[0].y > q[2].x + q[2].y) continue;
        Mat transform;
        try {
            transform = getPerspectiveTransform(grid, q);
        } catch (const std::invalid_argument &) {
            continue;
        }
        std::vector<bool> used(points.size());
        Points found;
        for (int i = 0; i < w * h; ++i) {
            int x = i % w, y = i / w;
            auto p = project(transform, x, y);
            double limit = .38 * std::min(distance(p, project(transform, x + 1, y)),
                                          distance(p, project(transform, x, y + 1)));
            size_t index = points.size();
            for (size_t j = 0; j < points.size(); ++j) {
                double d = distance(points[j], p);
                if (!used[j] && d < limit) {
                    limit = d;
                    index = j;
                }
            }
            if (index == points.size()) break;
            used[index] = true;
            found.push_back(points[index]);
        }
        if (found.size() != points.size()) continue;
        // 验证相邻格中心的黑白交替，拒绝普通矩形点阵。
        double sums[2]{};
        int counts[2]{};
        for (int y = 0; y < h - 1; ++y)
            for (int x = 0; x < w - 1; ++x) {
                auto p = project(transform, x + .5, y + .5);
                int k = (x + y) % 2;
                sums[k] += sample(gray, p.x, p.y);
                ++counts[k];
            }
        if (std::abs(sums[0] / counts[0] - sums[1] / counts[1]) < 20) continue;
        ordered = std::move(found);
        return true;
    }
    return false;
}
} // namespace

bool findChessboardCorners(const Mat &image, Size pattern, std::vector<Point2f> &corners) {
    MYCV_ASSERT(!image.empty() && (image.type == U8C1 || image.type == U8C3));
    MYCV_ASSERT(pattern.width >= 3 && pattern.height >= 3);
    corners.clear();
    int64_t n = int64_t(pattern.width) * pattern.height;
    if (n > 4096 || image.cols < 10 || image.rows < 10) return false;
    Mat gray = image.type == U8C1 ? image : cvtColor(image, COLOR_BGR2GRAY);
    auto candidates = goodFeaturesToTrack(gray, int(n) * 6, .02, 6, {}, 5);
    if (candidates.size() < size_t(n)) return false;
    cornerSubPix(gray, candidates, {4, 4});
    struct Scored {
        Point2f p;
        double score;
    };
    std::vector<Scored> ranked;
    for (auto p : candidates) {
        double score = contrast(gray, p);
        if (score > 50) ranked.push_back({p, score});
    }
    std::sort(ranked.begin(), ranked.end(), [](Scored a, Scored b) { return a.score > b.score; });
    Points points;
    for (auto item : ranked) {
        if (std::none_of(points.begin(), points.end(),
                         [&](Point2f q) { return distance(q, item.p) < 4; }))
            points.push_back(item.p);
        if (points.size() == size_t(n)) break;
    }
    return points.size() == size_t(n) && orderGrid(gray, points, pattern, corners);
}
} // namespace mycv
