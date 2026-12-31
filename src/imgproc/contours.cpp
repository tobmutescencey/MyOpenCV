#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/types.hpp>
#include <mycv/imgproc/contours.hpp>
#include <utility>

namespace mycv {
namespace {

// 8 邻域，屏幕坐标顺时针：E SE S SW W NW N NE
constexpr int DX[8] = {1, 1, 0, -1, -1, -1, 0, 1};
constexpr int DY[8] = {0, 1, 1, 1, 0, -1, -1, -1};

// 从 start 绕一个连通域的外边界走一圈
std::vector<Point> traceOne(const Mat &bin, Point start, std::vector<uint8_t> &visited) {
    std::vector<Point> contour;
    const int W = bin.cols, H = bin.rows;

    // 找 start 的第一个白邻居，确定初始方向
    int firstDir = -1;
    for (int k = 0; k < 8; ++k) {
        const int nx = start.x + DX[k], ny = start.y + DY[k];
        if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
        if (bin.ptr(ny)[nx]) {
            firstDir = k;
            break;
        }
    }
    if (firstDir < 0) { // 孤立单点
        contour.push_back(start);
        visited[static_cast<std::size_t>(start.y) * bin.cols + start.x] = 1;
        return contour;
    }

    // 起点自己也是轮廓的一部分，漏了它圆的顶点就会少一行
    contour.push_back(start);
    visited[static_cast<std::size_t>(start.y) * bin.cols + start.x] = 1;

    Point p = {start.x + DX[firstDir], start.y + DY[firstDir]};
    int fromDir = firstDir; // p 是从上一步的哪个方向走过来的

    for (;;) {
        contour.push_back(p);
        visited[static_cast<std::size_t>(p.y) * bin.cols + p.x] = 1;

        // 从"来路"的顺时针下一个方向开始扫，绕一圈找下一个白点。
        // 不能从来路本身开始，否则会立刻找到上一步的点，原地打转
        const int startScan = (fromDir + 4 + 1) % 8;
        int found = -1;
        for (int k = 0; k < 8; ++k) {
            const int d = (startScan + k) % 8;
            const int nx = p.x + DX[d], ny = p.y + DY[d];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            if (bin.ptr(ny)[nx]) {
                found = d;
                break;
            }
        }
        if (found < 0) break; // 断头，正常不该出现

        const Point n = {p.x + DX[found], p.y + DY[found]};
        if (n.x == start.x && n.y == start.y) break; // 回到起点，闭合

        fromDir = found;
        p = n;
    }
    return contour;
}

// 8 连通洪泛，把整个连通域标记掉。
// 少了这一步，"左邻居是黑的白像素"会在物体内部和孔洞边上不断触发，同一块区域被跟踪多次
void floodMark(const Mat &bin, Point seed, std::vector<uint8_t> &visited) {
    const int W = bin.cols, H = bin.rows;
    std::vector<Point> stack{seed};
    visited[static_cast<std::size_t>(seed.y) * bin.cols + seed.x] = 1;

    while (!stack.empty()) {
        const Point p = stack.back();
        stack.pop_back();
        for (int k = 0; k < 8; ++k) {
            const int nx = p.x + DX[k], ny = p.y + DY[k];
            if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
            const std::size_t idx = static_cast<std::size_t>(ny) * bin.cols + nx;
            if (!bin.ptr(ny)[nx] || visited[idx]) continue;
            visited[idx] = 1;
            stack.push_back({nx, ny});
        }
    }
}

// 判断 ax*by > ay*bx。坐标差的绝对值最多为 UINT32_MAX，
// 先比较符号，再用无符号乘积比较大小，避免有符号乘法和相减溢出。
bool turnsLeft(const Point &o, const Point &a, const Point &b) {
    const int64_t ax = int64_t(a.x) - o.x, ay = int64_t(a.y) - o.y;
    const int64_t bx = int64_t(b.x) - o.x, by = int64_t(b.y) - o.y;
    const bool negL = ax && by && ((ax < 0) != (by < 0));
    const bool negR = ay && bx && ((ay < 0) != (bx < 0));
    if (negL != negR) return negR;
    const uint64_t lhs = uint64_t(std::abs(ax)) * std::abs(by);
    const uint64_t rhs = uint64_t(std::abs(ay)) * std::abs(bx);
    return negL ? lhs < rhs : lhs > rhs;
}

} // namespace

std::vector<std::vector<Point>> findContours(const Mat &binary) {
    MYCV_ASSERT(!binary.empty());
    MYCV_ASSERT(binary.type == U8C1);

    const int W = binary.cols, H = binary.rows;
    std::vector<uint8_t> visited(static_cast<std::size_t>(H) * binary.cols, 0);
    std::vector<std::vector<Point>> out;

    for (int y = 0; y < H; ++y) {
        const uint8_t *row = binary.ptr(y);
        for (int x = 0; x < W; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y) * binary.cols + x;
            if (!row[x] || visited[idx]) continue;
            if (x > 0 && row[x - 1]) continue; // 只从左边界起步

            out.push_back(traceOne(binary, {x, y}, visited));
            floodMark(binary, {x, y}, visited); // 整个连通域标掉
        }
    }
    return out;
}

Rect boundingRect(const std::vector<Point> &contour) {
    if (contour.empty()) return {};
    int xmin = contour[0].x, xmax = contour[0].x;
    int ymin = contour[0].y, ymax = contour[0].y;
    for (const auto &p : contour) {
        if (p.x < xmin) xmin = p.x;
        if (p.x > xmax) xmax = p.x;
        if (p.y < ymin) ymin = p.y;
        if (p.y > ymax) ymax = p.y;
    }
    const int64_t width = int64_t(xmax) - xmin + 1;
    const int64_t height = int64_t(ymax) - ymin + 1;
    MYCV_ASSERT(width <= std::numeric_limits<int>::max());
    MYCV_ASSERT(height <= std::numeric_limits<int>::max());
    return {xmin, ymin, static_cast<int>(width), static_cast<int>(height)};
}

double contourArea(const std::vector<Point> &contour) {
    if (contour.size() < 3) return 0.0;

    // 鞋带公式：2*面积 = |Σ (x_i * y_{i+1} - x_{i+1} * y_i)|
    // 单条边的行列式可用 int64_t 表示，所有边之和可能超出该范围。
    long double twice = 0;
    const std::size_t n = contour.size();
    for (std::size_t i = 0; i < n; ++i) {
        const Point &a = contour[i];
        const Point &b = contour[(i + 1) % n];
        twice += int64_t(a.x) * b.y - int64_t(b.x) * a.y;
    }
    return static_cast<double>(std::abs(twice) * 0.5L);
}

namespace {
double segmentLength(Point a, Point b) { return std::hypot(double(a.x) - b.x, double(a.y) - b.y); }

// 凸性判断复用凸包的无溢出转向判断。
bool sameTurn(Point a, Point b, Point c, bool left) {
    return left ? turnsLeft(a, b, c) : turnsLeft(c, b, a);
}
} // namespace

bool isContourConvex(const std::vector<Point> &p) {
    if (p.size() < 3) return false;
    bool left = turnsLeft(p.back(), p[0], p[1]);
    for (size_t i = 0; i < p.size(); ++i)
        if (!sameTurn(i ? p[i - 1] : p.back(), p[i], p[(i + 1) % p.size()], left)) return false;
    return true;
}

double arcLength(const std::vector<Point> &p, bool closed) {
    if (p.size() < 2) return 0;
    double length = closed ? segmentLength(p.back(), p.front()) : 0;
    for (size_t i = 1; i < p.size(); ++i)
        length += segmentLength(p[i - 1], p[i]);
    return length;
}

ContourStats analyzeContour(const std::vector<Point> &p) {
    ContourStats stats;
    if (p.empty()) return stats;
    Point lo = p.front(), hi = lo, prev = p.back();
    stats.convex = p.size() >= 3;
    bool left = stats.convex && turnsLeft(prev, p[0], p[1]);
    // 以首点为局部原点，减少大坐标下质心计算的消减误差。
    long double twice = 0, mx = 0, my = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        Point cur = p[i];
        lo.x = std::min(lo.x, cur.x);
        lo.y = std::min(lo.y, cur.y);
        hi.x = std::max(hi.x, cur.x);
        hi.y = std::max(hi.y, cur.y);
        stats.perimeter += segmentLength(prev, cur);
        if (stats.convex && !sameTurn(prev, cur, p[(i + 1) % p.size()], left)) stats.convex = false;
        int64_t x = int64_t(prev.x) - p[0].x, y = int64_t(prev.y) - p[0].y;
        int64_t u = int64_t(cur.x) - p[0].x, v = int64_t(cur.y) - p[0].y;
        long double cross = static_cast<long double>(x) * v - static_cast<long double>(y) * u;
        twice += cross;
        mx += cross * (x + u);
        my += cross * (y + v);
        prev = cur;
    }
    int64_t w = int64_t(hi.x) - lo.x + 1, h = int64_t(hi.y) - lo.y + 1;
    MYCV_ASSERT(w <= INT32_MAX && h <= INT32_MAX);
    stats.bounds = {lo.x, lo.y, int(w), int(h)};
    stats.area = double(std::abs(twice) / 2);
    if (twice != 0) {
        stats.cx = double(p[0].x + mx / (3 * twice));
        stats.cy = double(p[0].y + my / (3 * twice));
    }
    return stats;
}

std::vector<Point> convexHull(std::vector<Point> pts) {
    if (pts.size() < 3) return pts;

    std::sort(pts.begin(), pts.end(),
              [](const Point &a, const Point &b) { return a.x != b.x ? a.x < b.x : a.y < b.y; });

    std::vector<Point> hull;
    hull.reserve(pts.size() * 2);

    // 下凸包：左到右，遇到右转就把栈顶弹掉
    for (const auto &p : pts) {
        while (hull.size() >= 2 && !turnsLeft(hull[hull.size() - 2], hull.back(), p))
            hull.pop_back();
        hull.push_back(p);
    }

    // 上凸包：右到左，下界是 lower，别把下凸包的点弹掉
    const std::size_t lower = hull.size();
    for (int i = static_cast<int>(pts.size()) - 2; i >= 0; --i) {
        const Point &p = pts[static_cast<std::size_t>(i)];
        while (hull.size() > lower && !turnsLeft(hull[hull.size() - 2], hull.back(), p))
            hull.pop_back();
        hull.push_back(p);
    }

    hull.pop_back(); // 走完一圈回到起点，去掉重复的那个
    return hull;
}

RotatedRect minAreaRect(const std::vector<Point> &contour) {
    RotatedRect out;
    if (contour.empty()) return out;

    const std::vector<Point> hull = convexHull(contour);
    if (hull.size() < 3) { // 退化成一个点或一条线，退回轴对齐框
        const Rect r = boundingRect(contour);
        out.center = {r.x + r.width * 0.5f, r.y + r.height * 0.5f};
        out.size = {static_cast<float>(r.width), static_cast<float>(r.height)};
        out.angle = 0;
        return out;
    }

    constexpr double PI = 3.14159265358979323846;

    // 枚举凸包的每条边：最小外接矩形必然有一条边和凸包的某条边共线
    double bestArea = -1.0;
    double bestUx = 1.0, bestUy = 0.0;
    double bestMinU = 0, bestMaxU = 0, bestMinV = 0, bestMaxV = 0;

    const std::size_t n = hull.size();
    // 将凸包投影到边方向 u 和法线 v，两个投影区间的长度之积就是面积。
    // 当前边确定 minV，另外三个极值由支撑点给出。边按凸包顺序旋转时，
    // 每个支撑点只需沿同一方向前进一圈，全部候选框合计 O(h)。
    size_t left = 0, right = 0, top = 0;
    auto support = [&](size_t &index, double x, double y, bool initial) {
        auto dot = [&](size_t k) { return hull[k].x * x + hull[k].y * y; };
        if (initial) {
            for (size_t j = 1; j < n; ++j)
                if (dot(j) > dot(index)) index = j;
        } else {
            while (dot((index + 1) % n) > dot(index))
                index = (index + 1) % n;
        }
        return dot(index);
    };
    for (std::size_t i = 0; i < n; ++i) {
        const Point &a = hull[i];
        const Point &b = hull[(i + 1) % n];
        const double dx = double(b.x) - a.x;
        const double dy = double(b.y) - a.y;
        const double len = std::sqrt(dx * dx + dy * dy);
        if (len < 1e-12) continue;

        const double ux = dx / len, uy = dy / len; // 沿边方向
        const double vx = -uy, vy = ux; // 法线方向

        const double minU = -support(left, -dx, -dy, i == 0) / len;
        const double maxU = support(right, dx, dy, i == 0) / len;
        const double minV = a.x * vx + a.y * vy;
        const double maxV = support(top, -dy, dx, i == 0) / len;

        const double area = (maxU - minU) * (maxV - minV);
        if (bestArea < 0 || area < bestArea) {
            bestArea = area;
            bestUx = ux;
            bestUy = uy;
            bestMinU = minU;
            bestMaxU = maxU;
            bestMinV = minV;
            bestMaxV = maxV;
        }
    }

    // 中心：u/v 两个方向的区间中点，转回 xy
    const double cu = (bestMinU + bestMaxU) * 0.5;
    const double cv = (bestMinV + bestMaxV) * 0.5;
    const double vx = -bestUy, vy = bestUx;
    out.center = {static_cast<float>(cu * bestUx + cv * vx),
                  static_cast<float>(cu * bestUy + cv * vy)};

    double w = bestMaxU - bestMinU;
    double h = bestMaxV - bestMinV;
    double angle = std::atan2(bestUy, bestUx) * 180.0 / PI;

    // 规范：width 一定是长边，angle 是长边与 x 轴夹角，落在 [0, 180)
    if (h > w) {
        std::swap(w, h);
        angle += 90.0;
    }
    angle = std::fmod(angle, 180.0);
    if (angle < 0) angle += 180.0;

    out.size = {static_cast<float>(w), static_cast<float>(h)};
    out.angle = static_cast<float>(angle);
    return out;
}

} // namespace mycv
