#include "camera_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/calib3d/epipolar.hpp>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>

namespace mycv {
Matx33d fundamentalFromPose(const CameraModel &first, const CameraModel &second,
                            const Matx33d &rotation, Vec3d translation) {
    calib::validate(first);
    calib::validate(second);
    // F = K2^(-T) [t]× R K1^(-1)，逐列变换 K1 逆矩阵的三个基向量。
    const Vec3d rays[] = {{1 / first.fx, 0, 0},
                          {0, 1 / first.fy, 0},
                          {-first.cx / first.fx, -first.cy / first.fy, 1}};
    Matx33d f;
    for (int i = 0; i < 3; ++i) {
        auto n = calib::cross(translation, calib::rotate(rotation, rays[i]));
        f(0, i) = n[0] / second.fx;
        f(1, i) = n[1] / second.fy;
        f(2, i) = n[2] - second.cx * f(0, i) - second.cy * f(1, i);
        for (int j = 0; j < 3; ++j)
            MYCV_ASSERT(std::isfinite(f(j, i)));
    }
    return f;
}

bool epipolarLine(const Matx33d &f, Point2f point, EpipolarView source, Vec3d &line) {
    MYCV_ASSERT(source == EpipolarView::First || source == EpipolarView::Second);
    Vec3d l;
    for (int i = 0; i < 3; ++i)
        l[i] = source == EpipolarView::First ? f(i, 0) * point.x + f(i, 1) * point.y + f(i, 2)
                                             : f(0, i) * point.x + f(1, i) * point.y + f(2, i);
    double norm = std::hypot(l[0], l[1]);
    if (!(norm > 0) || !std::isfinite(norm) || !std::isfinite(l[2] / norm)) return false;
    line = {l[0] / norm, l[1] / norm, l[2] / norm};
    return true;
}

double pointLineDistance(Point2f point, Vec3d line) {
    double norm = std::hypot(line[0], line[1]);
    MYCV_ASSERT(norm > 0 && std::isfinite(norm) && std::isfinite(line[2]));
    MYCV_ASSERT(std::isfinite(point.x) && std::isfinite(point.y));
    return std::abs(line[0] / norm * point.x + line[1] / norm * point.y + line[2] / norm);
}

namespace {
using Pixels = std::vector<Point2f>;

struct Normalization {
    double x = 0, y = 0, scale = 0;

    bool fit(const Pixels &points) {
        for (auto p : points) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y)) return false;
            x += p.x;
            y += p.y;
        }
        x /= points.size();
        y /= points.size();
        double sum = 0;
        for (auto p : points)
            sum += std::hypot(p.x - x, p.y - y);
        if (sum == 0) return false;
        scale = std::sqrt(2.) * points.size() / sum;
        return true;
    }

    Vec3d apply(Point2f p) const { return {scale * (p.x - x), scale * (p.y - y), 1}; }
};

// 左乘 Tᵀ 或右乘 T，分别还原第二幅和第一幅图的坐标。
void undo(Matx33d &m, const Normalization &a, const Normalization &b) {
    for (int i = 0; i < 3; ++i) {
        m(i, 0) *= a.scale;
        m(i, 1) *= a.scale;
        m(i, 2) -= a.x * m(i, 0) + a.y * m(i, 1);
    }
    for (int i = 0; i < 3; ++i) {
        m(0, i) *= b.scale;
        m(1, i) *= b.scale;
        m(2, i) -= b.x * m(0, i) + b.y * m(1, i);
    }
}

bool eightPoint(const Pixels &first, const Pixels &second, bool essential, Matx33d &out) {
    MYCV_ASSERT(first.size() == second.size() && first.size() <= std::numeric_limits<int>::max());
    if (first.size() < 8) return false;
    Normalization a, b;
    if (!a.fit(first) || !b.fit(second)) return false;
    // 经济型 SVD 对 8×9 矩阵会省略零空间，补零行保持方程不变。
    Mat design = Mat::zeros(std::max(9, int(first.size())), 9, F64C1);
    for (int i = 0; i < int(first.size()); ++i) {
        auto p = a.apply(first[i]), q = b.apply(second[i]);
        auto row = design.ptr<double>(i);
        for (int j = 0; j < 9; ++j)
            row[j] = q[j / 3] * p[j % 3];
    }
    Mat w, u, vt;
    svd(design, w, u, vt);
    // 输入坐标为 float，拒绝只有舍入误差支撑的第八个方向。
    if (w.at<double>(7, 0) <= std::numeric_limits<float>::epsilon() * w.at<double>(0, 0))
        return false;
    Matx33d m;
    std::copy_n(vt.ptr<double>(8), 9, m.val);
    // E 的等奇异值约束只在相机坐标系成立，F 在归一化空间降秩。
    if (essential) undo(m, a, b);
    Mat raw(3, 3, F64C1);
    for (int i = 0; i < 3; ++i)
        std::copy_n(m.val + 3 * i, 3, raw.ptr<double>(i));
    svd(raw, w, u, vt);
    double s = w.at<double>(0, 0), t = w.at<double>(1, 0);
    if (t <= s * std::numeric_limits<double>::epsilon()) return false;
    if (essential) s = t = (s + t) / 2;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            m(i, j) = s * u.at<double>(i, 0) * vt.at<double>(0, j) +
                      t * u.at<double>(i, 1) * vt.at<double>(1, j);
    if (!essential) undo(m, a, b);
    double norm = 0;
    for (double v : m.val)
        norm = std::hypot(norm, v);
    if (!(norm > 0) || !std::isfinite(norm)) return false;
    for (double &v : m.val)
        v /= norm;
    out = m;
    return true;
}
} // namespace

bool estimateFundamental(const Pixels &first, const Pixels &second, Matx33d &f) {
    return eightPoint(first, second, false, f);
}

bool estimateEssential(const Pixels &first, const Pixels &second, Matx33d &e) {
    return eightPoint(first, second, true, e);
}

double sampsonDistance(Point2f first, Point2f second, const Matx33d &m) {
    auto l = calib::rotate(m, {first.x, first.y, 1});
    double x = m(0, 0) * second.x + m(1, 0) * second.y + m(2, 0);
    double y = m(0, 1) * second.x + m(1, 1) * second.y + m(2, 1);
    double norm = std::hypot(std::hypot(x, y), std::hypot(l[0], l[1]));
    if (norm == 0) return std::numeric_limits<double>::infinity();
    double d = (second.x * l[0] + second.y * l[1] + l[2]) / norm;
    return d * d;
}

bool decomposeEssential(const Matx33d &e, std::array<RelativePose, 4> &poses) {
    double scale = 0;
    for (double x : e.val) {
        if (!std::isfinite(x)) return false;
        scale = std::max(scale, std::abs(x));
    }
    if (scale == 0) return false;
    Mat raw(3, 3, F64C1), w, u, vt;
    for (int i = 0; i < 9; ++i)
        raw.at<double>(i / 3, i % 3) = e[i] / scale;
    svd(raw, w, u, vt);
    const double tolerance = 1e-6 * w.at<double>(0, 0);
    if (w.at<double>(0, 0) - w.at<double>(1, 0) > tolerance || w.at<double>(2, 0) > tolerance)
        return false;

    // 用前两列的叉积补齐 U 和 V 的右手基，保证两组旋转的行列式均为 +1。
    Vec3d t = calib::cross({u.at<double>(0, 0), u.at<double>(1, 0), u.at<double>(2, 0)},
                           {u.at<double>(0, 1), u.at<double>(1, 1), u.at<double>(2, 1)});
    Vec3d v = calib::cross({vt.at<double>(0, 0), vt.at<double>(0, 1), vt.at<double>(0, 2)},
                           {vt.at<double>(1, 0), vt.at<double>(1, 1), vt.at<double>(1, 2)});
    // 展开 U W Vᵀ 和 U Wᵀ Vᵀ，W 为绕 z 轴旋转 90°。
    Matx33d a, b;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double d =
                u.at<double>(i, 1) * vt.at<double>(0, j) - u.at<double>(i, 0) * vt.at<double>(1, j);
            a(i, j) = t[i] * v[j] + d;
            b(i, j) = t[i] * v[j] - d;
        }
    Vec3d opposite{-t[0], -t[1], -t[2]};
    poses = {{{a, t}, {a, opposite}, {b, t}, {b, opposite}}};
    return true;
}

bool triangulatePoint(Point2f first, Point2f second, const RelativePose &pose,
                      TriangulatedPoint &point, double minParallax) {
    MYCV_ASSERT(minParallax >= 0 && minParallax < std::acos(0.));
    const auto &r = pose.rotation;
    const auto &t = pose.translation;
    if (t[0] == 0 && t[1] == 0 && t[2] == 0) return false;
    // 在第二相机坐标系中，两条直线分别为 t + s a 和 d b。
    auto a = calib::rotate(r, {first.x, first.y, 1});
    Vec3d b{second.x, second.y, 1};
    auto n = calib::cross(a, b);
    double nn = calib::dot(n, n), ab = calib::dot(a, b);
    double sine = std::sqrt(nn);
    if (!(std::atan2(sine, std::abs(ab)) > minParallax)) return false;
    // 最近点之差平行于 n。用叉积求深度，避免小角度下两个近似相等的数相减。
    double s = calib::dot(calib::cross(b, t), n) / nn;
    double d = calib::dot(calib::cross(a, t), n) / nn;
    Vec3d offset, x;
    for (int i = 0; i < 3; ++i)
        offset[i] = (s * a[i] + d * b[i] - t[i]) * .5;
    for (int i = 0; i < 3; ++i) {
        x[i] = r(0, i) * offset[0] + r(1, i) * offset[1] + r(2, i) * offset[2];
        if (!std::isfinite(x[i])) return false;
    }
    double z = offset[2] + t[2];
    if (!std::isfinite(z)) return false;
    point = {x, z, std::atan2(sine, ab)};
    return true;
}

bool recoverPose(const Matx33d &e, const Pixels &first, const Pixels &second, RelativePose &pose,
                 double minParallax) {
    MYCV_ASSERT(first.size() == second.size());
    MYCV_ASSERT(minParallax >= 0 && minParallax < std::acos(0.));
    std::array<RelativePose, 4> candidates;
    if (first.empty() || !decomposeEssential(e, candidates)) return false;
    const RelativePose *winner = nullptr;
    for (const auto &candidate : candidates) {
        size_t votes = 0;
        for (size_t i = 0; i < first.size(); ++i) {
            TriangulatedPoint p;
            if (triangulatePoint(first[i], second[i], candidate, p, minParallax) &&
                p.position[2] > 0 && p.secondDepth > 0)
                ++votes;
        }
        if (votes <= first.size() / 2) continue;
        if (winner) return false;
        winner = &candidate;
    }
    if (!winner) return false;
    pose = *winner;
    return true;
}
} // namespace mycv
