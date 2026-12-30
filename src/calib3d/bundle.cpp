#include "camera_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/calib3d/bundle.hpp>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>

namespace mycv {
namespace calib {
XY bundleProjection(const CameraModel &camera, const Pose &pose, Vec3d point, BundleJacobian *j) {
    auto p = rotate(pose.r, point);
    double z = p[2] + pose.t[2];
    if (!(z > 0)) return {std::numeric_limits<double>::infinity(), 0};
    double x = (p[0] + pose.t[0]) / z, y = (p[1] + pose.t[1]) / z;
    if (j) {
        auto jac = distortionJacobian(camera, x, y);
        for (int k = 0; k < 2; ++k) {
            auto g = projectionGradient(camera, jac, x, y, z, k);
            auto angle = cross(p, g);
            for (int i = 0; i < 3; ++i) {
                (*j)(k, i) = angle[i];
                (*j)(k, i + 3) = g[i];
                (*j)(k, i + 6) = g[0] * pose.r(0, i) + g[1] * pose.r(1, i) + g[2] * pose.r(2, i);
            }
        }
    }
    return pixel(camera, x, y);
}
} // namespace calib

namespace {
using Poses = std::vector<RelativePose>;
using Observations = std::vector<BundleObservation>;
using calib::World;
struct Edge {
    int offset;
    Matx<double, 6, 3> cross;
};
struct Block {
    Matx33d normal;
    Vec3d rhs;
    std::vector<Edge> edges;
};

double evaluateBundle(const CameraModel &camera, const Observations &obs, const Poses &poses,
                      const World &points, std::vector<Block> *blocks = nullptr,
                      Mat *normal = nullptr, Mat *rhs = nullptr) {
    double cost = 0;
    for (auto &o : obs) {
        auto &p = poses[o.frame];
        calib::BundleJacobian j;
        auto uv = calib::bundleProjection(camera, {p.rotation, p.translation}, points[o.point],
                                          blocks ? &j : nullptr);
        double r[] = {o.pixel.x - uv.x, o.pixel.y - uv.y};
        cost += r[0] * r[0] + r[1] * r[1];
        if (!blocks || !std::isfinite(cost)) continue;
        auto &block = (*blocks)[o.point];
        int offset = 6 * (o.frame - 1);
        if (o.frame) block.edges.push_back({offset, {}});
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < 3; ++i) {
                block.rhs[i] += j(k, i + 6) * r[k];
                for (int l = 0; l < 3; ++l)
                    block.normal(i, l) += j(k, i + 6) * j(k, l + 6);
            }
            if (!o.frame) continue;
            for (int i = 0; i < 6; ++i) {
                rhs->at<double>(offset + i, 0) += j(k, i) * r[k];
                for (int l = 0; l < 6; ++l)
                    normal->at<double>(offset + i, offset + l) += j(k, i) * j(k, l);
                for (int l = 0; l < 3; ++l)
                    block.edges.back().cross(i, l) += j(k, i) * j(k, l + 6);
            }
        }
    }
    return cost;
}

// Schur 补消去各点的 3×3 块 C，只对相机变量构造稠密系统。
bool eliminate(Block &block, Mat &normal, Mat &rhs, double lambda) {
    Mat c(3, 3, F64C1), inverse;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            c.at<double>(i, j) = block.normal(i, j);
        c.at<double>(i, i) += lambda * std::max(1., block.normal(i, i));
    }
    if (!invert(c, inverse)) return false;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            block.normal(i, j) = inverse.at<double>(i, j);
    for (auto &a : block.edges)
        for (int i = 0; i < 6; ++i) {
            Vec3d row;
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    row[j] += a.cross(i, k) * block.normal(k, j);
            rhs.at<double>(a.offset + i, 0) -= calib::dot(row, block.rhs);
            for (auto &b : block.edges)
                for (int j = 0; j < 6; ++j)
                    for (int k = 0; k < 3; ++k)
                        normal.at<double>(a.offset + i, b.offset + j) -= row[k] * b.cross(j, k);
        }
    return true;
}

double baseline(const Poses &poses) {
    auto t = poses[1].translation;
    return std::hypot(t[0], t[1], t[2]);
}

bool update(Poses &poses, World &points, std::vector<Block> &blocks, Mat &normal, Mat &rhs,
            double lambda, double length) {
    for (int i = 0; i < normal.rows; ++i) {
        auto &d = normal.at<double>(i, i);
        d += lambda * std::max(1., d);
    }
    for (auto &block : blocks)
        if (!eliminate(block, normal, rhs, lambda)) return false;
    Mat step;
    if (!solve(normal, rhs, step)) return false;
    for (size_t i = 1; i < poses.size(); ++i) {
        auto &p = poses[i];
        auto next = calib::increment({p.rotation, p.translation}, step.ptr<double>(6 * (i - 1)));
        p = {next.r, next.t};
    }
    // 回代点增量，再统一缩放所有平移和地图点，保持投影及初始基线。
    double scale = length / baseline(poses);
    if (!(scale > 0) || !std::isfinite(scale)) return false;
    for (size_t i = 1; i < poses.size(); ++i)
        for (auto &v : poses[i].translation.val)
            v *= scale;
    for (size_t i = 0; i < points.size(); ++i) {
        auto &b = blocks[i];
        Vec3d v = b.rhs;
        for (auto &edge : b.edges)
            for (int k = 0; k < 6; ++k)
                for (int j = 0; j < 3; ++j)
                    v[j] -= edge.cross(k, j) * step.at<double>(edge.offset + k, 0);
        auto dx = calib::rotate(b.normal, v);
        for (int j = 0; j < 3; ++j)
            points[i][j] = (points[i][j] + dx[j]) * scale;
    }
    return true;
}
} // namespace

bool bundleAdjust(const CameraModel &camera, const Observations &obs, Poses &poses, World &points,
                  int maxIterations) {
    calib::validate(camera);
    MYCV_ASSERT(maxIterations > 0 && poses.size() <= size_t(INT32_MAX / 6));
    if (poses.size() < 2 || points.empty()) return false;
    int n = 6 * (int(poses.size()) - 1);
    if (2 * obs.size() < n + 3 * points.size() - 1) return false;
    for (int i = 0; i < 9; ++i)
        if (poses[0].rotation[i] != double(i % 4 == 0)) return false;
    for (double v : poses[0].translation.val)
        if (v != 0) return false;
    double length = baseline(poses);
    if (!(length > 0) || !std::isfinite(length)) return false;

    std::vector<std::vector<int>> views(points.size());
    std::vector<int> counts(poses.size());
    for (auto &o : obs) {
        MYCV_ASSERT(o.frame >= 0 && size_t(o.frame) < poses.size() && o.point >= 0 &&
                    size_t(o.point) < points.size());
        views[o.point].push_back(o.frame);
        ++counts[o.frame];
    }
    // 不连通的相机组各有独立坐标系，单个首帧和基线无法约束它们。
    std::vector<int> parent(poses.size(), -1);
    auto root = [&](int f) {
        while (parent[f] >= 0)
            f = parent[f];
        return f;
    };
    for (auto &v : views) {
        std::sort(v.begin(), v.end());
        if (v.size() < 2 || std::adjacent_find(v.begin(), v.end()) != v.end()) return false;
        for (int f : v) {
            int a = root(v.front()), b = root(f);
            if (a == b) continue;
            if (parent[a] > parent[b]) std::swap(a, b);
            parent[a] += parent[b];
            parent[b] = a;
        }
    }
    if (parent[root(0)] != -int(poses.size())) return false;
    if (*std::min_element(counts.begin(), counts.end()) < 3) return false;

    double lambda = 1e-3;
    bool accepted = false;
    for (int iter = 0; iter < maxIterations; ++iter) {
        Mat normal = Mat::zeros(n, n, F64C1), rhs = Mat::zeros(n, 1, F64C1);
        std::vector<Block> blocks(points.size());
        double cost = evaluateBundle(camera, obs, poses, points, &blocks, &normal, &rhs);
        if (!std::isfinite(cost)) return accepted;
        if (cost < 1e-16) return true;
        auto trial = poses;
        auto world = points;
        if (!update(trial, world, blocks, normal, rhs, lambda, length)) return accepted;
        double next = evaluateBundle(camera, obs, trial, world);
        if (next < cost) {
            poses.swap(trial);
            points.swap(world);
            accepted = true;
            lambda = std::max(1e-12, lambda * .25);
            if (cost - next < 1e-12 * (1 + cost)) break;
        } else if (std::abs(next - cost) < 1e-14 * (1 + cost) && lambda < 1) {
            return true;
        } else {
            lambda *= 10;
        }
    }
    return accepted;
}
} // namespace mycv
