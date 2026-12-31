#include "camera_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>
#include <mycv/core/stat.hpp>
#include <mycv/imgproc/geom.hpp>

namespace mycv {
using namespace calib;
namespace calib {
bool unit(Vec3d &a) {
    double length = std::sqrt(dot(a, a));
    if (!(length > 1e-12) || !std::isfinite(length)) return false;
    for (double &v : a.val)
        v /= length;
    return true;
}

// 用点云主轴判定共面性。中心化后所有尺度都以点云均方根半径为单位。
int sampleSize(const World &world, Mat &vt) {
    int n = int(world.size());
    Mat xyz(n, 3, F64C1);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k)
            xyz.at<double>(i, k) = world[i][k];
    Mat w, u;
    svd(xyz, w, u, vt);
    double largest = w.at<double>(0, 0);
    if (!largest || w.at<double>(1, 0) < 1e-7 * largest) return 0;
    return w.at<double>(2, 0) < 1e-6 * largest ? 4 : 6;
}

bool initialPose(const World &world, const Pixels &points, Pose &pose) {
    int n = int(world.size());
    Mat w, u, vt;
    int minimum = sampleSize(world, vt);
    if (!minimum || n < minimum) return false;
    bool planar = minimum == 4;
    Vec3d a, b, t;
    Vec3d e1{1, 0, 0}, e2{0, 1, 0};
    if (planar) {
        for (int k = 0; k < 3; ++k) {
            e1[k] = vt.at<double>(0, k);
            e2[k] = vt.at<double>(1, k);
        }
        Pixels plane;
        for (auto p : world)
            plane.push_back({float(dot(p, e1)), float(dot(p, e2))});
        Mat h = findHomography(plane, points);
        if (h.empty()) return false;
        for (int k = 0; k < 3; ++k) {
            a[k] = h.at<double>(k, 0);
            b[k] = h.at<double>(k, 1);
            t[k] = h.at<double>(k, 2);
        }
    } else {
        // 非共面时解 3×4 投影矩阵 P，约束为 (P0 - x P2) X = (P1 - y P2) X = 0。
        Mat design = Mat::zeros(2 * n, 12, F64C1);
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < 2; ++k) {
                auto row = design.ptr<double>(2 * i + k);
                double z = k ? points[i].y : points[i].x;
                for (int j = 0; j < 4; ++j) {
                    double v = j < 3 ? world[i][j] : 1;
                    row[4 * k + j] = v;
                    row[8 + j] = -z * v;
                }
            }
        }
        svd(design, w, u, vt);
        if (w.at<double>(10, 0) <= 1e-9 * w.at<double>(0, 0)) return false;
        auto p = vt.ptr<double>(11);
        for (int k = 0; k < 3; ++k) {
            a[k] = p[4 * k];
            b[k] = p[4 * k + 1];
            t[k] = p[4 * k + 3];
        }
    }
    // 选择质心深度为正的解，正交化前两列，叉乘保证右手系。
    double scale = 2 / (std::sqrt(dot(a, a)) + std::sqrt(dot(b, b)));
    if (t[2] < 0) scale = -scale;
    for (int k = 0; k < 3; ++k) {
        a[k] *= scale;
        b[k] *= scale;
        pose.t[k] = t[k] * scale;
    }
    if (!unit(a)) return false;
    Vec3d c = cross(a, b), e3 = cross(e1, e2);
    if (!unit(c)) return false;
    b = cross(c, a);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            pose.r(i, j) = a[i] * e1[j] + b[i] * e2[j] + c[i] * e3[j];
    return true;
}

Pose increment(const Pose &p, const double *delta) {
    auto dr = rodrigues({delta[0], delta[1], delta[2]});
    Pose next{};
    for (int i = 0; i < 3; ++i) {
        next.t[i] = p.t[i] + delta[i + 3];
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                next.r(i, j) += dr(i, k) * p.r(k, j);
    }
    return next;
}

// 在 SO(3) 上左乘小旋转。投影对相机坐标的导数与旋转、平移的导数组合成 2×6 雅可比。
double evaluate(const World &world, const Pixels &pixels, const CameraModel &camera,
                const Pose &pose, Mat *normal, Mat *rhs) {
    double error = 0;
    for (size_t i = 0; i < world.size(); ++i) {
        auto p = rotate(pose.r, world[i]);
        double z = p[2] + pose.t[2];
        if (!(z > 0)) return std::numeric_limits<double>::infinity();
        double x = (p[0] + pose.t[0]) / z, y = (p[1] + pose.t[1]) / z;
        auto uv = pixel(camera, x, y);
        double residual[] = {pixels[i].x - uv.x, pixels[i].y - uv.y};
        error += residual[0] * residual[0] + residual[1] * residual[1];
        if (!normal) continue;
        auto jac = distortionJacobian(camera, x, y);
        for (int k = 0; k < 2; ++k) {
            auto gradient = projectionGradient(camera, jac, x, y, z, k);
            auto angle = cross(p, gradient);
            double j[15] = {angle[0], angle[1], angle[2], gradient[0], gradient[1], gradient[2]};
            // 标定时在六个外参后追加 fx, fy, cx, cy, k1, k2, p1, p2, k3。
            if (normal->rows == 15) {
                double f = k ? camera.fy : camera.fx;
                double r2 = x * x + y * y;
                j[6 + k] = (k ? uv.y - camera.cy : uv.x - camera.cx) / f;
                j[8 + k] = 1;
                j[10] = f * (k ? y : x) * r2;
                j[11] = j[10] * r2;
                j[12] = f * (k ? r2 + 2 * y * y : 2 * x * y);
                j[13] = f * (k ? 2 * x * y : r2 + 2 * x * x);
                j[14] = j[11] * r2;
            }
            for (int a = 0; a < normal->rows; ++a) {
                rhs->at<double>(a, 0) += j[a] * residual[k];
                for (int b = 0; b < normal->cols; ++b)
                    normal->at<double>(a, b) += j[a] * j[b];
            }
        }
    }
    return error;
}

bool refine(const World &world, const Pixels &pixels, const CameraModel &camera, Pose &pose) {
    double lambda = 1e-3;
    // 每轮累加前清零，复用固定大小的法方程缓冲。
    double coefficients[36], residuals[6];
    auto normal = Mat::wrap(6, 6, F64C1, coefficients, sizeof(coefficients));
    auto rhs = Mat::wrap(6, 1, F64C1, residuals, sizeof(residuals));
    Mat step;
    for (int iter = 0; iter < 40; ++iter) {
        normal.setTo(0);
        rhs.setTo(0);
        double cost = evaluate(world, pixels, camera, pose, &normal, &rhs);
        if (!std::isfinite(cost)) return false;
        if (cost < 1e-16) return true;
        for (int j = 0; j < 6; ++j)
            normal.at<double>(j, j) *= 1 + lambda;
        if (!solve(normal, rhs, step)) return false;
        if (norm(step, NORM_INF) < 1e-11 && lambda < 1) return true;
        auto trial = increment(pose, step.ptr<double>(0));
        double next = evaluate(world, pixels, camera, trial);
        if (std::abs(next - cost) <= 1e-14 * (1 + cost) && lambda < 1) return true;
        if (next < cost) {
            pose = trial;
            if (cost - next <= 1e-12 * (1 + cost)) return true;
            lambda = std::max(1e-12, lambda * .25);
        } else {
            lambda *= 10;
            if (lambda > 1e12) break;
        }
    }
    return false;
}

Vec3d rotationVector(const Matx33d &r) {
    Vec3d axis{r(2, 1) - r(1, 2), r(0, 2) - r(2, 0), r(1, 0) - r(0, 1)};
    double angle = std::atan2(std::sqrt(dot(axis, axis)), r(0, 0) + r(1, 1) + r(2, 2) - 1);
    if (angle < 1e-12) return {};
    if (angle > std::acos(-1.0) - 1e-6) {
        // 接近 π 时反对称部分趋于零，改用 R + I 的最长列恢复轴向。
        int k = 0;
        for (int i = 1; i < 3; ++i)
            if (r(i, i) > r(k, k)) k = i;
        Vec3d direction;
        for (int i = 0; i < 3; ++i)
            direction[i] = (r(i, k) + r(k, i)) / 2 + (i == k);
        if (dot(axis, direction) < 0) angle = -angle;
        axis = direction;
    }
    unit(axis);
    for (double &v : axis.val)
        v *= angle;
    return axis;
}
} // namespace calib

bool solvePnP(const std::vector<Point3f> &objects, const Pixels &pixels, const CameraModel &camera,
              Vec3d &rvec, Vec3d &tvec) {
    validate(camera);
    MYCV_ASSERT(&rvec != &tvec && objects.size() == pixels.size() &&
                objects.size() <= INT32_MAX / 2);
    if (objects.size() < 4) return false;
    Vec3d center;
    World world;
    Pixels normalized;
    world.reserve(objects.size());
    normalized.reserve(objects.size());
    for (size_t i = 0; i < objects.size(); ++i) {
        auto p = objects[i];
        XY q;
        if (!unproject(camera, pixels[i], q)) return false;
        if (std::max(std::abs(q.x), std::abs(q.y)) > std::numeric_limits<float>::max())
            return false;
        normalized.push_back(checked(q));
        world.emplace_back(p.x, p.y, p.z);
        for (int j = 0; j < 3; ++j) {
            if (!std::isfinite(world.back()[j])) return false;
            center[j] += world.back()[j];
        }
    }
    for (double &v : center.val)
        v /= world.size();
    double variance = 0;
    for (auto &p : world) {
        for (int j = 0; j < 3; ++j)
            p[j] -= center[j];
        variance += dot(p, p);
    }
    double scale = std::sqrt(variance / world.size());
    if (!(scale > 0)) return false;
    for (auto &p : world)
        for (double &v : p.val)
            v /= scale;
    Pose pose;
    try {
        if (!initialPose(world, normalized, pose) || !refine(world, pixels, camera, pose))
            return false;
    } catch (const std::runtime_error &) {
        return false;
    }
    auto offset = rotate(pose.r, center);
    rvec = rotationVector(pose.r);
    for (int j = 0; j < 3; ++j)
        tvec[j] = scale * pose.t[j] - offset[j];
    return true;
}

} // namespace mycv
