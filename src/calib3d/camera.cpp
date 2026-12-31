#include "camera_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/draw.hpp>
#include <mycv/imgproc/geom.hpp>

namespace mycv {
using namespace calib;
namespace calib {
void validate(const CameraModel &c) {
    MYCV_ASSERT(c.fx > 0 && c.fy > 0);
    for (double d : {c.fx, c.fy, c.cx, c.cy, c.k1, c.k2, c.p1, c.p2, c.k3})
        MYCV_ASSERT(std::isfinite(d));
}

double dot(Vec3d a, Vec3d b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Vec3d cross(Vec3d a, Vec3d b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec3d rotate(const Matx33d &r, Vec3d p) {
    Vec3d q;
    for (int i = 0; i < 3; ++i)
        q[i] = r(i, 0) * p[0] + r(i, 1) * p[1] + r(i, 2) * p[2];
    return q;
}

XY pixel(const CameraModel &c, double x, double y) {
    double r2 = x * x + y * y;
    double radial = 1 + r2 * (c.k1 + r2 * (c.k2 + r2 * c.k3));
    double u = x * radial + 2 * c.p1 * x * y + c.p2 * (r2 + 2 * x * x);
    double v = y * radial + c.p1 * (r2 + 2 * y * y) + 2 * c.p2 * x * y;
    return {c.fx * u + c.cx, c.fy * v + c.cy};
}

// 畸变对归一化坐标的导数，同时用于逆畸变和位姿优化。
Symmetric2 distortionJacobian(const CameraModel &c, double x, double y) {
    double r2 = x * x + y * y;
    double f = 1 + r2 * (c.k1 + r2 * (c.k2 + r2 * c.k3));
    double g = 2 * (c.k1 + r2 * (2 * c.k2 + 3 * r2 * c.k3));
    double a = f + g * x * x + 2 * c.p1 * y + 6 * c.p2 * x;
    double b = g * x * y + 2 * c.p1 * x + 2 * c.p2 * y;
    double d = f + g * y * y + 6 * c.p1 * y + 2 * c.p2 * x;
    return {a, b, d};
}

// 在归一化平面用牛顿法反解径向和切向畸变。
bool unproject(const CameraModel &c, Point2f p, XY &q) {
    q = {(p.x - c.cx) / c.fx, (p.y - c.cy) / c.fy};
    for (int i = 0; i < 20; ++i) {
        double x = q.x, y = q.y;
        auto uv = pixel(c, x, y);
        double dx = (uv.x - p.x) / c.fx, dy = (uv.y - p.y) / c.fy;
        if (std::hypot(dx, dy) < 1e-12) return true;
        auto [a, b, d] = distortionJacobian(c, x, y);
        double det = a * d - b * b;
        if (!std::isfinite(det) || std::abs(det) < 1e-14) return false;
        q.x -= (d * dx - b * dy) / det;
        q.y -= (a * dy - b * dx) / det;
    }
    return false;
}

Point2f checked(XY p) {
    constexpr double limit = std::numeric_limits<float>::max();
    MYCV_ASSERT(std::abs(p.x) <= limit && std::abs(p.y) <= limit);
    return {float(p.x), float(p.y)};
}
} // namespace calib

Matx33d rodrigues(Vec3d r) {
    double theta = std::hypot(r[0], r[1], r[2]);
    MYCV_ASSERT(std::isfinite(theta));
    if (theta == 0) return {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (double &v : r.val)
        v /= theta;
    double c = std::cos(theta), s = std::sin(theta);
    Matx33d result;
    for (int i = 0; i < 3; ++i) {
        Vec3d axis;
        axis[i] = 1;
        auto skew = cross(r, axis);
        for (int j = 0; j < 3; ++j)
            result(j, i) = c * axis[j] + (1 - c) * r[j] * r[i] + s * skew[j];
    }
    return result;
}

std::vector<Point2f> projectPoints(const std::vector<Point3f> &points, Vec3d rvec, Vec3d tvec,
                                   const CameraModel &camera) {
    validate(camera);
    auto r = rodrigues(rvec);
    std::vector<Point2f> result;
    result.reserve(points.size());
    for (auto p : points) {
        auto q = rotate(r, {p.x, p.y, p.z});
        for (int i = 0; i < 3; ++i)
            q[i] += tvec[i];
        MYCV_ASSERT(std::isfinite(q[2]) && q[2] != 0);
        result.push_back(checked(pixel(camera, q[0] / q[2], q[1] / q[2])));
    }
    return result;
}

static void validateOutputCamera(const CameraModel &output) {
    validate(output);
    MYCV_ASSERT(output.k1 == 0 && output.k2 == 0 && output.k3 == 0 && output.p1 == 0 &&
                output.p2 == 0);
}

std::vector<Point2f> undistortPoints(const std::vector<Point2f> &points,
                                     const CameraModel &camera) {
    return undistortPoints(points, camera, {1, 1, 0, 0});
}

std::vector<Point2f> undistortPoints(const std::vector<Point2f> &points, const CameraModel &camera,
                                     const CameraModel &output) {
    validate(camera);
    validateOutputCamera(output);
    std::vector<Point2f> result;
    result.reserve(points.size());
    for (auto p : points) {
        XY q;
        MYCV_ASSERT(unproject(camera, p, q));
        result.push_back(checked({output.fx * q.x + output.cx, output.fy * q.y + output.cy}));
    }
    return result;
}

void initUndistortMap(const CameraModel &camera, Size size, Mat &mapX, Mat &mapY) {
    initUndistortMap(camera, {camera.fx, camera.fy, camera.cx, camera.cy}, size, mapX, mapY);
}

void initUndistortMap(const CameraModel &camera, const CameraModel &output, Size size, Mat &mapX,
                      Mat &mapY) {
    validate(camera);
    validateOutputCamera(output);
    MYCV_ASSERT(&mapX != &mapY && size.width > 0 && size.height > 0);
    Mat mx(size.height, size.width, F32C1), my(size.height, size.width, F32C1);
    for (int y = 0; y < size.height; ++y) {
        auto u = mx.ptr<float>(y), v = my.ptr<float>(y);
        for (int x = 0; x < size.width; ++x) {
            auto p =
                checked(pixel(camera, (x - output.cx) / output.fx, (y - output.cy) / output.fy));
            u[x] = p.x;
            v[x] = p.y;
        }
    }
    mapX = mx;
    mapY = my;
}

void undistort(const Mat &src, Mat &dst, const CameraModel &camera) {
    Mat x, y;
    initUndistortMap(camera, {src.cols, src.rows}, x, y);
    remap(src, dst, x, y);
}

Mat undistort(const Mat &src, const CameraModel &camera) {
    Mat dst;
    undistort(src, dst, camera);
    return dst;
}

void drawFrameAxes(Mat &image, const CameraModel &camera, Vec3d rvec, Vec3d tvec, double length,
                   int thickness) {
    validate(camera);
    MYCV_ASSERT(!image.empty() && image.type == U8C3 && thickness > 0);
    MYCV_ASSERT(length > 0 && std::isfinite(length));
    for (double component : tvec.val)
        MYCV_ASSERT(std::isfinite(component));
    auto r = rodrigues(rvec);
    if (tvec[2] <= 0) return;
    auto point = [&](Vec3d p) {
        auto uv = pixel(camera, p[0] / p[2], p[1] / p[2]);
        MYCV_ASSERT(std::isfinite(uv.x) && std::isfinite(uv.y));
        return Point{saturate_cast<int>(uv.x), saturate_cast<int>(uv.y)};
    };
    auto origin = point(tvec);
    const Scalar colors[] = {{0, 0, 255}, {0, 255, 0}, {255, 0, 0}};
    for (int i = 0; i < 3; ++i) {
        auto end = tvec;
        for (int j = 0; j < 3; ++j)
            end[j] += length * r(j, i);
        if (end[2] > 0) line(image, origin, point(end), colors[i], thickness);
    }
}

} // namespace mycv
