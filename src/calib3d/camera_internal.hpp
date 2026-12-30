#pragma once
#include <mycv/calib3d/camera.hpp>

namespace mycv::calib {
struct XY {
    double x, y;
};

struct Symmetric2 {
    double xx, xy, yy;
};

struct Pose {
    Matx33d r;
    Vec3d t;
};

using World = std::vector<Vec3d>;
using Pixels = std::vector<Point2f>;

Point2f checked(XY p);
void validate(const CameraModel &c);
double dot(Vec3d a, Vec3d b);
Vec3d cross(Vec3d a, Vec3d b);
Vec3d rotate(const Matx33d &r, Vec3d p);
XY pixel(const CameraModel &c, double x, double y);
Symmetric2 distortionJacobian(const CameraModel &c, double x, double y);
inline Vec3d projectionGradient(const CameraModel &camera, Symmetric2 jac, double x, double y,
                                double z, int k) {
    double dx = (k ? camera.fy * jac.xy : camera.fx * jac.xx) / z;
    double dy = (k ? camera.fy * jac.yy : camera.fx * jac.xy) / z;
    return {dx, dy, -x * dx - y * dy};
}

using BundleJacobian = Matx<double, 2, 9>;
XY bundleProjection(const CameraModel &camera, const Pose &pose, Vec3d point, BundleJacobian *j);
bool unproject(const CameraModel &c, Point2f p, XY &q);
int sampleSize(const World &world, Mat &vt);
Pose increment(const Pose &p, const double *delta);
Vec3d rotationVector(const Matx33d &r);
double evaluate(const World &world, const Pixels &pixels, const CameraModel &camera,
                const Pose &pose, Mat *normal = nullptr, Mat *rhs = nullptr);
} // namespace mycv::calib
