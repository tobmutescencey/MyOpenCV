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
bool unproject(const CameraModel &c, Point2f p, XY &q);
int sampleSize(const World &world, Mat &vt);
Pose increment(const Pose &p, const double *delta);
Vec3d rotationVector(const Matx33d &r);
double evaluate(const World &world, const Pixels &pixels, const CameraModel &camera,
                const Pose &pose, Mat *normal = nullptr, Mat *rhs = nullptr);
} // namespace mycv::calib
