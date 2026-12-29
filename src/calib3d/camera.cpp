#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/calib3d/camera.hpp>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>
#include <mycv/core/stat.hpp>
#include <mycv/imgproc/draw.hpp>
#include <mycv/imgproc/geom.hpp>
#include <numeric>
#include <random>

namespace mycv {
namespace {
struct XY {
    double x, y;
};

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

struct Symmetric2 {
    double xx, xy, yy;
};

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
} // namespace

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

std::vector<Point2f> undistortPoints(const std::vector<Point2f> &points,
                                     const CameraModel &camera) {
    validate(camera);
    std::vector<Point2f> result;
    result.reserve(points.size());
    for (auto p : points) {
        XY q;
        MYCV_ASSERT(unproject(camera, p, q));
        result.push_back(checked(q));
    }
    return result;
}

void initUndistortMap(const CameraModel &camera, Size size, Mat &mapX, Mat &mapY) {
    validate(camera);
    MYCV_ASSERT(&mapX != &mapY && size.width > 0 && size.height > 0);
    Mat mx(size.height, size.width, F32C1), my(size.height, size.width, F32C1);
    for (int y = 0; y < size.height; ++y) {
        auto u = mx.ptr<float>(y), v = my.ptr<float>(y);
        for (int x = 0; x < size.width; ++x) {
            auto p =
                checked(pixel(camera, (x - camera.cx) / camera.fx, (y - camera.cy) / camera.fy));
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

namespace {
struct Pose {
    Matx33d r;
    Vec3d t;
};

using World = std::vector<Vec3d>;
using Pixels = std::vector<Point2f>;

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
                const Pose &pose, Mat *normal = nullptr, Mat *rhs = nullptr) {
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
        auto [xx, xy, yy] = distortionJacobian(camera, x, y);
        for (int k = 0; k < 2; ++k) {
            double dx = (k ? camera.fy * xy : camera.fx * xx) / z;
            double dy = (k ? camera.fy * yy : camera.fx * xy) / z;
            Vec3d gradient{dx, dy, -x * dx - y * dy};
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
    for (int iter = 0; iter < 40; ++iter) {
        Mat normal = Mat::zeros(6, 6, F64C1), rhs = Mat::zeros(6, 1, F64C1), step;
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
} // namespace

bool solvePnP(const std::vector<Point3f> &objects, const Pixels &pixels, const CameraModel &camera,
              Vec3d &rvec, Vec3d &tvec) {
    validate(camera);
    MYCV_ASSERT(&rvec != &tvec && objects.size() == pixels.size() &&
                objects.size() <= INT32_MAX / 2);
    if (objects.size() < 4) return false;
    Vec3d center;
    World world;
    Pixels normalized;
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

namespace {
struct PoseConsensus {
    Vec3d rotation, translation;
    std::vector<int> indices;
    double cost = 0;
};

// 拟合子集后按所有观测点的像素误差评分。相机后方的点不能成为内点。
bool tryPose(const std::vector<Point3f> &objects, const Pixels &pixels, const CameraModel &camera,
             const std::vector<int> &subset, int minimum, double threshold, PoseConsensus &best) {
    std::vector<Point3f> sample;
    Pixels image;
    for (int i : subset) {
        sample.push_back(objects[i]);
        image.push_back(pixels[i]);
    }
    PoseConsensus trial;
    if (!solvePnP(sample, image, camera, trial.rotation, trial.translation)) return false;
    auto r = rodrigues(trial.rotation);
    for (int i = 0; i < int(objects.size()); ++i) {
        auto p = objects[i];
        auto q = rotate(r, {p.x, p.y, p.z});
        for (int j = 0; j < 3; ++j)
            q[j] += trial.translation[j];
        if (q[2] <= 0) continue;
        auto uv = pixel(camera, q[0] / q[2], q[1] / q[2]);
        double error = std::hypot(uv.x - pixels[i].x, uv.y - pixels[i].y);
        if (error <= threshold) {
            trial.indices.push_back(i);
            trial.cost += error * error;
        }
    }
    if (int(trial.indices.size()) < minimum || trial.indices.size() < best.indices.size())
        return false;
    if (trial.indices.size() == best.indices.size() && trial.cost >= best.cost) return false;
    best = std::move(trial);
    return true;
}
} // namespace

bool solvePnPRansac(const std::vector<Point3f> &objects, const Pixels &pixels,
                    const CameraModel &camera, Vec3d &rvec, Vec3d &tvec, std::vector<int> &inliers,
                    int maxIterations, double threshold, double confidence) {
    validate(camera);
    MYCV_ASSERT(&rvec != &tvec && objects.size() == pixels.size() &&
                objects.size() <= INT32_MAX / 2);
    MYCV_ASSERT(maxIterations > 0 && threshold > 0 && std::isfinite(threshold));
    MYCV_ASSERT(confidence > 0 && confidence < 1);
    const int n = int(objects.size());
    if (n < 4) return false;
    Vec3d center;
    for (int i = 0; i < n; ++i) {
        auto p = objects[i];
        for (float value : {p.x, p.y, p.z, pixels[i].x, pixels[i].y})
            if (!std::isfinite(value)) return false;
        center[0] += p.x;
        center[1] += p.y;
        center[2] += p.z;
    }
    World world;
    for (auto p : objects)
        world.emplace_back(p.x - center[0] / n, p.y - center[1] / n, p.z - center[2] / n);
    Mat axes;
    int minimum;
    try {
        minimum = sampleSize(world, axes);
    } catch (const std::runtime_error &) {
        return false;
    }
    if (!minimum || n < minimum) return false;
    if (n == minimum) maxIterations = 1;
    std::mt19937 random(0x504e50);
    std::vector<int> ids(n), subset(minimum);
    std::iota(ids.begin(), ids.end(), 0);
    PoseConsensus best;
    for (int iteration = 0; iteration < maxIterations; ++iteration) {
        for (int j = 0; j < minimum; ++j) {
            int k = std::uniform_int_distribution<int>(j, n - 1)(random);
            std::swap(ids[j], ids[k]);
            subset[j] = ids[j];
        }
        if (!tryPose(objects, pixels, camera, subset, minimum, threshold, best)) continue;
        // 用当前内点重估，再依据无放回抽样概率更新剩余迭代上限。
        for (int pass = 0; pass < 3 && int(best.indices.size()) > minimum; ++pass) {
            auto previous = best.indices;
            if (!tryPose(objects, pixels, camera, previous, minimum, threshold, best) ||
                previous == best.indices)
                break;
        }
        if (int(best.indices.size()) == n) break;
        double probability = 1;
        for (int j = 0; j < minimum; ++j)
            probability *= (int(best.indices.size()) - j) / double(n - j);
        double count = std::ceil(std::log1p(-confidence) / std::log1p(-probability));
        if (count < maxIterations) maxIterations = int(count);
    }
    if (best.indices.empty()) return false;
    rvec = best.rotation;
    tvec = best.translation;
    inliers = std::move(best.indices);
    return true;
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

namespace {
using Views = std::vector<Pixels>;

// 张正友初始化。先把像素平移到图像中心并按长边缩放，再求 B = K^-T K^-1。
// 零倾斜时 B01=0，未知量为 B00、B11、B02、B12、B22。
bool initialCamera(const Views &views, Size size, const Pixels &plane, CameraModel &camera) {
    double scale = std::max(size.width, size.height);
    double ox = (size.width - 1) * .5, oy = (size.height - 1) * .5;
    Mat constraints(int(views.size()) * 2, 5, F64C1);
    for (int i = 0; i < int(views.size()); ++i) {
        Pixels normalized;
        for (auto p : views[i])
            normalized.push_back({float((p.x - ox) / scale), float((p.y - oy) / scale)});
        Mat h = findHomography(plane, normalized);
        if (h.empty()) return false;
        auto coefficients = [&](int a, int b) {
            auto x = h.ptr<double>(0), y = h.ptr<double>(1), z = h.ptr<double>(2);
            return Vec<double, 5>{x[a] * x[b], y[a] * y[b], x[a] * z[b] + z[a] * x[b],
                                  y[a] * z[b] + z[a] * y[b], z[a] * z[b]};
        };
        auto ab = coefficients(0, 1), aa = coefficients(0, 0), bb = coefficients(1, 1);
        // 旋转矩阵的前两列互相正交且长度相等。
        for (int j = 0; j < 5; ++j) {
            constraints.at<double>(2 * i, j) = ab[j];
            constraints.at<double>(2 * i + 1, j) = aa[j] - bb[j];
        }
    }
    Mat w, u, vt;
    svd(constraints, w, u, vt);
    if (w.at<double>(3, 0) < 1e-5 * w.at<double>(0, 0)) return false;
    auto b = vt.ptr<double>(4);
    if (b[0] * b[1] <= 0) return false;
    double cx = -b[2] / b[0], cy = -b[3] / b[1];
    double d = b[4] + b[2] * cx + b[3] * cy;
    if (d / b[0] <= 0) return false;
    camera = {scale * std::sqrt(d / b[0]), scale * std::sqrt(d / b[1]), ox + scale * cx,
              oy + scale * cy};
    return true;
}

struct ViewStep {
    Mat offset, coupling;
};

// 对每幅图的 6×6 外参块做消元，所有视图只共用一个 9×9 内参方程。
bool calibrationStep(const Views &views, const World &world, const CameraModel &camera,
                     const std::vector<Pose> &poses, double lambda, CameraModel &trial,
                     std::vector<Pose> &next) {
    Mat system = Mat::zeros(9, 9, F64C1), target = Mat::zeros(9, 1, F64C1);
    std::vector<ViewStep> steps;
    for (size_t i = 0; i < views.size(); ++i) {
        Mat h = Mat::zeros(15, 15, F64C1), g = Mat::zeros(15, 1, F64C1);
        if (!std::isfinite(evaluate(world, views[i], camera, poses[i], &h, &g))) return false;
        for (int j = 0; j < 15; ++j)
            h.at<double>(j, j) *= 1 + lambda;
        Mat a = h.roi({0, 0, 6, 6}), b = h.roi({6, 0, 9, 6}), inv;
        if (!invert(a, inv)) return false;
        Mat offset = inv * g.rowRange(0, 6), coupling = inv * b;
        steps.push_back({offset, coupling});
        Mat correction = b.t() * coupling, shift = b.t() * offset;
        for (int j = 0; j < 9; ++j) {
            target.at<double>(j, 0) += g.at<double>(j + 6, 0) - shift.at<double>(j, 0);
            for (int k = 0; k < 9; ++k)
                system.at<double>(j, k) += h.at<double>(j + 6, k + 6) - correction.at<double>(j, k);
        }
    }
    Mat delta;
    if (!solve(system, target, delta)) return false;
    auto d = delta.ptr<double>(0);
    trial = {camera.fx + d[0], camera.fy + d[1], camera.cx + d[2],
             camera.cy + d[3], camera.k1 + d[4], camera.k2 + d[5],
             camera.p1 + d[6], camera.p2 + d[7], camera.k3 + d[8]};
    for (size_t i = 0; i < steps.size(); ++i) {
        Mat correction = steps[i].coupling * delta;
        double step[6];
        for (int j = 0; j < 6; ++j)
            step[j] = steps[i].offset.at<double>(j, 0) - correction.at<double>(j, 0);
        next.push_back(increment(poses[i], step));
    }
    return true;
}
} // namespace

bool calibrateCamera(const Views &views, Size imageSize, Size pattern, double squareSize,
                     CalibrationResult &result) {
    MYCV_ASSERT(imageSize.width > 0 && imageSize.height > 0);
    MYCV_ASSERT(pattern.width >= 3 && pattern.height >= 3 && squareSize > 0 &&
                std::isfinite(squareSize));
    MYCV_ASSERT(views.size() <= INT32_MAX / 2);
    if (views.size() < 3) return false;
    for (const auto &view : views) {
        MYCV_ASSERT(view.size() == size_t(pattern.width) * pattern.height);
        for (auto p : view)
            MYCV_ASSERT(std::isfinite(p.x) && std::isfinite(p.y));
    }
    Pixels plane;
    World world;
    std::vector<Point3f> objects;
    for (int y = 0; y < pattern.height; ++y)
        for (int x = 0; x < pattern.width; ++x) {
            plane.push_back({float(x), float(y)});
            world.emplace_back(x, y, 0);
            objects.push_back({float(x), float(y), 0});
        }
    CalibrationResult fit;
    auto &camera = fit.camera;
    std::vector<Pose> poses;
    try {
        if (!initialCamera(views, imageSize, plane, camera)) return false;
        for (const auto &view : views) {
            Vec3d r, t;
            if (!solvePnP(objects, view, camera, r, t)) return false;
            poses.push_back({rodrigues(r), t});
        }
        auto cost = [&](const CameraModel &c, const std::vector<Pose> &p) {
            double sum = 0;
            for (size_t i = 0; i < views.size(); ++i)
                sum += evaluate(world, views[i], c, p[i]);
            return sum;
        };
        double error = cost(camera, poses), lambda = 1e-3;
        if (!std::isfinite(error)) return false;
        for (int iter = 0; iter < 80; ++iter) {
            CameraModel trial;
            std::vector<Pose> next;
            if (!calibrationStep(views, world, camera, poses, lambda, trial, next)) return false;
            double updated = cost(trial, next);
            if (trial.fx > 0 && trial.fy > 0 && updated < error) {
                double reduction = error - updated;
                camera = trial;
                poses = std::move(next);
                error = updated;
                if (reduction < 1e-12 * (1 + error)) break;
                lambda = std::max(1e-12, lambda * .25);
            } else {
                lambda *= 10;
                if (lambda > 1e10) break;
            }
        }
        validate(camera);
        fit.rms = std::sqrt(error / views.size() / world.size());
        for (auto &pose : poses) {
            fit.rvecs.push_back(rotationVector(pose.r));
            for (double &v : pose.t.val) {
                v *= squareSize;
                if (!std::isfinite(v)) return false;
            }
            fit.tvecs.push_back(pose.t);
        }
    } catch (const std::runtime_error &) {
        return false;
    }
    result = std::move(fit);
    return true;
}
} // namespace mycv
