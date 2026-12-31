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

bool evaluateCalibration(const CameraModel &camera, const Views &views, Size imageSize,
                         Size pattern, CalibrationEvaluation &result) {
    validate(camera);
    MYCV_ASSERT(imageSize.width > 0 && imageSize.height > 0);
    MYCV_ASSERT(pattern.width >= 3 && pattern.height >= 3 &&
                pattern.width <= INT32_MAX / 2 / pattern.height);
    if (views.empty()) return false;
    const size_t count = size_t(pattern.width) * pattern.height;
    for (const auto &view : views) {
        MYCV_ASSERT(view.size() == count);
        for (auto p : view)
            MYCV_ASSERT(p.x >= 0 && p.x < imageSize.width && p.y >= 0 && p.y < imageSize.height);
    }

    // 方格边长只影响平移尺度，像素误差可直接用单位网格计算。
    std::vector<Point3f> grid;
    grid.reserve(count);
    for (int y = 0; y < pattern.height; ++y)
        for (int x = 0; x < pattern.width; ++x)
            grid.push_back({float(x), float(y), 0});

    struct Accumulator {
        size_t n = 0;
        double sum = 0, peak = 0;
        void add(double squared) {
            ++n;
            sum += squared;
            peak = std::max(peak, squared);
        }
        ReprojectionStats stats() const { return {n, n ? std::sqrt(sum / n) : 0, std::sqrt(peak)}; }
    };
    Accumulator all, center, edge;
    CalibrationEvaluation report;
    report.perView.reserve(views.size());
    for (const auto &view : views) {
        Vec3d r, t;
        if (!solvePnP(grid, view, camera, r, t)) return false;
        auto predicted = projectPoints(grid, r, t, camera);
        Accumulator frame;
        for (size_t i = 0; i < count; ++i) {
            auto p = view[i];
            double dx = double(predicted[i].x) - p.x, dy = double(predicted[i].y) - p.y;
            double squared = dx * dx + dy * dy;
            bool inside = p.x >= .25 * imageSize.width && p.x < .75 * imageSize.width &&
                          p.y >= .25 * imageSize.height && p.y < .75 * imageSize.height;
            (inside ? center : edge).add(squared);
            frame.add(squared);
            all.add(squared);
        }
        report.perView.push_back(frame.stats());
    }
    report.overall = all.stats();
    report.center = center.stats();
    report.edge = edge.stats();
    result = std::move(report);
    return true;
}
} // namespace mycv
