#include "test_utils.hpp"
#include "../src/calib3d/camera_internal.hpp"
#include <cmath>
#include <mycv/calib3d/bundle.hpp>

using namespace mycv;
static const CameraModel camera{610, 590, 320, 240, -.1, .03, .001, -.002, .004};

static void checkJacobian() {
    calib::Pose pose{rodrigues({.1, -.2, .03}), {-.4, .03, .2}};
    Vec3d point{-.6, .8, 4};
    calib::BundleJacobian j;
    calib::bundleProjection(camera, pose, point, &j);
    for (int col = 0; col < 9; ++col) {
        auto shifted = [&](double h) {
            double step[9]{};
            step[col] = h;
            Vec3d x = point;
            for (int i = 0; i < 3; ++i) x[i] += step[i + 6];
            return calib::bundleProjection(camera, calib::increment(pose, step), x, nullptr);
        };
        double h = 1e-6;
        auto a = shifted(h), b = shifted(-h);
        CHECK(std::abs((a.x - b.x) / (2 * h) - j(0, col)) < 1e-6);
        CHECK(std::abs((a.y - b.y) / (2 * h) - j(1, col)) < 1e-6);
    }
}

static void checkScene(double noise) {
    std::mt19937 rng(312);
    std::uniform_real_distribution<double> sample(-1, 1);
    std::vector<Vec3d> truth, points;
    std::vector<RelativePose> exact, poses;
    std::vector<BundleObservation> obs;
    for (int i = 0; i < 48; ++i) {
        truth.emplace_back(sample(rng), sample(rng), 4 + sample(rng));
        auto p = truth.back();
        for (auto &v : p.val) v += .07 * sample(rng);
        points.push_back(p);
    }
    for (int f = 0; f < 4; ++f) {
        Vec3d r{.01 * f, .04 * f, -.015 * f}, t{-.3 * f, 0, 0};
        exact.push_back({rodrigues(r), t});
        std::vector<Point3f> objects;
        for (auto p : truth) objects.push_back({float(p[0]), float(p[1]), float(p[2])});
        auto pixels = projectPoints(objects, r, t, camera);
        for (int i = 0; i < int(points.size()); ++i) {
            if ((i + f) % 7 == 0) continue;
            auto p = pixels[i];
            p.x += noise * sample(rng);
            p.y += noise * sample(rng);
            obs.push_back({f, i, p});
        }
        if (f) {
            r[1] += .012;
            t[1] += .018;
            if (f == 1) t[0] = -std::sqrt(.09 - t[1] * t[1]);
        }
        poses.push_back({rodrigues(r), t});
    }
    auto errors = [&]() {
        Vec<double, 4> sum;
        for (auto o : obs) {
            auto &p = poses[o.frame];
            auto q = calib::bundleProjection(camera, {p.rotation, p.translation}, points[o.point], nullptr);
            double dx = q.x - o.pixel.x, dy = q.y - o.pixel.y;
            sum[0] += dx * dx + dy * dy;
        }
        for (size_t i = 0; i < poses.size(); ++i) {
            for (int j = 0; j < 9; ++j)
                sum[1] += std::pow(poses[i].rotation[j] - exact[i].rotation[j], 2);
            for (int j = 0; j < 3; ++j)
                sum[3] += std::pow(poses[i].translation[j] - exact[i].translation[j], 2);
        }
        for (size_t i = 0; i < points.size(); ++i)
            for (int j = 0; j < 3; ++j) sum[2] += std::pow(points[i][j] - truth[i][j], 2);
        return Vec<double, 4>{std::sqrt(sum[0] / obs.size()), std::sqrt(sum[1] / poses.size()),
                              std::sqrt(sum[2] / points.size()), std::sqrt(sum[3] / poses.size())};
    };
    auto before = errors();
    CHECK(bundleAdjust(camera, obs, poses, points));
    auto after = errors();
    for (int i : {0, 1, 3}) CHECK(after[i] < before[i]);
    // 噪声下最小化像素残差不保证每次都改善深度，另限制三维 RMS 在场景深度的 3% 内。
    CHECK(after[2] < (noise ? .12 : .0001));
    std::printf("noise=%g RMS px %g -> %g rotation %g -> %g points %g -> %g t %g -> %g\n",
                noise, before[0], after[0], before[1], after[1], before[2], after[2],
                before[3], after[3]);
    CHECK(after[0] < (noise ? .2 : .0001));
    auto t = poses[1].translation;
    CHECK(std::abs(std::hypot(t[0], t[1], t[2]) - .3) < 1e-12);
    for (int j = 0; j < 9; ++j) CHECK(poses[0].rotation[j] == exact[0].rotation[j]);
    for (int j = 0; j < 3; ++j) CHECK(poses[0].translation[j] == 0);
    std::vector<BundleObservation> disconnected;
    for (int i = 0; i < int(points.size()); ++i)
        for (int f = 0; f < 2; ++f) disconnected.push_back({2 * (i % 2) + f, i, {}});
    CHECK(!bundleAdjust(camera, disconnected, poses, points));
    auto duplicate = obs;
    duplicate.push_back(obs.front());
    CHECK(!bundleAdjust(camera, duplicate, poses, points));
    points[0][2] = -10;
    auto saved = poses[1].translation;
    CHECK(!bundleAdjust(camera, obs, poses, points));
    CHECK(points[0][2] == -10 && poses[1].translation[0] == saved[0]);
    poses[1].translation = {};
    CHECK(!bundleAdjust(camera, obs, poses, points));
}

int main() {
    checkJacobian();
    checkScene(0);
    checkScene(.2);
    return testResult("test_bundle");
}
