#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/linalg.hpp>
#include <mycv/calib3d/epipolar.hpp>

using namespace mycv;

static Point2f pinhole(CameraModel k, double x, double y, double z) {
    return {float(k.fx * x / z + k.cx), float(k.fy * y / z + k.cy)};
}

static void checkScene(double baseline, double depthRange) {
    CameraModel a{610, 630, 320, 240}, b{725, 710, 305, 255};
    double c = std::cos(.12), s = std::sin(.12);
    Matx33d r{c, 0, s, 0, 1, 0, -s, 0, c};
    Vec3d t{-baseline, .2 * baseline, .1 * baseline};
    auto f = fundamentalFromPose(a, b, r, t);
    std::mt19937 rng(317);
    std::uniform_real_distribution<double> sample(-1, 1);
    double worst = 0;
    for (int i = 0; i < 128; ++i) {
        double x = sample(rng), y = sample(rng), z = 5 + depthRange * sample(rng);
        auto p = pinhole(a, x, y, z);
        auto q = pinhole(b, c * x + s * z + t[0], y + t[1], -s * x + c * z + t[2]);
        Vec3d l1, l2;
        bool forward = epipolarLine(f, p, EpipolarView::First, l2);
        bool reverse = epipolarLine(f, q, EpipolarView::Second, l1);
        CHECK(forward && reverse);
        if (!forward || !reverse) return;
        for (auto line : {l1, l2}) CHECK(std::abs(std::hypot(line[0], line[1]) - 1) < 1e-12);
        worst = std::max({worst, pointLineDistance(q, l2), pointLineDistance(p, l1)});
        // 沿法向加入亚像素扰动和大幅错配，距离应直接反映偏移量。
        for (double d : {.25, 20.}) {
            Point2f shifted{float(q.x + d * l2[0]), float(q.y + d * l2[1])};
            CHECK(std::abs(pointLineDistance(shifted, l2) - d) < 1e-4);
        }
    }
    std::printf("baseline=%g depthRange=%g max error=%.8g px\n", baseline, depthRange, worst);
    CHECK(worst < 1e-4);
}

static void checkEstimate(const Matx33d &m, Matx33d truth, bool essential, double tolerance) {
    double dot = 0, norm = 0;
    Mat raw(3, 3, F64C1), w, u, vt;
    for (int i = 0; i < 9; ++i) {
        raw.at<double>(i / 3, i % 3) = m[i];
        dot += truth[i] * m[i];
        norm += truth[i] * truth[i];
    }
    double error = 0;
    for (int i = 0; i < 9; ++i)
        error = std::hypot(error, m[i] - std::copysign(1., dot) * truth[i] / std::sqrt(norm));
    CHECK(error < tolerance);
    svd(raw, w, u, vt);
    CHECK(w.at<double>(1, 0) > 1e-10 && w.at<double>(2, 0) < 1e-12);
    if (essential) CHECK(std::abs(w.at<double>(0, 0) - w.at<double>(1, 0)) < 1e-12);
}

// 用已知深度还原的三维点选择候选，不依赖三角测量。
static void checkPoseCandidates(const Matx33d &e, const Matx33d &r, Vec3d t, double tolerance) {
    std::array<RelativePose, 4> poses;
    if (!decomposeEssential(e, poses)) {
        CHECK(false);
        return;
    }
    double baseline = std::hypot(t[0], t[1], t[2]);
    int matches = 0;
    for (auto &pose : poses) {
        auto &a = pose.rotation;
        auto &b = pose.translation;
        CameraModel unit{1, 1, 0, 0};
        auto rebuilt = fundamentalFromPose(unit, unit, a, b);
        for (double &v : rebuilt.val) v /= std::sqrt(2.);
        checkEstimate(rebuilt, e, true, 1e-10);
        CHECK(std::abs(std::hypot(b[0], b[1], b[2]) - 1) < 1e-12);
        double det = 0, trace = 0, dot = 0;
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3, k = (i + 2) % 3;
            det += a(0, i) * (a(1, j) * a(2, k) - a(1, k) * a(2, j));
            dot += b[i] * t[i] / baseline;
            for (int col = 0; col < 3; ++col) {
                trace += a(i, col) * r(i, col);
                double inner = 0;
                for (int row = 0; row < 3; ++row) inner += a(row, i) * a(row, col);
                CHECK(std::abs(inner - (i == col)) < 1e-12);
            }
        }
        CHECK(std::abs(det - 1) < 1e-12);
        double error = 0;
        for (Vec3d x : {Vec3d{.5, .2, 3}, Vec3d{-.4, .6, 5}, Vec3d{.1, -.7, 6}})
            for (int i = 0; i < 3; ++i) {
                double residual = baseline * b[i] - t[i];
                for (int j = 0; j < 3; ++j) residual += (a(i, j) - r(i, j)) * x[j];
                error = std::max(error, std::abs(residual));
            }
        if (error < 7 * tolerance) {
            ++matches;
            CHECK(std::acos(std::clamp((trace - 1) / 2, -1., 1.)) < tolerance);
            CHECK(std::acos(std::clamp(dot, -1., 1.)) < tolerance);
        }
    }
    CHECK(matches == 1);
    for (int i : {0, 2}) {
        for (int j = 0; j < 9; ++j)
            CHECK(poses[i].rotation[j] == poses[i + 1].rotation[j]);
        for (int j = 0; j < 3; ++j)
            CHECK(poses[i].translation[j] == -poses[i + 1].translation[j]);
    }
}

static void checkDecomposition() {
    CameraModel k{1, 1, 0, 0};
    auto r = rodrigues({.3, -.1, .2});
    Vec3d t{.1, -.5, .2};
    auto e = fundamentalFromPose(k, k, r, t);
    for (double scale : {1., -1e-100, 1e100}) {
        auto scaled = e;
        for (double &v : scaled.val) v *= scale;
        checkPoseCandidates(scaled, r, t, 1e-6);
    }
    std::array<RelativePose, 4> poses{};
    poses[0].translation[0] = 17;
    CHECK(!decomposeEssential(fundamentalFromPose(k, k, r, {}), poses));
    CHECK(!decomposeEssential(r, poses));
    e[0] = std::numeric_limits<double>::infinity();
    CHECK(!decomposeEssential(e, poses));
    CHECK(poses[0].translation[0] == 17);
}

static void checkTriangulation() {
    RelativePose pose{rodrigues({}), {-1, 0, 0}};
    TriangulatedPoint p{};
    CHECK(triangulatePoint({0, 0}, {-.25f, 0}, pose, p));
    CHECK(std::abs(p.position[2] - 4) < 1e-12 && std::abs(p.secondDepth - 4) < 1e-12);
    CHECK(std::abs(p.parallax - std::atan(.25)) < 1e-12);
    CHECK(!triangulatePoint({}, {}, pose, p));
    CHECK(!triangulatePoint({}, {-1e-6f, 0}, pose, p));
    CHECK(!triangulatePoint({}, {-.25f, 0}, {pose.rotation, {}}, p));
    CHECK(p.position[2] == 4);
    CHECK(triangulatePoint({}, {.25f, 0}, pose, p));
    CHECK(p.position[2] < 0 && p.secondDepth < 0);
    CameraModel unit{1, 1, 0, 0};
    auto e = fundamentalFromPose(unit, unit, pose.rotation, pose.translation);
    RelativePose result{};
    result.translation[0] = 17;
    CHECK(!recoverPose(e, {}, {}, result));
    CHECK(!recoverPose(e, {{}, {}}, {{-.25f, 0}, {.25f, 0}}, result));
    CHECK(!recoverPose(e, {{}}, {{-1e-6f, 0}}, result));
    CHECK(result.translation[0] == 17);
    CHECK(recoverPose(e, {{}, {}, {}}, {{-.25f, 0}, {-.125f, 0}, {.25f, 0}}, result));
    CHECK(result.translation[0] < -.999);
    CHECK_THROWS(recoverPose(e, {{}}, {}, result));
}

static void checkEightPoint(int count, double noise) {
    CameraModel a{610, 630, 320, 240}, b{725, 710, 305, 255};
    double c = std::cos(.12), s = std::sin(.12);
    Matx33d r{c, 0, s, 0, 1, 0, -s, 0, c};
    Vec3d t{-.35, .07, .035};
    std::mt19937 rng(731);
    std::uniform_real_distribution<double> sample(-1, 1);
    std::vector<Point2f> p, q;
    std::vector<double> depths;
    for (int i = 0; i < count; ++i) {
        double x = sample(rng), y = sample(rng), z = 5 + 2 * sample(rng);
        depths.push_back(z);
        p.push_back(pinhole(a, x, y, z));
        auto v = pinhole(b, c * x + s * z + t[0], y + t[1], -s * x + c * z + t[2]);
        v.x += noise * sample(rng);
        v.y += noise * sample(rng);
        q.push_back(v);
    }
    auto u = undistortPoints(p, a), v = undistortPoints(q, b);
    Matx33d f, e;
    bool ok = estimateFundamental(p, q, f) && estimateEssential(u, v, e);
    CHECK(ok);
    if (!ok) return;
    CameraModel unit{1, 1, 0, 0};
    RelativePose pose;
    if (!recoverPose(e, u, v, pose)) {
        CHECK(false);
        return;
    }
    double baseline = std::hypot(t[0], t[1], t[2]);
    double depthError = 0, pixelError = 0;
    for (int i = 0; i < count; ++i) {
        TriangulatedPoint point;
        if (!triangulatePoint(u[i], v[i], pose, point)) {
            CHECK(false);
            return;
        }
        Vec3d x = point.position, y = pose.translation;
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col) y[row] += pose.rotation(row, col) * x[col];
        CHECK(x[2] > 0 && y[2] > 0 && std::abs(y[2] - point.secondDepth) < 1e-10);
        depthError = std::max(depthError, std::abs(x[2] * baseline / depths[i] - 1));
        auto left = pinhole(a, x[0], x[1], x[2]), right = pinhole(b, y[0], y[1], y[2]);
        pixelError = std::max({pixelError, double(std::hypot(left.x - p[i].x, left.y - p[i].y)),
                               double(std::hypot(right.x - q[i].x, right.y - q[i].y))});
    }
    std::printf("max relative depth error=%.8g max reprojection=%.8g px\n", depthError, pixelError);
    CHECK(depthError < (noise ? .1 : .001));
    CHECK(pixelError < (noise ? 2. : .01));
    checkPoseCandidates(e, r, t, noise ? .04 : .001);
    checkEstimate(f, fundamentalFromPose(a, b, r, t), false, noise ? .03 : .001);
    checkEstimate(e, fundamentalFromPose(unit, unit, r, t), true, noise ? .03 : .001);
    double sum = 0;
    for (int i = 0; i < count; ++i) {
        sum += sampsonDistance(p[i], q[i], f);
        CHECK(sampsonDistance(u[i], v[i], e) < (noise ? 1e-5 : 1e-9));
    }
    std::printf("pairs=%d noise=%g F RMS=%.8g px\n", count, noise, std::sqrt(sum / count));
    CHECK(sum / count < (noise ? .04 : 1e-7));
}

static void checkDegenerate() {
    std::vector<Point2f> p, q;
    Matx33d m{1, 2, 3, 4, 5, 6, 7, 8, 9};
    CHECK(!estimateFundamental(p, q, m));
    for (int i = 0; i < 20; ++i) {
        p.push_back({float(i % 5), float(i / 5)});
        q.push_back({p.back().x + 2, p.back().y});
    }
    CHECK(!estimateFundamental(p, q, m));
    CHECK(!estimateEssential(p, p, m));
    for (auto &point : p) point.y = 2 * point.x;
    CHECK(!estimateFundamental(p, q, m));
    CHECK(!estimateEssential(p, std::vector<Point2f>(p.size()), m));
    CHECK(m[0] == 1 && m[8] == 9);
    CHECK(std::isinf(sampsonDistance({}, {}, {})));
    Matx33d horizontal{0, 0, 0, 0, 0, -3, 0, 3, 0};
    CHECK(std::abs(sampsonDistance({1, 2}, {3, 4}, horizontal) - 2) < 1e-12);
}

int main() {
    checkTriangulation();
    checkDecomposition();
    checkEightPoint(8, 0);
    checkEightPoint(128, 0);
    checkEightPoint(128, .25);
    checkDegenerate();
    checkScene(.35, 2);
    checkScene(.35, 1e-5);
    checkScene(1e-8, 2);
    CameraModel k{500, 500, 320, 240};
    auto r = rodrigues({0, .2, 0});
    Vec3d line{1, 2, 3};
    CHECK(!epipolarLine(fundamentalFromPose(k, k, r, {}), {10, 20}, EpipolarView::First, line));
    CHECK(line[0] == 1 && line[1] == 2 && line[2] == 3);
    auto f = fundamentalFromPose(k, k, rodrigues({}), {-1, 0, 0});
    CHECK(epipolarLine(f, {44, 80}, EpipolarView::First, line));
    CHECK(pointLineDistance({300, 80}, line) < 1e-12);
    CHECK(pointLineDistance({2, 4}, {0, -3, 6}) == 2);
    CHECK_THROWS(pointLineDistance({}, {0, 0, 1}));
    CHECK_THROWS(fundamentalFromPose({}, k, r, {}));
    return testResult("test_epipolar");
}
