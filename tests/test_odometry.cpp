#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/video/odometry.hpp>

using namespace mycv;

struct Frame {
    Vec3d center;
    Matx33d rotation;
};

// 相邻帧的相机位移，用前一帧坐标系表达。
static Vec3d step(const Frame &a, const Frame &b, double scale) {
    Vec3d v;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            v[i] += a.rotation(i, j) * (b.center[j] - a.center[j]) * scale;
    return v;
}

static Matx33d turn(const Frame &a, const Frame &b) {
    Matx33d r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                r(i, j) += b.rotation(i, k) * a.rotation(j, k);
    return r;
}

static void evaluate(const std::vector<Frame> &truth, const std::vector<Frame> &estimated,
                     bool loop, double noise) {
    // 两条轨迹的首帧原点与轴向已重合，相似变换只剩全局尺度。
    double xy = 0, xx = 0;
    for (size_t i = 0; i < truth.size(); ++i)
        for (int j = 0; j < 3; ++j) {
            xy += estimated[i].center[j] * truth[i].center[j];
            xx += estimated[i].center[j] * estimated[i].center[j];
        }
    double scale = xy / xx;
    CHECK(scale > 0);
    double ate = 0, rpe = 0, angles = 0;
    for (size_t i = 1; i < truth.size(); ++i) {
        auto a = step(truth[i - 1], truth[i], 1);
        auto b = step(estimated[i - 1], estimated[i], scale);
        for (int j = 0; j < 3; ++j) {
            double d = estimated[i].center[j] * scale - truth[i].center[j];
            ate += d * d;
            rpe += (a[j] - b[j]) * (a[j] - b[j]);
        }
        auto r = turn(truth[i - 1], truth[i]);
        auto s = turn(estimated[i - 1], estimated[i]);
        double trace = 0;
        for (int j = 0; j < 9; ++j) trace += r[j] * s[j];
        double angle = std::acos(std::clamp((trace - 1) / 2, -1., 1.));
        angles += angle * angle;
    }
    ate = std::sqrt(ate / truth.size());
    rpe = std::sqrt(rpe / (truth.size() - 1));
    angles = std::sqrt(angles / (truth.size() - 1));
    std::printf("loop=%d noise=%g scale=%g ATE=%g m RPE=%g m rotation=%g rad\n",
                int(loop), noise, scale, ate, rpe, angles);
    CHECK(ate < (noise ? .03 : .0001));
    CHECK(rpe < (noise ? .03 : .0001));
    CHECK(angles < (noise ? .01 : .0001));
}

static void trajectory(bool loop, double noise) {
    CameraModel k{530, 520, 320, 240};
    std::mt19937 rng(931);
    std::uniform_real_distribution<double> sample(-1, 1);
    std::vector<Vec3d> scene;
    for (int i = 0; i < 96; ++i)
        scene.emplace_back(sample(rng), sample(rng), 5 + 1.5 * sample(rng));
    std::vector<Frame> truth, estimated;
    std::vector<Point2f> first;
    MonocularOdometry vo;
    CHECK(!vo.track({}));
    for (int i = 0; i <= 16; ++i) {
        double phase = i * std::acos(-1.) / 8;
        double yaw = .06 * std::sin(phase), c = std::cos(yaw), s = std::sin(yaw);
        Vec3d center = loop ? Vec3d{.45 * std::sin(phase), .45 * (1 - std::cos(phase)), 0}
                            : Vec3d{.12 * i - .004 * i * i, 0, 0};
        truth.push_back({center, {c, 0, s, 0, 1, 0, -s, 0, c}});
        std::vector<Point2f> pixels;
        for (auto p : scene) {
            double x = p[0] - center[0], y = p[1] - center[1], z = p[2];
            double depth = -s * x + c * z;
            pixels.push_back({float(k.cx + k.fx * (c * x + s * z) / depth + noise * sample(rng)),
                              float(k.cy + k.fy * y / depth + noise * sample(rng))});
        }
        if (i == 0) {
            first = pixels;
            estimated.push_back(truth.front());
            CHECK(!vo.initialize(k, first, first));
            continue;
        }
        if (i == 1) {
            if (!vo.initialize(k, first, pixels)) {
                CHECK(false);
                return;
            }
        } else {
            if (i == 5) {
                auto before = vo.cameraCenter();
                auto missing = pixels;
                for (auto &p : missing) p.x = std::numeric_limits<float>::quiet_NaN();
                CHECK(!vo.track(missing));
                CHECK(!vo.initialize(k, first, missing));
                CHECK_THROWS(vo.track({}));
                CHECK(!vo.initialize(k, first, first));
                for (int j = 0; j < 3; ++j) CHECK(vo.cameraCenter()[j] == before[j]);
            }
            pixels[0].x = std::numeric_limits<float>::quiet_NaN();
            for (int j = 1; j <= 8; ++j) pixels[j].x += 80;
            if (!vo.track(pixels)) {
                CHECK(false);
                return;
            }
        }
        estimated.push_back({vo.cameraCenter(), vo.pose().rotation});
    }
    evaluate(truth, estimated, loop, noise);
}

int main() {
    trajectory(false, 0);
    trajectory(true, 0);
    trajectory(true, .05);
    return testResult("test_odometry");
}
