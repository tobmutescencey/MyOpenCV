#include "test_utils.hpp"
#include <cmath>
#include <limits>
#include <mycv/video/attitude.hpp>

using namespace mycv;
static Quaterniond yaw(double a) { return {std::cos(a / 2), 0, 0, std::sin(a / 2)}; }
static double angle(const AttitudeSample &s) {
    return RigidTransform::fromQuaternion(s.orientation).euler()[2];
}

static void checkCalibration() {
    std::vector<GyroSample> gyro;
    for (int i = 0; i <= 4000; ++i) {
        double t = i * .005;
        gyro.push_back({t, {.006, -.004, .9 * std::cos(1.5 * t) + .01}});
    }
    for (double drift : {-.0004, .0003}) {
        std::vector<AttitudeSample> camera;
        for (int i = 0; i < 390; ++i) {
            double stamp = .1 + i * .05;
            double t = stamp - .012 + drift * (stamp - .1);
            double noise = .0002 * std::sin(i * 1.7);
            if (i % 41 == 15) noise += .5;
            camera.push_back({stamp, yaw(.6 * std::sin(1.5 * t) + noise)});
        }
        auto c = calibrateAttitude(gyro, camera);
        CHECK(c.has_value());
        if (!c) continue;
        CHECK(c->reference == camera.front().time);
        CHECK(std::abs(c->offset + .012) < .0002 && std::abs(c->drift - drift) < .00002);
        CHECK(std::abs(c->bias[0] - .006) < .0001 && std::abs(c->bias[1] + .004) < .0001);
        CHECK(std::abs(c->bias[2] - .01) < .0001);
        auto result = fuseAttitude(gyro, camera, *c, .5, .1);
        for (auto &s : result)
            CHECK(std::abs(angle(s) - .6 * std::sin(1.5 * s.time)) < .001);
    }
    std::vector<AttitudeSample> constant{
        {.1, yaw(.1)}, {.2, yaw(.2)}, {.3, yaw(.3)}, {.4, yaw(.4)}};
    for (auto &g : gyro)
        g.rate = {0, 0, 1};
    CHECK(!calibrateAttitude(gyro, constant));
    CHECK(!calibrateAttitude(gyro, constant, -1));
    CHECK_THROWS(fuseAttitude(gyro, constant, AttitudeCalibration{0, 0, -1}, .5, .1));
    CHECK_THROWS(fuseAttitude(gyro, constant, {}, .5, -.1));
    constant[2].orientation = yaw(1.);
    constant[3].orientation = yaw(.42);
    auto gated = fuseAttitude(gyro, constant, {}, 1, .1);
    CHECK(std::abs(angle(gated.back()) - std::remainder(20.02, 2 * std::acos(-1.))) < 1e-9);
}

static void checkRecovery() {
    std::vector<GyroSample> gyro;
    for (int i = 0; i <= 50; ++i)
        gyro.push_back({i * .1, {0, 0, 1}});
    // 世界系固定的横滚修正。在快速偏航时，本体系误差方向会持续变化。
    auto observation = [](double t, double roll) {
        auto pose =
            RigidTransform::fromEuler({roll, 0, 0}) * RigidTransform::fromQuaternion(yaw(t));
        return AttitudeSample{t, pose.quaternion()};
    };
    std::vector<AttitudeSample> camera{{0, {}},
                                       observation(2, -.8),
                                       observation(2.1, .5),
                                       observation(2.2, .5),
                                       observation(2.3, .5)};
    auto error = [](const AttitudeSample &s, double roll) {
        auto expected =
            RigidTransform::fromEuler({roll, 0, 0}) * RigidTransform::fromQuaternion(yaw(s.time));
        auto e =
            (expected.inverse() * RigidTransform::fromQuaternion(s.orientation)).rotationVector();
        return std::hypot(e[0], e[1], e[2]);
    };
    auto path = fuseAttitude(gyro, camera, {}, .25, .15, {});
    CHECK(error(path[22], 0) < 1e-9);
    CHECK(error(path[23], .5) < 1e-9);
    CHECK(error(fuseAttitude(gyro, camera, {}, .25, .15).back(), 0) < 1e-9);
    CHECK(error(fuseAttitude(gyro, camera, {}, 0, .15, {}).back(), 0) < 1e-9);
    // 未发生长中断时，不允许连续离群观测触发重置。
    CHECK(error(fuseAttitude(gyro, camera, {}, .25, .15, {3, 3, .03}).back(), 0) < 1e-9);
    camera.back() = observation(4, .5);
    CHECK(error(fuseAttitude(gyro, camera, {}, .25, .15, {}).back(), 0) < 1e-9);
    camera[2] = observation(2.1, 0);
    camera.push_back(observation(4.1, .5));
    CHECK(error(fuseAttitude(gyro, camera, {}, .25, .15, {}).back(), 0) < 1e-9);
    CHECK_THROWS(fuseAttitude(gyro, camera, {}, .25, .15, {0, 3, .03}));
    CHECK_THROWS(fuseAttitude(gyro, camera, {}, .25, .15, {1, 1, .03}));
    CHECK_THROWS(fuseAttitude(gyro, camera, {}, .25, .15, {1, 3, -.1}));
}

static void checkOnlineBias() {
    GyroBiasTracker tracker;
    CHECK(!tracker.observe({}));
    Vec3d rate{.01, -.02, .03};
    for (int i = 0; i < 200; ++i) {
        tracker.integrate(rate, .05);
        CHECK(tracker.observe({}));
    }
    auto b = tracker.bias();
    for (int i = 0; i < 3; ++i)
        CHECK(std::abs(b[i] - rate[i]) < 2e-6);
    tracker.integrate(rate, .05);
    CHECK(!tracker.observe(yaw(.8)));
    tracker.integrate(rate, .3);
    CHECK(!tracker.observe({}));
    tracker.interrupt();
    tracker.integrate(rate, .05);
    CHECK(!tracker.observe({}));
    for (int i = 0; i < 3; ++i)
        CHECK(tracker.bias()[i] == b[i]);
    CHECK_THROWS(tracker.integrate(rate, 0));
    CHECK_THROWS(GyroBiasTracker({}, {0, .25, .5, .1}));

    GyroBiasTracker limited({0, 0, .05}, {.01, .25, 1, .02});
    limited.observe({});
    limited.integrate({0, 0, .4}, .1);
    CHECK(limited.observe({}));
    CHECK(std::abs(limited.bias()[2] - .07) < 1e-10);

    std::vector<GyroSample> gyro;
    std::vector<AttitudeSample> camera;
    for (int i = 0; i <= 2000; ++i) {
        double t = i * .01;
        gyro.push_back({t, {0, 0, .001 * t}});
        if (i % 5 == 0) camera.push_back({t, i == 1000 ? yaw(.8) : yaw(0)});
    }
    auto online = fuseAdaptiveAttitude(gyro, camera, {}, .25, .15);
    CHECK(std::abs(online.bias[2] - .019) < .0001);
    CHECK(std::abs(angle(online.path.back())) < .0003);
    auto raw = fuseAdaptiveAttitude(gyro, camera, {}, 0, .15);
    CHECK(raw.bias[2] == 0 && std::abs(angle(raw.path.back()) - .2) < 1e-9);
    auto last = online.bias[2];
    gyro.push_back({22, {0, 0, .022}});
    camera.push_back({22, yaw(.7)});
    CHECK(fuseAdaptiveAttitude(gyro, camera, {}, .25, .15).bias[2] == last);

    // 一致的错误定位不能通过小于其偏差的重置角上限。
    for (auto &g : gyro)
        g.rate = {};
    camera = {{0, {}}, {2, yaw(.6)}, {2.1, yaw(.6)}, {2.2, yaw(.6)}, {2.3, {}}, {2.4, {}}};
    auto safe = fuseAdaptiveAttitude(gyro, camera, {}, .25, .15, {1, 3, .03, .4});
    CHECK(std::abs(angle(safe.path.back())) < 1e-10 && safe.bias[2] == 0);
    CHECK_THROWS(fuseAdaptiveAttitude(gyro, camera, {}, .25, .15, {1, 3, .03, -1}));
    camera = {{0, {}}, {2, yaw(.3)}, {2.1, yaw(.3)}, {2.2, yaw(.3)}};
    auto restored = fuseAdaptiveAttitude(gyro, camera, {}, .25, .15, {1, 3, .03, .4});
    CHECK(std::abs(angle(restored.path.back()) - .3) < 1e-10 && restored.bias[2] == 0);
}

static void checkMounting() {
    // 世界到相机绕 z 正转 90°，IMU 到相机绕 x 正转 90°。直接列出基向量的像。
    RigidTransform worldToCamera({0, -1, 0, 1, 0, 0, 0, 0, 1}, {3, 4, 5});
    RigidTransform imuToCamera({1, 0, 0, 0, 0, -1, 0, 1, 0}, {-2, 7, 8});
    auto sample = imuAttitudeFromCamera(12.5, worldToCamera, imuToCamera);
    CHECK(sample.time == 12.5);
    auto r = RigidTransform::fromQuaternion(sample.orientation).rotation();
    Matx33d expected{0, 0, -1, -1, 0, 0, 0, 1, 0};
    for (int i = 0; i < 9; ++i)
        CHECK(std::abs(r[i] - expected[i]) < 1e-12);
    CHECK_THROWS(imuAttitudeFromCamera(std::numeric_limits<double>::quiet_NaN(), worldToCamera,
                                       imuToCamera));

    std::vector<GyroSample> gyro;
    std::vector<AttitudeSample> aligned, tilted;
    auto wrong = imuToCamera * RigidTransform::fromEuler({.04, 0, 0});
    for (int i = 0; i <= 1200; ++i) {
        double t = i * .005;
        gyro.push_back({t, {0, 0, .8 * std::cos(2 * t) + .01}});
        if (i < 20 || i > 1180 || i % 10 != 0) continue;
        auto camera = imuToCamera * RigidTransform::fromQuaternion(yaw(-.4 * std::sin(2 * t)));
        aligned.push_back(imuAttitudeFromCamera(t - .012, camera, imuToCamera));
        tilted.push_back(imuAttitudeFromCamera(t - .012, camera, wrong));
    }
    auto c = calibrateAttitude(gyro, aligned);
    CHECK(c && std::abs(c->offset - .012) < .0001 && std::abs(c->bias[2] - .01) < .0001);
    if (!c) return;
    auto correct = fuseAttitude(gyro, aligned, *c, .25, .15);
    auto incorrect = fuseAttitude(gyro, tilted, *c, .25, .15);
    auto a = RigidTransform::fromQuaternion(correct.back().orientation);
    auto b = RigidTransform::fromQuaternion(incorrect.back().orientation);
    auto diff = (a.inverse() * b).rotationVector();
    CHECK(std::abs(angle(correct.back()) - .4 * std::sin(12.)) < .0001);
    CHECK(std::abs(std::hypot(diff[0], diff[1], diff[2]) - .04) < .001);
}

static void checkMountingCalibration() {
    const auto mount = RigidTransform::fromEuler({.7, -.3, 1.2}, {1, 2, 3});
    const AttitudeCalibration c{10, .1, .001, {.01, -.02, .03}};
    std::vector<GyroSample> gyro;
    std::vector<CameraPoseSample> camera;
    auto pose = RigidTransform::fromEuler({.2, .3, .4});
    // 每个区间用三角形角速度脉冲生成精确转角，两个轴即可确定安装旋转。
    double dt = 1.001;
    gyro.push_back({c.imuTime(10), c.bias});
    camera.push_back({10, mount * pose.inverse()});
    for (int i = 0; i < 4; ++i) {
        int axis = i < 2 ? 0 : 1;
        double angle = i % 2 ? -.25 : .4;
        auto peak = c.bias;
        peak[axis] += 2 * angle / dt;
        gyro.push_back({c.imuTime(10.5 + i), peak});
        gyro.push_back({c.imuTime(11 + i), c.bias});
        Vec3d euler{};
        euler[axis] = angle;
        pose = pose * RigidTransform::fromEuler(euler);
        camera.push_back({11. + i, mount * pose.inverse()});
        if (i == 1) {
            CHECK(!calibrateMountingRotation(gyro, camera, c));
            auto damaged = camera;
            damaged[1].worldToCamera =
                RigidTransform::fromEuler({0, .6, 0}) * camera[1].worldToCamera;
            CHECK(!calibrateMountingRotation(gyro, damaged, c));
        }
    }
    auto fitted = calibrateMountingRotation(gyro, camera, c);
    CHECK(fitted && fitted->intervals == 4 && fitted->rmsRadians < 1e-9);
    if (fitted) {
        for (int j = 0; j < 9; ++j)
            CHECK(std::abs(mount.rotation()[j] - fitted->imuToCamera.rotation()[j]) < 1e-9);
        auto translation = fitted->imuToCamera.translation();
        for (double x : translation.val)
            CHECK(x == 0);
    }
    auto damaged = camera;
    damaged[1].worldToCamera = RigidTransform::fromEuler({0, .6, 0}) * camera[1].worldToCamera;
    // 另加一个干净的 X 区间，在两个异常区间之外保留完整的双轴约束。
    auto peak = c.bias;
    peak[0] += .8 / dt;
    gyro.push_back({c.imuTime(14.5), peak});
    gyro.push_back({c.imuTime(15), c.bias});
    pose = pose * RigidTransform::fromEuler({.4, 0, 0});
    damaged.push_back({15, mount * pose.inverse()});
    auto robust = calibrateMountingRotation(gyro, damaged, c);
    CHECK(robust && robust->rmsRadians > .1);
    if (robust) {
        auto error = (mount.inverse() * robust->imuToCamera).rotationVector();
        CHECK(std::hypot(error[0], error[1], error[2]) < .005);
    }
    for (auto &g : gyro)
        g.rate = c.bias;
    CHECK(!calibrateMountingRotation(gyro, camera, c));
    CHECK_THROWS(calibrateMountingRotation(gyro, camera));
    camera[2].time = camera[1].time;
    CHECK_THROWS(calibrateMountingRotation(gyro, camera, c));
}

static void checkJointCalibration() {
    const auto mount = RigidTransform::fromEuler({-.41, .23, 1.4}, {10, -2, 4});
    const Vec3d bias{.012, -.007, .005};
    std::vector<GyroSample> gyro;
    std::vector<CameraPoseSample> frames;
    for (int i = 0; i <= 3200; ++i) {
        double t = i * .005, roll = .4 * std::sin(2 * t), yawRate = .9 * std::cos(1.5 * t);
        gyro.push_back({t,
                        {.8 * std::cos(2 * t) + bias[0], yawRate * std::sin(roll) + bias[1],
                         yawRate * std::cos(roll) + bias[2]}});
    }
    for (double sign : {-1., 1.}) {
        frames.clear();
        for (int i = 0; i < 310; ++i) {
            double stamp = .15 + i * .05;
            double t = stamp + sign * (.024 - .0004 * (stamp - .15));
            auto pose =
                RigidTransform::fromEuler({.4 * std::sin(2 * t), 0, .6 * std::sin(1.5 * t)});
            frames.push_back({stamp, mount * pose.inverse()});
        }
        auto fit = calibrateCameraImu(gyro, frames);
        CHECK(fit.has_value());
        if (!fit) continue;
        auto &c = fit->clockAndBias;
        CHECK(c.reference == frames.front().time);
        CHECK(std::abs(c.offset - sign * .024) < 1e-5);
        CHECK(std::abs(c.drift + sign * .0004) < 1e-6);
        auto diff = (mount.inverse() * fit->imuToCamera).rotationVector();
        for (int j = 0; j < 3; ++j) {
            CHECK(std::abs(c.bias[j] - bias[j]) < 1e-5);
            CHECK(std::abs(diff[j]) < 1e-5);
        }
        for (size_t i = 15; i < frames.size(); i += 41)
            frames[i].worldToCamera =
                RigidTransform::fromEuler({0, .7, 0}) * frames[i].worldToCamera;
        auto robust = calibrateCameraImu(gyro, frames);
        CHECK(robust && std::abs(robust->clockAndBias.offset - sign * .024) < .0002);
    }
    CHECK(!calibrateCameraImu(gyro, frames, -1));
    CHECK_THROWS(calibrateCameraImu(gyro, frames, std::numeric_limits<double>::quiet_NaN()));
    CHECK_THROWS(calibrateCameraImu(gyro, {}));
    // 单轴变速即使有非零三轴零偏，也无法确定绕该轴的安装旋转。
    for (auto &g : gyro)
        g.rate = {bias[0], bias[1], std::cos(g.time) + bias[2]};
    for (auto &f : frames)
        f.worldToCamera = mount * RigidTransform::fromQuaternion(yaw(-std::sin(f.time)));
    CHECK(!calibrateCameraImu(gyro, frames));
    for (auto &f : frames)
        f.worldToCamera = mount;
    CHECK(!calibrateCameraImu(gyro, frames));
    frames.back().time = frames.front().time;
    CHECK_THROWS(calibrateCameraImu(gyro, frames));
}

static void checkTimeSearch() {
    using Status = CameraImuSearchStatus;
    auto mount = RigidTransform::fromEuler({.3, -.6, .25});
    const double pi = std::acos(-1.);
    for (bool periodic : {false, true}) {
        double w = periodic ? 2 * pi : 1.9;
        double v = periodic ? 4 * pi : 3.2;
        std::vector<GyroSample> gyro;
        for (int i = 0; i <= 2000; ++i) {
            double t = i * .005, pitch = .2 * std::sin(w * t);
            double yawRate = .25 * v * std::cos(v * t);
            gyro.push_back({t,
                            {-std::sin(pitch) * yawRate + .01, .2 * w * std::cos(w * t),
                             std::cos(pitch) * yawRate - .005}});
        }
        for (double offset : {-.573, .573}) {
            std::vector<CameraPoseSample> camera;
            for (int i = 0; i <= 160; ++i) {
                double stamp = 1 + i * .05;
                double t = stamp + offset - .00025 * (stamp - 1);
                auto pose =
                    RigidTransform::fromEuler({0, .2 * std::sin(w * t), .25 * std::sin(v * t)});
                camera.push_back({stamp, mount * pose.inverse()});
            }
            auto result = searchCameraImu(gyro, camera, {0, .025, 32});
            if (periodic) {
                CHECK(result.status == Status::Ambiguous && !result.fit);
                continue;
            }
            CHECK(result.status == Status::Success && result.fit);
            if (result.fit) CHECK(std::abs(result.fit->clockAndBias.offset - offset) < .0001);
            for (size_t i = 0; i < camera.size(); ++i)
                camera[i].time += .003 * std::cos(1.8 * i);
            auto uniform = searchCameraImu(gyro, camera, {0, .025, 32, true});
            CHECK(uniform.status == Status::Success && uniform.fit);
            if (uniform.fit) {
                auto &c = uniform.fit->clockAndBias;
                CHECK(c.reference == camera.front().time);
                CHECK(std::abs(c.imuTime(1) - 1 - offset) < .0002);
                CHECK(std::abs(c.drift + .00025) < .00005);
            }
            CHECK_THROWS(searchCameraImu(gyro, camera, {0, 0, 8}));
            CHECK_THROWS(searchCameraImu(gyro, camera, {0, .02, -1}));
            auto uncovered = searchCameraImu(gyro, camera, {10, .02, 8});
            CHECK(uncovered.status == Status::NoFit && !uncovered.fit);
        }
    }
}

int main() {
    checkTimeSearch();
    checkJointCalibration();
    checkMountingCalibration();
    checkMounting();
    checkOnlineBias();
    checkRecovery();
    checkCalibration();
    std::vector<GyroSample> gyro;
    for (int i = 0; i <= 100; ++i)
        gyro.push_back({i * .01, {0, 0, i * .02}});
    for (double shift : {-.017, .0, .023}) {
        std::vector<AttitudeSample> camera;
        for (double t : {.105, .234, .239, .801})
            camera.push_back({t - shift, yaw(t * t)});
        auto offset = estimateTimeOffset(gyro, camera, .001, 40);
        CHECK(offset && std::abs(*offset - shift) < 1e-10);
        auto path = fuseAttitude(gyro, camera, shift, .4);
        CHECK(path.size() == 91);
        for (auto &s : path)
            CHECK(std::abs(angle(s) - s.time * s.time) < 1e-10);
    }
    // 视觉丢帧跨过一个长区间，角速度零偏不应主导时间偏移估计。
    std::vector<GyroSample> biased;
    std::vector<AttitudeSample> sparse;
    for (int i = 0; i <= 2000; ++i) {
        double t = i * .005;
        biased.push_back({t, {0, 0, 2.1 * std::cos(3 * t) + .01}});
    }
    for (int i = 2; i <= 197; ++i) {
        double t = i * .05 + .002;
        if (t < 4 || t >= 5) sparse.push_back({t - .017, yaw(.7 * std::sin(3 * t))});
    }
    auto sync = estimateTimeOffset(biased, sparse, .001, 50);
    CHECK(sync && std::abs(*sync - .017) < 1e-10);
    std::vector<AttitudeSample> camera{{.1, {}}, {.5, yaw(.4)}, {.9, yaw(.8)}};
    for (auto &g : gyro)
        g.rate = {0, 0, 1};
    CHECK(!estimateTimeOffset(gyro, camera, .001, 50));
    for (auto &g : gyro)
        g.rate[2] += .1;
    auto raw = fuseAttitude(gyro, camera, 0, 0);
    auto fused = fuseAttitude(gyro, camera, 0, .5);
    CHECK(std::abs(angle(raw.back()) - .99) < 1e-10);
    CHECK(std::abs(angle(fused.back()) - .94) < 1e-10);
    CHECK(std::abs(angle(fuseAttitude(gyro, camera, 0, 1).back()) - .91) < 1e-10);
    // 初始朝向旋转 90 度，本体系 x 转动后应沿世界 y 轴转动。
    const double halfPi = std::acos(0.);
    auto body = fuseAttitude({{0, {halfPi, 0, 0}}, {1, {halfPi, 0, 0}}}, {{0, yaw(halfPi)}}, 0, 0);
    auto z = RigidTransform::fromQuaternion(body.back().orientation).transformDirection({0, 0, 1});
    CHECK(std::abs(z[0] - 1) < 1e-10);
    CHECK_THROWS(fuseAttitude(gyro, camera, 0, 1.1));
    CHECK_THROWS(fuseAttitude(gyro, camera, .2, .5));
    CHECK_THROWS(estimateTimeOffset(gyro, camera, .01, 20));
    CHECK_THROWS(estimateTimeOffset(gyro, camera, 0, 20));
    CHECK_THROWS(fuseAttitude(gyro, {}, 0, .5));
    camera[1].time = .1;
    CHECK_THROWS(fuseAttitude(gyro, camera, 0, .5));
    camera.resize(1);
    gyro[1].rate[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK_THROWS(fuseAttitude(gyro, camera, 0, .5));
    return testResult("test_attitude");
}
