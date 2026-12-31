#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mycv/video/attitude.hpp>
#include <random>

using namespace mycv;
static RigidTransform truth(double t) {
    return RigidTransform::fromEuler({0, .3 * std::sin(2 * t), .7 * std::sin(3 * t)});
}

static void report(const char *name, const std::vector<AttitudeSample> &path, double begin = .105) {
    double sum = 0, peak = 0, last = 0;
    size_t count = 0;
    for (auto &s : path) {
        if (s.time < begin) continue; // 各组只比较共同的 IMU 采样时刻
        ++count;
        auto estimate = RigidTransform::fromQuaternion(s.orientation);
        auto e = (truth(s.time).inverse() * estimate).rotationVector();
        last = std::hypot(e[0], e[1], e[2]) * 180 / std::acos(-1.);
        peak = std::max(peak, last);
        sum += last * last;
    }
    std::printf("%s RMS=%.4f peak=%.4f end=%.4f deg\n", name, std::sqrt(sum / count), peak, last);
}

static bool noisyReplay() {
    std::vector<GyroSample> gyro;
    std::vector<AttitudeSample> train, test;
    std::mt19937 rng(71);
    std::normal_distribution<double> noise(0, .001);
    for (int i = 0; i <= 12000; ++i) {
        double t = i * .005, pitch = .3 * std::sin(2 * t), yawRate = 2.1 * std::cos(3 * t);
        gyro.push_back({t,
                        {-std::sin(pitch) * yawRate + .006, .6 * std::cos(2 * t) - .004,
                         std::cos(pitch) * yawRate + .01}});
    }
    for (int i = 0; i < 1195; ++i) {
        double stamp = .1 + i * .05;
        double t = stamp + .017 + (stamp - .1) * .0003;
        if (t >= 50 && t < 52) continue;
        Vec3d error{noise(rng), noise(rng), noise(rng)};
        if (i % 37 == 18) error[1] += .6;
        auto observation = truth(t) * RigidTransform::fromRodrigues(error);
        (stamp < 40 ? train : test).push_back({stamp, observation.quaternion()});
    }
    auto c = calibrateAttitude(gyro, train);
    if (!c) return false;
    std::printf("offset=%.3f ms drift=%.2f ppm bias=(%.6f, %.6f, %.6f) rad/s\n", c->offset * 1000,
                c->drift * 1e6, c->bias[0], c->bias[1], c->bias[2]);
    auto fixed = AttitudeCalibration{c->reference, c->offset};
    auto clock = *c;
    clock.bias = {};
    report("fixed", fuseAttitude(gyro, test, fixed, .25, 4), 40.2);
    report("fixed+gate", fuseAttitude(gyro, test, fixed, .25, .15), 40.2);
    report("clock+gate", fuseAttitude(gyro, test, clock, .25, .15), 40.2);
    report("clock+bias+gate", fuseAttitude(gyro, test, *c, .25, .15), 40.2);
    return true;
}

static void gapReplay(const char *name, double jitter, double slope, bool gap,
                      bool recover = false) {
    std::vector<GyroSample> gyro;
    std::vector<AttitudeSample> camera;
    for (int i = 0; i <= 8000; ++i) {
        double t = i * .005, pitch = .3 * std::sin(2 * t), yawRate = 2.1 * std::cos(3 * t);
        gyro.push_back({t,
                        {-std::sin(pitch) * yawRate, .6 * std::cos(2 * t),
                         std::cos(pitch) * yawRate + slope * t}});
    }
    double returnTime = 0;
    for (int i = 1; i < 800; ++i) {
        if (gap && i >= 200 && i < 600) continue;
        double t = i * .05;
        auto pose = truth(t);
        if (gap && i == 600) pose = pose * RigidTransform::fromEuler({.6, 0, 0});
        camera.push_back({t + jitter * std::sin(i * 1.7), pose.quaternion()});
        if (i == 600) returnTime = camera.back().time;
    }
    auto path = recover ? fuseAttitude(gyro, camera, {}, .25, .15, AttitudeRecovery{})
                        : fuseAttitude(gyro, camera, {}, .25, .15);
    report(name, path, 30);
    if (slope > 0 && (!gap || recover)) {
        auto adaptive = fuseAdaptiveAttitude(gyro, camera, {}, .25, .15);
        report("online", adaptive.path, 30);
        auto b = adaptive.bias;
        std::printf("final bias=(%.6f, %.6f, %.6f) rad/s\n", b[0], b[1], b[2]);
    }
    if (!gap) return;
    int consecutive = 0;
    for (const auto &s : path) {
        if (s.time < returnTime) continue;
        auto pose = RigidTransform::fromQuaternion(s.orientation);
        auto e = (truth(s.time).inverse() * pose).rotationVector();
        if (std::hypot(e[0], e[1], e[2]) < std::acos(-1.) / 180)
            ++consecutive;
        else
            consecutive = 0;
        if (consecutive == 100) {
            std::printf("confirmed recovery after %.3f s\n", s.time - returnTime);
            return;
        }
    }
    std::puts("no recovery");
}

static void persistentError() {
    std::vector<GyroSample> gyro;
    std::vector<AttitudeSample> camera;
    for (int i = 0; i <= 1000; ++i)
        gyro.push_back({i * .005, {0, 0, .5}});
    for (int i = 0; i <= 100; ++i) {
        if (i >= 20 && i < 60) continue;
        double t = i * .05;
        auto pose = RigidTransform::fromEuler({0, 0, .5 * t});
        if (i >= 60 && i < 70) pose = RigidTransform::fromEuler({.6, 0, 0}) * pose;
        camera.push_back({t, pose.quaternion()});
    }
    for (auto recovery : {AttitudeRecovery{}, AttitudeRecovery{1, 3, .03, .4}}) {
        auto result = fuseAdaptiveAttitude(gyro, camera, {}, .25, .15, recovery);
        auto pose = RigidTransform::fromQuaternion(result.path.back().orientation);
        auto error = (RigidTransform::fromEuler({0, 0, 2.5}).inverse() * pose).rotationVector();
        std::printf("persistent limit=%.3f end=%.4f deg\n", recovery.maxRealignment,
                    std::hypot(error[0], error[1], error[2]) * 180 / std::acos(-1.));
    }
}

// 用另一条包含滚转的独立轨迹检查标定结果。真值由解析欧拉角给出。
static bool fitMount(const std::vector<GyroSample> &gyro,
                     const std::vector<CameraPoseSample> &frames, const AttitudeCalibration &clock,
                     const RigidTransform &mount) {
    std::vector<CameraPoseSample> train;
    for (auto &f : frames)
        if (f.time < 40) train.push_back(f);
    std::mt19937 rng(83);
    std::normal_distribution<double> noise(0, .001);
    const double deg = 180 / std::acos(-1.);
    for (int mode = 0; mode < 3; ++mode) {
        auto camera = train;
        rng.seed(83);
        noise.reset();
        for (size_t i = 0; i < camera.size() && mode; ++i) {
            Vec3d error{noise(rng), noise(rng), noise(rng)};
            if (mode == 2 && i % 37 == 18) error[0] += .6;
            camera[i].worldToCamera =
                RigidTransform::fromRodrigues(error) * camera[i].worldToCamera;
        }
        auto joint = calibrateCameraImu(gyro, camera);
        if (!joint) {
            std::fprintf(stderr, "joint calibration failed (mode %d)\n", mode);
            return false;
        }
        auto fit = calibrateMountingRotation(gyro, camera, clock);
        if (!fit) return false;
        auto diff = (mount.inverse() * fit->imuToCamera).rotationVector();
        // Rz(yaw) Rx(roll)，20 秒，陀螺仪与视觉均使用新的时间原点。
        auto reference = [](double t) {
            return RigidTransform::fromEuler({.5 * std::sin(1.7 * t), 0, -.8 * std::cos(t)});
        };
        std::vector<GyroSample> rates, biasedRates;
        std::vector<AttitudeSample> jointObservations;
        std::vector<AttitudeSample> observations;
        for (int i = 0; i <= 4000; ++i) {
            double t = i * .005, roll = .5 * std::sin(1.7 * t), yawRate = .8 * std::sin(t);
            rates.push_back(
                {t, {.85 * std::cos(1.7 * t), yawRate * std::sin(roll), yawRate * std::cos(roll)}});
            // 联合标定验证保留原时间轴、时差、漂移及恒定零偏。
            auto rate = rates.back().rate;
            for (int j = 0; j < 3; ++j)
                rate[j] += clock.bias[j];
            biasedRates.push_back({60 + t, rate});
            if (i % 10 == 0 && i >= 20 && i <= 3980) {
                double stamp =
                    clock.reference + (60 + t - clock.reference - clock.offset) / (1 + clock.drift);
                jointObservations.push_back(imuAttitudeFromCamera(
                    stamp, mount * reference(t).inverse(), joint->imuToCamera));
            }
            if (i % 10 == 0)
                observations.push_back(
                    imuAttitudeFromCamera(t, mount * reference(t).inverse(), fit->imuToCamera));
        }
        auto rms = [&](const std::vector<AttitudeSample> &path, double origin) {
            double sum = 0;
            size_t count = 0;
            for (auto &s : path) {
                double t = s.time - origin;
                if (origin && t < .2) continue;
                auto pose = RigidTransform::fromQuaternion(s.orientation);
                auto e = (reference(t).inverse() * pose).rotationVector();
                for (double v : e.val)
                    sum += v * v;
                ++count;
            }
            return std::sqrt(sum / count) * deg;
        };
        const char *names[]{"clean", "noise", "outliers"};
        std::printf("fit %s intervals=%zu mount_err_deg=%.6f residual_deg=%.6f test_RMS_deg=%.6f\n",
                    names[mode], fit->intervals, std::hypot(diff[0], diff[1], diff[2]) * deg,
                    fit->rmsRadians * deg, rms(fuseAttitude(rates, observations, 0, .25), 0));
        auto &c = joint->clockAndBias;
        auto err = (mount.inverse() * joint->imuToCamera).rotationVector();
        double db = std::hypot(c.bias[0] - clock.bias[0], c.bias[1] - clock.bias[1],
                               c.bias[2] - clock.bias[2]);
        auto path = fuseAttitude(biasedRates, jointObservations, c, .25, .15);
        std::printf("joint %s mount_err_deg=%.6f dt_err_ms=%+.5f drift_err_ppm=%+.3f "
                    "bias_err=%.7f test_RMS_deg=%.6f\n",
                    names[mode], std::hypot(err[0], err[1], err[2]) * deg,
                    (c.offset - clock.offset) * 1000, (c.drift - clock.drift) * 1e6, db,
                    rms(path, 60));
    }
    return true;
}

// 使用同一份相机位姿，只改变回放时采用的 IMU 到相机安装旋转。
static bool mountingReplay() {
    const double rad = std::acos(-1.) / 180;
    const auto mount = RigidTransform::fromEuler({.2, -.3, .4});
    const Vec3d bias{.006, -.004, .01};
    std::vector<GyroSample> gyro;
    for (int i = 0; i <= 12000; ++i) {
        double t = i * .005, pitch = .3 * std::sin(2 * t), yawRate = 2.1 * std::cos(3 * t);
        double ramp = .002 * std::max(0., t - 40);
        gyro.push_back({t,
                        {-std::sin(pitch) * yawRate + bias[0], .6 * std::cos(2 * t) + bias[1],
                         std::cos(pitch) * yawRate + bias[2] + ramp}});
    }
    std::vector<CameraPoseSample> frames;
    double returned = 0;
    for (int i = 0; i < 1195; ++i) {
        double stamp = .1 + i * .05;
        double t = stamp + .017 + (stamp - .1) * .0003;
        if (t >= 45 && t < 55) continue;
        if (!returned && t >= 55) returned = t;
        frames.push_back({stamp, mount * truth(t).inverse()});
    }

    auto run = [&](const char *label, const RigidTransform &assumed) {
        std::vector<AttitudeSample> train, test;
        for (auto &f : frames) {
            auto sample = imuAttitudeFromCamera(f.time, f.worldToCamera, assumed);
            (f.time < 40 ? train : test).push_back(sample);
        }
        auto evaluate = [&](const AttitudeCalibration &calibration) {
            auto path = fuseAttitude(gyro, test, calibration, .25, .15, {});
            double sum = 0, last = 0, delay = -1;
            int n = 0, stable = 0;
            for (auto &s : path) {
                if (s.time < 40.2) continue;
                auto pose = RigidTransform::fromQuaternion(s.orientation);
                auto e = (truth(s.time).inverse() * pose).rotationVector();
                last = std::hypot(e[0], e[1], e[2]) / rad;
                if (s.time < 45) {
                    sum += last * last;
                    ++n;
                }
                if (s.time < returned) continue;
                stable = last < 1 ? stable + 1 : 0;
                if (stable == 100 && delay < 0) delay = s.time - returned;
            }
            std::printf(" pre_RMS_deg=%.4f end_deg=%.4f stable_s=%.3f\n", std::sqrt(sum / n), last,
                        delay);
        };
        std::printf("mount %s known", label);
        evaluate({.1, .017, .0003, bias});
        auto c = calibrateAttitude(gyro, train);
        if (!c) {
            std::printf("mount %s calibration failed\n", label);
            return;
        }
        double db = std::hypot(c->bias[0] - bias[0], c->bias[1] - bias[1], c->bias[2] - bias[2]);
        std::printf("mount %s fitted dt_err_ms=%+.4f drift_err_ppm=%+.2f bias_err=%.6f", label,
                    (c->offset - .017) * 1000, c->drift * 1e6 - 300, db);
        evaluate(*c);
    };
    run("correct", mount);
    for (int axis = 0; axis < 3; ++axis) {
        for (double degrees : {.5, 2., 5.}) {
            Vec3d error;
            error[axis] = degrees * rad;
            char label[16];
            std::snprintf(label, sizeof(label), "%c+%.1f", "xyz"[axis], degrees);
            run(label, mount * RigidTransform::fromRodrigues(error));
        }
    }
    return fitMount(gyro, frames, {.1, .017, .0003, bias}, mount);
}

// 非周期组的滚转相位含二次项，周期组每 2 秒重复同一运动。
static void searchReplay(double offset, double jitter, bool periodic) {
    const auto mount = RigidTransform::fromEuler({-.31, .22, .63});
    double pi = std::acos(-1.);
    auto phase = [&](double t) { return periodic ? pi * t : 1.2 * t + .045 * t * t; };
    double frequency = periodic ? 2 * pi : 2.7;
    std::vector<GyroSample> gyro;
    std::vector<CameraPoseSample> camera;
    for (int i = 0; i <= 4800; ++i) {
        double t = .005 * i, roll = .35 * std::sin(phase(t));
        double rollRate = .35 * std::cos(phase(t)) * (periodic ? pi : 1.2 + .09 * t);
        double yawRate = .4 * frequency * std::cos(frequency * t);
        gyro.push_back(
            {t,
             {rollRate + .006, yawRate * std::sin(roll) - .004, yawRate * std::cos(roll) + .01}});
    }
    for (int i = 0; i <= 400; ++i) {
        double stamp = 2 + .05 * i, t = stamp + offset + .0002 * (stamp - 2);
        auto pose =
            RigidTransform::fromEuler({.35 * std::sin(phase(t)), 0, .4 * std::sin(frequency * t)});
        camera.push_back({stamp + jitter * std::sin(1.7 * i), mount * pose.inverse()});
    }
    std::printf("offset=%.3f jitter_ms=%.1f periodic=%d\n", offset, jitter * 1000, int(periodic));
    auto reportFit = [&](const char *method, const std::optional<JointAttitudeCalibration> &fit) {
        if (!fit) {
            std::printf("%s no fit\n", method);
            return;
        }
        auto e = (mount.inverse() * fit->imuToCamera).rotationVector();
        std::printf("%s dt_err_ms=%.4f drift_err_ppm=%.3f mount_err_deg=%.5f\n", method,
                    1000 * (fit->clockAndBias.offset - offset),
                    1e6 * (fit->clockAndBias.drift - .0002),
                    std::hypot(e[0], e[1], e[2]) * 180 / pi);
    };
    reportFit("local", calibrateCameraImu(gyro, camera));
    reportFit("known-seed", calibrateCameraImu(gyro, camera, offset));
    for (bool uniform : {false, true}) {
        auto result = searchCameraImu(gyro, camera, {0, .02, 75, uniform});
        if (result.status == CameraImuSearchStatus::Ambiguous)
            std::printf("uniform=%d ambiguous\n", int(uniform));
        else
            reportFit(uniform ? "uniform" : "search", result.fit);
    }
}

int main() {
    std::vector<GyroSample> gyro;
    std::vector<AttitudeSample> camera;
    for (int i = 0; i <= 2000; ++i) {
        double t = i * .005, pitch = .3 * std::sin(2 * t), yawRate = 2.1 * std::cos(3 * t);
        // Rz(yaw) Ry(pitch) 的本体系角速度，z 轴加入固定零偏。
        gyro.push_back(
            {t,
             {-std::sin(pitch) * yawRate, .6 * std::cos(2 * t), std::cos(pitch) * yawRate + .01}});
    }
    for (int i = 2; i <= 197; ++i) {
        double t = i * .05 + .002;
        if (t >= 4 && t < 5) continue;
        camera.push_back({t - .017, truth(t).quaternion()});
    }
    auto offset = estimateTimeOffset(gyro, camera, .001, 50);
    if (!offset) return 1;
    std::printf("offset=%.1f ms error=%.1f ms\n", *offset * 1000, (*offset - .017) * 1000);
    report("gyro", fuseAttitude(gyro, camera, .017, 0));
    report("unsynced", fuseAttitude(gyro, camera, 0, .25));
    report("synced", fuseAttitude(gyro, camera, *offset, .25));
    if (!noisyReplay()) return 1;
    gapReplay("control", 0, 0, false);
    gapReplay("jitter", .003, 0, false);
    gapReplay("ramp", 0, .001, false);
    gapReplay("jitter+ramp", .003, .001, false);
    gapReplay("gap", .003, .001, true);
    gapReplay("gap+recovery", .003, .001, true, true);
    persistentError();
    if (!mountingReplay()) return 1;
    searchReplay(.837, 0, false);
    searchReplay(-.837, .003, false);
    searchReplay(.837, .003, true);
    return 0;
}
