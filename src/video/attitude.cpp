#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>
#include <mycv/video/attitude.hpp>
#include <utility>

namespace mycv {
AttitudeSample imuAttitudeFromCamera(double cameraTime, const RigidTransform &worldToCamera,
                                     const RigidTransform &imuToCamera) {
    MYCV_ASSERT(std::isfinite(cameraTime));
    auto cameraToWorld = RigidTransform(worldToCamera.rotation()).inverse();
    return {cameraTime, (cameraToWorld * RigidTransform(imuToCamera.rotation())).quaternion()};
}

GyroBiasTracker::GyroBiasTracker(Vec3d initial, GyroBiasOptions options)
    : options_(options), initial_(initial), bias_(initial) {
    for (double v : initial.val)
        MYCV_ASSERT(std::isfinite(v));
    for (double v :
         {options.timeConstant, options.maxInterval, options.maxRateError, options.maxAdjustment})
        MYCV_ASSERT(std::isfinite(v) && v > 0);
}

void GyroBiasTracker::interrupt() {
    elapsed_ = 0;
    previous_.reset();
    delta_ = {};
}

void GyroBiasTracker::integrate(Vec3d meanRate, double dt) {
    MYCV_ASSERT(dt > 0 && std::isfinite(dt));
    for (double v : meanRate.val)
        MYCV_ASSERT(std::isfinite(v));
    if (!previous_) return;
    if (elapsed_ + dt > options_.maxInterval) {
        interrupt();
        return;
    }
    Vec3d increment;
    for (int j = 0; j < 3; ++j)
        increment[j] = (meanRate[j] - bias_[j]) * dt;
    delta_ = delta_ * RigidTransform::fromRodrigues(increment);
    elapsed_ += dt;
}

bool GyroBiasTracker::observe(Quaterniond orientation) {
    auto current = RigidTransform::fromQuaternion(orientation);
    bool updated = false;
    if (previous_ && elapsed_ > 0) {
        // 比较同一区间的相对旋转，避免把绝对姿态修正累积进零偏。
        auto visual = previous_->inverse() * current;
        auto error = (visual.inverse() * delta_).rotationVector();
        if (std::hypot(error[0], error[1], error[2]) <= options_.maxRateError * elapsed_) {
            double weight = -std::expm1(-elapsed_ / options_.timeConstant);
            Vec3d change;
            for (int j = 0; j < 3; ++j)
                change[j] = bias_[j] - initial_[j] + weight * (error[j] / elapsed_);
            double length = std::hypot(change[0], change[1], change[2]);
            double scale = length > options_.maxAdjustment ? options_.maxAdjustment / length : 1;
            for (int j = 0; j < 3; ++j)
                bias_[j] = initial_[j] + scale * change[j];
            updated = true;
        }
    }
    previous_ = current;
    elapsed_ = 0;
    delta_ = {};
    return updated;
}

namespace {
using Rotation = RigidTransform;

void validateGyro(const std::vector<GyroSample> &gyro) {
    MYCV_ASSERT(gyro.size() >= 2);
    double last = -std::numeric_limits<double>::infinity();
    for (auto &g : gyro) {
        MYCV_ASSERT(std::isfinite(g.time) && g.time > last);
        for (double x : g.rate.val)
            MYCV_ASSERT(std::isfinite(x));
        last = g.time;
    }
}

void validatePoses(const std::vector<CameraPoseSample> &camera) {
    MYCV_ASSERT(camera.size() >= 4);
    double last = -std::numeric_limits<double>::infinity();
    for (auto &f : camera) {
        MYCV_ASSERT(std::isfinite(f.time) && f.time > last);
        last = f.time;
    }
}

void validate(const std::vector<GyroSample> &gyro, const std::vector<AttitudeSample> &camera) {
    validateGyro(gyro);
    MYCV_ASSERT(!camera.empty());
    double last = -std::numeric_limits<double>::infinity();
    for (auto &c : camera) {
        MYCV_ASSERT(std::isfinite(c.time) && c.time > last);
        Rotation::fromQuaternion(c.orientation);
        last = c.time;
    }
}

// 在陀螺仪采样点和相机观测时刻分段。每段使用线性插值的中点角速度。
struct Integrator {
    const std::vector<GyroSample> &gyro;
    double time;
    Vec3d bias{};
    size_t next = 1;
    GyroBiasTracker *tracker = nullptr;

    Rotation advance(double end, Rotation pose) {
        MYCV_ASSERT(end >= time && end <= gyro.back().time);
        while (time < end) {
            while (gyro[next].time <= time)
                ++next;
            auto &a = gyro[next - 1];
            auto &b = gyro[next];
            double stop = std::min(end, b.time), dt = stop - time;
            double u = ((time - a.time) + dt * .5) / (b.time - a.time);
            Vec3d mean, delta;
            for (int j = 0; j < 3; ++j) {
                mean[j] = (1 - u) * a.rate[j] + u * b.rate[j];
                delta[j] = (mean[j] - bias[j]) * dt;
            }
            if (tracker) tracker->integrate(mean, dt);
            pose = pose * Rotation::fromRodrigues(delta);
            time = stop;
        }
        return pose;
    }
};
// 每个区间独立从前一视觉姿态积分，避免单个坏观测污染后续整条轨迹。
template <class Visit>
bool residuals(const std::vector<GyroSample> &gyro, const std::vector<AttitudeSample> &camera,
               const AttitudeCalibration &c, Visit visit, const Rotation *mount = nullptr) {
    double start = c.imuTime(camera.front().time);
    if (!(c.drift > -1 && start >= gyro.front().time &&
          c.imuTime(camera.back().time) <= gyro.back().time))
        return false;
    Integrator imu{gyro, start, c.bias};
    auto orientation = [&](size_t i) {
        auto pose = Rotation::fromQuaternion(camera[i].orientation);
        return mount ? pose * *mount : pose;
    };
    auto previous = orientation(0);
    for (size_t i = 1; i < camera.size(); ++i) {
        double end = c.imuTime(camera[i].time);
        if (!(end > imu.time)) return false;
        auto predicted = imu.advance(end, previous);
        auto measured = orientation(i);
        auto error = (predicted.inverse() * measured).rotationVector();
        for (double &v : error.val)
            v /= camera[i].time - camera[i - 1].time;
        visit(i - 1, error);
        previous = measured;
    }
    return true;
}
} // namespace

std::optional<MountingRotation>
calibrateMountingRotation(const std::vector<GyroSample> &gyro,
                          const std::vector<CameraPoseSample> &camera,
                          const AttitudeCalibration &calibration) {
    validateGyro(gyro);
    MYCV_ASSERT(camera.size() >= 3);
    MYCV_ASSERT(calibration.drift > -1 && std::isfinite(calibration.drift));
    for (double b : calibration.bias.val)
        MYCV_ASSERT(std::isfinite(b));
    double first = calibration.imuTime(camera.front().time);
    MYCV_ASSERT(first >= gyro.front().time &&
                calibration.imuTime(camera.back().time) <= gyro.back().time);
    Integrator imu{gyro, first, calibration.bias};
    struct Pair {
        Vec3d body, camera;
        double weight;
    };
    constexpr double scale = .01; // Cauchy 权重的角度尺度，rad
    std::vector<Pair> pairs;
    pairs.reserve(camera.size() - 1);
    auto previous = Rotation(camera.front().worldToCamera.rotation());
    for (size_t i = 1; i < camera.size(); ++i) {
        double end = calibration.imuTime(camera[i].time);
        MYCV_ASSERT(end > imu.time && end <= gyro.back().time);
        auto current = Rotation(camera[i].worldToCamera.rotation());
        auto body = imu.advance(end, {}).rotationVector();
        auto visual = (previous * current.inverse()).rotationVector();
        previous = current;
        double a = std::hypot(body[0], body[1], body[2]);
        double b = std::hypot(visual[0], visual[1], visual[2]);
        // 接近半周时旋转向量符号不稳定。两侧转角差是旋转残差的下界。
        if (std::min(a, b) < 1e-6 || std::max(a, b) >= std::acos(-1.) - 1e-4) continue;
        double d = (a - b) / scale;
        pairs.push_back({body, visual, 1 / (1 + d * d)});
    }
    if (pairs.size() < 2) return std::nullopt;

    // 相机相对旋转 = X * 本体相对旋转 * Xᵀ，取对数得到 v_camera = X * v_body。
    Rotation mount;
    for (int pass = 0; pass < 5; ++pass) {
        Mat cross = Mat::zeros(3, 3, F64C1);
        for (auto &p : pairs)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    cross.at<double>(j, k) += p.weight * p.camera[j] * p.body[k];
        Mat w, u, vt;
        svd(cross, w, u, vt);
        if (w.at<double>(1, 0) <= 1e-4 * w.at<double>(0, 0)) return std::nullopt;
        if (determinant(u) * determinant(vt) < 0)
            for (int j = 0; j < 3; ++j)
                u.at<double>(j, 2) *= -1;
        Matx33d r{};
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                for (int l = 0; l < 3; ++l)
                    r(j, k) += u.at<double>(j, l) * vt.at<double>(l, k);
        mount = Rotation(r);
        if (pass == 4) break;
        for (auto &p : pairs) {
            auto predicted = mount.transformDirection(p.body);
            double squared = 0;
            for (int j = 0; j < 3; ++j) {
                double d = predicted[j] - p.camera[j];
                squared += d * d;
            }
            p.weight = 1 / (1 + squared / (scale * scale));
        }
    }
    double sum = 0;
    for (auto &p : pairs) {
        auto predicted = Rotation::fromRodrigues(mount.transformDirection(p.body));
        auto visual = Rotation::fromRodrigues(p.camera);
        auto error = (predicted.inverse() * visual).rotationVector();
        for (double v : error.val)
            sum += v * v;
    }
    return MountingRotation{mount, std::sqrt(sum / pairs.size()), pairs.size()};
}

std::optional<double> estimateTimeOffset(const std::vector<GyroSample> &gyro,
                                         const std::vector<AttitudeSample> &camera,
                                         double stepSeconds, int steps) {
    validate(gyro, camera);
    MYCV_ASSERT(camera.size() >= 2 && steps > 0 && stepSeconds > 0);
    MYCV_ASSERT(camera.front().time - steps * stepSeconds >= gyro.front().time &&
                camera.back().time + steps * stepSeconds <= gyro.back().time);
    double best = std::numeric_limits<double>::infinity(), second = best, offset = 0;
    for (int64_t k = -int64_t(steps); k <= steps; ++k) {
        double shift = k * stepSeconds;
        double sum = 0;
        auto accumulate = [&](size_t, Vec3d e) {
            for (double v : e.val)
                sum += v * v;
        };
        if (!residuals(gyro, camera, {0, shift}, accumulate)) return std::nullopt;
        double cost = sum / (camera.size() - 1);
        if (cost < best) {
            second = best;
            best = cost;
            offset = shift;
        } else
            second = std::min(second, cost);
    }
    if (second - best <= 1e-14) return std::nullopt;
    return offset;
}

namespace {
// 已对齐的姿态只优化 5 个时钟与零偏参数，原始相机姿态另加 3 个旋转增量。
template <int N>
std::optional<AttitudeCalibration> refineAttitude(const std::vector<GyroSample> &gyro,
                                                  const std::vector<AttitudeSample> &camera,
                                                  AttitudeCalibration c, Rotation *mount) {
    double span = camera.back().time - c.reference;
    // 将漂移参数表示为整个标定区间累积的秒数，避免量纲随时长剧烈变化。
    std::vector<Vec3d> error(camera.size() - 1), jac[N];
    for (auto &column : jac)
        column.resize(error.size());
    constexpr double h = 1e-6;
    for (int iteration = 0; iteration < 20; ++iteration) {
        auto store = [&](size_t i, Vec3d e) { error[i] = e; };
        if (!residuals(gyro, camera, c, store, mount)) return std::nullopt;
        for (int j = 0; j < N; ++j) {
            auto perturbed = c;
            Rotation rotated;
            const Rotation *trial = mount;
            if (j == 0)
                perturbed.offset += h;
            else if (j == 1)
                perturbed.drift += h / span;
            else if (j < 5)
                perturbed.bias[j - 2] += h;
            else if constexpr (N == 8) {
                Vec3d delta{};
                delta[j - 5] = h;
                rotated = *mount * Rotation::fromRodrigues(delta);
                trial = &rotated;
            }
            auto differentiate = [&](size_t i, Vec3d e) {
                for (int k = 0; k < 3; ++k)
                    jac[j][i][k] = (e[k] - error[i][k]) / h;
            };
            if (!residuals(gyro, camera, perturbed, differentiate, trial)) return std::nullopt;
        }
        Mat normal = Mat::zeros(N, N, F64C1), rhs = Mat::zeros(N, 1, F64C1), step;
        for (size_t i = 0; i < error.size(); ++i) {
            auto e = error[i];
            // Cauchy 权重，特征角速度误差 0.1 rad/s。
            double weight = 1 / (1 + 100 * (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]));
            for (int j = 0; j < N; ++j)
                for (int k = 0; k < 3; ++k) {
                    double w = weight * jac[j][i][k];
                    rhs.at<double>(j, 0) -= w * e[k];
                    for (int l = 0; l < N; ++l)
                        normal.at<double>(j, l) += w * jac[l][i][k];
                }
        }
        Mat values, u, vt;
        svd(normal, values, u, vt);
        if (values.at<double>(N - 1, 0) <= 1e-9 * values.at<double>(0, 0) ||
            !solve(normal, rhs, step))
            return std::nullopt;
        double largest = 0;
        for (int j = 0; j < N; ++j)
            largest = std::max(largest, std::abs(step.at<double>(j, 0)));
        if (largest < 1e-8) return c;
        c.offset += step.at<double>(0, 0);
        c.drift += step.at<double>(1, 0) / span;
        for (int j = 0; j < 3; ++j)
            c.bias[j] += step.at<double>(j + 2, 0);
        if constexpr (N == 8) {
            Vec3d delta;
            for (int j = 0; j < 3; ++j)
                delta[j] = step.at<double>(j + 5, 0);
            *mount = *mount * Rotation::fromRodrigues(delta);
        }
    }
    return std::nullopt;
}

} // namespace

std::optional<AttitudeCalibration> calibrateAttitude(const std::vector<GyroSample> &gyro,
                                                     const std::vector<AttitudeSample> &camera,
                                                     double initialOffset) {
    validate(gyro, camera);
    MYCV_ASSERT(camera.size() >= 4 && std::isfinite(initialOffset));
    AttitudeCalibration c{camera.front().time, initialOffset};
    return refineAttitude<5>(gyro, camera, c, nullptr);
}

std::optional<JointAttitudeCalibration>
calibrateCameraImu(const std::vector<GyroSample> &gyro, const std::vector<CameraPoseSample> &camera,
                   double initialOffset) {
    validateGyro(gyro);
    validatePoses(camera);
    MYCV_ASSERT(std::isfinite(initialOffset));
    AttitudeCalibration initial{camera.front().time, initialOffset};
    if (initial.imuTime(camera.front().time) < gyro.front().time ||
        initial.imuTime(camera.back().time) > gyro.back().time)
        return std::nullopt;
    auto seed = calibrateMountingRotation(gyro, camera, initial);
    if (!seed) return std::nullopt;
    std::vector<AttitudeSample> cameraToWorld;
    cameraToWorld.reserve(camera.size());
    for (auto &f : camera)
        cameraToWorld.push_back(
            {f.time, Rotation(f.worldToCamera.rotation()).inverse().quaternion()});
    auto mount = seed->imuToCamera;
    auto fit = refineAttitude<8>(gyro, cameraToWorld, initial, &mount);
    if (!fit) return std::nullopt;
    return JointAttitudeCalibration{mount, *fit};
}

CameraImuSearchResult searchCameraImu(const std::vector<GyroSample> &gyro,
                                      const std::vector<CameraPoseSample> &camera,
                                      CameraImuSearchOptions options) {
    validateGyro(gyro);
    validatePoses(camera);
    MYCV_ASSERT(options.steps > 0 && options.stepSeconds > 0);
    double radius = options.steps * options.stepSeconds;
    double lower = options.center - radius, upper = options.center + radius;
    MYCV_ASSERT(std::isfinite(lower) && std::isfinite(upper) && lower < upper);
    auto frames = camera;
    if (options.uniformCameraRate) {
        // 用相对时间拟合等间隔帧序列，避免大纪元时间戳直接参与求和。
        double origin = camera.front().time, mid = .5 * (frames.size() - 1);
        double mean = 0, xx = 0, xy = 0;
        for (size_t i = 0; i < frames.size(); ++i) {
            double x = double(i) - mid, y = camera[i].time - origin;
            mean += y;
            xx += x * x;
            xy += x * y;
        }
        for (size_t i = 0; i < frames.size(); ++i)
            frames[i].time = origin + (mean / frames.size() + (double(i) - mid) * (xy / xx));
        validatePoses(frames);
    }
    std::vector<AttitudeSample> cameraToWorld;
    std::vector<double> angles;
    for (size_t i = 0; i < frames.size(); ++i) {
        auto pose = Rotation(frames[i].worldToCamera.rotation());
        if (i) {
            auto delta = Rotation(frames[i - 1].worldToCamera.rotation()) * pose.inverse();
            auto v = delta.rotationVector();
            angles.push_back(std::hypot(v[0], v[1], v[2]));
        }
        cameraToWorld.push_back({frames[i].time, pose.inverse().quaternion()});
    }

    // 相似变换不改变旋转角，粗筛时无需猜测安装旋转。
    struct Candidate {
        double offset, cost;
    };
    std::vector<Candidate> grid;
    for (int64_t k = -int64_t(options.steps); k <= options.steps; ++k) {
        double offset = options.center + k * options.stepSeconds;
        double start = frames.front().time + offset;
        if (start < gyro.front().time || frames.back().time + offset > gyro.back().time) continue;
        Integrator imu{gyro, start};
        double cost = 0;
        for (size_t i = 1; i < frames.size(); ++i) {
            auto v = imu.advance(frames[i].time + offset, {}).rotationVector();
            double dt = frames[i].time - frames[i - 1].time;
            double d = (std::hypot(v[0], v[1], v[2]) - angles[i - 1]) / dt;
            cost += std::log1p(100 * d * d);
        }
        grid.push_back({offset, cost});
    }
    std::vector<Candidate> seeds;
    for (size_t i = 0; i < grid.size(); ++i) {
        if (i && grid[i - 1].cost < grid[i].cost) continue;
        if (i + 1 < grid.size() && grid[i + 1].cost < grid[i].cost) continue;
        seeds.push_back(grid[i]);
    }
    std::sort(seeds.begin(), seeds.end(), [](auto a, auto b) { return a.cost < b.cost; });
    struct Solution {
        JointAttitudeCalibration fit;
        double cost;
    };
    std::vector<Solution> solutions;
    for (size_t i = 0; i < std::min<size_t>(seeds.size(), 8); ++i) {
        auto fit = calibrateCameraImu(gyro, frames, seeds[i].offset);
        if (!fit) continue;
        auto &c = fit->clockAndBias;
        double offset = c.offset + (camera.front().time - c.reference) * c.drift;
        if (offset < lower || offset > upper) continue;
        double cost = 0;
        auto score = [&](size_t, Vec3d v) {
            cost += std::log1p(100 * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
        };
        if (!residuals(gyro, cameraToWorld, c, score, &fit->imuToCamera)) continue;
        fit->clockAndBias.reference = camera.front().time;
        fit->clockAndBias.offset = offset;
        solutions.push_back({*fit, cost / angles.size()});
    }
    using Status = CameraImuSearchStatus;
    if (solutions.empty()) return {Status::NoFit, {}};
    std::sort(solutions.begin(), solutions.end(), [](auto &a, auto &b) { return a.cost < b.cost; });
    const auto &best = solutions.front();
    for (auto &s : solutions) {
        if (s.cost > best.cost * 1.05 + 1e-10) break;
        if (std::abs(s.fit.clockAndBias.offset - best.fit.clockAndBias.offset) >=
            options.stepSeconds)
            return {Status::Ambiguous, {}};
    }
    return {Status::Success, best.fit};
}

std::vector<AttitudeSample> fuseAttitude(const std::vector<GyroSample> &gyro,
                                         const std::vector<AttitudeSample> &camera, double offset,
                                         double gain) {
    return fuseAttitude(gyro, camera, AttitudeCalibration{0, offset}, gain, std::acos(-1.));
}

namespace {
double rotationAngle(const Rotation &r) {
    auto v = r.rotationVector();
    return std::hypot(v[0], v[1], v[2]);
}

struct RecoveryState {
    const AttitudeRecovery *options;
    double previous;
    bool pending = false;
    int count = 0;
    Rotation anchor{};

    bool accept(double time, const Rotation &pose, const Rotation &observed, bool rejected) {
        if (!options) return !rejected;
        if (time - previous >= options->gapSeconds) {
            pending = true;
            count = 0;
        }
        previous = time;
        if (!rejected) {
            pending = false;
            return true;
        }
        if (!pending) return false;
        // 同一段本体系旋转会同时右乘预测与观测，左侧的世界系修正保持不变。
        auto correction = observed * pose.inverse();
        if (options->maxRealignment < std::acos(-1.) &&
            rotationAngle(correction) > options->maxRealignment) {
            count = 0;
            return false;
        }
        if (!count || rotationAngle(anchor.inverse() * correction) > options->maxSpread) {
            anchor = correction;
            count = 0;
        }
        if (++count < options->confirmations) return false;
        pending = false;
        return true;
    }
};

std::vector<AttitudeSample> replayAttitude(const std::vector<GyroSample> &gyro,
                                           const std::vector<AttitudeSample> &camera,
                                           const AttitudeCalibration &calibration, double gain,
                                           double maxError, const AttitudeRecovery *recovery,
                                           GyroBiasTracker *tracker = nullptr) {
    validate(gyro, camera);
    MYCV_ASSERT(gain >= 0 && gain <= 1 && maxError >= 0 && std::isfinite(maxError));
    MYCV_ASSERT(calibration.drift > -1 && std::isfinite(calibration.drift));
    for (double b : calibration.bias.val)
        MYCV_ASSERT(std::isfinite(b));
    double first = calibration.imuTime(camera.front().time);
    MYCV_ASSERT(first >= gyro.front().time &&
                calibration.imuTime(camera.back().time) <= gyro.back().time);
    if (recovery) {
        MYCV_ASSERT(recovery->gapSeconds > 0 && std::isfinite(recovery->gapSeconds));
        MYCV_ASSERT(recovery->confirmations >= 2);
        MYCV_ASSERT(recovery->maxRealignment >= 0 && recovery->maxRealignment <= std::acos(-1.));
        MYCV_ASSERT(recovery->maxSpread >= 0 && recovery->maxSpread < std::acos(-1.));
    }
    RecoveryState state{recovery, first};
    Integrator imu{gyro, first, calibration.bias};
    if (tracker && gain > 0) {
        imu.tracker = tracker;
        tracker->observe(camera.front().orientation);
    }
    auto pose = Rotation::fromQuaternion(camera.front().orientation);
    std::vector<AttitudeSample> result{{imu.time, pose.quaternion()}};
    size_t i = 1;
    for (auto &g : gyro) {
        if (g.time <= imu.time) continue;
        while (gain > 0 && i < camera.size() && calibration.imuTime(camera[i].time) <= g.time) {
            pose = imu.advance(calibration.imuTime(camera[i].time), pose);
            auto observed = Rotation::fromQuaternion(camera[i++].orientation);
            auto correction = (pose.inverse() * observed).rotationVector();
            bool rejected = maxError < std::acos(-1.) &&
                            std::hypot(correction[0], correction[1], correction[2]) > maxError;
            bool gap = recovery && imu.time - state.previous >= recovery->gapSeconds;
            bool accepted = state.accept(imu.time, pose, observed, rejected);
            if (tracker) {
                if (rejected || gap) tracker->interrupt();
                if (accepted) tracker->observe(camera[i - 1].orientation);
                imu.bias = tracker->bias();
            }
            if (!accepted) continue;
            if (rejected || gain == 1) {
                pose = observed;
                continue;
            }
            for (double &v : correction.val)
                v *= gain;
            pose = pose * Rotation::fromRodrigues(correction);
        }
        pose = imu.advance(g.time, pose);
        result.push_back({g.time, pose.quaternion()});
        pose = Rotation::fromQuaternion(result.back().orientation);
    }
    return result;
}
} // namespace

std::vector<AttitudeSample> fuseAttitude(const std::vector<GyroSample> &gyro,
                                         const std::vector<AttitudeSample> &camera,
                                         const AttitudeCalibration &calibration, double gain,
                                         double maxError) {
    return replayAttitude(gyro, camera, calibration, gain, maxError, nullptr);
}

std::vector<AttitudeSample> fuseAttitude(const std::vector<GyroSample> &gyro,
                                         const std::vector<AttitudeSample> &camera,
                                         const AttitudeCalibration &calibration, double gain,
                                         double maxError, AttitudeRecovery recovery) {
    return replayAttitude(gyro, camera, calibration, gain, maxError, &recovery);
}

AdaptiveAttitude fuseAdaptiveAttitude(const std::vector<GyroSample> &gyro,
                                      const std::vector<AttitudeSample> &camera,
                                      const AttitudeCalibration &calibration, double gain,
                                      double maxError, AttitudeRecovery recovery,
                                      GyroBiasOptions options) {
    GyroBiasTracker tracker(calibration.bias, options);
    auto path = replayAttitude(gyro, camera, calibration, gain, maxError, &recovery, &tracker);
    return {std::move(path), tracker.bias()};
}
} // namespace mycv
