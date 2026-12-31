#pragma once
#include <cstddef>
#include <mycv/calib3d/rigid.hpp>
#include <optional>
#include <vector>

namespace mycv {
struct GyroSample {
    double time; // 秒，严格递增
    Vec3d rate; // IMU 本体系角速度，rad/s
};

struct AttitudeSample {
    double time; // 秒，严格递增
    Quaterniond orientation; // IMU 本体系到世界系，已应用相机安装外参
};

// 将 PnP 的世界到相机位姿转换为 IMU 到世界的姿态。仅使用旋转，保留相机时间。
AttitudeSample imuAttitudeFromCamera(double cameraTime, const RigidTransform &worldToCamera,
                                     const RigidTransform &imuToCamera);

// IMU 时间 = 相机时间 + offset。搜索 [-steps, steps] * stepSeconds。
// 所有候选都须被陀螺仪序列覆盖。最优值不唯一时返回空。
std::optional<double> estimateTimeOffset(const std::vector<GyroSample> &gyro,
                                         const std::vector<AttitudeSample> &camera,
                                         double stepSeconds, int steps);

// 首个对齐的视觉姿态初始化，其后输出每个严格晚于它的 IMU 采样点。
// gain 在 [0,1]，0 为纯积分，1 表示在视觉时刻完全采用观测。
std::vector<AttitudeSample> fuseAttitude(const std::vector<GyroSample> &gyro,
                                         const std::vector<AttitudeSample> &camera, double offset,
                                         double gain);

// IMU 时间 = 相机时间 + offset + (相机时间 - reference) * drift。
// drift 为秒/秒，bias 为需从陀螺仪读数中减去的三轴常量 (rad/s)。
struct AttitudeCalibration {
    double reference = 0, offset = 0, drift = 0;
    Vec3d bias{};
    double imuTime(double t) const { return t + (offset + (t - reference) * drift); }
};

struct CameraPoseSample {
    double time; // 相机时间，秒
    RigidTransform worldToCamera; // PnP 方向，忽略平移
};

struct MountingRotation {
    RigidTransform imuToCamera; // 只估计旋转，平移为零
    double rmsRadians; // 参与拟合的相邻区间的未加权旋转残差 RMS
    std::size_t intervals;
};

// 需至少三帧和两个非平行的旋转轴。默认时钟已对齐，陀螺仪已扣除零偏。
// 单轴、静止或有效旋转不足时返回空。相邻帧间的转角应小于 π。
std::optional<MountingRotation>
calibrateMountingRotation(const std::vector<GyroSample> &gyro,
                          const std::vector<CameraPoseSample> &camera,
                          const AttitudeCalibration &calibration = {});

struct JointAttitudeCalibration {
    RigidTransform imuToCamera; // IMU 到相机的旋转，平移为零
    AttitudeCalibration clockAndBias;
};

// 从原始 PnP 位姿和陀螺仪联合拟合安装旋转、时差、漂移和零偏。
// 至少四帧，需变速多轴运动，IMU 两端预留时间。初始时差单位为秒。
// 初值覆盖不足、退化或迭代未收敛时返回空。
std::optional<JointAttitudeCalibration>
calibrateCameraImu(const std::vector<GyroSample> &gyro, const std::vector<CameraPoseSample> &camera,
                   double initialOffset = 0);

struct CameraImuSearchOptions {
    double center = 0; // 秒，搜索 center ± steps * stepSeconds
    double stepSeconds = .02;
    int steps = 75;
    bool uniformCameraRate = false; // 仅限恒定帧率且无丢帧，按帧序号拟合时间戳
};

enum class CameraImuSearchStatus { Success, Ambiguous, NoFit };

struct CameraImuSearchResult {
    CameraImuSearchStatus status;
    std::optional<JointAttitudeCalibration> fit; // 仅 Success 有值
};

// 按相对转角粗搜索，再精化多个局部最优值。覆盖不足的网格点跳过。
CameraImuSearchResult searchCameraImu(const std::vector<GyroSample> &gyro,
                                      const std::vector<CameraPoseSample> &camera,
                                      CameraImuSearchOptions options = {});

// 从近似时差开始局部拟合。需变速运动并在两端预留 IMU 样本。
// reference 取第一帧相机时刻。退化、越界或未收敛时返回空。
std::optional<AttitudeCalibration> calibrateAttitude(const std::vector<GyroSample> &gyro,
                                                     const std::vector<AttitudeSample> &camera,
                                                     double initialOffset = 0);

// 首帧用于初始化。之后相对预测的旋转角超过 maxError (rad) 时跳过该次修正。
std::vector<AttitudeSample> fuseAttitude(const std::vector<GyroSample> &gyro,
                                         const std::vector<AttitudeSample> &camera,
                                         const AttitudeCalibration &calibration, double gain,
                                         double maxError);

// 长时间无视觉观测后，连续多帧的世界系修正一致才重新采用视觉姿态。
struct AttitudeRecovery {
    double gapSeconds = 1;
    int confirmations = 3;
    double maxSpread = .03; // 与本组首个修正的最大夹角，rad
    double maxRealignment = 3.141592653589793; // 多帧重置允许的最大角度，rad
};

std::vector<AttitudeSample> fuseAttitude(const std::vector<GyroSample> &gyro,
                                         const std::vector<AttitudeSample> &camera,
                                         const AttitudeCalibration &calibration, double gain,
                                         double maxError, AttitudeRecovery recovery);

// 在线零偏估计。按时间顺序输入已对齐的陀螺仪区间与视觉姿态，
// 区间须在视觉时刻拆分。初始值可使用离线标定的 bias。
struct GyroBiasOptions {
    double timeConstant = 1; // 秒，指数平滑时间常数
    double maxInterval = .25; // 秒，超过此间隔重新建立视觉参考
    double maxRateError = .5; // rad/s，拒绝过大的区间角速度残差
    double maxAdjustment = .1; // rad/s，相对初始零偏的最大修正模长
};

class GyroBiasTracker {
  public:
    explicit GyroBiasTracker(Vec3d initial = {}, GyroBiasOptions options = {});
    // 平均角速度为未扣除零偏的本体系读数，dt 单位为秒。
    void integrate(Vec3d meanRate, double dt);
    // 只提交通过筛选的观测。返回本次是否更新了零偏。
    bool observe(Quaterniond orientation);
    void interrupt(); // 丢弃尚未完成的区间，保留零偏
    Vec3d bias() const { return bias_; }

  private:
    GyroBiasOptions options_;
    Vec3d initial_, bias_;
    double elapsed_ = 0;
    std::optional<RigidTransform> previous_;
    RigidTransform delta_;
};

// 每次回放从 calibration.bias 开始。返回各 IMU 时刻的姿态及最终零偏。
struct AdaptiveAttitude {
    std::vector<AttitudeSample> path;
    Vec3d bias;
};

AdaptiveAttitude fuseAdaptiveAttitude(const std::vector<GyroSample> &gyro,
                                      const std::vector<AttitudeSample> &camera,
                                      const AttitudeCalibration &calibration, double gain,
                                      double maxError, AttitudeRecovery recovery = {},
                                      GyroBiasOptions options = {});
} // namespace mycv
