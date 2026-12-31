#pragma once
#include <mycv/perception/work_plane.hpp>

namespace mycv {
// 基座系笛卡尔平移。长度单位由应用统一，时间为同一单调时钟的秒数。
struct ArmLimits {
    Vec3d lower, upper;
    double maxSpeed = 0;
};

struct ArmFeedback {
    Vec3d position;
    double timestamp = 0;
};

struct VelocityCommand {
    Vec3d velocity;
    double expiresAt = 0;
};

// 适配器返回 false 表示通信或执行失败。接收端须自行执行指令到期停止。
class ArmPort {
  public:
    virtual ~ArmPort() = default;
    virtual bool read(ArmFeedback &feedback) noexcept = 0;
    virtual bool send(const VelocityCommand &command) noexcept = 0;
    virtual bool stop() noexcept = 0;
};

struct ServoOptions {
    ArmLimits limits;
    Vec3d offset{}; // 基座系中末端相对目标的期望偏移
    double gain = 4; // 比例增益，1/s
    double tolerance = 0; // 位置死区
    double maxAge = .1; // 观测及反馈最大年龄
    double commandLifetime = .04;
    double maxAcceleration = 0; // 速度向量变化率上限，0 关闭
    double predictionLead = 0; // 补偿观测年龄后再前瞻的秒数，0 关闭预测
};

enum class ServoStatus {
    Following,
    Settled,
    Lost,
    Invalid,
    Stale,
    OutOfOrder,
    Outside,
    ReadFailed,
    SendFailed,
    StopFailed,
    Fault
};

struct ServoReport {
    ServoStatus status;
    std::optional<VelocityCommand> command; // 仅发送成功时存在
};

class PositionServo {
  public:
    explicit PositionServo(ServoOptions options);
    // target 必须已在基座系表达。每次调用消费一个新的观测。
    ServoReport step(ArmPort &arm, const PlaneResult &target, double now);
    bool faulted() const { return fault_; }
    // 清除通信故障前先确认停止。保留时间水位，拒绝旧观测。
    bool reset(ArmPort &arm);

  private:
    ServoOptions options_;
    std::optional<double> lastTime_, lastObservation_, lastFeedback_;
    std::optional<Vec3d> previousGoal_;
    Vec3d targetVelocity_{};
    std::optional<VelocityCommand> previousCommand_;
    void clearMotion();
    bool fault_ = false;
};

// 固定姿态，acceleration 为 0 时速度瞬时响应。advance 接受绝对仿真时间。
class SimulatedArm final : public ArmPort {
  public:
    SimulatedArm(ArmLimits limits, Vec3d initial, double start = 0, double acceleration = 0);
    void advance(double now);
    bool read(ArmFeedback &feedback) noexcept override;
    bool send(const VelocityCommand &command) noexcept override;
    bool stop() noexcept override;
    Vec3d velocity() const { return velocity_; }
    Vec3d position() const { return state_.position; }

  private:
    void move(Vec3d desired, double dt) noexcept;
    double acceleration_;
    Vec3d velocity_{};
    ArmLimits limits_;
    ArmFeedback state_, start_;
    std::optional<VelocityCommand> active_;
};
} // namespace mycv
