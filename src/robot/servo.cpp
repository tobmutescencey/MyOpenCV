#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/robot/servo.hpp>

namespace mycv {
namespace {
bool finite(Vec3d p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

double norm(Vec3d v) { return std::hypot(v[0], v[1], v[2]); }

void validate(const ArmLimits &limits) {
    MYCV_ASSERT(finite(limits.lower) && finite(limits.upper));
    for (int i = 0; i < 3; ++i) MYCV_ASSERT(limits.lower[i] <= limits.upper[i]);
    MYCV_ASSERT(limits.maxSpeed > 0 && std::isfinite(limits.maxSpeed));
}

bool inside(const ArmLimits &limits, Vec3d p) {
    for (int i = 0; i < 3; ++i)
        if (!(p[i] >= limits.lower[i] && p[i] <= limits.upper[i])) return false;
    return true;
}

Vec3d integrate(Vec3d position, Vec3d velocity, double duration) {
    for (int i = 0; i < 3; ++i) position[i] += velocity[i] * duration;
    return position;
}
} // namespace

PositionServo::PositionServo(ServoOptions options) : options_(options) {
    validate(options.limits);
    MYCV_ASSERT(finite(options.offset));
    MYCV_ASSERT(options.gain > 0 && std::isfinite(options.gain));
    MYCV_ASSERT(options.tolerance >= 0 && std::isfinite(options.tolerance));
    MYCV_ASSERT(options.maxAge > 0 && std::isfinite(options.maxAge));
    MYCV_ASSERT(options.commandLifetime > 0 && std::isfinite(options.commandLifetime));
    MYCV_ASSERT(options.maxAcceleration >= 0 && std::isfinite(options.maxAcceleration));
    MYCV_ASSERT(options.predictionLead >= 0 && std::isfinite(options.predictionLead));
}

void PositionServo::clearMotion() {
    previousGoal_.reset();
    targetVelocity_ = {};
    previousCommand_.reset();
}

bool PositionServo::reset(ArmPort &arm) {
    clearMotion();
    fault_ = !arm.stop();
    return !fault_;
}

ServoReport PositionServo::step(ArmPort &arm, const PlaneResult &target, double now) {
    using S = ServoStatus;
    auto halt = [&](S status) -> ServoReport {
        if (status != S::Settled) clearMotion();
        previousCommand_.reset();
        if (!arm.stop()) status = S::StopFailed;
        if (status == S::ReadFailed || status == S::SendFailed || status == S::StopFailed)
            fault_ = true;
        return {status, {}};
    };
    if (fault_) return halt(S::Fault);
    if (!std::isfinite(now)) return halt(S::Invalid);
    if (lastTime_ && now <= *lastTime_) return halt(S::OutOfOrder);
    double dt = lastTime_ ? now - *lastTime_ : 0;
    lastTime_ = now;
    if (!target.timestamp || !std::isfinite(*target.timestamp) || *target.timestamp > now)
        return halt(S::Invalid);
    double stamp = *target.timestamp;
    if (lastObservation_ && stamp <= *lastObservation_) return halt(S::OutOfOrder);
    double interval = lastObservation_ ? stamp - *lastObservation_ : 0;
    lastObservation_ = stamp;
    if (!target.valid()) return halt(S::Lost);
    const auto &o = options_;
    if (now - stamp >= o.maxAge) return halt(S::Stale);
    Vec3d goal = *target.point;
    for (int i = 0; i < 3; ++i) goal[i] += o.offset[i];
    if (!finite(goal)) return halt(S::Invalid);
    if (!inside(o.limits, goal)) return halt(S::Outside);

    ArmFeedback feedback{};
    if (!arm.read(feedback)) return halt(S::ReadFailed);
    if (!finite(feedback.position) || !std::isfinite(feedback.timestamp) || feedback.timestamp > now)
        return halt(S::Invalid);
    if (lastFeedback_ && feedback.timestamp < *lastFeedback_) return halt(S::OutOfOrder);
    lastFeedback_ = feedback.timestamp;
    if (now - feedback.timestamp >= o.maxAge) return halt(S::Stale);
    if (!inside(o.limits, feedback.position)) return halt(S::Outside);
    if (o.predictionLead > 0) {
        // 按曝光间隔估速，低通抑制像素量化噪声。长间断后重新建模。
        Vec3d measured = goal;
        if (previousGoal_ && interval < o.maxAge) {
            double alpha = interval / (.08 + interval);
            for (int i = 0; i < 3; ++i) {
                double rate = (goal[i] - (*previousGoal_)[i]) / interval;
                targetVelocity_[i] += alpha * (rate - targetVelocity_[i]);
            }
            double speed = norm(targetVelocity_);
            if (!std::isfinite(speed)) return halt(S::Invalid);
            if (speed > o.limits.maxSpeed)
                for (int i = 0; i < 3; ++i) targetVelocity_[i] *= o.limits.maxSpeed / speed;
            goal = integrate(goal, targetVelocity_, now - stamp + o.predictionLead);
            if (!finite(goal)) return halt(S::Invalid);
            if (!inside(o.limits, goal)) return halt(S::Outside);
        } else {
            targetVelocity_ = {};
        }
        previousGoal_ = measured;
    }
    Vec3d error;
    for (int i = 0; i < 3; ++i) error[i] = goal[i] - feedback.position[i];
    double distance = norm(error);
    if (!std::isfinite(distance)) return halt(S::Invalid);
    bool settled = distance <= o.tolerance;

    // 指令不跨越观测、反馈或自身的有效期。限制步长，避免理想模型越过目标。
    double end = std::min({now + o.commandLifetime, stamp + o.maxAge, feedback.timestamp + o.maxAge});
    if (!std::isfinite(end) || end <= now) return halt(S::Invalid);
    // 向内留出浮点舍入余量，避免限速后的向量在接收端略超上限。
    double cap = o.limits.maxSpeed * (1 - 8 * std::numeric_limits<double>::epsilon());
    double scale = settled ? 0 : std::min({o.gain, cap / distance, 1. / (end - now)});
    Vec3d velocity;
    for (int i = 0; i < 3; ++i) velocity[i] = scale * error[i];
    if (o.maxAcceleration > 0) {
        Vec3d previous{};
        if (previousCommand_ && now < previousCommand_->expiresAt)
            previous = previousCommand_->velocity;
        Vec3d delta;
        for (int i = 0; i < 3; ++i) delta[i] = velocity[i] - previous[i];
        double change = norm(delta), allowed = o.maxAcceleration * dt;
        if (change > allowed)
            velocity = integrate(previous, delta, allowed / change);
    }
    if (settled && norm(velocity) == 0) return halt(S::Settled);
    if (!inside(o.limits, integrate(feedback.position, velocity, end - now))) return halt(S::Outside);
    VelocityCommand command{velocity, end};
    if (!arm.send(command)) return halt(S::SendFailed);
    previousCommand_ = command;
    return {S::Following, command};
}

SimulatedArm::SimulatedArm(ArmLimits limits, Vec3d initial, double start, double acceleration)
    : acceleration_(acceleration), limits_(limits), state_{initial, start} {
    validate(limits);
    MYCV_ASSERT(acceleration >= 0 && std::isfinite(acceleration));
    MYCV_ASSERT(inside(limits, initial) && std::isfinite(start));
}

// 速度沿直线过渡，先按梯形面积积分加速段，再积分剩余匀速段。
void SimulatedArm::move(Vec3d desired, double dt) noexcept {
    Vec3d delta;
    for (int i = 0; i < 3; ++i) delta[i] = desired[i] - velocity_[i];
    double duration = norm(delta) / acceleration_;
    double ramp = std::min(dt, duration);
    Vec3d next = dt >= duration ? desired : integrate(velocity_, delta, ramp / duration);
    state_.position = integrate(state_.position, velocity_, ramp * .5);
    state_.position = integrate(state_.position, next, dt - ramp * .5);
    velocity_ = next;
}

void SimulatedArm::advance(double now) {
    MYCV_ASSERT(std::isfinite(now) && now >= state_.timestamp);
    if (acceleration_ > 0) {
        if (active_) {
            double end = std::min(now, active_->expiresAt);
            move(active_->velocity, end - state_.timestamp);
            state_.timestamp = end;
            if (now >= active_->expiresAt) active_.reset();
        }
        if (!active_) move({}, now - state_.timestamp);
    } else if (active_) {
        // 始终从接收指令时的位置积分，细分时间步不会累计舍入漂移。
        double dt = std::min(now, active_->expiresAt) - start_.timestamp;
        state_.position = integrate(start_.position, active_->velocity, dt);
        if (now >= active_->expiresAt) stop();
    }
    state_.timestamp = now;
}

bool SimulatedArm::read(ArmFeedback &feedback) noexcept {
    feedback = state_;
    return true;
}

bool SimulatedArm::send(const VelocityCommand &command) noexcept {
    stop();
    double dt = command.expiresAt - state_.timestamp;
    if (!(dt > 0) || !std::isfinite(dt) || !finite(command.velocity) ||
        norm(command.velocity) > limits_.maxSpeed) return false;
    if (acceleration_ > 0) {
        // 各轴速度始终在初速与指令速度之间。为任意时刻开始的直线制动预留空间。
        double horizon = dt + .5 * std::max(norm(velocity_), norm(command.velocity)) / acceleration_;
        if (!std::isfinite(horizon) ||
            !inside(limits_, integrate(state_.position, velocity_, horizon)) ||
            !inside(limits_, integrate(state_.position, command.velocity, horizon))) return false;
    } else {
        if (!inside(limits_, integrate(state_.position, command.velocity, dt))) return false;
        velocity_ = command.velocity;
    }
    start_ = state_;
    active_ = command;
    return true;
}

bool SimulatedArm::stop() noexcept {
    if (acceleration_ == 0) velocity_ = {};
    active_.reset();
    return true;
}
} // namespace mycv
