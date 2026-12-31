#include "test_utils.hpp"
#include <cmath>
#include <mycv/robot/servo.hpp>

using namespace mycv;
using S = ServoStatus;

static const ArmLimits limits{{-10, -10, -10}, {10, 10, 10}, 5};
static PlaneResult target(double t, Vec3d p = {3, 4, 0}) {
    return {PlaneStatus::Located, p, t};
}

struct TestPort : ArmPort {
    ArmFeedback feedback{{}, 0};
    bool readable = true, writable = true, stoppable = true;
    int sends = 0, stops = 0;
    bool read(ArmFeedback &out) noexcept override {
        out = feedback;
        return readable;
    }
    bool send(const VelocityCommand &) noexcept override {
        ++sends;
        return writable;
    }
    bool stop() noexcept override {
        ++stops;
        return stoppable;
    }
};

static void timing() {
    SimulatedArm arm(limits, {});
    PositionServo servo({limits});
    auto r = servo.step(arm, target(0), 0);
    CHECK(r.status == S::Following && r.command);
    if (!r.command) return;
    auto v = r.command->velocity;
    CHECK(std::abs(v[0] - 3) < 1e-12 && std::abs(v[1] - 4) < 1e-12);
    // 控制循环停顿一秒，执行器只积分有效期内的 40 ms。
    arm.advance(1);
    CHECK(std::abs(arm.position()[0] - .12) < 1e-12);
    CHECK(std::abs(arm.position()[1] - .16) < 1e-12);
    r = servo.step(arm, target(.92), 1);
    CHECK(r.command && std::abs(r.command->expiresAt - 1.02) < 1e-12);
    arm.advance(1.01);
    CHECK(servo.step(arm, {PlaneStatus::Lost, {}, 1.01}, 1.01).status == S::Lost);
    auto held = arm.position();
    arm.advance(2);
    CHECK(arm.position()[0] == held[0] && arm.position()[1] == held[1]);
    CHECK(servo.step(arm, target(1.8), 2).status == S::Stale);
    CHECK(servo.step(arm, target(2), 2).status == S::OutOfOrder);
    CHECK(servo.step(arm, target(1.8), 2.01).status == S::OutOfOrder);
    CHECK(servo.step(arm, target(2.05), 2.02).status == S::Invalid);
    CHECK(servo.step(arm, target(NAN), 2.03).status == S::Invalid);
    CHECK(servo.step(arm, {PlaneStatus::Located, Vec3d{}, {}}, 2.04).status == S::Invalid);
    CHECK(servo.step(arm, target(2.05, {NAN, 0, 0}), 2.05).status == S::Invalid);
    CHECK(servo.step(arm, target(2.06), NAN).status == S::Invalid);
    CHECK_THROWS(arm.advance(1));
}

static void bounds() {
    ServoOptions options{limits};
    options.gain = 100;
    options.offset = {0, 0, 2};
    options.tolerance = .01;
    PositionServo servo(options);
    SimulatedArm arm(limits, {0, 0, 9.9});
    CHECK(servo.step(arm, target(0, {0, 0, 8}), 0).status == S::Following);
    for (int i = 1; i <= 40; ++i) arm.advance(i / 1000.);
    CHECK(std::abs(arm.position()[2] - 10) < 1e-12);
    CHECK(servo.step(arm, target(.04, {0, 0, 7.995}), .04).status == S::Settled);
    CHECK(servo.step(arm, target(.05, {0, 0, 8.01}), .05).status == S::Outside);
    CHECK(!arm.send({{0, 0, 1}, .1}));
    CHECK(!arm.send({{4, 4, 0}, .1}));
    CHECK(!arm.send({{}, .04}));
    CHECK(!arm.send({{NAN, 0, 0}, .1}));
    CHECK(!arm.send({{}, INFINITY}));
    CHECK_THROWS(SimulatedArm(limits, {11, 0, 0}));
    options.limits.maxSpeed = 0;
    CHECK_THROWS(PositionServo{options});
    options.limits = limits;
    options.maxAge = NAN;
    CHECK_THROWS(PositionServo{options});
}

static void failures() {
    PositionServo servo({limits});
    TestPort arm;
    auto step = [&](double t, S expected) {
        int before = arm.stops;
        auto report = servo.step(arm, target(t), t);
        CHECK(report.status == expected && !report.command);
        CHECK(arm.stops == before + 1);
    };
    step(.1, S::Stale);
    arm.feedback.timestamp = .22;
    step(.2, S::Invalid);
    arm.feedback.position = {0, 11, 0};
    step(.25, S::Outside);
    arm.readable = false;
    step(.3, S::ReadFailed);
    arm.readable = true;
    step(.4, S::Fault);
    CHECK(servo.faulted() && arm.sends == 0);
    CHECK(servo.reset(arm));
    arm.feedback = {{}, .5};
    arm.writable = false;
    step(.5, S::SendFailed);
    CHECK(servo.faulted() && arm.sends == 1);
    arm.stoppable = false;
    CHECK(!servo.reset(arm));
    step(.6, S::StopFailed);
    arm.stoppable = arm.writable = true;
    CHECK(servo.reset(arm));
    step(.5, S::OutOfOrder);
    arm.feedback.timestamp = .68;
    auto result = servo.step(arm, target(.75), .75);
    CHECK(result.command && std::abs(result.command->expiresAt - .78) < 1e-12);
    CHECK(!servo.faulted() && arm.sends == 2);
    arm.feedback.timestamp = .67;
    step(.76, S::OutOfOrder);
    CHECK(arm.sends == 2);
}

static void motion() {
    ServoOptions options{limits};
    options.maxAcceleration = 50;
    TestPort port;
    PositionServo servo(options);
    auto checkSpeed = [&](double t, Vec3d point, double expected) {
        port.feedback.timestamp = t;
        auto r = servo.step(port, target(t, point), t);
        CHECK(r.command.has_value());
        if (!r.command) return;
        auto v = r.command->velocity;
        CHECK(std::abs(v[0] - .6 * expected) < 1e-10);
        CHECK(std::abs(v[1] - .8 * expected) < 1e-10);
    };
    checkSpeed(0, {3, 4, 0}, 0);
    checkSpeed(.02, {3, 4, 0}, 1);
    checkSpeed(.05, {3, 4, 0}, 2.5);
    checkSpeed(.07, {}, 1.5);
    checkSpeed(.08, {-3, -4, 0}, 1);
    CHECK(servo.step(port, {PlaneStatus::Lost, {}, .09}, .09).status == S::Lost);
    checkSpeed(.1, {-3, -4, 0}, -.5);
    checkSpeed(.16, {3, 4, 0}, 3); // 旧指令已过期，从静止起步
    options.maxAcceleration = -1;
    CHECK_THROWS(PositionServo{options});
}

static void prediction() {
    ServoOptions options{limits};
    options.predictionLead = .15;
    options.gain = 1;
    PositionServo servo(options);
    TestPort port;
    auto step = [&](double stamp, double x) {
        port.feedback.timestamp = stamp + .02;
        return servo.step(port, target(stamp, {x, 0, 0}), stamp + .02);
    };
    CHECK(step(0, 0).status == S::Settled);
    auto moving = step(.08, .16);
    CHECK(moving.command && std::abs(moving.command->velocity[0] - .33) < 1e-10);
    CHECK(step(.12, 9.9).status == S::Outside);
    auto recovered = step(.14, 1);
    CHECK(recovered.command && recovered.command->velocity[0] == 1);
    auto gap = step(.3, 2);
    CHECK(gap.command && gap.command->velocity[0] == 2);
    options.predictionLead = NAN;
    CHECK_THROWS(PositionServo{options});
}

static void braking() {
    CHECK_THROWS(SimulatedArm(limits, {}, 0, -1));
    SimulatedArm arm(limits, {}, 0, 10);
    CHECK(arm.send({{3, 4, 0}, 1}));
    arm.advance(.25);
    CHECK(std::abs(arm.velocity()[0] - 1.5) < 1e-12);
    CHECK(std::abs(arm.position()[1] - .25) < 1e-12);
    arm.advance(1);
    CHECK(arm.velocity()[1] == 4);
    CHECK(std::abs(arm.position()[1] - 3) < 1e-12);
    arm.advance(2);
    CHECK(arm.velocity()[1] == 0);
    CHECK(std::abs(arm.position()[1] - 4) < 1e-12);

    SimulatedArm paused(limits, {}, 0, 10);
    CHECK(paused.send({{3, 4, 0}, 1}));
    paused.advance(2);
    CHECK(std::abs(paused.position()[0] - arm.position()[0]) < 1e-12);

    SimulatedArm edge(limits, {7, 0, 0}, 0, 10);
    CHECK(edge.send({{5, 0, 0}, .35}));
    edge.advance(.3);
    // 当前 x=7.45，匀速终点 9.95 在界内，但制动余量不足。
    CHECK(!edge.send({{5, 0, 0}, .8}));
    CHECK(edge.stop());
    CHECK(std::abs(edge.velocity()[0] - 3) < 1e-12);
    edge.advance(.45);
    CHECK(std::abs(edge.velocity()[0] - 1.5) < 1e-12);
    edge.advance(1);
    CHECK(std::abs(edge.position()[0] - 7.9) < 1e-12);
    CHECK(edge.velocity()[0] == 0);
}

int main() {
    braking();
    motion();
    prediction();
    timing();
    bounds();
    failures();
    return testResult("test_servo");
}
