#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mycv/mycv.hpp>

using namespace mycv;

// 同步链路。反馈保持采样值，指令到达时仍使用原截止时间。
struct Link : ArmPort {
    SimulatedArm &arm;
    ArmFeedback sample{};
    double arrival = 0;
    explicit Link(SimulatedArm &device) : arm(device) {}
    bool read(ArmFeedback &out) noexcept override {
        out = sample;
        return true;
    }
    bool send(const VelocityCommand &command) noexcept override {
        arm.advance(arrival);
        return arm.send(command);
    }
    bool stop() noexcept override {
        arm.advance(arrival);
        return arm.stop();
    }
};

// 眼在手上，光心与末端重合，光轴沿基座 -Z。图像由运动后的相机位置生成。
static int run(bool impaired, double lead, double &rms, double acceleration = 0) {
    ArmLimits limits{{-100, -80, 250}, {100, 80, 350}, 90};
    SimulatedArm arm(limits, {0, 0, 300}, 0, acceleration);
    ServoOptions options{limits};
    options.offset = {0, 0, 300};
    options.gain = 6;
    options.tolerance = .5;
    Link link(arm);
    options.predictionLead = lead;
    if (impaired) options.maxAcceleration = 450;
    PositionServo servo(options);
    CameraModel camera{300, 300, 160, 120};
    Mat frame(240, 320, U8C3);
    ObjectTracker tracker;
    double squared = 0, peak = 0, speed = 0;
    int count = 0, lost = 0, dropped = 0;
    for (int i = 0; i < 600; ++i) {
        double now = i / 30.;
        arm.advance(now);
        auto p = arm.position();
        double x = 35 * std::cos(.65 * now), y = 25 * std::sin(.65 * now);
        frame.setTo(Scalar::all(60));
        bool hidden = i >= 180 && i < 184;
        Point pixel{int(std::lround(camera.cx + camera.fx * (x - p[0]) / p[2])),
                    int(std::lround(camera.cy - camera.fy * (y - p[1]) / p[2]))};
        if (!hidden) circle(frame, pixel, 12, Scalar(0, 0, 220), -1);
        if (i == 0 && !tracker.selectAt(frame, pixel, 0)) return 1;
        RigidTransform cameraToBase({1, 0, 0, 0, -1, 0, 0, 0, -1}, p);
        WorkPlaneLocator plane(camera, cameraToBase);
        auto observation = plane.locateTarget(tracker.update(frame, now));
        // 丢失定位结果时不刷新指令，仍对该帧评分。
        bool drop = impaired && i % 47 == 21;
        ServoReport report{ServoStatus::Lost, {}};
        if (drop) {
            ++dropped;
        } else {
            double decision = now + (impaired ? .018 : 0);
            double age = impaired ? .010 + .002 * (i % 5 - 2) : 0;
            arm.advance(decision - age);
            arm.read(link.sample);
            if (impaired) link.sample.position[0] += (i % 2 ? .12 : -.12);
            link.arrival = decision + (impaired ? .006 : 0);
            report = servo.step(link, observation, decision);
        }
        if (hidden) {
            if (report.status != ServoStatus::Lost || report.command) return 2;
            ++lost;
            continue;
        }
        if (!drop && report.status != ServoStatus::Following && report.status != ServoStatus::Settled)
            return 3;
        if (report.command) {
            auto v = report.command->velocity;
            speed = std::max(speed, std::hypot(v[0], v[1], v[2]));
        }
        if (i >= 30) {
            double error = std::hypot(x - p[0], y - p[1]);
            peak = std::max(peak, error);
            squared += error * error;
            ++count;
        }
    }
    arm.stop();
    rms = std::sqrt(squared / count);
    std::printf("acceleration=%.0f ", acceleration);
    std::printf("lead=%.3f dropped=%d ", lead, dropped);
    std::printf("visible after warmup=%d lost=%d rms=%.3f mm peak=%.3f mm speed=%.3f mm/s\n",
                count, lost, rms, peak, speed);
    return dropped == (impaired ? 13 : 0) && count == 566 && lost == 4 && speed <= limits.maxSpeed && rms < 5 && peak < 10 ? 0 : 4;
}

int main() {
    double baseline, delayed, predicted;
    if (int result = run(false, 0, baseline)) return result;
    if (int result = run(true, 0, delayed)) return result;
    if (int result = run(true, .16, predicted)) return result;
    if (predicted >= delayed) return 5;
    if (int result = run(true, 0, delayed, 600)) return result;
    if (int result = run(true, .16, predicted, 600)) return result;
    return predicted < delayed ? 0 : 6;
}
