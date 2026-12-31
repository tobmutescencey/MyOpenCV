#pragma once
#include <cstddef>
#include <deque>
#include <mycv/core/types.hpp>
#include <optional>

namespace mycv {
struct PlanarMotionOptions {
    double positionSigma = 1; // 每轴测量标准差，mm
    double accelerationSigma = 1200; // 每步随机加速度标准差，mm/s²
    double maxGap = .2; // 秒
    double historySeconds = 3;
    std::size_t capacity = 512; // 同时限制高帧率下的历史长度
};

struct MotionSample {
    double time;
    Point2f position;
    std::optional<Point2f> forecast; // 当时对 300 ms 后位置的预测
};

struct MotionEstimate {
    Point2f position, velocity, acceleration;
    std::optional<double> forecastError; // mm，最近一次匹配的 300 ms 预测误差
    Point2f predict(double seconds) const; // 匀速外推，秒数非负
};

class PlanarMotion {
  public:
    explicit PlanarMotion(PlanarMotionOptions options = {});
    // 同一目标，毫米和秒。丢失、时间不递增或超时均重置，连续五帧后返回估计。
    std::optional<MotionEstimate> update(std::optional<Point2f> position, double time);
    void reset();
    // 历史由实例持有。更新或重置后重新获取元素引用。
    const std::deque<MotionSample> &history() const { return history_; }

  private:
    struct Axis {
        double x = 0, v = 0, a = 0;
        double xx = 1, xv = 0, vv = 250000;
        void update(double z, double dt, const PlanarMotionOptions &options);
    };
    PlanarMotionOptions options_;
    Axis x_, y_;
    std::deque<MotionSample> history_;
    int count_ = 0;
};
} // namespace mycv
