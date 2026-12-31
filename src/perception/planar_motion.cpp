#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/perception/planar_motion.hpp>

namespace mycv {
PlanarMotion::PlanarMotion(PlanarMotionOptions options) : options_(options) {
    for (double value : {options.positionSigma, options.accelerationSigma, options.maxGap,
                         options.historySeconds})
        MYCV_ASSERT(value > 0 && std::isfinite(value * value) && value * value > 0);
    MYCV_ASSERT(options.capacity > 0);
}

void PlanarMotion::reset() {
    history_.clear();
    count_ = 0;
}

Point2f MotionEstimate::predict(double seconds) const {
    MYCV_ASSERT(std::isfinite(seconds) && seconds >= 0);
    return {float(position.x + velocity.x * seconds), float(position.y + velocity.y * seconds)};
}

void PlanarMotion::Axis::update(double z, double dt, const PlanarMotionOptions &options) {
    const double q = options.accelerationSigma * options.accelerationSigma;
    const double noise = options.positionSigma * options.positionSigma;
    // 状态 [位置, 速度]，过程噪声协方差 q G Gᵀ，G = [dt²/2, dt]ᵀ。
    const double d = dt * dt / 2;
    double p = xx + 2 * dt * xv + dt * dt * vv + q * d * d;
    double c = xv + dt * vv + q * dt * d;
    double s = p + noise, innovation = z - (x + v * dt);
    x += v * dt + p / s * innovation;
    double dv = c / s * innovation;
    v += dv;
    a += (dv / dt - a) * -std::expm1(-dt / .15);
    xx = noise * p / s;
    xv = noise * c / s;
    vv += q * dt * dt - c * c / s;
}

std::optional<MotionEstimate> PlanarMotion::update(std::optional<Point2f> point, double now) {
    MYCV_ASSERT(std::isfinite(now));
    MYCV_ASSERT(!point || (std::isfinite(point->x) && std::isfinite(point->y)));
    double dt = history_.empty() ? 0 : now - history_.back().time;
    if (!point || dt <= 0 || dt > options_.maxGap) {
        reset();
        if (!point) return {};
        x_ = Axis{point->x};
        y_ = Axis{point->y};
        x_.xx = y_.xx = options_.positionSigma * options_.positionSigma;
    } else {
        x_.update(point->x, dt, options_);
        y_.update(point->y, dt, options_);
        if (count_ == 1) x_.a = y_.a = 0;
    }
    count_ = std::min(5, count_ + 1);
    while (!history_.empty() && (history_.size() >= options_.capacity ||
                                now - history_.front().time > options_.historySeconds))
        history_.pop_front();
    Point2f position{float(x_.x), float(y_.x)};
    history_.push_back({now, position, {}});
    if (count_ < 5) return {};
    MotionEstimate result{position, {float(x_.v), float(y_.v)}, {float(x_.a), float(y_.a)}, {}};
    history_.back().forecast = result.predict(.3);
    // 用当前原始观测核对历史预测，时间匹配容差 25 ms。
    double nearest = .025;
    for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
        double lag = now - it->time;
        if (lag > .325) break;
        if (it->forecast && std::abs(lag - .3) < nearest) {
            nearest = std::abs(lag - .3);
            result.forecastError = std::hypot(point->x - it->forecast->x, point->y - it->forecast->y);
        }
    }
    return result;
}
} // namespace mycv
