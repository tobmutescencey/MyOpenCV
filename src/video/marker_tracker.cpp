#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/video/marker_tracker.hpp>

namespace mycv {
MarkerTracker::MarkerTracker(MarkerShape shape, Point2f seed, MarkerTrackerOptions options)
    : shape_(shape), options_(options) {
    MYCV_ASSERT(shape >= MarkerShape::Circle && shape <= MarkerShape::Triangle);
    MYCV_ASSERT(std::isfinite(options.radius) && options.radius > 0);
    MYCV_ASSERT(std::isfinite(options.minSeparation) && options.minSeparation >= 0);
    MYCV_ASSERT(options.maxMisses >= 0);
    reset(seed);
}

void MarkerTracker::reset(Point2f seed) {
    MYCV_ASSERT(std::isfinite(seed.x) && std::isfinite(seed.y));
    x_ = seed.x;
    y_ = seed.y;
    vx_ = vy_ = 0;
    misses_ = 0;
    decision_ = MarkerDecision::Waiting;
    locked_ = expired_ = false;
}

MarkerObservation MarkerTracker::update(const std::vector<GeometricMarker> &candidates) {
    if (expired_) return {TrackState::Lost, {}};
    const double dt = double(misses_) + 1;
    const double px = x_ + vx_ * dt, py = y_ + vy_ * dt;
    const GeometricMarker *best = nullptr;
    double first = std::numeric_limits<double>::infinity(), second = first;
    for (const auto &m : candidates) {
        if (m.shape != shape_) continue;
        double d = std::hypot(m.center.x - px, m.center.y - py);
        if (!(d <= options_.radius)) continue;
        if (d < first) {
            second = first;
            first = d;
            best = &m;
        } else if (d < second) {
            second = d;
        }
    }
    if (!best || second == first || second - first < options_.minSeparation) {
        // 首次命中前只等待种子附近的目标，不从预测位置生成观测。
        if (locked_) {
            if (misses_ == options_.maxMisses)
                expired_ = true;
            else
                ++misses_;
        }
        decision_ = expired_ ? MarkerDecision::Expired
                    : best   ? MarkerDecision::Ambiguous
                             : MarkerDecision::NoMatch;
        return {TrackState::Lost, {}};
    }
    auto state = misses_ ? TrackState::Reacquired : TrackState::Tracking;
    if (locked_) {
        vx_ = (best->center.x - x_) / dt;
        vy_ = (best->center.y - y_) / dt;
    }
    x_ = best->center.x;
    y_ = best->center.y;
    decision_ = MarkerDecision::Matched;
    locked_ = true;
    misses_ = 0;
    return {state, *best};
}
} // namespace mycv
