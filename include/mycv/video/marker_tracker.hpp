#pragma once
#include <mycv/imgproc/markers.hpp>
#include <mycv/video/track_state.hpp>
#include <optional>

namespace mycv {
struct MarkerTrackerOptions {
    double radius = 24; // 预测中心周围的搜索半径，像素
    double minSeparation = 2; // 前两名距离差的下限，完全同分始终拒绝
    int maxMisses = 5; // 已锁定后允许连续缺失的帧数
};

enum class MarkerDecision { Waiting, Matched, NoMatch, Ambiguous, Expired };

struct MarkerObservation {
    TrackState state;
    std::optional<GeometricMarker> marker; // Lost 时为空
};

// 每帧提交同一颜色范围、同一坐标系下的检测结果，帧间隔视为相等。
class MarkerTracker {
  public:
    MarkerTracker(MarkerShape shape, Point2f seed, MarkerTrackerOptions options = {});
    void reset(Point2f seed);
    MarkerObservation update(const std::vector<GeometricMarker> &candidates);
    MarkerDecision decision() const { return decision_; }
    bool expired() const { return expired_; }

  private:
    MarkerDecision decision_ = MarkerDecision::Waiting;
    MarkerShape shape_;
    MarkerTrackerOptions options_;
    double x_ = 0, y_ = 0, vx_ = 0, vy_ = 0;
    int misses_ = 0;
    bool locked_ = false, expired_ = false;
};
} // namespace mycv
