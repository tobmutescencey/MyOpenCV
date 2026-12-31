#pragma once
#include <map>
#include <mycv/video/target_tracker.hpp>
#include <mycv/video/track_state.hpp>
#include <optional>

namespace mycv {

struct TargetObservation {
    int id;
    TrackState state;
    std::optional<TargetTrack> track; // Lost 时没有位置
};

// 由调用者分配唯一 ID。同一帧先更新已有目标，再添加新目标。
class MultiTargetTracker {
  public:
    bool add(int id, const Mat &gray, Rect target);
    bool remove(int id) { return entries.erase(id) != 0; }
    // 同尺寸 U8C1，按 ID 升序返回，每个已注册目标一项。
    std::vector<TargetObservation> update(const Mat &gray);

  private:
    struct Entry {
        TargetTracker tracker;
        Mat pattern;
        Point2f center;
        bool lost = false;
    };
    std::map<int, Entry> entries;
    Size size{};
};
} // namespace mycv
