#pragma once
#include <mycv/video/target_tracker.hpp>
#include <mycv/video/track_state.hpp>
#include <optional>

namespace mycv {
// 坐标为输入图像的像素，时间戳由调用者提供，单位秒。
struct TargetResult {
    TrackState state = TrackState::Lost;
    std::optional<TargetTrack> track;
    std::optional<double> timestamp;

    bool valid() const { return state != TrackState::Lost && track.has_value(); }
};
} // namespace mycv
