#pragma once
#include "test_utils.hpp"
#include <mycv/mycv.hpp>

namespace perception_scene {
using namespace mycv;

// 同一输入和状态序列用于延迟与堆分配审计，造图、结果校验在测量区间外。
template <class Measure> void replay(bool texture, Measure measure) {
    Mat frame(240, 320, U8C3);
    auto clutter = makeRandomBGR(240, 320, 83);
    auto patch = blur(makeRandomBGR(48, 56, 46), {3, 3});
    ObjectTracker tracker;
    auto draw = [&](int x) {
        frame.setTo(Scalar::all(100));
        if (x < 0) return;
        if (texture) {
            auto dst = frame.roi({x, 40, patch.cols, patch.rows});
            patch.copyTo(dst);
        } else {
            circle(frame, {x + 28, 64}, 14, Scalar(15, 20, 210), -1);
        }
    };
    draw(40);
    bool selected = false;
    measure("select", frame, [&] {
        selected = texture ? tracker.select(frame, {40, 40, 56, 48})
                           : tracker.selectAt(frame, {68, 64}, 0);
    });
    CHECK(selected);
    if (!selected) return;
    auto step = [&](const char *name, int x, TrackState expected) {
        draw(x);
        TargetResult result;
        measure(name, frame, [&] { result = tracker.update(frame); });
        CHECK(result.state == expected);
        CHECK(result.track.has_value() == (x >= 0));
        if (result.track) {
            CHECK(std::abs(result.track->center.x - (x + (texture ? 27.5 : 28))) < 1);
            CHECK(std::abs(result.track->center.y - (texture ? 63.5 : 64)) < 1);
        }
    };
    step("first", 42, TrackState::Tracking);
    for (int x = 44; x <= 50; x += 2) step("steady", x, TrackState::Tracking);
    step("lost", -1, TrackState::Lost);
    step("missing", -1, TrackState::Lost);
    step("reacquired", texture ? 200 : 56, TrackState::Reacquired);
    if (texture) {
        // 区分纯色遮挡与有纹理的无目标场景。
        step("lost_again", -1, TrackState::Lost);
        clutter.copyTo(frame);
        TargetResult result;
        measure("clutter", frame, [&] { result = tracker.update(frame); });
        CHECK(!result.valid());
    }
}
} // namespace perception_scene
