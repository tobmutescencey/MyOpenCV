#include "association.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/video/multi_tracker.hpp>

namespace mycv {
namespace {
bool overlap(const TargetTrack &a, const TargetTrack &b) {
    auto extent = [](const TargetTrack &t) {
        auto p = t.corners[0], q = t.corners[2];
        return std::hypot(p.x - q.x, p.y - q.y);
    };
    return std::hypot(a.center.x - b.center.x, a.center.y - b.center.y) <
           .2 * std::min(extent(a), extent(b));
}
} // namespace

bool MultiTargetTracker::add(int id, const Mat &gray, Rect target) {
    MYCV_ASSERT(entries.empty() || (gray.cols == size.width && gray.rows == size.height));
    if (entries.count(id)) return false;
    Entry entry;
    if (!entry.tracker.initialize(gray, target)) return false;
    entry.pattern = gray.roi(target).clone();
    entry.center = detail::boxCenter(target);
    entries.emplace(id, std::move(entry));
    size = {gray.cols, gray.rows};
    return true;
}

std::vector<TargetObservation> MultiTargetTracker::update(const Mat &gray) {
    MYCV_ASSERT(!gray.empty() && gray.type == U8C1);
    MYCV_ASSERT(entries.empty() || (gray.cols == size.width && gray.rows == size.height));
    std::vector<detail::Proposal> candidates;
    candidates.reserve(entries.size());
    for (auto &[id, e] : entries)
        candidates.push_back(detail::propose(e.tracker, gray, e.pattern, e.center, e.lost));
    // 先统一消解冲突，避免按 ID 顺序抢占同一目标。近似同分时双方都不确认。
    for (size_t i = 0; i < candidates.size(); ++i)
        for (size_t j = 0; j < i; ++j) {
            auto &a = candidates[i], &b = candidates[j];
            if (!a.score || !b.score || !overlap(a.track, b.track)) continue;
            if (a.score <= b.score + .05) a.conflict = true;
            if (b.score <= a.score + .05) b.conflict = true;
        }
    std::vector<TargetObservation> results;
    results.reserve(entries.size());
    for (auto &[id, e] : entries) {
        auto &p = candidates[results.size()];
        e.lost = !detail::confirm(e.tracker, gray, p);
        if (e.lost) {
            results.push_back({id, TrackState::Lost, std::nullopt});
        } else {
            e.center = p.track.center;
            results.push_back(
                {id, p.box.width ? TrackState::Reacquired : TrackState::Tracking, p.track});
        }
    }
    return results;
}
} // namespace mycv
