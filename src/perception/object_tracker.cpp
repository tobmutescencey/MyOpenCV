#include "../video/association.hpp"
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/perception/object_tracker.hpp>
#include <utility>

namespace mycv {
ObjectTracker::ObjectTracker(ObjectTrackerOptions options) : options_(options) {
    MYCV_ASSERT(options.buffers.candidates > 0 && options.timing.deadline.count() >= 0);
    MYCV_ASSERT(options.texture.interval > 0 && options.texture.maxAttempts >= 0);
    // 与直接构造 MarkerTracker 共用参数检查。
    MarkerTracker(MarkerShape::Circle, {}, options.association);
}

void ObjectTracker::clearDiagnostics() {
    failures_ = wait_ = 0;
    report_.reset();
    updateReport_.reset();
}

const Mat &ObjectTracker::gray(const Mat &frame) {
    MYCV_ASSERT(!frame.empty() && (frame.type == U8C1 || frame.type == U8C3));
    if (frame.type == U8C1) return frame;
    cvtColor(frame, gray_, COLOR_BGR2GRAY);
    return gray_;
}

void ObjectTracker::prepareTexture() {
    MYCV_ASSERT(model_ && !model_->color_ && !lost_);
    gray_.create(size_.height, size_.width, U8C1);
    tracker_.prepare();
}

bool ObjectTracker::select(const Mat &frame, Rect roi) {
    const auto limit = options_.texture.maxWorkspaceBytes;
    MYCV_ASSERT(!limit || TargetTracker::workspaceBytes({frame.cols, frame.rows}) <= limit);
    const Mat &image = gray(frame);
    TargetTracker next;
    if (!next.initialize(image, roi)) return false;
    model_ = TargetModel(image.roi(roi).clone());
    pipeline_.reset();
    clearDiagnostics();
    tracker_ = std::move(next);
    size_ = {image.cols, image.rows};
    last_ = detail::boxCenter(roi);
    lost_ = false;
    return true;
}

void ObjectTracker::setModel(const TargetModel &model) {
    MYCV_ASSERT(model.color_ || !model.pattern_.empty());
    pipeline_.reset();
    clearDiagnostics();
    model_ = model;
    tracker_ = TargetTracker{};
    size_ = {};
    lost_ = true;
}

TargetModel ObjectTracker::model() const {
    MYCV_ASSERT(ready());
    return *model_;
}

TargetResult ObjectTracker::update(const Mat &frame, std::optional<double> timestamp) {
    MYCV_ASSERT(ready() && (!timestamp || std::isfinite(*timestamp)));
    MYCV_ASSERT(!size_.width || (frame.cols == size_.width && frame.rows == size_.height));
    using Clock = std::chrono::steady_clock;
    const auto timing = options_.timing;
    const bool timed = timing.enabled || timing.deadline.count();
    Clock::time_point start;
    if (timed) start = Clock::now();
    ObjectPath path = expired() ? ObjectPath::Expired : ObjectPath::Color;
    auto result =
        model_->color_ ? updateColor(frame, timestamp) : updateTexture(frame, timestamp, path);
    ObjectReport report{path, result.state};
    if (timed) {
        report.elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start);
        report.late = timing.deadline.count() && report.elapsed > timing.deadline;
    }
    updateReport_ = report;
    return result;
}

TargetResult ObjectTracker::updateTexture(const Mat &frame, std::optional<double> timestamp,
                                          ObjectPath &path) {
    const auto &pattern = model_->pattern_;
    MYCV_ASSERT(frame.cols >= pattern.cols && frame.rows >= pattern.rows);
    MYCV_ASSERT(!frame.empty() && (frame.type == U8C1 || frame.type == U8C3));
    const auto limit = options_.texture.maxWorkspaceBytes;
    if (!size_.width && limit)
        MYCV_ASSERT(TargetTracker::workspaceBytes({frame.cols, frame.rows}) <= limit);
    if (expired()) return {TrackState::Lost, {}, timestamp};
    if (wait_) {
        --wait_;
        path = ObjectPath::Deferred;
        return {TrackState::Lost, {}, timestamp};
    }
    const Mat &image = gray(frame);
    size_ = {image.cols, image.rows};
    auto p = detail::propose(tracker_, image, pattern, last_, lost_, options_.texture.searchSimilarity,
                             options_.texture.robustRecovery);
    path = ObjectPath::OpticalFlow;
    if (p.searched) path = lost_ ? ObjectPath::GlobalSearch : ObjectPath::LocalSearch;
    lost_ = !detail::confirm(tracker_, image, p);
    if (lost_) {
        if (path == ObjectPath::GlobalSearch) {
            if (options_.texture.maxAttempts) ++failures_;
            wait_ = options_.texture.interval - 1;
        }
        return {TrackState::Lost, {}, timestamp};
    }
    failures_ = 0;
    if (p.box.width) tracker_.reference = p.track;
    last_ = p.track.center;
    return {p.box.width ? TrackState::Reacquired : TrackState::Tracking, p.track, timestamp};
}

void ObjectTracker::reset() { *this = ObjectTracker(options_); }
} // namespace mycv
