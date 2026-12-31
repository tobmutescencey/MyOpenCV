#include <algorithm>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/perception/object_tracker.hpp>

namespace mycv {
namespace {
// 用中心像素确定色相分支，在 5×5 邻域内剔除背景，再计算环形均值。
std::optional<HsvRange> sampleColor(const Mat &frame, Point p) {
    int w = std::min(5, frame.cols), h = std::min(5, frame.rows);
    int x = std::clamp(p.x - 2, 0, frame.cols - w);
    int y = std::clamp(p.y - 2, 0, frame.rows - h);
    auto hsv = cvtColor(frame.roi({x, y, w, h}), COLOR_BGR2HSV);
    auto center = hsv.at<Vec3b>(p.y - y, p.x - x);
    if (center[1] < 70 || center[2] < 35) return {};
    int sum = 0, saturation = 0, value = 0, count = 0;
    for (int i = 0; i < h; ++i)
        for (int j = 0; j < w; ++j) {
            auto v = hsv.at<Vec3b>(i, j);
            int delta = (v[0] - center[0] + 270) % 180 - 90;
            if (std::abs(delta) > 10 || v[1] < 70 || v[2] < 35) continue;
            sum += delta;
            saturation += v[1];
            value += v[2];
            ++count;
        }
    if (2 * count < w * h) return {};
    int hue = (center[0] + sum / count + 180) % 180;
    return HsvRange{(hue + 170) % 180,
                    (hue + 10) % 180,
                    std::max(50, saturation / (2 * count)),
                    255,
                    std::max(20, value / (3 * count)),
                    255};
}

ColorMarkerOptions detector(HsvRange range) {
    ColorMarkerOptions options;
    options.range = range;
    options.circleAnisotropyLimit = .013;
    return options;
}

ColorMarkerOptions followOptions(const ColorTarget &color) {
    auto options = detector(color.range);
    options.shape = color.shape;
    options.minPixels = color.pixels / 2;
    options.maxPixels = std::min(color.pixels, std::numeric_limits<size_t>::max() / 2) * 2;
    return options;
}
} // namespace

MarkerObservation
ObjectTracker::ColorAssociation::update(const std::vector<GeometricMarker> &markers) {
    bool initial = !tracker;
    if (initial) {
        // 文件模型没有位置先验，必须等到只剩一个候选。
        if (markers.size() != 1) {
            decision = markers.empty() ? MarkerDecision::NoMatch : MarkerDecision::Ambiguous;
            return {TrackState::Lost, {}};
        }
        tracker.emplace(markers.front().shape, markers.front().center, options);
    }
    auto observation = tracker->update(markers);
    decision = tracker->decision();
    if (initial && observation.marker) observation.state = TrackState::Reacquired;
    return observation;
}

MarkerDecision ObjectTracker::colorDecision() const {
    return pipeline_ ? pipeline_->tracker().decision : MarkerDecision::Waiting;
}

void ObjectTracker::prepareColor(Size size) {
    MYCV_ASSERT(model_ && model_->color_);
    if (pipeline_) {
        MYCV_ASSERT(size.width == size_.width && size.height == size_.height);
        return;
    }
    pipeline_.emplace(MarkerDetector(size, followOptions(*model_->color_), options_.buffers),
                      ColorAssociation{options_.association, {}}, options_.timing);
    size_ = size;
}

bool ObjectTracker::selectAt(const Mat &frame, Point point, int fallbackSize) {
    MYCV_ASSERT(!frame.empty() && (frame.type == U8C1 || frame.type == U8C3));
    MYCV_ASSERT(point.x >= 0 && point.x < frame.cols && point.y >= 0 && point.y < frame.rows);
    MYCV_ASSERT(fallbackSize >= 0);
    if (frame.type == U8C3) {
        if (auto range = sampleColor(frame, point)) {
            auto options = detector(*range);
            options.requiredPixel = point;
            Size size{frame.cols, frame.rows};
            MarkerDetector next(size, options, options_.buffers);
            auto batch = next.detect(frame);
            if (batch.total == 1) {
                const auto &m = batch.markers.front();
                ColorTarget color{*range, m.shape, {m.bounds.width, m.bounds.height}, m.pixels};
                next.setOptions(followOptions(color));
                ColorAssociation association{options_.association, {}};
                association.update(batch.markers);
                setModel(TargetModel(color));
                size_ = size;
                pipeline_.emplace(std::move(next), std::move(association), options_.timing);
                return true;
            }
        }
    }
    if (!fallbackSize) return false;
    int w = std::min(fallbackSize, frame.cols), h = std::min(fallbackSize, frame.rows);
    return select(frame, {std::clamp(point.x - w / 2, 0, frame.cols - w),
                          std::clamp(point.y - h / 2, 0, frame.rows - h), w, h});
}

TargetResult ObjectTracker::updateColor(const Mat &frame, std::optional<double> timestamp) {
    MYCV_ASSERT(!frame.empty() && frame.type == U8C3);
    if (expired()) {
        report_.reset();
        return {TrackState::Lost, {}, timestamp};
    }
    if (!pipeline_) prepareColor({frame.cols, frame.rows});
    report_ = pipeline_->run(frame);
    const auto &observation = report_->observation;
    if (!observation.marker) return {TrackState::Lost, {}, timestamp};
    auto &m = *observation.marker;
    float x = float(m.bounds.x), y = float(m.bounds.y);
    float r = x + m.bounds.width - 1, b = y + m.bounds.height - 1;
    TargetTrack track{m.center, {{{x, y}, {r, y}, {r, b}, {x, b}}}, 0};
    return {observation.state, track, timestamp};
}
} // namespace mycv
