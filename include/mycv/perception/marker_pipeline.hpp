#pragma once
#include <chrono>
#include <mycv/core/check.hpp>
#include <mycv/video/marker_tracker.hpp>
#include <type_traits>
#include <utility>

namespace mycv {
struct MarkerBufferBudget {
    std::size_t candidates = 32;
    std::size_t maxBytes = 0; // 0 不另设字节上限
};

struct MarkerBufferPlan {
    std::size_t workspaceBytes, candidateBytes;
    std::size_t bytes() const { return workspaceBytes + candidateBytes; }
};

struct MarkerBatch {
    const std::vector<GeometricMarker> &markers;
    std::size_t total;
    std::size_t workspacePeak = 0;
};

// 固定尺寸，构造时分配。返回的候选仅在下次 detect 前有效。
template <class Options = MarkerOptions> class MarkerDetector {
  public:
    static MarkerBufferPlan plan(Size size, const Options &options = {},
                                 MarkerBufferBudget budget = {}) {
        MYCV_ASSERT(size.width > 0 && size.height > 0 && budget.candidates > 0);
        std::size_t bytes;
        if constexpr (std::is_same_v<Options, MarkerOptions>)
            bytes = markerWorkspaceBytes(size.width, options);
        else
            bytes = colorMarkerWorkspaceBytes(size, options);
        MYCV_ASSERT(budget.candidates <=
                    (std::numeric_limits<std::size_t>::max() - bytes) / sizeof(GeometricMarker));
        MarkerBufferPlan result{bytes, budget.candidates * sizeof(GeometricMarker)};
        MYCV_ASSERT(!budget.maxBytes || result.bytes() <= budget.maxBytes);
        return result;
    }

    explicit MarkerDetector(Size size, Options options = {}, MarkerBufferBudget budget = {})
        : size_(size), options_(options), limit_(budget.candidates),
          storage_(plan(size, options, budget).workspaceBytes) {
        markers_.reserve(limit_);
        MYCV_ASSERT(!budget.maxBytes || reservedBytes() <= budget.maxBytes);
    }
    MarkerDetector(const MarkerDetector &) = delete;
    MarkerDetector &operator=(const MarkerDetector &) = delete;
    MarkerDetector(MarkerDetector &&) = default;
    MarkerDetector &operator=(MarkerDetector &&) = default;

    std::size_t reservedBytes() const {
        return storage_.capacity() + markers_.capacity() * sizeof(GeometricMarker);
    }

    const std::vector<GeometricMarker> &lastMarkers() const { return markers_; }

    // 复用已分配缓冲，拒绝需要更多工作区的新参数。
    void setOptions(const Options &options) {
        MYCV_ASSERT(plan(size_, options, {limit_}).workspaceBytes <= storage_.size());
        options_ = options;
    }

    MarkerBatch detect(const Mat &frame) {
        MYCV_ASSERT(frame.cols == size_.width && frame.rows == size_.height);
        Workspace workspace(storage_.data(), storage_.size());
        std::size_t total;
        if constexpr (std::is_same_v<Options, MarkerOptions>)
            total = detectGeometricMarkers(frame, markers_, workspace, options_, limit_);
        else
            total = detectColorMarkers(frame, markers_, workspace, options_, limit_);
        return {markers_, total, workspace.peakBytes()};
    }

  private:
    Size size_;
    Options options_;
    std::size_t limit_;
    std::vector<uint8_t> storage_;
    std::vector<GeometricMarker> markers_;
};

struct MarkerTiming {
    bool enabled = false;
    std::chrono::nanoseconds deadline{}; // 正值自动开启计时，含同步输出
};

struct MarkerReport {
    MarkerObservation observation;
    std::size_t candidates, workspacePeak;
    bool overflow;
    std::chrono::nanoseconds detection{}, tracking{}, output{};
    bool late = false;
    auto elapsed() const { return detection + tracking + output; }
};

// 以值持有模块。输出按参数顺序同步执行，异常向上传播。
template <class Detector, class Tracker> class MarkerPipeline {
  public:
    MarkerPipeline(Detector detector, Tracker tracker, MarkerTiming timing = {})
        : detector_(std::move(detector)), tracker_(std::move(tracker)), timing_(timing) {
        MYCV_ASSERT(timing.deadline.count() >= 0);
    }
    const Detector &detector() const { return detector_; }
    const Tracker &tracker() const { return tracker_; }
    Detector &detector() { return detector_; }
    Tracker &tracker() { return tracker_; }

    template <class... Outputs> MarkerReport run(const Mat &frame, Outputs &&...outputs) {
        using Clock = std::chrono::steady_clock;
        using Ns = std::chrono::nanoseconds;
        const bool timed = timing_.enabled || timing_.deadline.count();
        Clock::time_point start, detected, tracked;
        if (timed) start = Clock::now();
        const MarkerBatch batch = detector_.detect(frame);
        if (timed) detected = Clock::now();
        // 截断可能隐藏次优匹配，按缺失一帧推进运动模型。
        const bool overflow = batch.total > batch.markers.size();
        const std::vector<GeometricMarker> empty;
        const auto observation = tracker_.update(overflow ? empty : batch.markers);
        if (timed) tracked = Clock::now();
        (outputs(observation), ...);
        MarkerReport report{observation, batch.total, batch.workspacePeak, overflow};
        if (timed) {
            const auto end = Clock::now();
            report.detection = std::chrono::duration_cast<Ns>(detected - start);
            report.tracking = std::chrono::duration_cast<Ns>(tracked - detected);
            report.output = std::chrono::duration_cast<Ns>(end - tracked);
            report.late = timing_.deadline.count() && report.elapsed() > timing_.deadline;
        }
        return report;
    }

  private:
    Detector detector_;
    Tracker tracker_;
    MarkerTiming timing_;
};
} // namespace mycv
