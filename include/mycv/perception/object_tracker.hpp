#pragma once
#include <mycv/perception/marker_pipeline.hpp>
#include <mycv/perception/target.hpp>
#include <mycv/perception/target_model.hpp>

namespace mycv {
struct TextureSearchOptions {
    int interval = 1; // 全图搜索失败后，每隔 interval 帧再试
    int maxAttempts = 0; // 每次失锁允许的全图搜索次数，0 不限
    std::size_t maxWorkspaceBytes = 0; // 光流跟踪临时区上限，0 不限
    bool searchSimilarity = false; // 按模板校正光流，普通搜索失败后尝试旋转和等比缩放
    bool robustRecovery = false; // 包含相似变换搜索，增加遮挡核验和大范围全图搜索
};

enum class ObjectPath { Color, OpticalFlow, LocalSearch, GlobalSearch, Deferred, Expired };

struct ObjectReport {
    ObjectPath path;
    TrackState state;
    std::chrono::nanoseconds elapsed{};
    bool late = false;
};

struct ObjectTrackerOptions {
    MarkerBufferBudget buffers{};
    MarkerTrackerOptions association{};
    MarkerTiming timing{};
    TextureSearchOptions texture{};
};

// 单目标二维跟踪。输入 U8C1 或 BGR U8C3，返回后可覆盖。
class ObjectTracker {
  public:
    ObjectTracker() = default;
    explicit ObjectTracker(ObjectTrackerOptions options);
    // 加载颜色模型后可提前分配。点击成功时已完成分配。
    void prepareColor(Size size);
    // 纹理选取或重捕获成功后预留光流缓冲，含 BGR 转灰度存储。
    void prepareTexture();
    std::size_t colorBufferBytes() const {
        return pipeline_ ? pipeline_->detector().reservedBytes() : 0;
    }
    const std::optional<MarkerReport> &colorReport() const { return report_; }
    MarkerDecision colorDecision() const;
    // 最近一次成功返回的 update，含失锁及跳过搜索的帧。
    const std::optional<ObjectReport> &report() const { return updateReport_; }
    // 纹理不足时返回 false，原目标保持不变。
    bool select(const Mat &frame, Rect roi);
    // 点击彩色标记内部自动建模，失败时尝试纹理窗口。fallbackSize 为零时仅尝试颜色。
    bool selectAt(const Mat &frame, Point point, int fallbackSize = 64);
    // 载入模型后，下一帧从全图搜索。
    void setModel(const TargetModel &model);
    bool ready() const { return model_.has_value(); }
    // 连续丢失或全图搜索次数超限，需要重新选择或载入模型。
    bool expired() const {
        return colorDecision() == MarkerDecision::Expired ||
               (options_.texture.maxAttempts > 0 && failures_ >= options_.texture.maxAttempts);
    }
    TargetModel model() const;
    // 时间戳以秒为单位，仅透传。选择目标后保持输入宽高不变。
    TargetResult update(const Mat &frame, std::optional<double> timestamp = {});
    void reset();

  private:
    void clearDiagnostics();
    TargetResult updateTexture(const Mat &frame, std::optional<double> timestamp, ObjectPath &path);
    std::optional<ObjectReport> updateReport_;
    int failures_ = 0, wait_ = 0;
    const Mat &gray(const Mat &frame);
    struct ColorAssociation {
        MarkerTrackerOptions options;
        std::optional<MarkerTracker> tracker;
        MarkerDecision decision = MarkerDecision::Waiting;
        MarkerObservation update(const std::vector<GeometricMarker> &markers);
    };
    using ColorPipeline = MarkerPipeline<MarkerDetector<ColorMarkerOptions>, ColorAssociation>;
    TargetResult updateColor(const Mat &frame, std::optional<double> timestamp);
    ObjectTrackerOptions options_;
    std::optional<ColorPipeline> pipeline_;
    std::optional<MarkerReport> report_;
    Mat gray_;
    std::optional<TargetModel> model_;
    TargetTracker tracker_;
    Size size_{};
    Point2f last_{};
    bool lost_ = true;
};
} // namespace mycv
