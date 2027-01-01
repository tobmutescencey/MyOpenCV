#pragma once
#include <array>
#include <mycv/video/tracking.hpp>

namespace mycv {
struct TargetTrack {
    Point2f center;
    std::array<Point2f, 4> corners; // 初始框左上、右上、右下、左下像素中心的投影
    int inliers = 0;
};

// 同尺寸 U8C1 序列。内部保存最近成功帧，调用方可以复用输入缓冲。
class TargetTracker {
  public:
    TargetTracker() = default;
    TargetTracker(TargetTracker &&) = default;
    TargetTracker &operator=(TargetTracker &&) = default;
    TargetTracker(const TargetTracker &) = delete;
    TargetTracker &operator=(const TargetTracker &) = delete;
    // 降采样、光流和相似变换共用的临时区，不含两帧金字塔与点集。
    static std::size_t workspaceBytes(Size size);
    // 成功初始化后可提前分配下一帧金字塔及点集，避免首次 update 分配。
    void prepare();
    bool initialize(const Mat &gray, Rect target);
    // 失败时保留输出与最后一次成功的跟踪状态。
    bool update(const Mat &gray, TargetTrack &result);

  private:
    friend class ObjectTracker;
    TargetTrack reference{}; // 重捕获时光流选点区域可能只覆盖原模板的内接区域
    Rect initial{};
    std::vector<Point2f> anchors, points;
    // 正反向光流复用容量。成功时与上一帧点集交换，失败时保留原点集。
    std::vector<Point2f> tracked, back;
    std::vector<uint8_t> forward, reverse;
    std::vector<float> error, reverseError;
    std::vector<Mat> previous, next;
    std::vector<uint8_t> scratch;
};
} // namespace mycv
