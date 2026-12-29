#pragma once
#include <mycv/core/mat.hpp>

namespace mycv {
// 估计两帧间的主导相似变换，方向为上一帧到当前帧。跟踪不可靠时返回空矩阵。
Mat estimateGlobalMotion(const Mat &previous, const Mat &current);

// 在线防抖。smoothing 为历史权重，范围 [0,1)，值越大越平稳，跟随运动越慢。
class VideoStabilizer {
  public:
    explicit VideoStabilizer(double smoothing = .85);
    Mat process(const Mat &frame);
    void reset();
    // 当前帧到防抖画面的 2×3 变换。首帧、重置和跟踪失败时为空。
    Mat correction() const { return correction_.empty() ? Mat() : correction_.clone(); }

  private:
    double smoothing_;
    Mat previous_, correction_;
};
} // namespace mycv
