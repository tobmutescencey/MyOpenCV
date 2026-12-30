#pragma once
#include <mycv/core/mat.hpp>
#include <mycv/core/workspace.hpp>
#include <vector>

namespace mycv {
// 估计两帧间的主导相似变换，方向为上一帧到当前帧。跟踪不可靠时返回空矩阵。
Mat estimateGlobalMotion(const Mat &previous, const Mat &current);

// 在线防抖。smoothing 为历史权重，范围 [0,1)，值越大越平稳，跟随运动越慢。
class VideoStabilizer {
  public:
    explicit VideoStabilizer(double smoothing = .85);
    // 外部模式借用两帧的灰度图及各降采样层。reset 保留绑定，复制得到自有历史。
    static std::size_t requiredPixelBytes(Size size);
    VideoStabilizer(void *pixels, std::size_t capacity, double smoothing = .85);
    VideoStabilizer(const VideoStabilizer &other);
    VideoStabilizer &operator=(const VideoStabilizer &other);
    VideoStabilizer(VideoStabilizer &&other) noexcept;
    VideoStabilizer &operator=(VideoStabilizer &&other) noexcept;
    Mat process(const Mat &frame);
    // 同尺寸、同类型时复用 dst。输入与输出交叠时，重采样前会保留输入快照。
    void process(const Mat &frame, Mat &dst);
    // 仅本次降采样和双向 LK 使用 work，不保留引用。
    void process(const Mat &frame, Mat &dst, Workspace &work);
    void reset();
    const Workspace &workspace() const { return workspace_; }
    // 当前帧到防抖画面的 2×3 变换。首帧、重置和跟踪失败时为空。
    Mat correction() const { return correction_.empty() ? Mat() : correction_.clone(); }

  private:
    double smoothing_;
    uint8_t *pixels_ = nullptr;
    std::size_t capacity_ = 0;
    std::vector<Mat> previous_, scratch_;
    Mat correction_;
    Workspace workspace_;
};
} // namespace mycv
