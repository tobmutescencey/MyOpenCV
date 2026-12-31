#pragma once
#include <mycv/core/mat.hpp>
#include <mycv/imgproc/markers.hpp>
#include <string>

namespace mycv {
struct ColorTarget {
    HsvRange range;
    MarkerShape shape;
    Size size;
    std::size_t pixels;
};

// 纹理模型共享独立灰度模板。颜色模型只保存 HSV 和几何特征。
class TargetModel {
  public:
    // 空图、非法区域或纹理不足时抛异常。纹理模型保存为 .pgm，颜色模型保存为 .mycv。
    static TargetModel fromROI(const Mat &frame, Rect roi);
    static TargetModel load(const std::string &path);
    void save(const std::string &path) const;
    Size size() const { return color_ ? color_->size : Size{pattern_.cols, pattern_.rows}; }
    std::optional<ColorTarget> color() const { return color_; }

  private:
    friend class ObjectTracker;
    explicit TargetModel(const Mat &pattern) : pattern_(pattern) {}
    explicit TargetModel(ColorTarget color) : color_(color) {}
    Mat pattern_;
    std::optional<ColorTarget> color_;
};
} // namespace mycv
