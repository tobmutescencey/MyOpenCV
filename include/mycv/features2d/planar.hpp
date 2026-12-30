#pragma once
#include <array>
#include <mycv/features2d/features2d.hpp>

namespace mycv {
struct PlanarMatch {
    Mat homography; // F64C1，模板到搜索图
    std::array<Point2f, 4> corners; // 左上、右上、右下、左下像素中心的投影
    int matches = 0, inliers = 0;
    double coverage = 0; // 模板内点凸包面积占模板面积的比例
};

// 具有纹理的平面目标，输入均为 U8C1。模板特征可跨帧复用。
class PlanarTemplate {
  public:
    explicit PlanarTemplate(const Mat &pattern, int maxFeatures = 1000);
    // threshold 为 RANSAC 在搜索图上的像素阈值。验证失败时保留输出。
    bool match(const Mat &image, PlanarMatch &result, double threshold = 3.) const;

  private:
    BinaryFeatures features;
    Size size;
    int limit;
};
} // namespace mycv
