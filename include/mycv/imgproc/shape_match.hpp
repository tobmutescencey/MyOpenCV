#pragma once
#include <mycv/core/mat.hpp>
#include <vector>

namespace mycv {
struct ShapeMatch {
    Point2f center; // 模板中心在搜索图中的位置，像素中心为整数坐标
    double angle, scale, score;
};

// U8C1 模板。保留强度不低于最大梯度指定比例的边缘峰，构建后可复用。
class ShapeTemplate {
  public:
    explicit ShapeTemplate(const Mat &pattern, double relativeThreshold = .3);
    // 正角为图像逆时针方向，单位为度。仅搜索边缘采样点全部可见的候选。
    // 要求明暗极性一致。无正响应时返回 false 并保留输出。
    bool match(const Mat &image, const std::vector<double> &angles,
               const std::vector<double> &scales, ShapeMatch &result) const;

  private:
    struct Edge {
        double x, y, nx, ny;
    };
    std::vector<Edge> edges;
};
} // namespace mycv
