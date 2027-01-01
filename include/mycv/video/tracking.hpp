#pragma once
#include <mycv/core/mat.hpp>
#include <mycv/core/workspace.hpp>
#include <vector>

namespace mycv {
// 5×5 二项式低通后取偶数行列，宽高向上取半。支持 U8C1 和 U8C3。
Mat pyrDown(const Mat &src);
void pyrDown(const Mat &src, Mat &dst);

// U8C3 BGR 输入，逐像素等价于 pyrDown(cvtColor(bgr, COLOR_BGR2GRAY))。
// 灰度中间结果只保留一行。支持原地调用及跨帧工作空间复用。
MemoryRequirement pyrDownGrayMemory(Size size);
Mat pyrDownGray(const Mat &bgr);
void pyrDownGray(const Mat &bgr, Mat &dst);
void pyrDownGray(const Mat &bgr, Mat &dst, Workspace &workspace);

// 第 0 层共享原图，下一层不大于窗口时停止。maxLevel 为最高层下标。
std::vector<Mat> buildOpticalFlowPyramid(const Mat &gray, Size window = {21, 21}, int maxLevel = 3);

// 同尺寸 U8C1 图像间的稀疏光流。status 为 1 表示可用，error 是窗口灰度平均绝对差。
// 失败点保留原始坐标，误差为正无穷。prevPoints 和 nextPoints 可为同一对象。
void calcOpticalFlowPyrLK(const Mat &prev, const Mat &next, const std::vector<Point2f> &prevPoints,
                          std::vector<Point2f> &nextPoints, std::vector<uint8_t> &status,
                          std::vector<float> &error, Size window = {21, 21}, int maxLevel = 3,
                          int maxIterations = 30, double epsilon = .01,
                          double minEigenvalue = 1e-4);
void calcOpticalFlowPyrLK(const Mat &prev, const Mat &next, const std::vector<Point2f> &prevPoints,
                          std::vector<Point2f> &nextPoints, std::vector<uint8_t> &status,
                          std::vector<float> &error, Workspace &workspace, Size window = {21, 21},
                          int maxLevel = 3, int maxIterations = 30, double epsilon = .01,
                          double minEigenvalue = 1e-4);

// 两帧的降采样层按尺寸复用，每次重新计算。预算只含两座金字塔的像素。
class LKCache {
  public:
    explicit LKCache(std::size_t maxPixelBytes = std::size_t(-1)) : limit_(maxPixelBytes) {}
    // 借用独占的连续像素区，层表使用局部数组。release 保留绑定。
    LKCache(void *buffer, std::size_t capacity);
    LKCache(const LKCache &) = delete;
    LKCache &operator=(const LKCache &) = delete;
    std::size_t pixelBytes() const noexcept;
    void release() noexcept;

  private:
    std::size_t limit_;
    std::size_t externalBytes_ = 0;
    uint8_t *buffer_ = nullptr;
    std::vector<Mat> a_, b_;
    friend void calcOpticalFlowPyrLK(const Mat &, const Mat &, const std::vector<Point2f> &,
                                     std::vector<Point2f> &, std::vector<uint8_t> &,
                                     std::vector<float> &, Workspace &, LKCache &, Size, int, int,
                                     double, double);
};

// 超过像素预算抛 std::bad_alloc。缓存和工作空间均限串行使用。
void calcOpticalFlowPyrLK(const Mat &prev, const Mat &next, const std::vector<Point2f> &prevPoints,
                          std::vector<Point2f> &nextPoints, std::vector<uint8_t> &status,
                          std::vector<float> &error, Workspace &workspace, LKCache &cache,
                          Size window = {21, 21}, int maxLevel = 3, int maxIterations = 30,
                          double epsilon = .01, double minEigenvalue = 1e-4);
} // namespace mycv
