#pragma once
#include <mycv/core/stat.hpp>
#include <vector>

namespace mycv {
struct BinaryFeatures {
    std::vector<Point2f> points;
    Mat descriptors; // 每行对应 points 中的一个点
};

// 在 U8C1 图上计算 256 位 BRIEF，跳过无法容纳 31×31 邻域的点。
BinaryFeatures brief(const Mat &gray, const std::vector<Point2f> &points);

// points 使用原图坐标。angles 为图像坐标系中顺时针角度，octaves 从 0 开始。
struct OrbFeatures : BinaryFeatures {
    std::vector<float> angles;
    std::vector<int> octaves;
};

// 多尺度 FAST-9、Harris 排序、灰度质心定向和旋转 BRIEF。
OrbFeatures orb(const Mat &gray, int maxFeatures = 500, double scaleFactor = 1.2,
                int levels = 8, int fastThreshold = 20);

struct DMatch {
    int queryIdx;
    int trainIdx;
    float distance;
};

// 对等宽 U8C1 二进制描述子做穷举匹配。同距优先选择较小的行号。
class BFMatcher {
public:
    explicit BFMatcher(int normType = NORM_HAMMING, bool crossCheck = false);
    std::vector<DMatch> match(const Mat &query, const Mat &train) const;
    // 每个查询行返回至多 k 个匹配。交叉验证仅支持 k=1。
    std::vector<std::vector<DMatch>> knnMatch(const Mat &query, const Mat &train, int k) const;

private:
    bool crossCheck_;
};
} // namespace mycv
