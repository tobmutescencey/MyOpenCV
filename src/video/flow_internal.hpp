#pragma once
#include "../core/workspace.hpp"
#include <mycv/video/tracking.hpp>

namespace mycv::detail {
using Pyramid = std::vector<Mat>;

// 第 0 层由调用方提供，后续层复用同尺寸的独占缓冲区。
void downsample(Pyramid &levels, Workspace &workspace, Size window = {21, 21}, int maxLevel = 3);
void trackLevels(Workspace &workspace, const Pyramid &a, const Pyramid &b, const std::vector<Point2f> &prevPoints,
                 std::vector<Point2f> &nextPoints, std::vector<uint8_t> &status,
                 std::vector<float> &error, Size window = {21, 21}, int maxIterations = 30,
                 double epsilon = .01, double minEigenvalue = 1e-4);
} // namespace mycv::detail
