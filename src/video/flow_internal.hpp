#pragma once
#include "../core/workspace.hpp"
#include <mycv/video/tracking.hpp>

namespace mycv::detail {
using Pyramid = std::vector<Mat>;

// count 是每帧的层数（含原图），bytes 是两帧合计的像素存储。
struct PyramidLayout {
    int count = 1;
    size_t bytes = 0;
};
// 独立 LK 借用输入，只计降采样层的字节。
PyramidLayout pyramidLayout(Size size, Size window = {21, 21}, int maxLevel = 3);

// U8C1 降采样与 LK 不同时占用工作区，含固定缓冲首地址的对齐余量。
size_t flowScratchBytes(Size size, Size window, int maxLevel);

// 第 0 层由调用方提供，后续层复用同尺寸的独占缓冲区。
void downsample(Pyramid &levels, Workspace &workspace, Size window = {21, 21}, int maxLevel = 3,
                uint8_t *storage = nullptr);
void trackLevels(Workspace &workspace, const Pyramid &a, const Pyramid &b,
                 const std::vector<Point2f> &prevPoints, std::vector<Point2f> &nextPoints,
                 std::vector<uint8_t> &status, std::vector<float> &error, Size window = {21, 21},
                 int maxIterations = 30, double epsilon = .01, double minEigenvalue = 1e-4);
} // namespace mycv::detail
