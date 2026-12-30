#pragma once
#include <mycv/core/mat.hpp>

namespace mycv {
enum class StereoStatus : uint8_t { Invalid, Valid, PossibleOcclusion };

struct StereoResult {
    Mat disparity; // F32C1，左图坐标下的 xLeft - xRight，单位像素
    Mat depth; // F32C1，单位同 baseline
    Mat status; // U8C1，StereoStatus。无效及疑似遮挡处的视差、深度均为 0
};

// 已水平校正、主点相同的 U8C1 图对。搜索 [0, maxDisparity] 整数视差，
// 仅输出通过左右一致性检验的正视差。fx 为像素焦距，baseline 为正基线长度。
StereoResult stereoBlockMatch(const Mat &left, const Mat &right, double fx, double baseline,
                              int maxDisparity, int blockSize = 5);
} // namespace mycv
