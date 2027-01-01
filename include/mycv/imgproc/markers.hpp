#pragma once
#include <limits>
#include <mycv/core/mat.hpp>
#include <mycv/core/workspace.hpp>
#include <mycv/imgproc/color.hpp>
#include <optional>
#include <vector>

namespace mycv {
enum class MarkerShape { Circle, Square, Triangle };

struct GeometricMarker {
    MarkerShape shape;
    Rect bounds;
    Point2f center;
    std::size_t pixels;
    double quality = 0; // [0,1] 形状特征相对判定边界的余量，非概率
};

struct MarkerOptions {
    int threshold = 127; // 亮前景 > threshold，暗前景 <= threshold
    bool dark = false;
    std::size_t minPixels = 100;
    int localRadius = 0; // 0 使用固定阈值，1..32767 启用局部均值，忽略 threshold
    int minContrast = 15; // 亮度相对局部均值的有向差值须严格大于此值
    double minQuality = 0; // 保留 quality >= minQuality 的结果
};

// limit 与检测接口一致。outputBytes 只计保留的 GeometricMarker 元素。
MemoryRequirement markerMemory(Size size, const MarkerOptions &options = {},
                               std::size_t limit = std::numeric_limits<std::size_t>::max());
// 固定 Workspace 的保守容量，包含起始对齐，不含输出向量。
std::size_t markerWorkspaceBytes(int width);
std::size_t markerWorkspaceBytes(int width, const MarkerOptions &options);

// U8C1，8 连通。识别完整、近正视的实心圆、正方形和等边三角形。
// 接触图像边界的分量跳过。输出按分量结束的顺序写入。
void detectGeometricMarkers(const Mat &gray, std::vector<GeometricMarker> &out,
                            Workspace &workspace, const MarkerOptions &options = {});
std::vector<GeometricMarker> detectGeometricMarkers(const Mat &gray,
                                                    const MarkerOptions &options = {});

struct ColorMarkerOptions {
    HsvRange range;
    HsvLighting lighting{};
    std::size_t minPixels = 100;
    std::size_t maxPixels = std::numeric_limits<std::size_t>::max();
    double maxAspect = std::numeric_limits<double>::infinity(); // 外接框长边 / 短边
    double minQuality = 0;
    double circleAnisotropyLimit = .012; // 圆形归一化二阶矩方向差异上限
    std::optional<MarkerShape> shape{}; // 留空时接受三种形状
    Point requiredPixel{-1, -1}; // 仅保留包含该前景像素的分量，(-1,-1) 表示不限
};

// U8C3 BGR，逐行筛选并按 8 连通分类，跳过触边分量。容量不含结果向量。
MemoryRequirement colorMarkerMemory(Size size, const ColorMarkerOptions &options,
                                    std::size_t limit = std::numeric_limits<std::size_t>::max());
std::size_t colorMarkerWorkspaceBytes(Size size, const ColorMarkerOptions &options);
void detectColorMarkers(const Mat &bgr, std::vector<GeometricMarker> &out, Workspace &workspace,
                        const ColorMarkerOptions &options);
std::vector<GeometricMarker> detectColorMarkers(const Mat &bgr, const ColorMarkerOptions &options);
// 最多写入 limit 个，返回筛选后的总数（包括未写入的候选）。
std::size_t detectGeometricMarkers(const Mat &gray, std::vector<GeometricMarker> &out,
                                   Workspace &workspace, const MarkerOptions &options,
                                   std::size_t limit);
// 最多写入 limit 个，返回筛选后的总数（包括未写入的候选）。
std::size_t detectColorMarkers(const Mat &bgr, std::vector<GeometricMarker> &out,
                               Workspace &workspace, const ColorMarkerOptions &options,
                               std::size_t limit);
} // namespace mycv
