#pragma once
#include <cstddef>

namespace mycv {
// 默认以相对工作量计分。标定时各项系数应使用一致的代价单位。
// 算子按输出像素计费，blurEdge 按窗口初始化时访问的采样点计费。
struct GraphCostModel {
    double bgr = 5, gray = 1, yuv422 = 3, rgb565 = 7;
    double down = 32, blur = 8, blurEdge = 1;
    double gaussian = 12, gaussianBinary = 13, binary = 1, subtract = 2;
    double erode = 8, dilate = 8, maskErode = 5, maskDilate = 5;
    double transferByte = 1, dispatchRow = 32, tileSetup = 256;
    // 当 arena 超过缓存预算时，可额外计入数据传输代价。
    std::size_t cacheBytes = 0;
    double spillByte = 0;

    bool valid() const noexcept;
    // 用 VGA 分辨率的 YUYV 移动矩形场景标定部分权重。
    // 未测量的系数沿用通用默认值，总分不能直接换算为设备耗时。
    static GraphCostModel f407Vga();
};

struct GraphCost {
    double compute = 0, repeated = 0, transfer = 0, dispatch = 0, cache = 0;
    double transferBytes = 0;
    std::size_t tiles = 0; // 非 MIN_COST 策略为 0，未分块的代价候选为 1。

    double total() const noexcept { return compute + repeated + transfer + dispatch + cache; }
};
} // namespace mycv
