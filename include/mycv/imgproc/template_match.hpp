#pragma once
#include <mycv/core/mat.hpp>

namespace mycv {
enum class TemplateMetric { SAD, SSD, NCC, ZNCC };

struct TemplateMatch {
    Rect bounds; // 相对搜索图的最佳匹配区域
    double score; // SAD、SSD 取最小，NCC、ZNCC 取最大
    Mat response; // F64C1，各位置以模板左上角为索引
};

// 两幅输入均为非空 U8C1。仅计算模板完整落入搜索图的位置。
// 归一化分母为零时响应为 NaN，全部无效时 bounds 为空且 score 为 NaN。
// 同分时取行号最小、再取列号最小的位置。最佳位置不保证目标存在。
TemplateMatch matchTemplate(const Mat &image, const Mat &pattern, TemplateMetric metric);

struct TemplatePeak {
    Rect bounds;
    double score;
};

// 精确搜索，与 matchTemplate 同分同位置，省去整幅响应图。
TemplatePeak matchTemplatePeak(const Mat &image, const Mat &pattern, TemplateMetric metric);

// 近似搜索，只返回原图上的最佳候选。maxLevel 为最多降采样次数，0 表示全图搜索。
// 每层在上一层候选映射位置附近搜索，radius 为每侧搜索半径。
TemplatePeak matchTemplatePyramid(const Mat &image, const Mat &pattern, TemplateMetric metric,
                                  int maxLevel = 1, int radius = 3);
} // namespace mycv
