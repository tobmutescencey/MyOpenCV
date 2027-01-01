#include "template_pyramid.hpp"
#include <algorithm>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/video/tracking.hpp>

namespace mycv {
namespace {
TemplatePeak matchLevel(const Mat &image, const Mat &pattern, TemplateMetric metric, int maxLevel,
                        int radius, Mat *cache) {
    // 纯色遮挡使所有窗口的去均值方差为零，避免粗层失败后逐层全图搜索。
    if (metric == TemplateMetric::ZNCC) {
        const auto first = image.ptr(0)[0];
        bool flat = true;
        for (int y = 0; y < image.rows && flat; ++y) {
            auto row = image.ptr(y);
            flat = std::all_of(row, row + image.cols, [first](uint8_t v) { return v == first; });
        }
        if (flat) return {{}, std::numeric_limits<double>::quiet_NaN()};
    }
    Rect region{0, 0, image.cols, image.rows};
    // 降采样后的模板每边至少保留 8 个像素。粗层无有效响应时恢复整层搜索。
    if (maxLevel && std::min(pattern.rows, pattern.cols) >= 15) {
        Mat temporary;
        Mat &down = cache ? *cache : temporary;
        if (down.empty()) down = pyrDown(image);
        auto coarse = matchLevel(down, pyrDown(pattern), metric, maxLevel - 1, radius,
                                 cache ? cache + 1 : nullptr);
        if (coarse.bounds.width) {
            auto range = [radius](int pos, int size, int length) {
                const int last = size - length;
                const int center = std::min(2 * pos, last);
                return Range{center - std::min(radius, center),
                             center + std::min(radius, last - center) + length};
            };
            auto x = range(coarse.bounds.x, image.cols, pattern.cols);
            auto y = range(coarse.bounds.y, image.rows, pattern.rows);
            region = {x.start, y.start, x.end - x.start, y.end - y.start};
        }
    }
    auto result = matchTemplatePeak(image.roi(region), pattern, metric);
    if (!result.bounds.width && (region.width != image.cols || region.height != image.rows))
        result = matchTemplatePeak(image, pattern, metric);
    else if (result.bounds.width) {
        result.bounds.x += region.x;
        result.bounds.y += region.y;
    }
    return {result.bounds, result.score};
}
} // namespace

TemplatePeak detail::SearchPyramid::match(const Mat &pattern, int depth) {
    MYCV_ASSERT(depth >= 0 && depth <= 3);
    return matchLevel(image, pattern, TemplateMetric::ZNCC, depth, 2, levels);
}

TemplatePeak matchTemplatePyramid(const Mat &image, const Mat &pattern, TemplateMetric metric,
                                  int maxLevel, int radius) {
    MYCV_ASSERT(maxLevel >= 0 && radius >= 0);
    MYCV_ASSERT(!image.empty() && !pattern.empty() && image.type == U8C1 && pattern.type == U8C1);
    MYCV_ASSERT(pattern.rows <= image.rows && pattern.cols <= image.cols);
    return matchLevel(image, pattern, metric, maxLevel, radius, nullptr);
}
} // namespace mycv
