#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/template_match.hpp>

namespace mycv {
namespace {
template <bool squared> TemplatePeak match(const Mat &image, const Mat &pattern, Mat *response) {
    // 保证所有整数分数转换为 double 后仍能精确比较。
    constexpr uint64_t maxTerm = squared ? 255 * 255 : 255;
    MYCV_ASSERT(uint64_t(pattern.rows) * pattern.cols <= (uint64_t{1} << 53) / maxTerm);
    const int h = image.rows - pattern.rows + 1, w = image.cols - pattern.cols + 1;
    TemplatePeak result{{0, 0, pattern.cols, pattern.rows}, std::numeric_limits<double>::infinity()};
    if (response) response->create(h, w, F64C1);
    for (int y = 0; y < h; ++y) {
        auto row = response ? response->ptr<double>(y) : nullptr;
        for (int x = 0; x < w; ++x) {
            uint64_t sum = 0;
            for (int i = 0; i < pattern.rows; ++i) {
                auto a = image.ptr(y + i) + x, b = pattern.ptr(i);
                for (int j = 0; j < pattern.cols; ++j) {
                    int d = int(a[j]) - b[j];
                    sum += squared ? d * d : std::abs(d);
                }
            }
            if (row) row[x] = double(sum);
            if (double(sum) < result.score) {
                result.score = double(sum);
                result.bounds.x = x;
                result.bounds.y = y;
            }
        }
    }
    return result;
}

template <bool centered, class Sum>
TemplatePeak correlateImpl(const Mat &image, const Mat &pattern, Mat *response) {
    const uint64_t count = uint64_t(pattern.rows) * pattern.cols;
    MYCV_ASSERT(count <= (uint64_t{1} << 53) / (255 * 255));
    const int h = image.rows - pattern.rows + 1, w = image.cols - pattern.cols + 1;
    const double invalid = std::numeric_limits<double>::quiet_NaN();
    TemplatePeak result{{}, invalid};
    uint64_t sumB = 0, squareB = 0;
    for (int i = 0; i < pattern.rows; ++i) {
        auto b = pattern.ptr(i);
        for (int j = 0; j < pattern.cols; ++j) {
            if constexpr (centered) sumB += b[j];
            squareB += b[j] * b[j];
        }
    }
    // 先积累整数矩，再用扩展精度去均值。常量窗口不参与最大值比较。
    auto product = [&](uint64_t cross, uint64_t a, uint64_t b) -> long double {
        if constexpr (centered) return (long double)cross * count - (long double)a * b;
        return cross;
    };
    const auto normB = product(squareB, sumB, sumB);
    if (response) response->create(h, w, F64C1);
    for (int y = 0; y < h; ++y) {
        auto row = response ? response->ptr<double>(y) : nullptr;
        for (int x = 0; x < w; ++x) {
            if (row) row[x] = invalid;
            if (normB <= 0) continue;
            Sum sumA = 0, squareA = 0, cross = 0;
            for (int i = 0; i < pattern.rows; ++i) {
                auto a = image.ptr(y + i) + x, b = pattern.ptr(i);
                for (int j = 0; j < pattern.cols; ++j) {
                    if constexpr (centered) sumA += a[j];
                    squareA += a[j] * a[j];
                    cross += a[j] * b[j];
                }
            }
            const auto normA = product(squareA, sumA, sumA);
            if (normA <= 0) continue;
            auto score = product(cross, sumA, sumB) / std::sqrt(normA * normB);
            double value = double(std::clamp(score, -1.L, 1.L));
            if (row) row[x] = value;
            if (!result.bounds.width || value > result.score) {
                result.score = value;
                result.bounds = {x, y, pattern.cols, pattern.rows};
            }
        }
    }
    return result;
}

template <bool centered> TemplatePeak correlate(const Mat &image, const Mat &pattern, Mat *response) {
    // 小模板的每个乘积最多为 255²，缩窄内层累加器仍保持整数精确。
    constexpr uint64_t limit = std::numeric_limits<uint32_t>::max() / (255 * 255);
    if (uint64_t(pattern.rows) * pattern.cols <= limit)
        return correlateImpl<centered, uint32_t>(image, pattern, response);
    return correlateImpl<centered, uint64_t>(image, pattern, response);
}

TemplatePeak evaluate(const Mat &image, const Mat &pattern, TemplateMetric metric, Mat *response) {
    MYCV_ASSERT(!image.empty() && !pattern.empty() && image.type == U8C1 && pattern.type == U8C1);
    MYCV_ASSERT(pattern.rows <= image.rows && pattern.cols <= image.cols);
    MYCV_ASSERT(metric >= TemplateMetric::SAD && metric <= TemplateMetric::ZNCC);
    if (metric == TemplateMetric::NCC) return correlate<false>(image, pattern, response);
    if (metric == TemplateMetric::ZNCC) return correlate<true>(image, pattern, response);
    return metric == TemplateMetric::SSD ? match<true>(image, pattern, response)
                                         : match<false>(image, pattern, response);
}
} // namespace

TemplatePeak matchTemplatePeak(const Mat &image, const Mat &pattern, TemplateMetric metric) {
    return evaluate(image, pattern, metric, nullptr);
}

TemplateMatch matchTemplate(const Mat &image, const Mat &pattern, TemplateMetric metric) {
    Mat response;
    auto peak = evaluate(image, pattern, metric, &response);
    return {peak.bounds, peak.score, std::move(response)};
}
} // namespace mycv
