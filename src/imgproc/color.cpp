#include "detail.hpp"
#include "gray.hpp"
#include "hsv.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/core/saturate.hpp>
#include <mycv/core/stat.hpp>

namespace mycv {
namespace {
// 返回加入半个量化单位后的分子，除以色差 d 后得到色相。红色附近舍入到 180 时回绕。
int hueNumerator(int b, int g, int r, int v, int d) {
    int sector = v == r ? g - b : v == g ? 2 * d + b - r : 4 * d + r - g;
    int h = 30 * sector + d / 2;
    if (h < 0) h += 180 * d;
    return h;
}

void hsvRow(const uint8_t *src, uint8_t *dst, int width) {
    for (int x = 0; x < width; ++x, src += 3, dst += 3) {
        int b = src[0], g = src[1], r = src[2];
        int v = std::max({b, g, r}), d = v - std::min({b, g, r});
        dst[0] = d ? uint8_t(hueNumerator(b, g, r, v, d) / d) : 0;
        dst[1] = v ? uint8_t((255 * d + v / 2) / v) : 0;
        dst[2] = uint8_t(v);
    }
}
} // namespace

namespace detail {
void validateHsvRange(HsvRange t, HsvLighting light) {
    MYCV_ASSERT(light.blockWidth >= 0 && light.maxGlareWidth >= 0);
    MYCV_ASSERT(light.vFloor >= 0 && light.vFloor <= t.vMin);
    MYCV_ASSERT(t.hMin >= 0 && t.hMin < 180 && t.hMax >= 0 && t.hMax < 180);
    MYCV_ASSERT(t.sMin >= 0 && t.sMin <= t.sMax && t.sMax <= 255);
    MYCV_ASSERT(t.vMin >= 0 && t.vMin <= t.vMax && t.vMax <= 255);
}

static void maskBlock(const uint8_t *src, uint8_t *mask, int width, const HsvRange &t) {
    // 先筛亮度和饱和度。利用 floor(a/b) <= k 等价于 a < (k+1)b，避免逐像素除法。
    const bool wrap = t.hMin > t.hMax;
    for (int x = 0; x < width; ++x, src += 3) {
        int b = src[0], g = src[1], r = src[2];
        int v = std::max({b, g, r});
        mask[x] = 0;
        if (v < t.vMin || v > t.vMax) continue;
        int d = v - std::min({b, g, r});
        if (!d) {
            if (t.sMin == 0 && (wrap || t.hMin == 0)) mask[x] = 255;
            continue;
        }
        int s = 255 * d + v / 2;
        if (s < t.sMin * v || s >= (t.sMax + 1) * v) continue;
        int h = hueNumerator(b, g, r, v, d);
        bool lower = h >= t.hMin * d, upper = h < (t.hMax + 1) * d;
        if (wrap ? lower || upper : lower && upper) mask[x] = 255;
    }
}

void hsvMaskRow(const uint8_t *src, uint8_t *mask, int width, const HsvRange &range,
                HsvLighting light) {
    if (!light.blockWidth) {
        maskBlock(src, mask, width, range);
    } else {
        for (int x = 0; x < width;) {
            int n = std::min(light.blockWidth, width - x);
            auto begin = src + size_t(x) * 3;
            int peak = *std::max_element(begin, begin + size_t(n) * 3);
            auto local = range;
            local.vMin = std::max(light.vFloor, (range.vMin * peak + 127) / 255);
            maskBlock(begin, mask + x, n, local);
            x += n;
        }
    }
    if (!light.maxGlareWidth || range.vMax != 255) return;
    // 跨块检查整段缺口。只推断掩膜，不能从截断的通道还原原始颜色。
    int left = -1;
    for (int x = 0; x < width; ++x) {
        if (mask[x]) {
            if (left >= 0 && x - left > 1 && x - left - 1 <= light.maxGlareWidth)
                std::fill(mask + left + 1, mask + x, uint8_t(255));
            left = x;
        } else if (left >= 0) {
            auto p = src + size_t(x) * 3;
            int low = std::min({p[0], p[1], p[2]});
            if (std::max({p[0], p[1], p[2]}) != 255 || 255 - low >= range.sMin) left = -1;
        }
    }
}
} // namespace detail

static void checkColorViews(ConstImageView src, ImageView dst, int outputType) {
    MYCV_ASSERT(src.type == U8C3 && dst.type == outputType);
    MYCV_ASSERT(src.rows == dst.rows && src.cols == dst.cols);
    MYCV_ASSERT(!detail::pixelOverlap(src, dst));
}

static void convertRows(ConstImageView src, ImageView dst, int code) {
    detail::parallelRows(dst, [&](int y) {
        if (code == COLOR_BGR2GRAY)
            detail::grayRow(src.ptr(y), dst.ptr(y), src.cols);
        else
            hsvRow(src.ptr(y), dst.ptr(y), src.cols);
    });
}

void cvtColor(ConstImageView src, ImageView dst, int code) {
    MYCV_ASSERT(code == COLOR_BGR2GRAY || code == COLOR_BGR2HSV);
    checkColorViews(src, dst, code == COLOR_BGR2GRAY ? U8C1 : U8C3);
    convertRows(src, dst, code);
}

Mat cvtColor(const Mat &src, int code) {
    Mat dst;
    cvtColor(src, dst, code);
    return dst;
}

void cvtColor(const Mat &input, Mat &dst, int code) {
    MYCV_ASSERT(code == COLOR_BGR2GRAY || code == COLOR_BGR2HSV);
    MYCV_ASSERT(!input.empty() && input.type == U8C3);
    const Mat src = detail::readable(input, dst);
    dst.create(src.rows, src.cols, code == COLOR_BGR2GRAY ? U8C1 : U8C3);
    convertRows(ConstImageView(src), ImageView(dst), code);
}

Mat grayWorld(const Mat &bgr) {
    Mat dst;
    grayWorld(bgr, dst);
    return dst;
}

void grayWorld(const Mat &input, Mat &dst) {
    MYCV_ASSERT(!input.empty() && input.type == U8C3);
    const Mat src = &input == &dst ? input : detail::readable(input, dst);
    auto avg = mean(src);
    double gain[3]{1, 1, 1};
    if (avg[0] > 0 && avg[1] > 0 && avg[2] > 0) {
        double target = (avg[0] + avg[1] + avg[2]) / 3;
        for (int c = 0; c < 3; ++c)
            gain[c] = target / avg[c];
    }
    dst.create(src.rows, src.cols, U8C3);
    detail::parallelRows(dst, [&](int y) {
        auto p = src.ptr(y);
        auto q = dst.ptr(y);
        for (int x = 0; x < src.cols; ++x, p += 3, q += 3)
            for (int c = 0; c < 3; ++c)
                q[c] = saturate_cast<uint8_t>(p[c] * gain[c]);
    });
}

Mat normalizeBrightness(const Mat &src, double target) {
    Mat dst;
    normalizeBrightness(src, dst, target);
    return dst;
}

void normalizeBrightness(const Mat &src, Mat &dst, double target) {
    MYCV_ASSERT(!src.empty() && (src.type == U8C1 || src.type == U8C3));
    MYCV_ASSERT(target >= 0 && target <= 255);
    auto avg = mean(src);
    double brightness = avg[0];
    if (src.type == U8C3)
        brightness =
            (detail::grayBlue * avg[0] + detail::grayGreen * avg[1] + detail::grayRed * avg[2]) /
            32768;
    src.convertTo(dst, -1, brightness > 0 ? target / brightness : 1);
}

Mat inRange(const Mat &src, Scalar lower, Scalar upper) {
    Mat dst;
    inRange(src, dst, lower, upper);
    return dst;
}

void inRange(const Mat &input, Mat &dst, Scalar lower, Scalar upper) {
    int cn = channels(input.type);
    MYCV_ASSERT(!input.empty() && depthOf(input.type) == DEPTH_8U && cn >= 1 && cn <= 4);
    int lo[4], hi[4];
    for (int c = 0; c < cn; ++c) {
        MYCV_ASSERT(std::isfinite(lower[c]) && std::isfinite(upper[c]));
        lo[c] = int(std::ceil(std::clamp(lower[c], 0., 256.)));
        hi[c] = int(std::floor(std::clamp(upper[c], -1., 255.)));
    }
    const Mat src = detail::readable(input, dst);
    dst.create(src.rows, src.cols, U8C1);
    detail::parallelRows(dst, [&](int y) {
        auto p = src.ptr(y);
        auto mask = dst.ptr(y);
        for (int x = 0; x < src.cols; ++x, p += cn) {
            bool hit = true;
            for (int c = 0; c < cn; ++c)
                hit &= p[c] >= lo[c] && p[c] <= hi[c];
            mask[x] = hit ? 255 : 0;
        }
    });
}

HsvRange adaptHsvRange(const Mat &bgr, HsvRange range, double quantile) {
    MYCV_ASSERT(!bgr.empty() && bgr.type == U8C3 && quantile >= 0 && quantile <= 1);
    detail::validateHsvRange(range);
    size_t saturation[256]{}, value[256]{}, count = 0;
    for (int y = 0; y < bgr.rows; ++y) {
        auto p = bgr.ptr(y);
        for (int x = 0; x < bgr.cols; ++x, p += 3) {
            uint8_t hsv[3];
            hsvRow(p, hsv, 1);
            auto [h, s, v] = hsv;
            bool hue = range.hMin <= range.hMax ? h >= range.hMin && h <= range.hMax
                                                : h >= range.hMin || h <= range.hMax;
            if (!hue || s < range.sMin || s > range.sMax || v < range.vMin || v > range.vMax)
                continue;
            ++saturation[s];
            ++value[v];
            ++count;
        }
    }
    if (!count) return range;
    auto lower = [&](const size_t *hist) {
        size_t rank = size_t(quantile * (count - 1));
        for (int i = 0; i < 256; ++i) {
            if (rank < hist[i]) return i;
            rank -= hist[i];
        }
        return 255;
    };
    range.sMin = lower(saturation);
    range.vMin = lower(value);
    return range;
}

static void maskRows(ConstImageView src, ImageView dst, HsvRange range, HsvLighting lighting) {
    detail::parallelRows(
        dst, [&](int y) { detail::hsvMaskRow(src.ptr(y), dst.ptr(y), src.cols, range, lighting); });
}

Mat hsvMask(const Mat &bgr, HsvRange range) { return hsvMask(bgr, range, {}); }

Mat hsvMask(const Mat &bgr, HsvRange range, HsvLighting lighting) {
    Mat dst;
    hsvMask(bgr, dst, range, lighting);
    return dst;
}

void hsvMask(const Mat &input, Mat &dst, HsvRange range) { hsvMask(input, dst, range, {}); }

void hsvMask(const Mat &input, Mat &dst, HsvRange range, HsvLighting lighting) {
    MYCV_ASSERT(!input.empty() && input.type == U8C3);
    detail::validateHsvRange(range, lighting);
    const Mat src = detail::readable(input, dst);
    dst.create(src.rows, src.cols, U8C1);
    maskRows(ConstImageView(src), ImageView(dst), range, lighting);
}

void hsvMask(ConstImageView src, ImageView dst, HsvRange range, HsvLighting lighting) {
    detail::validateHsvRange(range, lighting);
    checkColorViews(src, dst, U8C1);
    maskRows(src, dst, range, lighting);
}
} // namespace mycv
