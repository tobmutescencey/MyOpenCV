#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mycv/imgproc/template_match.hpp>
#include <random>
#ifdef MYCV_MEMORY_STATS
#include "../src/core/memory_stats.hpp"
#endif

using namespace mycv;

static void fillRandom(Mat &image, std::mt19937 &rng) {
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x)
            image.ptr(y)[x] = 32 + rng() % 192;
}

static void experiment(TemplateMetric metric) {
    std::mt19937 rng(410);
    Mat image(120, 160, U8C1), pattern(16, 16, U8C1);
    fillRandom(image, rng);
    fillRandom(pattern, rng);
    const Rect target{91, 57, pattern.cols, pattern.rows};
    auto patch = image.roi(target);
    auto place = [&](int bias, int noise) {
        for (int y = 0; y < patch.rows; ++y)
            for (int x = 0; x < patch.cols; ++x)
                patch.ptr(y)[x] = pattern.ptr(y)[x] + bias + int(rng() % (2 * noise + 1)) - noise;
    };
    place(0, 0);
    std::printf("%s\n", metric == TemplateMetric::SAD ? "SAD" : "SSD");
    for (int i = 0; i < 5; ++i)
        matchTemplate(image, pattern, metric);
    double times[40];
    using Clock = std::chrono::steady_clock;
    for (auto &ms : times) {
        auto start = Clock::now();
        auto m = matchTemplate(image, pattern, metric);
        ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    std::sort(times, times + 40);
    std::printf("P50=%.3f ms P95=%.3f ms\n", times[19], times[37]);
#ifdef MYCV_MEMORY_STATS
    detail::resetBufferPeak();
    auto before = detail::bufferStats();
    {
        auto m = matchTemplate(image, pattern, metric);
        auto after = detail::bufferStats();
        std::printf("Mat allocations=%zu peak delta=%zu B\n",
                    after.allocations - before.allocations, after.peakBytes - before.liveBytes);
    }
#endif
    // 演示阈值，按每像素平均绝对差或均方根差判断。
    auto accepted = [&](double score) {
        double mean = score / (pattern.rows * pattern.cols);
        return (metric == TemplateMetric::SAD ? mean : std::sqrt(mean)) <= 15;
    };
    for (int mode = 0; mode < 3; ++mode) {
        if (mode == 1) place(12, 0);
        if (mode == 2) place(0, 8);
        auto m = matchTemplate(image, pattern, metric);
        auto r = m.bounds;
        std::printf("%s rect=(%d,%d,%d,%d) score=%.0f response=%dx%d error=%.1f px accepted=%d\n",
                    mode == 0   ? "clean"
                    : mode == 1 ? "bias"
                                : "noise",
                    r.x, r.y, r.width, r.height, m.score, m.response.cols, m.response.rows,
                    std::hypot(r.x - target.x, r.y - target.y), int(accepted(m.score)));
    }
    for (int similar = 0; similar < 2; ++similar) {
        int falsePositives = 0;
        for (int i = 0; i < 32; ++i) {
            fillRandom(image, rng);
            // 相似干扰物保留模板上方 13 行，底部 3 行为独立随机纹理。
            if (similar)
                for (int y = 0; y < 13; ++y)
                    std::copy_n(pattern.ptr(y), pattern.cols, patch.ptr(y));
            falsePositives += accepted(matchTemplate(image, pattern, metric).score);
        }
        std::printf("%s false accepts=%d/32\n", similar ? "distractor" : "background",
                    falsePositives);
    }
}

static void compareSearch(TemplateMetric metric) {
    using Clock = std::chrono::steady_clock;
    std::mt19937 rng(420);
    Mat image(121, 161, U8C1), pattern(31, 33, U8C1);
    double times[3][40]{};
    int misses[3]{};
    double worst[3]{};
    for (int i = -5; i < 40; ++i) {
        fillRandom(image, rng);
        int x = rng() % 129, y = rng() % 91;
        for (int j = 0; j < pattern.rows; ++j)
            for (int k = 0; k < pattern.cols; ++k) {
                int value = rng() % 100;
                pattern.ptr(j)[k] = value;
                image.ptr(y + j)[x + k] = 2 * value + (metric == TemplateMetric::ZNCC ? 35 : 0);
            }
        for (int mode = 0; mode < 3; ++mode) {
            auto start = Clock::now();
            auto m = matchTemplatePyramid(image, pattern, metric, mode);
            auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            if (i < 0) continue;
            times[mode][i] = ms;
            auto error = std::hypot(m.bounds.x - x, m.bounds.y - y);
            worst[mode] = std::max(worst[mode], error);
            misses[mode] += !m.bounds.width || error > 0;
        }
    }
    std::printf("%s 161x121 / 33x31\n", metric == TemplateMetric::NCC ? "NCC" : "ZNCC");
    for (int mode = 0; mode < 3; ++mode) {
        std::sort(times[mode], times[mode] + 40);
        std::printf("level=%d misses=%d/40 worst=%.2f px P50=%.3f ms P95=%.3f ms speedup=%.2fx",
                    mode, misses[mode], worst[mode], times[mode][19], times[mode][37],
                    times[0][19] / times[mode][19]);
#ifdef MYCV_MEMORY_STATS
        detail::resetBufferPeak();
        auto before = detail::bufferStats();
        matchTemplatePyramid(image, pattern, metric, mode);
        auto after = detail::bufferStats();
        std::printf(" Mat allocations=%zu peak delta=%zu B", after.allocations - before.allocations,
                    after.peakBytes - before.liveBytes);
#endif
        std::puts("");
    }
}

int main() {
    experiment(TemplateMetric::SAD);
    experiment(TemplateMetric::SSD);
    compareSearch(TemplateMetric::NCC);
    compareSearch(TemplateMetric::ZNCC);
}
