#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mycv/mycv.hpp>
#include <stdexcept>
#include <vector>

using namespace mycv;

static void evaluate(const char *scene, const Mat &image, const Mat &labels,
                     const Mat &prior = {}) {
    if (image.type != U8C3 || labels.type != U8C1 || image.rows != labels.rows ||
        image.cols != labels.cols)
        throw std::invalid_argument("Expected color image and matching grayscale labels");
    const HsvRange fixed{170, 10, 100, 255, 80, 255};
    const HsvRange broad{170, 10, 60, 255, 20, 255};
    auto score = [&](const char *method, HsvRange range, HsvLighting light = {}) {
        Mat mask;
        hsvMask(image, mask, range, light);
        std::vector<double> times;
        for (int i = 0; i < 40; ++i) {
            auto start = std::chrono::steady_clock::now();
            hsvMask(image, mask, range, light);
            auto elapsed = std::chrono::steady_clock::now() - start;
            times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        }
        std::sort(times.begin(), times.end());
        size_t tp = 0, fp = 0, fn = 0, tn = 0;
        for (int y = 0; y < image.rows; ++y) {
            for (int x = 0; x < image.cols; ++x) {
                bool hit = mask.ptr(y)[x] != 0;
                switch (labels.ptr(y)[x]) {
                case 255:
                    ++(hit ? tp : fn);
                    break;
                case 0:
                    ++(hit ? fp : tn);
                    break;
                case 128:
                    break;
                default:
                    throw std::invalid_argument("Labels must be 0, 128 or 255");
                }
            }
        }
        if (!tp && !fp && !fn && !tn) throw std::invalid_argument("No labeled pixels");
        std::printf("%s %-8s S>=%3d V>=%3d TP=%zu FP=%zu FN=%zu TN=%zu", scene, method, range.sMin,
                    range.vMin, tp, fp, fn, tn);
        if (fp + tn) std::printf(" FPR=%.2f%%", 100.0 * fp / (fp + tn));
        if (fn + tp) std::printf(" FNR=%.2f%%", 100.0 * fn / (fn + tp));
        std::printf(" P95=%.3f ms\n", times[37]);
    };
    score("fixed", fixed);
    score("low-V", {170, 10, 100, 255, 20, 255});
    score("broad", broad);
    score("adaptive", adaptHsvRange(image, broad));
    score("local", fixed, {32, 20, 0});
    score("glare", fixed, {32, 20, 48});
    if (!prior.empty()) {
        auto learned = adaptHsvRange(prior, broad);
        score("roi-raw", learned, {32, 20, 48});
        // 为下一帧光照变化留出余量，保留初始范围的下限。
        learned.sMin = std::max(broad.sMin, learned.sMin / 2);
        learned.vMin = std::max(broad.vMin, learned.vMin / 2);
        score("roi", learned, {32, 20, 48});
    }
    std::printf("row workspace fixed=%zu B compensated=%zu B\n",
                rowPipelineWorkspaceBytes({image.cols, image.rows}, {RowStep::hsvMask(fixed)}),
                rowPipelineWorkspaceBytes({image.cols, image.rows},
                                          {RowStep::hsvMask(fixed, {32, 20, 48})}));
}

int main(int argc, char **argv) try {
    if (argc == 3 || argc == 4) {
        evaluate(argv[1], imread(argv[1]), imread(argv[2]), argc == 4 ? imread(argv[3]) : Mat{});
        return 0;
    }
    if (argc != 1)
        throw std::invalid_argument("Usage: sample_hsv_quality [image labels.pgm [target.ppm]]");
    Mat image(240, 320, U8C3), labels(240, 320, U8C1);
    Mat prior;
    for (int mode = 0; mode < 3; ++mode) {
        for (int y = 0; y < image.rows; ++y) {
            for (int x = 0; x < image.cols; ++x) {
                bool target = y >= 80 && y < 160;
                labels.ptr(y)[x] = target ? 255 : 0;
                // 上方为低饱和度红色干扰，下方为蓝色背景。
                int b = target ? 25 : y < 80 ? 100 : 180;
                int g = target ? 35 : 95;
                int r = target ? 210 : y < 80 ? 140 : 55;
                int gain = mode == 0 ? 100 : 15 + 85 * x / (image.cols - 1);
                int glare = mode == 2 ? std::max(0, 230 - 4 * std::abs(x - 230)) : 0;
                auto pixel = image.ptr(y) + 3 * x;
                for (int c : {b, g, r})
                    *pixel++ = uint8_t(std::min(255, c * gain / 100 + glare));
            }
        }
        evaluate(mode == 0 ? "uniform" : mode == 1 ? "gradient" : "glare", image, labels, prior);
        prior = image.roi({0, 100, image.cols, 40}).clone();
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
