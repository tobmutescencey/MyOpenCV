#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mycv/mycv.hpp>
#include <random>

// 对照路径只用于本例 640×480 亮前景。32 位积分图的最大值为 78,336,000。
static void thresholdFrame(const mycv::Mat &frame, mycv::Mat &mask, std::vector<uint32_t> &sum,
                           int radius, int contrast) {
    int stride = frame.cols + 1;
    for (int y = 0; y < frame.rows; ++y) {
        auto row = frame.ptr(y);
        auto prev = sum.data() + y * stride;
        auto next = prev + stride;
        uint32_t total = 0;
        for (int x = 0; x < frame.cols; ++x) {
            total += row[x];
            next[x + 1] = total + prev[x + 1];
        }
    }
    for (int y = 0; y < frame.rows; ++y) {
        int top = std::max(0, y - radius), bottom = std::min(frame.rows, y + radius + 1);
        auto a = sum.data() + top * stride, b = sum.data() + bottom * stride;
        auto src = frame.ptr(y);
        auto dst = mask.ptr(y);
        for (int x = 0; x < frame.cols; ++x) {
            int l = std::max(0, x - radius), r = std::min(frame.cols, x + radius + 1);
            int value = int((b[r] - b[l]) - (a[r] - a[l]));
            dst[x] = (src[x] - contrast) * (r - l) * (bottom - top) > value ? 255 : 0;
        }
    }
}

static void benchmark(bool gradient, int radiusWindow, bool staged = false) {
    using namespace mycv;
    Mat frame = Mat::zeros(480, 640, U8C1);
    MarkerOptions options;
    options.localRadius = staged ? 0 : radiusWindow;
    Mat mask;
    std::vector<uint32_t> sum;
    if (staged) {
        mask = Mat::zeros(frame.rows, frame.cols, U8C1);
        sum.resize((frame.rows + 1) * (frame.cols + 1));
    }
    options.minContrast = 24;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> noise(-7, 7);
    std::vector<uint8_t> storage(markerWorkspaceBytes(frame.cols, options));
    Workspace workspace(storage.data(), storage.size());
    std::vector<GeometricMarker> results;
    results.reserve(8);
    std::vector<double> times;
    int hits = 0, extras = 0, highQuality[3]{};
    double maxError = 0;
    for (int i = 0; i < 120; ++i) {
        frame.setTo(45);
        double angle = (i + .37) * .113;
        double c = std::cos(angle), s = std::sin(angle);
        double radius = 15 + (i * 17 % 57);
        double cy = 240.25 + 80 * std::cos(.17 * i);
        double offset = .3 + 13 * std::sin(.2 * i);
        for (int k = 0; k < 3; ++k) {
            double cx = 110 + 210 * k + offset;
            for (int y = int(cy) - 72; y <= int(cy) + 72; ++y) {
                auto row = frame.ptr(y);
                for (int x = int(cx) - 72; x <= int(cx) + 72; ++x) {
                    double dx = (x - cx) / radius, dy = (y - cy) / radius;
                    double u = c * dx + s * dy, v = c * dy - s * dx;
                    bool hit = k == 0   ? dx * dx + dy * dy <= 1
                               : k == 1 ? std::abs(u) + std::abs(v) <= 1
                                        : u <= .5 && std::sqrt(3.) * std::abs(v) <= u + 1;
                    if (hit) row[x] = uint8_t(150 + i % 100);
                }
            }
        }
        frame.roi({20, 40, 125, 20}).setTo(200);
        frame.roi({430, 400, 7, 7}).setTo(255);
        if (gradient) {
            for (int y = 0; y < frame.rows; ++y) {
                auto row = frame.ptr(y);
                for (int x = 0; x < frame.cols; ++x) {
                    int bg = 12 + (i % 2 ? x : 639 - x) * 126 / 639 + y * 16 / 479;
                    row[x] = uint8_t(bg + (row[x] > 100 ? 85 : 0) + noise(rng));
                }
            }
        }
        auto start = std::chrono::steady_clock::now();
        if (staged) thresholdFrame(frame, mask, sum, radiusWindow, options.minContrast);
        detectGeometricMarkers(staged ? mask : frame, results, workspace, options);
        auto elapsed = std::chrono::steady_clock::now() - start;
        times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        bool seen[3]{};
        for (auto &marker : results) {
            int k = int(marker.shape);
            double error =
                std::hypot(marker.center.x - (110 + 210 * k + offset), marker.center.y - cy);
            if (seen[k] || error > 1) {
                ++extras;
                continue;
            }
            seen[k] = true;
            ++hits;
            if (marker.quality >= .5) ++highQuality[k];
            maxError = std::max(maxError, error);
        }
    }
    std::sort(times.begin(), times.end());
    if (staged)
        std::printf("staged extra=%zu B ", sum.size() * sizeof(uint32_t) + frame.rows * frame.cols);
    std::printf("%s radius=%d ", gradient ? "gradient+noise" : "uniform", radiusWindow);
    std::printf("hits %d/360, extras %d, max center error %.3f px, P50 %.3f ms, P95 %.3f ms, "
                "workspace %zu B, heap blocks %zu\n",
                hits, extras, maxError, times[59], times[113], workspace.peakBytes(),
                workspace.allocations());
    std::printf("quality >= 0.5: circles %d/120, squares %d/120, triangles %d/120\n",
                highQuality[0], highQuality[1], highQuality[2]);
}

int main() {
    benchmark(false, 0);
    benchmark(true, 0);
    benchmark(true, 100);
    benchmark(true, 100, true);
}
