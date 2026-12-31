#include <algorithm>
#include <chrono>
#include <cstdio>
#include <mycv/mycv.hpp>

static void benchmark() {
    using namespace mycv;
    auto mask = Mat::zeros(480, 640, U8C1);
    for (int y = 4; y < mask.rows; y += 16)
        for (int x = 4; x < mask.cols; x += 16)
            mask.roi({x, y, 8, 8}).setTo(255);

    const char *names[]{"Basic", "Centroid", "Geometry", "Full"};
    for (auto mode : {ComponentMode::Basic, ComponentMode::Centroid, ComponentMode::Geometry,
                      ComponentMode::Full}) {
        ComponentOptions options;
        options.mode = mode;
        std::vector<uint8_t> storage(componentWorkspaceBytes(mask.cols, options));
        Workspace workspace(storage.data(), storage.size());
        std::vector<double> ms;
        size_t pixels = 0;
        for (int i = -5; i < 100; ++i) {
            pixels = 0;
            auto start = std::chrono::steady_clock::now();
            scanComponents(
                mask, workspace,
                [](const ComponentStats &s, void *ctx) { *static_cast<size_t *>(ctx) += s.pixels; },
                &pixels, options);
            auto elapsed = std::chrono::steady_clock::now() - start;
            if (i >= 0) ms.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        }
        std::sort(ms.begin(), ms.end());
        std::printf("%s: %zu pixels, %zu B scratch, P50 %.3f ms, P95 %.3f ms\n", names[int(mode)],
                    pixels, workspace.peakBytes(), ms[49], ms[94]);
    }
}

int main() {
    benchmark();
    using namespace mycv;
    auto mask = Mat::zeros(480, 640, U8C1);
    mask.roi({10, 20, 30, 40}).setTo(255);
    mask.roi({40, 60, 20, 20}).setTo(255);
    mask.roi({620, 470, 20, 10}).setTo(255);

    for (int connectivity : {4, 8}) {
        ComponentOptions options;
        options.connectivity = connectivity;
        std::vector<uint8_t> storage(componentWorkspaceBytes(mask.cols, options));
        Workspace workspace(storage.data(), storage.size());
        struct Summary {
            size_t count = 0, pixels = 0, borders = 0;
        } summary;
        scanComponents(
            mask, workspace,
            [](const ComponentStats &s, void *context) {
                auto &total = *static_cast<Summary *>(context);
                ++total.count;
                total.pixels += s.pixels;
                total.borders += s.touchesBorder;
            },
            &summary, options);
        std::printf("%d-connected: %zu components, %zu pixels, %zu border, %zu B scratch\n",
                    connectivity, summary.count, summary.pixels, summary.borders,
                    workspace.peakBytes());
    }
}
