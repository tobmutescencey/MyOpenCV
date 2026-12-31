#include <cmath>
#include <cstdio>
#include <mycv/mycv.hpp>
#include <random>

using namespace mycv;

// 每幅图含一个完整标记，另有轻度遮挡、重度遮挡和粘连样本各一组。
int main() {
    auto frame = Mat::zeros(144, 512, U8C1);
    MarkerOptions options;
    options.localRadius = 48;
    options.minContrast = 30;
    std::vector<uint8_t> buffer(markerWorkspaceBytes(frame.cols, options));
    Workspace workspace(buffer.data(), buffer.size());
    std::vector<GeometricMarker> markers;
    markers.reserve(8);
    std::mt19937 rng(73);
    std::uniform_int_distribution<int> noise(-6, 6);
    int counts[3][5]{};
    const double thresholds[]{0, .25, .5};
    for (int i = 0; i < 120; ++i) {
        for (int y = 0; y < frame.rows; ++y) {
            auto row = frame.ptr(y);
            for (int x = 0; x < frame.cols; ++x) {
                int grid = ((x + i) % 31 < 2 || y % 29 < 2) ? 36 : 0;
                row[x] =
                    uint8_t(35 + x / 12 + 11 * std::sin((x + y + i) * .17) + grid + noise(rng));
            }
        }
        int side = 36 + 2 * (i % 13), y = 72 + i % 17 - 8;
        int cut = (side + 10) / 20;
        for (int k = 0; k < 3; ++k) {
            int x = 64 + k * 128;
            int missing = k == 0 ? 0 : k == 1 ? cut : side / 5;
            frame.roi({x - side / 2, y - side / 2, side - missing, side}).setTo(215);
        }
        int r = side / 3;
        circle(frame, {448 - r, y}, r, 215, -1);
        circle(frame, {448 + r, y}, r, 215, -1);
        detectGeometricMarkers(frame, markers, workspace, options);
        bool seen[3][4]{};
        for (const auto &m : markers) {
            int k = int(m.center.x) / 128;
            bool expected =
                std::abs(m.center.y - y) < 5 && std::abs(m.center.x - (64 + k * 128)) < 16;
            if (k == 0 && m.shape != MarkerShape::Square) expected = false;
            for (int j = 0; j < 3; ++j) {
                if (m.quality < thresholds[j]) continue;
                if (expected && !seen[j][k]) {
                    ++counts[j][k];
                    seen[j][k] = true;
                } else {
                    ++counts[j][4];
                }
            }
        }
    }
    for (int j = 0; j < 3; ++j) {
        auto n = counts[j];
        std::printf("quality >= %.2f intact=%d mild=%d heavy=%d joined=%d other=%d\n",
                    thresholds[j], n[0], n[1], n[2], n[3], n[4]);
    }
}
