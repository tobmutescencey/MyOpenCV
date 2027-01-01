#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/geom.hpp>
#include <mycv/perception.hpp>

using namespace mycv;

int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && std::string(argv[1]) != "--robust")) return 1;
    const Size size{256, 224};
    const Rect roi{92, 82, 73, 61};
    auto texture = [](int rows, int cols, unsigned seed) {
        return cvtColor(blur(makeRandomBGR(rows, cols, seed), {5, 5}), COLOR_BGR2GRAY);
    };
    auto patch = texture(61, 73, 46);
    auto background = texture(size.height, size.width, 92);
    auto model = TargetModel::fromROI(patch, {0, 0, 73, 61});
    ObjectTrackerOptions options;
    options.texture.searchSimilarity = true;
    options.texture.robustRecovery = argc == 2;
    options.timing.enabled = true;
    ObjectTracker tracker(options);
    std::puts("scene,mode,angle,scale,state,ok,center_px,angle_deg,scale_pct,ms");
    for (std::string scene : {"clean", "light", "blur", "noise", "clutter"}) {
        unsigned seed = 19;
        auto render = [&](double angle, double scale) {
            auto m = getRotationMatrix2D({36, 30}, angle, scale);
            m.ptr<double>(0)[2] += roi.x;
            m.ptr<double>(1)[2] += roi.y;
            auto frame = warpAffine(patch, m, size, INTER_LINEAR, BORDER_CONSTANT, Scalar::all(100));
            if (scene == "clutter") {
                auto mask = warpAffine(Mat(61, 73, U8C1, Scalar::all(255)), m, size);
                for (int y = 0; y < frame.rows; ++y)
                    for (int x = 0; x < frame.cols; ++x)
                        if (!mask.ptr(y)[x]) frame.ptr(y)[x] = background.ptr(y)[x];
            }
            if (scene == "blur") return blur(frame, {3, 3});
            if (scene == "noise" || scene == "light")
                for (int y = 0; y < frame.rows; ++y)
                    for (int x = 0; x < frame.cols; ++x) {
                        auto &v = frame.ptr(y)[x];
                        seed = seed * 1664525u + 1013904223u;
                        int value = scene == "light" ? v * 7 / 10 + 45 : v + int(seed >> 28) - 8;
                        v = std::clamp(value, 0, 255);
                    }
            return frame;
        };
        auto measure = [&](const char *mode, double angle, double scale, const Mat &frame) {
            auto r = tracker.update(frame);
            double ms = tracker.report()->elapsed.count() * 1e-6;
            std::printf("%s,%s,%g,%g,", scene.c_str(), mode, angle, scale);
            if (!r.valid()) {
                std::printf("lost,%d,,,,%.6f\n", scale == 0, ms);
                return;
            }
            if (!scale) {
                std::printf("false_positive,0,,,,%.6f\n", ms);
                return;
            }
            auto &t = *r.track;
            double dx = t.corners[1].x - t.corners[0].x, dy = t.corners[1].y - t.corners[0].y;
            double pos = std::hypot(t.center.x - 128, t.center.y - 112);
            double rot = std::abs(std::remainder(std::atan2(-dy, dx) * 180 / std::acos(-1.) - angle, 360.));
            double zoom = std::abs(std::hypot(dx, dy) / (72 * scale) - 1) * 100;
            std::printf("%s,%d,%.5f,%.5f,%.5f,%.6f\n",
                        r.state == TrackState::Tracking ? "tracking" : "reacquired",
                        pos <= 2 && rot <= 3 && zoom <= 5, pos, rot, zoom, ms);
        };
        for (int angle : {-90, -60, -30, -17, 0, 23, 30, 60, 90})
            for (double scale : {.5, .8, 1., 1.13, 1.2, 1.5, 2.}) {
                tracker.setModel(model);
                measure("search", angle, scale, render(angle, scale));
            }
        // 独立的两条连续轨迹，均从原始模板开始。
        for (int sign : {-1, 1}) {
            if (!tracker.select(render(0, 1), roi)) return 1;
            for (int i = 1; i <= 45; ++i) {
                double angle = sign * 2 * i, scale = std::exp2(sign * i / 45.);
                measure("motion", angle, scale, render(angle, scale));
            }
            measure("absent", 0, 0, background);
        }
    }
}
