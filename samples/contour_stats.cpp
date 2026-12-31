#include <cstdio>
#include <mycv/mycv.hpp>

int main() {
    auto mask = mycv::Mat::zeros(96, 128, mycv::U8C1);
    mask.roi({12, 8, 81, 51}).setTo(255);
    mask.roi({106, 64, 3, 3}).setTo(255);
    std::size_t buffer[512];
    mycv::Workspace scratch(buffer, sizeof(buffer));
    std::vector<mycv::Point> polygon;
    polygon.reserve(512);
    for (const auto &points : mycv::findContours(mask)) {
        auto stats = mycv::analyzeContour(points);
        if (stats.area < 100 || points.size() > 512) continue;
        mycv::approxPolyDP(points, polygon, .5, true, scratch);
        mycv::ShapeMoments m{};
        if (!mycv::shapeMoments(polygon, m)) continue;
        std::printf("%zu -> %zu points, area %.1f, perimeter %.1f, center (%.1f, %.1f), "
                    "Hu[0] %.6f, scratch %zu B\n",
                    points.size(), polygon.size(), stats.area, stats.perimeter, stats.cx, stats.cy,
                    mycv::huMoments(m)[0], scratch.peakBytes());
    }
}
