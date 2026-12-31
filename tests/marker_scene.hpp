#pragma once
#include <mycv/mycv.hpp>

namespace marker_scene {
using namespace mycv;

// 两个半径为 14 的同色圆反向匀速运动，第 30 帧横坐标重合。
struct Scene {
    static constexpr int frames = 61;
    Mat image;
    ColorMarkerOptions options;
    std::vector<uint8_t> storage;
    Workspace workspace;
    std::vector<GeometricMarker> markers;
    MarkerTracker tracker;

    static ColorMarkerOptions settings() {
        ColorMarkerOptions o;
        o.range = {170, 10, 100, 255, 80, 255};
        o.lighting = {16, 20, 0};
        o.shape = MarkerShape::Circle;
        o.maxPixels = 1200;
        o.maxAspect = 1.05;
        o.circleAnisotropyLimit = .013;
        return o;
    }

    explicit Scene(Size size)
        : image(size.height, size.width, U8C3), options(settings()),
          storage(colorMarkerWorkspaceBytes(size, options)),
          workspace(storage.data(), storage.size()), tracker(MarkerShape::Circle, seed()) {
        markers.reserve(2);
    }

    Point2f seed() const { return {float(image.cols / 2 - 180), float(image.rows / 2)}; }

    Point draw(int i, int gap, bool visible = true) {
        int dx = (i - 30) * 6;
        Point target{image.cols / 2 + dx, image.rows / 2};
        image.setTo(Scalar(60, 40, 25));
        Scalar red(15, 20, 210);
        if (visible) circle(image, target, 14, red, -1);
        circle(image, {image.cols / 2 - dx, target.y + gap}, 14, red, -1);
        return target;
    }

    MarkerObservation process() {
        detectColorMarkers(image, markers, workspace, options);
        return tracker.update(markers);
    }
};
} // namespace marker_scene
