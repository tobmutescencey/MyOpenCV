#include <algorithm>
#include <cmath>
#include <cstdio>
#include <mycv/mycv.hpp>

using namespace mycv;

// 合成固定标定板和眼在手上的相机，平移单位统一为毫米。
int main() {
    CameraModel camera{600, 600, 320, 240};
    RigidTransform mount({1, 0, 0, 0, -1, 0, 0, 0, -1}, {30, 0, -20});
    std::vector<Point3f> board;
    for (int y = -2; y <= 2; ++y)
        for (int x = -3; x <= 3; ++x) board.push_back({float(20 * x), float(20 * y), 0});
    std::vector<HandEyeSample> samples;
    for (int i = 0; i < 10; ++i) {
        auto tool = RigidTransform::fromEuler({.15 * std::sin(i), .18 * std::cos(i), .05 * i},
                                             {10 * std::sin(i), 15 * std::cos(i), 620. + i});
        // 合成真值只用于生成图像点。标定板坐标系与基座重合。
        auto pose = (tool * mount).inverse();
        auto pixels = projectPoints(board, pose.rotationVector(), pose.translation(), camera);
        Vec3d rotation, translation;
        if (!solvePnP(board, pixels, camera, rotation, translation)) return 1;
        samples.push_back({tool, RigidTransform::fromRodrigues(rotation, translation)});
    }
    auto calibration = calibrateHandEye(samples);
    if (!calibration) return 2;
    FrameTree frames("base", LengthUnit::Millimetre);
    frames.add("tool", "base", RigidTransform::fromEuler({}, {0, 0, 620}));
    frames.add("camera", "tool", calibration->cameraToTool);
    WorkPlaneLocator locator(camera, frames.transform("camera", "base"));
    ObjectTracker tracker;
    Mat frame(480, 640, U8C3);
    double worst = 0;
    for (int i = 0; i < 12; ++i) {
        frame.setTo(Scalar::all(70));
        if (i != 6) circle(frame, {320 + 3 * i, 210}, 14, Scalar(0, 0, 230), -1);
        if (!i && !tracker.selectAt(frame, {320, 210}, 0)) return 3;
        auto position = locator.locateTarget(tracker.update(frame, i / 30.));
        if (i == 6) {
            if (position.status != PlaneStatus::Lost || position.point) return 4;
            std::puts("occluded");
            continue;
        }
        if (!position.valid()) return 5;
        // 光心 (30,0,600)，像素每向右移动 1 px，工作面 x 增加 1 mm。
        auto point = *position.point;
        double error = std::hypot(point[0] - (30 + 3 * i), point[1] - 30);
        worst = std::max(worst, error);
        std::printf("t=%.3f s, base=(%.4f, %.4f, %.4f) mm\n", *position.timestamp,
                    point[0], point[1], point[2]);
    }
    std::printf("max error=%.6f mm\n", worst);
    return worst < .01 ? 0 : 6;
}
