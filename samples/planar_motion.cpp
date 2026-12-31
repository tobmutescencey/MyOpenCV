// 无窗口示例，使用合成棋盘和匀速目标验证整个坐标链。
#include <cstdio>
#include <mycv/perception.hpp>

int main() {
    using namespace mycv;
    CameraModel camera{500, 500, 320, 240};
    Vec3d rotation{.1, -.2, .05}, translation{0, 0, 600};
    std::vector<Point3f> board;
    for (int row = 0; row < 10; ++row)
        for (int col = 0; col < 12; ++col)
            board.push_back({16.f * col - 88, 16.f * row - 72, 0});
    auto corners = projectPoints(board, rotation, translation, camera);
    auto pose = locateChessboard(camera, {12, 10}, 16, corners);
    if (!pose) return 1;

    WorkPlaneLocator locator(camera, pose->objectToCamera.inverse());
    PlanarMotion motion;
    for (int frame = 0; frame <= 30; ++frame) {
        auto pixel = projectPoints({{2.f * frame, -1.f * frame, 0}}, rotation, translation, camera);
        auto hit = locator.locate(pixel.front());
        std::optional<Point2f> xy;
        if (hit.valid()) xy = Point2f{float((*hit.point)[0]), float((*hit.point)[1])};
        auto estimate = motion.update(xy, frame / 30.);
        if (!estimate) continue;
        auto future = estimate->predict(.3);
        std::printf("frame %d  v=(%.2f, %.2f) mm/s  +300 ms=(%.2f, %.2f) mm\n", frame,
                    estimate->velocity.x, estimate->velocity.y, future.x, future.y);
    }
    return 0;
}
