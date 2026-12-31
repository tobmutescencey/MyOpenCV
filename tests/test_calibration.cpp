#include "test_utils.hpp"
#include <cmath>
#include <mycv/mycv.hpp>

using namespace mycv;
using Points = std::vector<Point2f>;

int main() {
    Mat board(216, 288, U8C1, Scalar(255));
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 10; ++x)
            if ((x + y) % 2 == 0) board.roi({24 + x * 24, 24 + y * 24, 24, 24}).setTo(0);
    Points corners;
    CHECK(findChessboardCorners(board, {9, 6}, corners));
    CHECK(corners.size() == 54);
    for (size_t i = 0; i < corners.size(); ++i) {
        CHECK(std::abs(corners[i].x - (47.5 + (i % 9) * 24)) < .01);
        CHECK(std::abs(corners[i].y - (47.5 + (i / 9) * 24)) < .01);
    }
    Point2f a[] = {{0, 0}, {287, 0}, {287, 215}, {0, 215}};
    Point2f b[] = {{55, 10}, {307, 55}, {290, 251}, {5, 225}};
    auto tilted = warpPerspective(board, getPerspectiveTransform(a, b), {320, 260}, INTER_LINEAR,
                                  BORDER_CONSTANT, 255);
    CHECK(findChessboardCorners(tilted, {9, 6}, corners));
    CHECK(findChessboardCorners(board, {6, 9}, corners));
    CHECK(!findChessboardCorners(Mat::zeros(200, 300, U8C1), {9, 6}, corners));
    CHECK(corners.empty());
    Points flat{{12, 12}};
    cornerSubPix(Mat::zeros(30, 30, U8C1), flat);
    CHECK(flat[0].x == 12 && flat[0].y == 12);
    CHECK_THROWS(cornerSubPix(board, flat, {0, 1}));
    CHECK_THROWS(findChessboardCorners(board, {2, 3}, corners));

    // 端到端：先将平面棋盘投影成像，再从像素检测角点并估计内参。
    std::vector<Points> detected, heldOut;
    CameraModel pinhole{610, 615, 320, 240};
    Point2f extent[] = {{23.5f, 23.5f}, {263.5f, 23.5f}, {263.5f, 191.5f}, {23.5f, 191.5f}};
    for (int i = 0; i < 12; ++i) {
        double shift = i >= 10 ? 2.5 : .6 * std::sin(i);
        auto q = projectPoints({{-1, -1, 0}, {9, -1, 0}, {9, 6, 0}, {-1, 6, 0}},
                               {.38 * std::sin(i), .42 * std::cos(i), .1 * std::sin(i)},
                               {-4 + shift, -2.5, 16 + .8 * std::cos(i)}, pinhole);
        Point2f target[] = {q[0], q[1], q[2], q[3]};
        auto image = warpPerspective(board, getPerspectiveTransform(extent, target), {640, 480},
                                     INTER_LINEAR, BORDER_CONSTANT, 255);
        if (findChessboardCorners(image, {9, 6}, corners))
            (i < 10 ? detected : heldOut).push_back(corners);
    }
    std::printf("Detected boards: %zu/10\n", detected.size());
    CHECK(detected.size() == 10);
    CalibrationResult measured;
    CHECK(calibrateCamera(detected, {640, 480}, {9, 6}, 1, measured));
    std::printf("Rasterized fx %.3f fy %.3f RMS %.4f\n", measured.camera.fx, measured.camera.fy,
                measured.rms);
    CHECK(std::abs(measured.camera.fx - pinhole.fx) < 5);
    CHECK(std::abs(measured.camera.fy - pinhole.fy) < 5);
    CHECK(measured.rms < .3);
    CalibrationEvaluation raster;
    CHECK(heldOut.size() == 2);
    CHECK(evaluateCalibration(measured.camera, heldOut, {640, 480}, {9, 6}, raster));
    CHECK(raster.overall.count == 108 && raster.overall.rms < .3);
    CHECK(raster.center.count > 0 && raster.edge.count > 0);
    std::printf("Held-out RMS %.5f center %.5f edge %.5f max %.5f px\n", raster.overall.rms,
                raster.center.rms, raster.edge.rms, raster.overall.maxError);

    CameraModel truth{720, 705, 318, 241, -.13, .035, .001, -.002, .008};
    std::vector<Point3f> obj;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 9; ++x)
            obj.push_back({float(20 * x), float(20 * y), 0});
    std::vector<Points> views;
    for (int i = 0; i < 10; ++i) {
        Vec3d r{.4 * std::sin(i), .45 * std::cos(i), .13 * std::sin(2 * i)};
        Vec3d t{-80 + 24 * std::cos(i), -50 + 14 * std::sin(i), 330 + 20 * std::sin(i)};
        views.push_back(projectPoints(obj, r, t, truth));
    }
    CalibrationResult result;
    CHECK(calibrateCamera(views, {640, 480}, {9, 6}, 20, result));
    auto c = result.camera;
    std::printf("K %.6f %.6f %.6f %.6f D %.6f %.6f %.6f %.6f %.6f RMS %.8f\n", c.fx, c.fy, c.cx,
                c.cy, c.k1, c.k2, c.p1, c.p2, c.k3, result.rms);
    CHECK(result.rms < .001 && result.rvecs.size() == views.size());
    CHECK(std::abs(c.fx - truth.fx) < .01 && std::abs(c.fy - truth.fy) < .01);
    CHECK(std::abs(c.cx - truth.cx) < .01 && std::abs(c.cy - truth.cy) < .01);
    CHECK(std::abs(c.k1 - truth.k1) < .001 && std::abs(c.k2 - truth.k2) < .001);
    CHECK(std::abs(c.p1 - truth.p1) < .001 && std::abs(c.p2 - truth.p2) < .001);
    CHECK(std::abs(c.k3 - truth.k3) < .001);
    if (!result.tvecs.empty()) CHECK(std::abs(result.tvecs[0][2] - 330) < .01);
    // 留出视图不参与内参拟合。第一幅仅覆盖中心，第二幅跨越右侧边界。
    Points middle = projectPoints(obj, {.1, -.2, .05}, {-80, -50, 520}, truth);
    Points right = projectPoints(obj, {-.15, .12, -.05}, {20, -50, 480}, truth);
    CalibrationEvaluation report;
    CHECK(evaluateCalibration(c, {middle}, {640, 480}, {9, 6}, report));
    CHECK(report.center.count == 54 && report.edge.count == 0);
    CHECK(report.overall.maxError < .001);
    CHECK(evaluateCalibration(c, {middle, right}, {640, 480}, {9, 6}, report));
    CHECK(report.overall.count == 108 && report.overall.rms < .001);
    CHECK(report.edge.count > 0 && report.center.count + report.edge.count == 108);
    right.back().x += 4;
    CHECK(evaluateCalibration(c, {middle, right}, {640, 480}, {9, 6}, report));
    CHECK(report.edge.maxError > 2 && report.edge.maxError == report.overall.maxError);
    CHECK(report.perView.size() == 2);
    if (report.perView.size() == 2) {
        CHECK(report.perView[0].rms < .001 && report.perView[1].rms > .3);
        auto sum = [](ReprojectionStats s) { return s.count * s.rms * s.rms; };
        CHECK(std::abs(sum(report.center) + sum(report.edge) - sum(report.overall)) < 1e-9);
        CHECK(std::abs(sum(report.perView[0]) + sum(report.perView[1]) - sum(report.overall)) <
              1e-9);
    }
    CHECK(!evaluateCalibration(c, {}, {640, 480}, {9, 6}, report));
    CHECK(!evaluateCalibration(c, {middle, Points(54)}, {640, 480}, {9, 6}, report));
    CHECK(report.overall.count == 108);
    CHECK_THROWS(evaluateCalibration(c, {middle}, {640, 480}, {8, 6}, report));
    CHECK_THROWS(evaluateCalibration(c, {middle}, {100, 100}, {9, 6}, report));
    CHECK(!calibrateCamera({views[0], views[0], views[0]}, {640, 480}, {9, 6}, 20, result));
    CHECK(!calibrateCamera({}, {640, 480}, {9, 6}, 20, result));
    CHECK(result.camera.fx == c.fx);
    CHECK_THROWS(calibrateCamera(views, {640, 480}, {8, 6}, 20, result));
    return testResult("test_calibration");
}
