#include "test_utils.hpp"
#include <mycv/mycv.hpp>
#include <cmath>

using namespace mycv;
using Points = std::vector<Point2f>;

int main() {
    Mat board(216, 288, U8C1, Scalar(255));
    for (int y = 0; y < 7; ++y)
        for (int x = 0; x < 10; ++x)
            if ((x + y) % 2 == 0) board.roi({24+x*24, 24+y*24, 24, 24}).setTo(0);
    Points corners;
    CHECK(findChessboardCorners(board, {9,6}, corners));
    CHECK(corners.size() == 54);
    for (size_t i = 0; i < corners.size(); ++i) {
        CHECK(std::abs(corners[i].x - (47.5 + (i%9)*24)) < .01);
        CHECK(std::abs(corners[i].y - (47.5 + (i/9)*24)) < .01);
    }
    Point2f a[] = {{0,0}, {287,0}, {287,215}, {0,215}};
    Point2f b[] = {{55,10}, {307,55}, {290,251}, {5,225}};
    auto tilted = warpPerspective(board, getPerspectiveTransform(a,b), {320,260},
                                  INTER_LINEAR, BORDER_CONSTANT, 255);
    CHECK(findChessboardCorners(tilted, {9,6}, corners));
    CHECK(findChessboardCorners(board, {6,9}, corners));
    CHECK(!findChessboardCorners(Mat::zeros(200, 300, U8C1), {9,6}, corners));
    CHECK(corners.empty());
    Points flat{{12,12}};
    cornerSubPix(Mat::zeros(30,30,U8C1), flat);
    CHECK(flat[0].x == 12 && flat[0].y == 12);
    CHECK_THROWS(cornerSubPix(board, flat, {0,1}));
    CHECK_THROWS(findChessboardCorners(board, {2,3}, corners));

    // 端到端：先将平面棋盘投影成像，再从像素检测角点并估计内参。
    std::vector<Points> detected;
    CameraModel pinhole{610, 615, 320, 240};
    Point2f extent[] = {{23.5f,23.5f}, {263.5f,23.5f}, {263.5f,191.5f}, {23.5f,191.5f}};
    for (int i = 0; i < 10; ++i) {
        auto q = projectPoints({{-1,-1,0}, {9,-1,0}, {9,6,0}, {-1,6,0}},
                               {.38*std::sin(i), .42*std::cos(i), .1*std::sin(i)},
                               {-4+.6*std::sin(i), -2.5, 16+.8*std::cos(i)}, pinhole);
        Point2f target[] = {q[0], q[1], q[2], q[3]};
        auto image = warpPerspective(board, getPerspectiveTransform(extent, target),
                                     {640,480}, INTER_LINEAR, BORDER_CONSTANT, 255);
        if (findChessboardCorners(image, {9,6}, corners)) detected.push_back(corners);
    }
    std::printf("Detected boards: %zu/10\n", detected.size());
    CHECK(detected.size() == 10);
    CalibrationResult measured;
    CHECK(calibrateCamera(detected, {640,480}, {9,6}, 1, measured));
    std::printf("Rasterized fx %.3f fy %.3f RMS %.4f\n", measured.camera.fx,
                measured.camera.fy, measured.rms);
    CHECK(std::abs(measured.camera.fx - pinhole.fx) < 5);
    CHECK(std::abs(measured.camera.fy - pinhole.fy) < 5);
    CHECK(measured.rms < .3);

    CameraModel truth{720, 705, 318, 241, -.13, .035, .001, -.002, .008};
    std::vector<Point3f> obj;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 9; ++x) obj.push_back({float(20*x),float(20*y),0});
    std::vector<Points> views;
    for (int i = 0; i < 10; ++i) {
        Vec3d r{.4*std::sin(i), .45*std::cos(i), .13*std::sin(2*i)};
        Vec3d t{-80+24*std::cos(i), -50+14*std::sin(i), 330+20*std::sin(i)};
        views.push_back(projectPoints(obj, r, t, truth));
    }
    CalibrationResult result;
    CHECK(calibrateCamera(views, {640,480}, {9,6}, 20, result));
    auto c = result.camera;
    std::printf("K %.6f %.6f %.6f %.6f D %.6f %.6f %.6f %.6f %.6f RMS %.8f\n",
                c.fx,c.fy,c.cx,c.cy,c.k1,c.k2,c.p1,c.p2,c.k3,result.rms);
    CHECK(result.rms < .001 && result.rvecs.size() == views.size());
    CHECK(std::abs(c.fx-truth.fx) < .01 && std::abs(c.fy-truth.fy) < .01);
    CHECK(std::abs(c.cx-truth.cx) < .01 && std::abs(c.cy-truth.cy) < .01);
    CHECK(std::abs(c.k1-truth.k1) < .001 && std::abs(c.k2-truth.k2) < .001);
    CHECK(std::abs(c.p1-truth.p1) < .001 && std::abs(c.p2-truth.p2) < .001);
    CHECK(std::abs(c.k3-truth.k3) < .001);
    if (!result.tvecs.empty()) CHECK(std::abs(result.tvecs[0][2]-330) < .01);
    CHECK(!calibrateCamera({views[0], views[0], views[0]}, {640,480}, {9,6}, 20, result));
    CHECK(!calibrateCamera({}, {640,480}, {9,6}, 20, result));
    CHECK(result.camera.fx == c.fx);
    CHECK_THROWS(calibrateCamera(views, {640,480}, {8,6}, 20, result));
    return testResult("test_calibration");
}
