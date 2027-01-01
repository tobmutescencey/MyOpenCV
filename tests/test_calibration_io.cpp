#include "test_utils.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mycv/io/calibration.hpp>

int main() {
    using namespace mycv;
    const std::string path = "test_calibration_io.tmp";
    auto write = [&](const std::string &text) { std::ofstream(path) << text; };
    const std::string record = "640 480\n474.6322779886487 473.56 333.03 262.12\n"
                               ".0027 -.0059 .00226 -.00247 -.00249";
    write(record);
    auto data = loadCameraCalibration(path, Size{640, 480});
    CHECK(!data.rmsPixels);
    CHECK_THROWS(loadCameraCalibration(path, Size{480, 640}));
    data.rmsPixels = .162180370564472;
    saveCameraCalibration(path, data);
    auto copy = loadCameraCalibration(path);
    CHECK(copy.rmsPixels == data.rmsPixels);
    CHECK(copy.camera.fx == 474.6322779886487 && copy.camera.fy == 473.56);
    CHECK(copy.camera.cx == 333.03 && copy.camera.cy == 262.12);
    CHECK(copy.camera.k1 == .0027 && copy.camera.k2 == -.0059 && copy.camera.k3 == -.00249);
    CHECK(copy.camera.p1 == .00226 && copy.camera.p2 == -.00247);
    data.camera.fx = std::numeric_limits<double>::infinity();
    CHECK_THROWS(saveCameraCalibration(path, data));
    CHECK(loadCameraCalibration(path).camera.fx == copy.camera.fx);
    for (auto suffix : {" RMS_px -1", " RMS_px", " rms 1", " RMS_px 0 extra"}) {
        write(record + suffix);
        CHECK_THROWS(loadCameraCalibration(path));
    }
    write("640 480 1 2");
    CHECK_THROWS(loadCameraCalibration(path));
    write("board_to_camera_rvec .1 -.2 .3\ntvec_mm 20 38 739\nrms_px .193\n");
    auto pose = loadBoardExtrinsics(path);
    saveBoardExtrinsics(path, pose);
    auto saved = loadBoardExtrinsics(path);
    CHECK(saved.rmsPixels == .193);
    auto q = saved.boardToCamera.inverse().transformPoint(pose.boardToCamera.transformPoint({1,2,3}));
    for (int i = 0; i < 3; ++i) CHECK(std::abs(q[i] - i - 1) < 1e-9);
    write("board_to_camera_rvec 0 0 0 tvec_mm 1 2 -5 rms_px 0");
    CHECK_THROWS(loadBoardExtrinsics(path));
    write("camera_to_board_rvec 0 0 0 tvec_mm 1 2 5 rms_px 0");
    CHECK_THROWS(loadBoardExtrinsics(path));
    std::filesystem::remove(path);
    CHECK_THROWS(loadCameraCalibration(path));
    return testResult("calibration_io");
}
