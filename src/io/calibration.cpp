#include "../calib3d/camera_internal.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <mycv/io/calibration.hpp>
#include <sstream>
#include <stdexcept>

namespace mycv {
namespace {
std::ifstream openRecord(const std::string &path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("无法读取标定文件 " + path);
    in.imbue(std::locale::classic());
    return in;
}

void writeRecord(const std::string &path, const std::string &text) {
    std::ofstream out(path);
    out << text;
    out.close();
    if (!out) throw std::runtime_error("无法写入标定文件 " + path);
}

void requireEnd(std::ifstream &in) {
    if (!in.eof()) in >> std::ws;
    if (in.bad() || !in.eof()) throw std::runtime_error("标定文件含多余数据或读取失败");
}

void checkRms(double value) {
    if (!std::isfinite(value) || value < 0) throw std::runtime_error("无效的标定 RMS");
}

void checkCamera(const CameraCalibration &data) {
    if (data.imageSize.width <= 0 || data.imageSize.height <= 0)
        throw std::runtime_error("无效的标定图像尺寸");
    calib::validate(data.camera);
    if (data.rmsPixels) checkRms(*data.rmsPixels);
}

void checkPose(Vec3d r, Vec3d t, double rms) {
    checkRms(rms);
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(r[i]) || !std::isfinite(t[i]))
            throw std::runtime_error("外参必须是有限数值");
    if (t[2] <= 0 || !std::isfinite(calib::dot(r, r)))
        throw std::runtime_error("无效的棋盘位姿");
}
} // namespace

CameraCalibration loadCameraCalibration(const std::string &path, std::optional<Size> expectedSize) {
    auto in = openRecord(path);
    CameraCalibration data;
    auto &c = data.camera;
    auto &s = data.imageSize;
    if (!(in >> s.width >> s.height >> c.fx >> c.fy >> c.cx >> c.cy >> c.k1 >> c.k2 >>
          c.p1 >> c.p2 >> c.k3))
        throw std::runtime_error("内参或畸变参数格式错误 " + path);
    if (!in.eof()) in >> std::ws;
    if (!in.eof()) {
        std::string key;
        double rms;
        if (!(in >> key >> rms) || key != "RMS_px")
            throw std::runtime_error("内参 RMS 格式错误 " + path);
        data.rmsPixels = rms;
    }
    requireEnd(in);
    checkCamera(data);
    if (expectedSize && (s.width != expectedSize->width || s.height != expectedSize->height))
        throw std::runtime_error("实际图像尺寸与标定尺寸不匹配");
    return data;
}

void saveCameraCalibration(const std::string &path, const CameraCalibration &data) {
    checkCamera(data);
    const auto &c = data.camera;
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(std::numeric_limits<double>::max_digits10)
         << data.imageSize.width << ' ' << data.imageSize.height << '\n'
         << c.fx << ' ' << c.fy << ' ' << c.cx << ' ' << c.cy << '\n'
         << c.k1 << ' ' << c.k2 << ' ' << c.p1 << ' ' << c.p2 << ' ' << c.k3 << '\n';
    if (data.rmsPixels) text << "RMS_px " << *data.rmsPixels << '\n';
    writeRecord(path, text.str());
}

BoardExtrinsics loadBoardExtrinsics(const std::string &path) {
    auto in = openRecord(path);
    std::string rotation, translation, error;
    Vec3d r{}, t{};
    double rms;
    if (!(in >> rotation >> r[0] >> r[1] >> r[2] >> translation >> t[0] >> t[1] >> t[2] >>
          error >> rms) || rotation != "board_to_camera_rvec" || translation != "tvec_mm" ||
        error != "rms_px")
        throw std::runtime_error("棋盘外参格式错误 " + path);
    requireEnd(in);
    checkPose(r, t, rms);
    return {RigidTransform::fromRodrigues(r, t), rms};
}

void saveBoardExtrinsics(const std::string &path, const BoardExtrinsics &data) {
    auto r = data.boardToCamera.rotationVector(), t = data.boardToCamera.translation();
    checkPose(r, t, data.rmsPixels);
    std::ostringstream text;
    text.imbue(std::locale::classic());
    text << std::setprecision(std::numeric_limits<double>::max_digits10)
         << "board_to_camera_rvec " << r[0] << ' ' << r[1] << ' ' << r[2]
         << "\ntvec_mm " << t[0] << ' ' << t[1] << ' ' << t[2]
         << "\nrms_px " << data.rmsPixels << '\n';
    writeRecord(path, text.str());
}
} // namespace mycv
