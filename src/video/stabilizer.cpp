#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/corners.hpp>
#include <mycv/imgproc/geom.hpp>
#include <mycv/video/stabilizer.hpp>
#include <mycv/video/tracking.hpp>

namespace mycv {
namespace {
Mat grayscale(const Mat &src) {
    MYCV_ASSERT(!src.empty() && (src.type == U8C1 || src.type == U8C3));
    return src.type == U8C1 ? src : cvtColor(src, COLOR_BGR2GRAY);
}

Mat homogeneous(const Mat &affine) {
    Mat h = Mat::eye(3, 3, F64C1);
    auto rows = h.rowRange(0, 2);
    affine.copyTo(rows);
    return h;
}

// C(t-1) 把上一帧映射到平滑画面。先乘帧间运动的逆矩阵，得到当前帧到
// 上一平滑画面的变换，再对中心位移、角度和对数尺度按同一权重衰减。
Mat smooth(const Mat &last, const Mat &motion, Size size, double weight) {
    Mat delta = invert(homogeneous(motion));
    if (!last.empty()) delta = homogeneous(last) * delta;
    auto a = delta.ptr<double>(0), b = delta.ptr<double>(1);
    double x = (size.width - 1) * .5, y = (size.height - 1) * .5;
    double dx = a[0] * x + a[1] * y + a[2] - x;
    double dy = b[0] * x + b[1] * y + b[2] - y;
    double scale = std::pow(std::hypot(a[0], b[0]), weight);
    double angle = -std::atan2(b[0], a[0]) * 180 / std::acos(-1.) * weight;
    auto result = getRotationMatrix2D({float(x), float(y)}, angle, scale);
    result.at<double>(0, 2) += weight * dx;
    result.at<double>(1, 2) += weight * dy;
    return result;
}
} // namespace

Mat estimateGlobalMotion(const Mat &previous, const Mat &current) {
    MYCV_ASSERT(previous.cols == current.cols && previous.rows == current.rows);
    auto a = grayscale(previous), b = grayscale(current);
    auto points = goodFeaturesToTrack(a, 180, .01, 10);
    if (points.size() < 8) return {};
    std::vector<Point2f> tracked, back, src, dst;
    std::vector<uint8_t> forward, reverse;
    std::vector<float> error, reverseError;
    calcOpticalFlowPyrLK(a, b, points, tracked, forward, error);
    calcOpticalFlowPyrLK(b, a, tracked, back, reverse, reverseError);
    for (size_t i = 0; i < points.size(); ++i) {
        if (!forward[i] || !reverse[i] || error[i] > 25 || reverseError[i] > 25) continue;
        if (std::hypot(points[i].x - back[i].x, points[i].y - back[i].y) > 1) continue;
        src.push_back(points[i]);
        dst.push_back(tracked[i]);
    }
    if (src.size() < 8) return {};
    Mat mask;
    auto motion = estimateAffinePartial2D(src, dst, mask, 2);
    if (motion.empty()) return {};
    int count = 0;
    for (int i = 0; i < mask.rows; ++i)
        count += mask.ptr(i)[0];
    if (count < 8 || count * 2 < mask.rows) return {};
    return motion;
}

VideoStabilizer::VideoStabilizer(double smoothing) : smoothing_(smoothing) {
    MYCV_ASSERT(smoothing >= 0 && smoothing < 1);
}

void VideoStabilizer::reset() {
    previous_.release();
    correction_.release();
}

Mat VideoStabilizer::process(const Mat &frame) {
    Mat gray = grayscale(frame);
    Mat motion;
    if (gray.rows == previous_.rows && gray.cols == previous_.cols)
        motion = estimateGlobalMotion(previous_, gray);
    previous_ = frame.type == U8C1 ? gray.clone() : gray;
    // 场景切换或跟踪中断时丢弃旧轨迹，避免沿用前一场景的坐标系。
    if (motion.empty()) {
        correction_.release();
        return frame.clone();
    }
    Size size{frame.cols, frame.rows};
    correction_ = smooth(correction_, motion, size, smoothing_);
    return warpAffine(frame, correction_, size, INTER_LINEAR, BORDER_REFLECT_101);
}
} // namespace mycv
