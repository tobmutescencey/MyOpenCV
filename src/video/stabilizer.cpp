#include "../core/workspace.hpp"
#include "flow_internal.hpp"
#include <cmath>
#include <functional>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/corners.hpp>
#include <mycv/imgproc/geom.hpp>
#include <mycv/video/stabilizer.hpp>
#include <mycv/video/tracking.hpp>
#include <utility>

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

Mat fitMotion(Workspace &workspace, const detail::Pyramid &a, const detail::Pyramid &b,
              std::vector<Point2f> &points) {
    std::vector<Point2f> tracked, back;
    std::vector<uint8_t> forward, reverse;
    std::vector<float> error, reverseError;
    detail::trackLevels(workspace, a, b, points, tracked, forward, error);
    detail::trackLevels(workspace, b, a, tracked, back, reverse, reverseError);
    // 原始选点和正向结果只用一次。按原顺序压到两段数组的前端，写位置不会超过读位置。
    size_t kept = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        if (!forward[i] || !reverse[i] || error[i] > 25 || reverseError[i] > 25) continue;
        if (std::hypot(points[i].x - back[i].x, points[i].y - back[i].y) > 1) continue;
        points[kept] = points[i];
        tracked[kept] = tracked[i];
        ++kept;
    }
    if (kept < 8) return {};
    points.resize(kept);
    tracked.resize(kept);
    Mat mask;
    auto motion = estimateAffinePartial2D(points, tracked, mask, 2);
    if (motion.empty()) return {};
    int count = 0;
    for (int i = 0; i < mask.rows; ++i)
        count += mask.ptr(i)[0];
    if (count < 8 || count * 2 < mask.rows) return {};
    return motion;
}

Mat estimate(Workspace &workspace, detail::Pyramid &a, detail::Pyramid &b, bool external = false) {
    auto build = [&](detail::Pyramid &levels) {
        const auto &gray = levels.front();
        auto storage = external ? gray.data + size_t(gray.rows) * gray.cols : nullptr;
        try {
            detail::downsample(levels, workspace, {21, 21}, 3, storage);
        } catch (...) {
            // 下次调用以层数判断历史是否完整，不能留下半座金字塔。
            levels.resize(1);
            throw;
        }
    };
    if (a.size() == 1) build(a);
    // 只降低选点分辨率。pyrDown 采样偶数坐标，奇数尺寸也使用精确的两倍映射。
    const bool large = a.size() > 1 && a[0].cols >= 640 && a[0].rows >= 480;
    bool currentReady = false;
    // 低通可能抹掉细节。点数不足或拟合失败时，复用金字塔在原图重试一次。
    for (int level = large ? 1 : 0; level >= 0; --level) {
        auto points = goodFeaturesToTrack(a[level], 180, .01, level ? 5 : 10);
        if (points.size() < 8) continue;
        if (level) {
            for (auto &p : points) {
                p.x *= 2;
                p.y *= 2;
            }
        }
        if (!currentReady) {
            build(b);
            currentReady = true;
        }
        auto motion = fitMotion(workspace, a, b, points);
        if (!motion.empty()) return motion;
    }
    return {};
}

} // namespace

Mat estimateGlobalMotion(const Mat &previous, const Mat &current) {
    MYCV_ASSERT(previous.cols == current.cols && previous.rows == current.rows);
    detail::Pyramid a{grayscale(previous)}, b{grayscale(current)};
    Workspace workspace;
    return estimate(workspace, a, b);
}

VideoStabilizer::VideoStabilizer(double smoothing) : smoothing_(smoothing) {
    MYCV_ASSERT(smoothing >= 0 && smoothing < 1);
}

static detail::PyramidLayout stabilizerLayout(Size size) {
    MYCV_ASSERT(size.width > 0 && size.height > 0);
    auto layout = detail::pyramidLayout(size);
    auto remaining = std::numeric_limits<size_t>::max() - layout.bytes;
    if (remaining / 2 / size.height < size_t(size.width)) throw std::bad_alloc();
    layout.bytes += 2 * size_t(size.width) * size.height;
    return layout;
}

size_t VideoStabilizer::requiredPixelBytes(Size size) { return stabilizerLayout(size).bytes; }

VideoStabilizer::VideoStabilizer(void *pixels, size_t capacity, double smoothing)
    : VideoStabilizer(smoothing) {
    MYCV_ASSERT(pixels);
    pixels_ = static_cast<uint8_t *>(pixels);
    capacity_ = capacity;
}

VideoStabilizer::VideoStabilizer(const VideoStabilizer &other)
    : smoothing_(other.smoothing_), previous_(other.previous_), correction_(other.correction_) {
    // 只需保留历史。自有像素由写入时的共享检查保护，借用像素须立即脱离。
    if (other.pixels_)
        for (auto &level : previous_)
            level = level.clone();
}

VideoStabilizer &VideoStabilizer::operator=(const VideoStabilizer &other) {
    if (this != &other) *this = VideoStabilizer(other);
    return *this;
}

VideoStabilizer::VideoStabilizer(VideoStabilizer &&other) noexcept : smoothing_(other.smoothing_) {
    *this = std::move(other);
}

VideoStabilizer &VideoStabilizer::operator=(VideoStabilizer &&other) noexcept {
    if (this != &other) {
        reset();
        smoothing_ = other.smoothing_;
        pixels_ = std::exchange(other.pixels_, nullptr);
        capacity_ = std::exchange(other.capacity_, 0);
        previous_ = std::move(other.previous_);
        scratch_ = std::move(other.scratch_);
        correction_ = std::move(other.correction_);
    }
    return *this;
}

void VideoStabilizer::reset() {
    workspace_.release();
    previous_.clear();
    scratch_.clear();
    correction_.release();
}

Mat VideoStabilizer::process(const Mat &frame) {
    Mat dst;
    process(frame, dst);
    return dst;
}

void VideoStabilizer::process(const Mat &frame, Mat &dst) { process(frame, dst, workspace_); }

void VideoStabilizer::process(const Mat &frame, Mat &dst, Workspace &work) {
    MYCV_ASSERT(!frame.empty() && (frame.type == U8C1 || frame.type == U8C3));
    detail::PyramidLayout layout;
    if (pixels_) {
        layout = stabilizerLayout({frame.cols, frame.rows});
        if (layout.bytes > capacity_) throw std::bad_alloc();
        const std::less_equal<const uint8_t *> before;
        auto separate = [&](const Mat &image) {
            return image.empty() || before(pixels_ + layout.bytes, image.data) ||
                   before(image.ptr(image.rows - 1) + size_t(image.cols) * elemSize(image.type),
                          pixels_);
        };
        MYCV_ASSERT(separate(frame) && separate(dst));
    }
    if (!previous_.empty() && (previous_[0].rows != frame.rows || previous_[0].cols != frame.cols))
        reset();
    if (pixels_) scratch_.reserve(layout.count);
    if (scratch_.empty()) scratch_.emplace_back();
    Mat &gray = scratch_.front();
    if (pixels_) {
        // 两个连续区交替读写，第 0 层之后紧接该帧的降采样层。
        const size_t stride = layout.bytes / 2;
        const bool second = !previous_.empty() && previous_[0].data == pixels_;
        gray = Mat::wrap(frame.rows, frame.cols, U8C1, second ? pixels_ + stride : pixels_, stride);
    } else if (gray.owner.use_count() > 1) {
        gray.release();
    }
    if (frame.type == U8C1)
        frame.copyTo(gray);
    else
        cvtColor(frame, gray, COLOR_BGR2GRAY);

    Mat motion;
    if (!previous_.empty()) motion = estimate(work, previous_, scratch_, pixels_ != nullptr);
    // 未到达建塔步骤时，旧的低分辨率层不能作为新帧的参考。
    if (motion.empty()) scratch_.resize(1);
    previous_.swap(scratch_);
    // 场景切换或跟踪中断时丢弃旧轨迹，避免沿用前一场景的坐标系。
    if (motion.empty()) {
        correction_.release();
        frame.copyTo(dst);
        return;
    }
    Size size{frame.cols, frame.rows};
    correction_ = smooth(correction_, motion, size, smoothing_);
    warpAffine(frame, dst, correction_, size, INTER_LINEAR, BORDER_REFLECT_101);
}
} // namespace mycv
