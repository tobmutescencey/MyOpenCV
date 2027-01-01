#include "../imgproc/similarity.hpp"
#include "flow_internal.hpp"
#include "target_features.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/corners.hpp>
#include <mycv/video/target_tracker.hpp>

namespace mycv {
namespace {
constexpr int windowSide = 2 * detail::targetMargin + 1;
constexpr Size window{windowSide, windowSide};
// 小目标在过粗的层上容易混入背景，默认只降采样一次。
constexpr int levels = 1;
constexpr int minimum = 6;
constexpr int maxPoints = 100;

bool spread(const std::vector<Point2f> &p, Rect box) {
    if (p.size() < minimum) return false;
    auto x = std::minmax_element(p.begin(), p.end(), [](auto a, auto b) { return a.x < b.x; });
    auto y = std::minmax_element(p.begin(), p.end(), [](auto a, auto b) { return a.y < b.y; });
    return x.second->x - x.first->x >= .25 * box.width &&
           y.second->y - y.first->y >= .25 * box.height;
}
} // namespace

std::vector<Point2f> detail::targetFeatures(const Mat &gray, Rect target) {
    MYCV_ASSERT(!gray.empty() && gray.type == U8C1);
    MYCV_ASSERT(target.width > 0 && target.height > 0 && target.x >= 0 && target.y >= 0 &&
                target.x <= gray.cols - target.width && target.y <= gray.rows - target.height);
    // 留出窗口边距，减少静止背景对运动目标边缘的干扰。
    constexpr int margin = targetMargin;
    if (target.width <= 2 * margin || target.height <= 2 * margin) return {};
    Rect inner{target.x + margin, target.y + margin, target.width - 2 * margin,
               target.height - 2 * margin};
    auto selected = goodFeaturesToTrack(gray.roi(inner), maxPoints, .01, 5);
    for (auto &p : selected) {
        p.x += inner.x;
        p.y += inner.y;
    }
    if (!spread(selected, target)) return {};
    return selected;
}

std::size_t TargetTracker::workspaceBytes(Size size) {
    constexpr size_t inliers = 2 * maxPoints * sizeof(int) + alignof(int) - 1;
    return std::max(inliers, detail::flowScratchBytes(size, window, levels));
}

void TargetTracker::prepare() {
    MYCV_ASSERT(!previous.empty());
    next.resize(previous.size());
    for (size_t i = 0; i < previous.size(); ++i)
        next[i].create(previous[i].rows, previous[i].cols, U8C1);
    const size_t n = points.size();
    tracked.reserve(n);
    back.reserve(n);
    forward.reserve(n);
    reverse.reserve(n);
    error.reserve(n);
    reverseError.reserve(n);
}

bool TargetTracker::initialize(const Mat &gray, Rect target) {
    auto selected = detail::targetFeatures(gray, target);
    if (selected.empty()) return false;
    auto bytes = workspaceBytes({gray.cols, gray.rows});
    if (scratch.size() < bytes) scratch.resize(bytes);
    Workspace workspace(scratch.data(), scratch.size());
    // 同尺寸重捕获时复用两组像素缓冲。点集只复制有效元素，避免带入角点筛选的多余容量。
    if (next.empty()) next.emplace_back();
    gray.copyTo(next[0]);
    detail::downsample(next, workspace, window, levels);
    points.reserve(selected.size());
    anchors.reserve(selected.size());
    points = selected;
    anchors = selected;
    previous.swap(next);
    if (!next.empty() && (next[0].cols != gray.cols || next[0].rows != gray.rows)) next.clear();
    initial = target;
    float l = target.x, t = target.y, r = target.x + target.width - 1;
    float b = target.y + target.height - 1;
    reference = {{(l + r) / 2, (t + b) / 2}, {{{l, t}, {r, t}, {r, b}, {l, b}}}, 0};
    return true;
}

bool TargetTracker::update(const Mat &gray, TargetTrack &result) {
    if (previous.empty()) return false;
    MYCV_ASSERT(!gray.empty() && gray.type == U8C1 && gray.rows == previous[0].rows &&
                gray.cols == previous[0].cols);
    Workspace workspace(scratch.data(), scratch.size());
    if (next.empty()) next.emplace_back();
    gray.copyTo(next[0]);
    detail::downsample(next, workspace, window, levels);
    detail::trackLevels(workspace, previous, next, points, tracked, forward, error, window);
    detail::trackLevels(workspace, next, previous, tracked, back, reverse, reverseError, window);

    // 反向结果用过后就地改存初始点。直接从初始框拟合，避免逐帧累乘变换矩阵。
    size_t kept = 0;
    for (size_t i = 0; i < points.size(); ++i) {
        auto p = tracked[i];
        if (!forward[i] || !reverse[i] || error[i] > 25 || reverseError[i] > 25 || p.x < 0 ||
            p.x >= gray.cols || p.y < 0 || p.y >= gray.rows ||
            std::hypot(points[i].x - back[i].x, points[i].y - back[i].y) > 1)
            continue;
        back[kept] = anchors[i];
        tracked[kept++] = p;
    }
    if (kept < minimum) return false;
    back.resize(kept);
    tracked.resize(kept);
    uint8_t flags[maxPoints];
    double transform[6];
    MYCV_ASSERT(kept <= maxPoints);
    auto mask = Mat::wrap(int(kept), 1, U8C1, flags, sizeof(flags));
    auto motion = Mat::wrap(2, 3, F64C1, transform, sizeof(transform));
    if (!detail::fitSimilarity(back, tracked, mask, motion, WorkspaceAccess::get(workspace), 2.))
        return false;
    size_t count = 0;
    for (size_t i = 0; i < kept; ++i) {
        if (!mask.ptr(int(i))[0]) continue;
        back[count] = back[i];
        tracked[count++] = tracked[i];
    }
    back.resize(count);
    tracked.resize(count);
    if (count * 2 < points.size() || !spread(back, initial)) return false;

    auto a = motion.ptr<double>(0), b = motion.ptr<double>(1);
    auto project = [&](double x, double y) {
        return Point2f{float(a[0] * x + a[1] * y + a[2]), float(b[0] * x + b[1] * y + b[2])};
    };
    auto center = project(reference.center.x, reference.center.y);
    if (!(center.x >= 0 && center.x < gray.cols && center.y >= 0 && center.y < gray.rows))
        return false;
    result = {center, reference.corners, int(count)};
    for (auto &corner : result.corners) corner = project(corner.x, corner.y);
    anchors.swap(back);
    points.swap(tracked);
    previous.swap(next);
    return true;
}
} // namespace mycv
