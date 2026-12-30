#include "../core/parallel.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>
#include <mycv/features2d/features2d.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/geom.hpp>
#include <mycv/stitching/stitch.hpp>

namespace mycv {
namespace {
OrbFeatures extract(const Mat &image) {
    Mat gray = image.type == U8C1 ? image : cvtColor(image, COLOR_BGR2GRAY);
    return orb(gray, 1000, 1.2, 8, 15);
}

Mat estimate(const Mat &base, const Mat &other) {
    auto a = extract(other), b = extract(base);
    if (a.points.size() < 8 || b.points.size() < 8) return {};
    BFMatcher matcher;
    auto forward = matcher.knnMatch(a.descriptors, b.descriptors, 2);
    auto reverse = matcher.match(b.descriptors, a.descriptors);
    std::vector<Point2f> src, dst;
    for (const auto &pair : forward) {
        const auto &m = pair[0];
        if (m.distance >= 0.8f * pair[1].distance || reverse[m.trainIdx].trainIdx != m.queryIdx)
            continue;
        src.push_back(a.points[m.queryIdx]);
        dst.push_back(b.points[m.trainIdx]);
    }
    if (src.size() < 8) return {};
    Mat mask;
    auto h = findHomography(src, dst, RANSAC, 3, mask);
    if (h.empty()) return {};
    int count = int(sum(mask)[0]);
    if (count < 8 || count * 4 < int(src.size())) return {};

    // 整像素裁剪常有大量完全一致的位移。仅在多数内点精确支持时采用平移，
    // 避免金字塔坐标的亚像素偏差给无损拼接引入透视形变。
    std::vector<float> dx, dy;
    for (size_t i = 0; i < src.size(); ++i) {
        if (!mask.ptr(int(i))[0]) continue;
        dx.push_back(dst[i].x - src[i].x);
        dy.push_back(dst[i].y - src[i].y);
    }
    auto median = [](std::vector<float> v) {
        auto mid = v.begin() + v.size() / 2;
        std::nth_element(v.begin(), mid, v.end());
        return std::round(*mid);
    };
    float x = median(dx), y = median(dy);
    int exact = 0;
    for (int i = 0; i < count; ++i)
        if (dx[i] == x && dy[i] == y) ++exact;
    if (exact >= 8 && exact * 2 > count) {
        h = Mat::eye(3, 3, F64C1);
        h.at<double>(0, 2) = x;
        h.at<double>(1, 2) = y;
    }
    return h;
}

struct Projection {
    const double *a, *b, *c;
    explicit Projection(const Mat &h)
        : a(h.ptr<double>(0)), b(h.ptr<double>(1)), c(h.ptr<double>(2)) {}

    bool map(double x, double y, double &u, double &v) const {
        double w = c[0] * x + c[1] * y + c[2];
        if (!std::isfinite(w) || w == 0) return false;
        u = (a[0] * x + a[1] * y + a[2]) / w;
        v = (b[0] * x + b[1] * y + b[2]) / w;
        return std::isfinite(u) && std::isfinite(v);
    }
};

// 用像素中心的外接矩形确定画布。四角齐次分母必须同号，否则投影穿过无穷远。
bool bounds(const Mat &base, const Mat &other, const Mat &h, Rect &canvas) {
    Projection project(h);
    double left = 0, top = 0, right = base.cols - 1, bottom = base.rows - 1;
    for (int y : {0, other.rows - 1}) {
        for (int x : {0, other.cols - 1}) {
            double u, v;
            if (!project.map(x, y, u, v)) return false;
            auto c = project.c;
            if ((c[0] * x + c[1] * y + c[2] < 0) != (c[2] < 0)) return false;
            left = std::min(left, u);
            top = std::min(top, v);
            right = std::max(right, u);
            bottom = std::max(bottom, v);
        }
    }
    left = std::floor(left + 1e-7);
    top = std::floor(top + 1e-7);
    double width = std::ceil(right - 1e-7) - left + 1;
    double height = std::ceil(bottom - 1e-7) - top + 1;
    // 防止错误的单应矩阵触发超大分配。
    if (width * height > 64000000) return false;
    canvas = {int(left), int(top), int(width), int(height)};
    return true;
}

double edgeDistance(const Mat &image, double x, double y) {
    return std::min({x + .5, y + .5, image.cols - .5 - x, image.rows - .5 - y});
}
} // namespace

Mat stitch(const Mat &base, const Mat &other, const Mat &otherToBase) {
    MYCV_ASSERT(!base.empty() && !other.empty() && base.type == other.type);
    MYCV_ASSERT(base.type == U8C1 || base.type == U8C3);
    MYCV_ASSERT(otherToBase.empty() || (otherToBase.rows == 3 && otherToBase.cols == 3 &&
                                        (otherToBase.type == F32C1 || otherToBase.type == F64C1)));
    Mat h = otherToBase.empty() ? estimate(base, other) : otherToBase.convertTo(DEPTH_64F);
    Rect canvas;
    if (h.empty() || !bounds(base, other, h, canvas)) return {};

    // 画布原点平移到 (0,0)，对第二张图只做一次双线性重采样。
    auto shift = Mat::eye(3, 3, F64C1);
    shift.at<double>(0, 2) = -canvas.x;
    shift.at<double>(1, 2) = -canvas.y;
    Mat inverse;
    if (!invert(shift * h, inverse)) return {};
    Mat result = warpPerspective(other, inverse, {canvas.width, canvas.height},
                                 INTER_LINEAR | WARP_INVERSE_MAP, BORDER_REPLICATE);
    const int cn = channels(base.type);
    Projection project(inverse);
    detail::parallelRows(result, [&](int y) {
        auto out = result.ptr(y);
        int by = y + canvas.y;
        for (int x = 0; x < canvas.width; ++x, out += cn) {
            int bx = x + canvas.x;
            double u, v;
            double wa = edgeDistance(base, bx, by);
            double wb = project.map(x, y, u, v) ? edgeDistance(other, u, v) : 0;
            // 覆盖范围由坐标决定，黑色像素也参与融合。
            if (wa <= 0) {
                if (wb <= 0) std::fill_n(out, cn, 0);
                continue;
            }
            auto src = base.ptr(by) + size_t(bx) * cn;
            if (wb <= 0) {
                std::copy_n(src, cn, out);
                continue;
            }
            for (int k = 0; k < cn; ++k)
                out[k] = saturate_cast<uint8_t>((wa * src[k] + wb * out[k]) / (wa + wb));
        }
    });
    return result;
}
} // namespace mycv
