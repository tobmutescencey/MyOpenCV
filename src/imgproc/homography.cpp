#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>
#include <mycv/imgproc/geom.hpp>
#include <numeric>
#include <random>
#include <stdexcept>

namespace mycv {
namespace {
using Points = std::vector<Point2f>;
using Indices = std::vector<int>;

// 分别平移两组点到质心，再令平均半径为 sqrt(2)，减小坐标尺度对 DLT 的影响。
Mat normalize(const Points &points, const Indices &ids) {
    double x = 0, y = 0;
    for (int i : ids) {
        x += points[i].x;
        y += points[i].y;
    }
    x /= ids.size();
    y /= ids.size();
    double radius = 0;
    for (int i : ids)
        radius += std::hypot(points[i].x - x, points[i].y - y);
    if (radius == 0) return {};
    double s = std::sqrt(2.0) * ids.size() / radius;
    Mat t = Mat::eye(3, 3, F64C1);
    t.at<double>(0, 0) = t.at<double>(1, 1) = s;
    t.at<double>(0, 2) = -s * x;
    t.at<double>(1, 2) = -s * y;
    return t;
}

Mat fit(const Points &src, const Points &dst, const Indices &ids) {
    auto a = normalize(src, ids), b = normalize(dst, ids);
    if (a.empty() || b.empty()) return {};
    // 每对点提供 u*w=X、v*w=Y 两行齐次约束。四点时补零行，
    // 使经济型 SVD 也能返回第九个右奇异向量。
    Mat design = Mat::zeros(std::max(9, 2 * int(ids.size())), 9, F64C1);
    for (int j = 0; j < int(ids.size()); ++j) {
        int i = ids[j];
        double x = a.at<double>(0, 0) * src[i].x + a.at<double>(0, 2);
        double y = a.at<double>(1, 1) * src[i].y + a.at<double>(1, 2);
        double u = b.at<double>(0, 0) * dst[i].x + b.at<double>(0, 2);
        double v = b.at<double>(1, 1) * dst[i].y + b.at<double>(1, 2);
        for (int k = 0; k < 2; ++k) {
            auto row = design.ptr<double>(2 * j + k);
            double z = k ? v : u;
            row[3 * k] = x;
            row[3 * k + 1] = y;
            row[3 * k + 2] = 1;
            row[6] = -z * x;
            row[7] = -z * y;
            row[8] = -z;
        }
    }
    Mat w, u, vt;
    try {
        svd(design, w, u, vt);
    } catch (const std::runtime_error &) {
        return {};
    }
    if (w.at<double>(7, 0) <= w.at<double>(0, 0) * 1e-10) return {};
    Mat h(3, 3, F64C1);
    for (int j = 0; j < 3; ++j)
        std::copy_n(vt.ptr<double>(8) + 3 * j, 3, h.ptr<double>(j));
    if (std::abs(determinant(h)) < 1e-12) return {};
    h = invert(b) * h * a;
    double scale = h.at<double>(2, 2);
    // h22 可以为零，此时以绝对值最大的系数定标。
    double largest = 0;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            largest = std::max(largest, std::abs(h.at<double>(r, c)));
    if (std::abs(scale) < 1e-12 * largest) scale = largest;
    return h.convertTo(DEPTH_64F, 1 / scale);
}

struct Consensus {
    Mat h;
    Indices ids;
    double error = 0;
};

bool consider(Consensus &best, const Mat &h, const Points &src, const Points &dst, double limit) {
    if (h.empty()) return false;
    Consensus trial{h, {}, 0};
    auto a = h.ptr<double>(0), b = h.ptr<double>(1), c = h.ptr<double>(2);
    for (int i = 0; i < int(src.size()); ++i) {
        double x = src[i].x, y = src[i].y;
        double w = c[0] * x + c[1] * y + c[2];
        if (!w) continue;
        double dx = (a[0] * x + a[1] * y + a[2]) / w - dst[i].x;
        double dy = (b[0] * x + b[1] * y + b[2]) / w - dst[i].y;
        double error = dx * dx + dy * dy;
        if (std::isfinite(error) && error <= limit) {
            trial.ids.push_back(i);
            trial.error += error;
        }
    }
    if (trial.ids.size() < 4 || trial.ids.size() < best.ids.size()) return false;
    if (trial.ids.size() == best.ids.size() && trial.error >= best.error) return false;
    best = std::move(trial);
    return true;
}
} // namespace

Mat findHomography(const Points &src, const Points &dst, int method, double threshold, Mat &mask,
                   int maxIters, double confidence) {
    MYCV_ASSERT(src.size() == dst.size() && src.size() <= size_t(INT32_MAX / 2));
    MYCV_ASSERT(method == 0 || method == RANSAC);
    MYCV_ASSERT(maxIters > 0 && confidence > 0 && confidence < 1);
    MYCV_ASSERT(method == 0 || (threshold > 0 && std::isfinite(threshold)));
    for (auto points : {&src, &dst})
        for (auto p : *points)
            MYCV_ASSERT(std::isfinite(p.x) && std::isfinite(p.y));
    int n = int(src.size());
    if (!n) {
        mask.release();
        return {};
    }
    mask.create(n, 1, U8C1);
    mask.setTo(0);
    if (n < 4) return {};
    Indices ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    if (method == 0) {
        Mat h = fit(src, dst, ids);
        if (!h.empty()) mask.setTo(1);
        return h;
    }

    std::mt19937 rng(0x52414e53);
    Consensus best;
    Indices sample(4);
    double limit = threshold * threshold;
    if (n == 4) maxIters = 1;
    for (int iter = 0; iter < maxIters; ++iter) {
        for (int j = 0; j < 4; ++j) {
            int index = std::uniform_int_distribution<int>(j, n - 1)(rng);
            std::swap(ids[j], ids[index]);
            sample[j] = ids[j];
        }
        if (!consider(best, fit(src, dst, sample), src, dst, limit)) continue;
        if (best.ids.size() == src.size()) break;
        // 无放回抽取四个内点的概率，按目标置信度收紧迭代上限。
        double probability = 1;
        for (int j = 0; j < 4; ++j)
            probability *= double(best.ids.size() - j) / (n - j);
        double count = std::ceil(std::log1p(-confidence) / std::log1p(-probability));
        if (count < maxIters) maxIters = int(count);
    }
    for (int pass = 0; pass < 3 && best.ids.size() > 4; ++pass) {
        auto h = fit(src, dst, best.ids);
        if (!consider(best, h, src, dst, limit)) break;
    }
    for (int i : best.ids)
        mask.ptr(i)[0] = 1;
    return best.h;
}

Mat findHomography(const Points &src, const Points &dst, int method, double threshold) {
    Mat mask;
    return findHomography(src, dst, method, threshold, mask);
}
} // namespace mycv
