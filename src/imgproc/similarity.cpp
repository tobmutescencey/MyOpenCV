#include "similarity.hpp"
#include "../geometry/ransac.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/geom.hpp>
#include <random>

namespace mycv {
namespace {
using Points = std::vector<Point2f>;

struct Similarity {
    double a, b, tx, ty;
};

// 去掉质心后以复数乘法表示旋转与缩放，最小化 |(a+ib) X - Y|²。
template <class Indices>
bool fit(const Points &src, const Points &dst, const Indices &ids, Similarity &model) {
    double x = 0, y = 0, u = 0, v = 0;
    for (int i : ids) {
        x += src[i].x;
        y += src[i].y;
        u += dst[i].x;
        v += dst[i].y;
    }
    x /= ids.size();
    y /= ids.size();
    u /= ids.size();
    v /= ids.size();
    double energy = 0, dot = 0, cross = 0;
    for (int i : ids) {
        double dx = src[i].x - x, dy = src[i].y - y;
        double du = dst[i].x - u, dv = dst[i].y - v;
        energy += dx * dx + dy * dy;
        dot += dx * du + dy * dv;
        cross += dx * dv - dy * du;
    }
    if (!energy || (!dot && !cross)) return false;
    double a = dot / energy, b = cross / energy;
    model = {a, b, u - a * x + b * y, v - b * x - a * y};
    return true;
}

struct Consensus {
    Similarity model{};
    std::pmr::vector<int> ids;
    explicit Consensus(std::pmr::memory_resource *pool) : ids(pool) {}
    double cost = 0;
};

template <class Indices>
bool consider(const Points &src, const Points &dst, const Indices &ids, double limit,
              Consensus &best, Consensus &trial) {
    trial.ids.clear();
    trial.cost = 0;
    if (!fit(src, dst, ids, trial.model)) return false;
    auto m = trial.model;
    for (int i = 0; i < int(src.size()); ++i) {
        double x = src[i].x, y = src[i].y;
        double dx = m.a * x - m.b * y + m.tx - dst[i].x;
        double dy = m.b * x + m.a * y + m.ty - dst[i].y;
        double error = dx * dx + dy * dy;
        if (error <= limit) {
            trial.ids.push_back(i);
            trial.cost += error;
        }
    }
    if (!detail::betterConsensus(trial.ids.size(), trial.cost, best.ids.size(), best.cost, 2))
        return false;
    best.ids.swap(trial.ids);
    best.model = trial.model;
    best.cost = trial.cost;
    return true;
}
} // namespace

bool detail::fitSimilarity(const Points &src, const Points &dst, Mat &mask, Mat &result,
                           std::pmr::memory_resource *pool, double threshold, int maxIters,
                           double confidence) {
    MYCV_ASSERT(src.size() == dst.size() && src.size() <= INT32_MAX);
    MYCV_ASSERT(threshold > 0 && std::isfinite(threshold) && maxIters > 0);
    MYCV_ASSERT(confidence > 0 && confidence < 1);
    for (auto points : {&src, &dst})
        for (auto p : *points)
            MYCV_ASSERT(std::isfinite(p.x) && std::isfinite(p.y));
    int n = int(src.size());
    if (!n) {
        mask.release();
        return false;
    }
    mask.create(n, 1, U8C1);
    mask.setTo(0);
    if (n < 2) return false;
    // 两份内点表交替使用。限制初次预留量，避免为大量离群点提前申请空间。
    Consensus best(pool), trial(pool);
    const int initial = std::min(n, 256);
    best.ids.reserve(initial);
    trial.ids.reserve(initial);
    std::mt19937 rng(0x53494D);
    double limit = threshold * threshold;
    std::array<int, 2> pair;
    if (n == 2) maxIters = 1;
    for (int i = 0; i < maxIters; ++i) {
        pair[0] = std::uniform_int_distribution<int>(0, n - 1)(rng);
        pair[1] = std::uniform_int_distribution<int>(0, n - 2)(rng);
        if (pair[1] >= pair[0]) ++pair[1];
        if (!consider(src, dst, pair, limit, best, trial)) continue;
        if (best.ids.size() == src.size()) break;
        maxIters = detail::iterationLimit(n, int(best.ids.size()), 2, confidence, maxIters);
    }
    if (best.ids.empty()) return false;
    for (int i = 0; i < 5; ++i) {
        if (!consider(src, dst, best.ids, limit, best, trial)) break;
        // 更新成功后，trial 保存上次的内点表。
        if (best.ids == trial.ids) break;
    }
    for (int i : best.ids)
        mask.ptr(i)[0] = 1;
    auto m = best.model;
    result.create(2, 3, F64C1);
    auto first = result.ptr<double>(0), second = result.ptr<double>(1);
    first[0] = second[1] = m.a;
    first[1] = -m.b;
    second[0] = m.b;
    first[2] = m.tx;
    second[2] = m.ty;
    return true;
}

Mat estimateAffinePartial2D(const Points &src, const Points &dst, Mat &mask, double threshold,
                            int maxIters, double confidence) {
    Mat result;
    detail::fitSimilarity(src, dst, mask, result, std::pmr::new_delete_resource(), threshold,
                          maxIters, confidence);
    return result;
}

Mat estimateAffinePartial2D(const Points &src, const Points &dst, double threshold) {
    Mat mask;
    return estimateAffinePartial2D(src, dst, mask, threshold);
}
} // namespace mycv
