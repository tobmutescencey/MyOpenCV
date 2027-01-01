#include "association.hpp"
#include "target_features.hpp"
#include "template_pyramid.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/imgproc/geom.hpp>
#include <mycv/imgproc/template_match.hpp>

namespace mycv::detail {
Point2f boxCenter(Rect box) {
    return {box.x + (box.width - 1) * .5f, box.y + (box.height - 1) * .5f};
}

namespace {
// 对当前四角限定的区域做稀疏 ZNCC，拒绝光流落到静止背景上的情况。
double similarity(const Mat &gray, const Mat &pattern, const TargetTrack &track) {
    auto a = track.corners[0], b = track.corners[1], d = track.corners[3];
    double aa = 0, bb = 0, ab = 0, sa = 0, sb = 0;
    size_t n = 0, total = 0;
    const int step = std::max(1, std::min(pattern.rows, pattern.cols) / 24);
    for (int y = 0; y < pattern.rows; y += step) {
        for (int x = 0; x < pattern.cols; x += step) {
            ++total;
            double u = double(x) / (pattern.cols - 1), v = double(y) / (pattern.rows - 1);
            double px = a.x + u * (b.x - a.x) + v * (d.x - a.x);
            double py = a.y + u * (b.y - a.y) + v * (d.y - a.y);
            if (!(px >= 0 && py >= 0 && px < gray.cols - 1 && py < gray.rows - 1)) continue;
            int i = int(px), j = int(py);
            auto r = gray.ptr(j), s = gray.ptr(j + 1);
            double fx = px - i, fy = py - j;
            double p = pattern.ptr(y)[x];
            double q = (1 - fy) * ((1 - fx) * r[i] + fx * r[i + 1]) +
                       fy * ((1 - fx) * s[i] + fx * s[i + 1]);
            sa += p;
            sb += q;
            aa += p * p;
            bb += q * q;
            ab += p * q;
            ++n;
        }
    }
    aa = n * aa - sa * sa;
    bb = n * bb - sb * sb;
    if (n * 2 < total || aa <= 0 || bb <= 0) return 0;
    return (n * ab - sa * sb) / std::sqrt(aa * bb);
}

// 四个子块独立搜索，至少三个支持同一平移，避免只凭局部相似就切换身份。
bool consistent(const Mat &patch, const Mat &pattern, int required = 3) {
    int votes = 0;
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i) {
            int w = pattern.cols / 2, h = pattern.rows / 2;
            Rect box{i * w, j * h, w, h};
            Rect inner{box.x + 2, box.y + 2, w - 4, h - 4};
            auto m = matchTemplatePeak(patch.roi(box), pattern.roi(inner), TemplateMetric::ZNCC);
            if (m.score >= .7 && std::abs(m.bounds.x - 2) <= 1 && std::abs(m.bounds.y - 2) <= 1)
                ++votes;
        }
    return votes >= required;
}

// 在原模板上细化相似变换。光流仍用自己的锚点跟踪，校正量不逐帧累积。
void refine(const Mat &gray, const Mat &pattern, TargetTrack &track, double &score,
            double minStep) {
    for (double step = 1.; step >= minStep; step *= .5) {
        for (int axis = 0; axis < 4; ++axis) {
            const auto base = track;
            for (int sign : {-1, 1}) {
                double delta = sign * step;
                double radians = axis == 0 ? 4 * delta * std::acos(-1.) / 180 : 0;
                double scale = axis == 1 ? 1 + .05 * delta : 1;
                double a = scale * std::cos(radians), b = scale * std::sin(radians);
                auto candidate = base;
                if (axis == 2) candidate.center.x += float(delta);
                if (axis == 3) candidate.center.y += float(delta);
                if (candidate.center.x < 0 || candidate.center.x >= gray.cols ||
                    candidate.center.y < 0 || candidate.center.y >= gray.rows)
                    continue;
                for (auto &p : candidate.corners) {
                    double x = p.x - base.center.x, y = p.y - base.center.y;
                    p = {float(candidate.center.x + a * x + b * y),
                         float(candidate.center.y - b * x + a * y)};
                }
                double quality = similarity(gray, pattern, candidate);
                if (quality <= score) continue;
                track = candidate;
                score = quality;
            }
        }
    }
}

// 遮挡时仅允许已通过正反光流和几何筛选的轨迹使用三个可见象限。
double visibleSupport(const Mat &gray, const Mat &pattern, const TargetTrack &track) {
    int votes = 0;
    double sum = 0;
    const int w = pattern.cols / 2, h = pattern.rows / 2;
    const auto a = track.corners[0], b = track.corners[1], d = track.corners[3];
    auto project = [&](int x, int y) {
        float u = float(x) / (pattern.cols - 1), v = float(y) / (pattern.rows - 1);
        return Point2f{a.x + u * (b.x - a.x) + v * (d.x - a.x),
                       a.y + u * (b.y - a.y) + v * (d.y - a.y)};
    };
    for (int y : {0, pattern.rows - h})
        for (int x : {0, pattern.cols - w}) {
            TargetTrack region{};
            region.corners[0] = project(x, y);
            region.corners[1] = project(x + w - 1, y);
            region.corners[3] = project(x, y + h - 1);
            double score = similarity(gray, pattern.roi({x, y, w, h}), region);
            if (score >= .75) {
                ++votes;
                sum += score;
            }
        }
    return votes >= 3 ? sum / votes : 0;
}

// 同一姿态的金字塔搜索只返回一个峰。遮住该内接区后检查第二个独立峰。
bool duplicate(const Mat &image, Rect box) {
    auto rest = image.clone();
    rest.roi(box).setTo(Scalar::all(0));
    auto peak = matchTemplatePyramid(rest, image.roi(box), TemplateMetric::ZNCC, 2);
    return peak.score >= .9;
}

// 仅搜索旋转模板的内接正方形，避免填充像素参与相关性计算。
Proposal searchSimilarity(const Mat &gray, const Mat &pattern, Rect area, bool robust,
                          bool wide, Proposal best) {
    const float cx = (pattern.cols - 1) * .5f, cy = (pattern.rows - 1) * .5f;
    SearchPyramid pyramid{gray.roi(area), {}};
    const int limit = wide ? 90 : 30;
    for (int angle = -limit; angle <= limit; angle += 10) {
        for (int percent = wide ? 50 : 80; percent <= (wide ? 200 : 120);
             percent += 10) {
            auto m = getRotationMatrix2D({cx, cy}, angle, percent / 100.);
            auto a = m.ptr<double>(0), b = m.ptr<double>(1);
            double span = std::abs(a[0]) + std::abs(a[1]);
            int radius = int(std::min(cx, cy) * (a[0] * a[0] + a[1] * a[1]) / span);
            int side = 2 * radius + 1;
            if (side < 17 || side > area.width || side > area.height) continue;
            a[2] += radius - cx;
            b[2] += radius - cy;
            auto inner = warpAffine(pattern, m, {side, side});
            // 大模板降三层后仍有至少 8 像素。小模板保留细节，轴对齐时
            // 额外保留一层，减少采样相位对纹理峰值位置的影响。
            int depth = 2;
            if (wide && side >= 57) depth = 3;
            if (wide && (side < 33 || (side <= 43 && angle % 90 == 0))) depth = 1;
            auto peak = pyramid.match(inner, depth);
            if (!(peak.score >= .45)) continue;
            auto box = peak.bounds;
            box.x += area.x;
            box.y += area.y;
            a[2] += box.x;
            b[2] += box.y;
            auto geometry = [cx, cy](const Mat &matrix, Point2f center) {
                auto u = matrix.ptr<double>(0), v = matrix.ptr<double>(1);
                auto project = [&](double x, double y) {
                    return Point2f{float(u[0] * x + u[1] * y + u[2]),
                                   float(v[0] * x + v[1] * y + v[2])};
                };
                return TargetTrack{center, {project(0, 0), project(2 * cx, 0),
                                            project(2 * cx, 2 * cy), project(0, 2 * cy)}, 0};
            };
            auto track = geometry(m, boxCenter(box));
            double score = similarity(gray, pattern, track);
            if (score < .4) continue;
            refine(gray, pattern, track, score, .125);
            if (score < .75 || (!robust && score <= best.score)) continue;
            auto origin = track.corners[0], right = track.corners[1];
            a[0] = b[1] = (right.x - origin.x) / (pattern.cols - 1);
            a[1] = (origin.y - right.y) / (pattern.cols - 1);
            b[0] = -a[1];
            a[2] = origin.x;
            b[2] = origin.y;
            auto aligned = warpAffine(gray, m, {pattern.cols, pattern.rows},
                                      INTER_LINEAR | WARP_INVERSE_MAP);
            if (!consistent(aligned, pattern, robust ? 4 : 3)) continue;
            if (robust && best.score > 0 &&
                std::hypot(best.track.center.x - track.center.x,
                           best.track.center.y - track.center.y) > .5 * std::min(side, best.box.width))
                return {};
            if (score > best.score) best = {track, box, score};
        }
    }
    if (robust && best.score > 0 && duplicate(gray, best.box)) return {};
    // 光流选点会在框内扣除 7 像素窗口边距。小目标仅在通过外观核验后
    // 补回部分边距，实际选点仍在内接区，投影四角保留模板坐标。
    constexpr int desiredSide = 25 + 2 * targetMargin; // 为角点保留最多 25×25 的内部区域
    if (robust && best.box.width && best.box.width < desiredSide) {
        auto &box = best.box;
        int pad = std::min({targetMargin, (desiredSide - box.width) / 2, box.x, box.y,
                            gray.cols - box.x - box.width, gray.rows - box.y - box.height});
        box = {box.x - pad, box.y - pad, box.width + 2 * pad, box.height + 2 * pad};
    }
    return best;
}

Proposal search(const Mat &gray, const Mat &pattern, Point2f last, bool global, bool adapt,
                bool robust) {
    Rect area{0, 0, gray.cols, gray.rows};
    if (!global) {
        auto expand = [](double center, int length, int size) {
            int64_t radius = int64_t(length) + length / 2;
            int64_t x = int64_t(center);
            return Range{int(std::max<int64_t>(0, x - radius)),
                         int(std::min<int64_t>(size, x + radius))};
        };
        auto x = expand(last.x, pattern.cols, gray.cols);
        auto y = expand(last.y, pattern.rows, gray.rows);
        area = {x.start, y.start, x.end - x.start, y.end - y.start};
    }
    auto fallback = [&](Proposal seed = {}) {
        return adapt ? searchSimilarity(gray, pattern, area, robust, robust && global, seed)
                     : Proposal{};
    };
    auto peak = matchTemplatePyramid(gray.roi(area), pattern, TemplateMetric::ZNCC);
    if (robust && !peak.bounds.width) return {};
    if (!(peak.score >= .8)) return fallback();
    Rect box = peak.bounds;
    box.x += area.x;
    box.y += area.y;
    if (!consistent(gray.roi(box), pattern, robust ? 4 : 3)) return fallback();
    float x = float(box.x), y = float(box.y);
    float r = float(box.x + box.width - 1), b = float(box.y + box.height - 1);
    TargetTrack track{boxCenter(box), {{{x, y}, {r, y}, {r, b}, {x, b}}}, 0};
    Proposal candidate{track, box, peak.score};
    return robust ? fallback(candidate) : candidate;
}

} // namespace

Proposal propose(TargetTracker &tracker, const Mat &gray, const Mat &pattern, Point2f last,
                 bool lost, bool adapt, bool robust) {
    adapt = adapt || robust;
    Proposal p;
    if (!lost && tracker.update(gray, p.track)) {
        p.score = similarity(gray, pattern, p.track);
        // 仅对中等相关的光流结果做三轮校正，仍须通过原有外观阈值。
        if (adapt && p.score >= .5 && p.score < .9)
            refine(gray, pattern, p.track, p.score, .25);
        if (p.score >= .65) return p;
        if (robust) {
            p.score = visibleSupport(gray, pattern, p.track);
            if (p.score > 0) return p;
        }
    }
    p = search(gray, pattern, last, lost, adapt, robust);
    p.searched = true;
    return p;
}

bool confirm(TargetTracker &tracker, const Mat &gray, const Proposal &p) {
    return p.score > 0 && !p.conflict && (!p.box.width || tracker.initialize(gray, p.box));
}
} // namespace mycv::detail
