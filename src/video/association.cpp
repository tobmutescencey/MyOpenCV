#include "association.hpp"
#include <algorithm>
#include <cmath>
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
bool consistent(const Mat &patch, const Mat &pattern) {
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
    return votes >= 3;
}

Proposal search(const Mat &gray, const Mat &pattern, Point2f last, bool global) {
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
    auto peak = matchTemplatePyramid(gray.roi(area), pattern, TemplateMetric::ZNCC);
    if (!(peak.score >= .8)) return {};
    Rect box = peak.bounds;
    box.x += area.x;
    box.y += area.y;
    if (!consistent(gray.roi(box), pattern)) return {};
    float x = float(box.x), y = float(box.y);
    float r = float(box.x + box.width - 1), b = float(box.y + box.height - 1);
    TargetTrack track{boxCenter(box), {{{x, y}, {r, y}, {r, b}, {x, b}}}, 0};
    return {track, box, peak.score};
}

} // namespace

Proposal propose(TargetTracker &tracker, const Mat &gray, const Mat &pattern, Point2f last,
                 bool lost) {
    Proposal p;
    if (!lost && tracker.update(gray, p.track)) {
        p.score = similarity(gray, pattern, p.track);
        if (p.score >= .65) return p;
    }
    p = search(gray, pattern, last, lost);
    p.searched = true;
    return p;
}

bool confirm(TargetTracker &tracker, const Mat &gray, const Proposal &p) {
    return p.score > 0 && !p.conflict && (!p.box.width || tracker.initialize(gray, p.box));
}
} // namespace mycv::detail
