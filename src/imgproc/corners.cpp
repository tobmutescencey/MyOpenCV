#include "detail.hpp"
#ifdef MYCV_MEMORY_STATS
#include "../core/memory_stats.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/corners.hpp>

namespace mycv {
#ifdef MYCV_MEMORY_STATS
static thread_local detail::CornerStats lastCorners;
detail::CornerStats detail::cornerStats() { return lastCorners; }
#endif
namespace {
struct Tensor {
    int64_t xx = 0, xy = 0, yy = 0;

    void add(const Tensor &v, int sign) {
        xx += sign * v.xx;
        xy += sign * v.xy;
        yy += sign * v.yy;
    }
};

template <class T> bool peak(const T *const rows[3], int x, bool strict) {
    T score = rows[1][x];
    for (int j = -1; j <= 1; ++j) {
        auto row = rows[j + 1];
        for (int i = -1; i <= 1; ++i) {
            if (!i && !j) continue;
            if (strict ? row[x + i] >= score : row[x + i] > score) return false;
        }
    }
    return true;
}

struct Candidate {
    // 普通图像用高、低各 16 位保存右、左端点。超宽图只存一个完整列号。
    uint32_t columns;
    int y;
    float score;

    int right(bool compact) const { return compact ? int(columns >> 16) : int(columns); }
    int left(bool compact) const { return compact ? int(columns & 0xffff) : int(columns); }
};

bool stronger(Candidate a, Candidate b) {
    if (a.score != b.score) return a.score > b.score;
    // 同行各段没有交叠，按右端点降序即可。
    return a.y != b.y ? a.y > b.y : a.columns > b.columns;
}

// 同行相邻的两个非严格极大值必然同分，合并后不同段的右端点至少相隔两列。
size_t candidateBound(int limit, int cell, bool compact, size_t maximum) {
    if (!limit) return maximum;
    const size_t side = 2 * size_t(cell) - 1;
    const size_t perRow = compact ? size_t(cell) : side;
    if (size_t(limit - 1) > (maximum - 1) / side / perRow) return maximum;
    return size_t(limit - 1) * side * perRow + 1;
}

struct PeakCollector {
    const Mat &mask;
    double quality;
    std::vector<Candidate> &candidates;
    size_t keep;
    int limit, cell;
    bool compact;
    float best = 0, minScore = 0;
    // 小配额且原上界较大时才试探，避免检查成本超过直接分批的代价。
    size_t maxBatch = keep + (keep + 1) / 2;
    size_t batch = limit > 0 && limit <= 256 && keep > 2048 ? 1024 : maxBatch;

    // 在较强的一半中找 limit 个相距至少 2d 的点，原地放在该段开头。
    // 任一入选点至多覆盖其中一个，所以选满前不可能轮到较弱的一半。
    // 若最终质量阈值淘汰了其中任一点，较弱的一半也会全部出局。
    bool separated(size_t first) {
        size_t found = 0;
        const double span = 2.0 * cell;
        // 只试少量候选，找不到足够的互斥点时保留全部，稍后再试。
        const size_t end = std::min(candidates.size(), first + 4 * size_t(limit));
        for (size_t i = first; i < end; ++i) {
            auto p = candidates[i];
            size_t j = 0;
            for (; j < found; ++j) {
                auto q = candidates[first + j];
                double dx = p.right(compact) - q.right(compact), dy = p.y - q.y;
                if (dx * dx + dy * dy < span * span) break;
            }
            if (j < found) continue;
            std::swap(candidates[first + found], candidates[i]);
            if (++found == size_t(limit)) return true;
        }
        return false;
    }

    void trim() {
        const size_t retained = batch == maxBatch ? keep : batch / 2;
        const size_t drop = batch - retained;
        auto first = candidates.rbegin();
        auto middle = first + retained; // 分区后指向待舍弃部分的最强点
        std::nth_element(first, middle, candidates.rend(), stronger);
        // 同分平台上分界值不再升高，扩大下一次试探的批量。
        if (batch == maxBatch || (middle->score > minScore && separated(drop))) {
            // 同分的新点行列号更大，仍须参加排序。
            minScore = middle->score;
            candidates.erase(candidates.begin(), candidates.begin() + drop);
        } else {
            batch = std::min(2 * batch, maxBatch);
        }
    }

    void collect(const Mat &scores, int y) {
        auto bottom = scores.ptr<float>(y % 3);
        auto valid = mask.empty() ? nullptr : mask.ptr(y);
        for (int x = 0; x < scores.cols; ++x)
            if (!valid || valid[x]) best = std::max(best, bottom[x]);

        if (y < 2 || best <= 0) return;
        const float *rows[] = {scores.ptr<float>((y - 2) % 3), scores.ptr<float>((y - 1) % 3),
                               bottom};
        auto allowed = mask.empty() ? nullptr : mask.ptr(y - 1);
        // 当前阈值只会升高。掩码限制候选中心，不屏蔽参与非极大值抑制的邻点。
        // 分批下界允许同分。统一为严格大于，行内抬高的下界从下一行生效。
        const double threshold = std::max(quality * best, std::nextafter(double(minScore), 0.));
        for (int x = 1; x < scores.cols - 1; ++x) {
            if (!(rows[1][x] > threshold) || (allowed && !allowed[x]) || !peak(rows, x, false))
                continue;
            const float score = rows[1][x];
            uint32_t columns = x;
            if (compact) {
                // 相邻窗口有两列重叠，延长同分段时只需检查新进入的右列。
                while (x + 2 < scores.cols && rows[1][x + 1] == score &&
                       (!allowed || allowed[x + 1]) && rows[0][x + 2] <= score &&
                       rows[1][x + 2] <= score && rows[2][x + 2] <= score)
                    ++x;
                columns |= uint32_t(x) << 16;
            }
            candidates.push_back({columns, y - 1, score});
            if (candidates.size() == batch) trim();
        }
    }
};

// 响应图接口保留所有行。只做选点时循环写三行，每写好一行就检查上一行。
void response(const Mat &input, Mat &dst, int block, int ksize, BorderType border, bool harris,
              double k, PeakCollector *peaks = nullptr) {
    MYCV_ASSERT(!input.empty() && input.type == U8C1);
    MYCV_ASSERT(block > 0 && block <= 255 && ksize == 3 && std::isfinite(k));
    MYCV_ASSERT(border == BORDER_REFLECT_101 || border == BORDER_REPLICATE);
    Mat src = detail::readable(input, dst);
    const int w = src.cols, h = src.rows, radius = block / 2;
    if (peaks && (w < 3 || h < 3)) return; // 没有能容纳 3×3 邻域的中心
    dst.create(peaks ? 3 : h, w, F32C1);
    std::vector<int16_t> dx(w), dy(w);
    std::vector<Tensor> columns(w);
    // 先维护每列的垂直窗口，再沿行滑动。用整数累加避免平坦区出现浮点残差。
    auto update = [&](int64_t y, int sign) {
        detail::gradientRow(src, borderInterpolate(y, h, border), dx.data(), dy.data(), border);
        for (int x = 0; x < w; ++x) {
            int a = dx[x], b = dy[x];
            columns[x].add({a * a, a * b, b * b}, sign);
        }
    };
    for (int i = 0; i < block; ++i)
        update(i - radius, 1);
    const double scale = 1.0 / (4 * 255 * block);
    const double norm = scale * scale;
    for (int y = 0; y < h; ++y) {
        if (y) {
            update(int64_t(y) - 1 - radius, -1);
            update(int64_t(y) - 1 - radius + block, 1);
        }
        Tensor sum;
        for (int i = 0; i < block; ++i)
            sum.add(columns[borderInterpolate(i - radius, w, border)], 1);
        auto out = dst.ptr<float>(peaks ? y % 3 : y);
        for (int x = 0; x < w; ++x) {
            if (x) {
                int64_t left = int64_t(x) - 1 - radius;
                sum.add(columns[borderInterpolate(left, w, border)], -1);
                sum.add(columns[borderInterpolate(left + block, w, border)], 1);
            }
            double a = sum.xx * norm, b = sum.xy * norm, c = sum.yy * norm;
            double trace = a + c;
            out[x] = harris ? a * c - b * b - k * trace * trace
                            : 0.5 * (trace - std::sqrt((a - c) * (a - c) + 4 * b * b));
        }
        if (peaks) peaks->collect(dst, y);
    }
}
} // namespace

void cornerHarris(const Mat &src, Mat &dst, int block, int ksize, double k, BorderType border) {
    response(src, dst, block, ksize, border, true, k);
}

Mat cornerHarris(const Mat &src, int block, int ksize, double k, BorderType border) {
    Mat dst;
    cornerHarris(src, dst, block, ksize, k, border);
    return dst;
}

void cornerMinEigenVal(const Mat &src, Mat &dst, int block, int ksize, BorderType border) {
    response(src, dst, block, ksize, border, false, 0);
}

Mat cornerMinEigenVal(const Mat &src, int block, int ksize, BorderType border) {
    Mat dst;
    cornerMinEigenVal(src, dst, block, ksize, border);
    return dst;
}

std::vector<Point2f> goodFeaturesToTrack(const Mat &src, int limit, double quality, double distance,
                                         const Mat &mask, int block, bool harris, double k) {
    MYCV_ASSERT(limit >= 0 && quality > 0 && std::isfinite(quality));
    MYCV_ASSERT(distance >= 0 && std::isfinite(distance));
    MYCV_ASSERT(mask.empty() ||
                (mask.type == U8C1 && mask.rows == src.rows && mask.cols == src.cols));
    const int extent = std::max({1, src.rows, src.cols});
    int cell = int(std::clamp(std::ceil(distance), 1.0, double(extent)));
    std::vector<Candidate> candidates;
    const bool compact = src.cols <= 65535;
    const size_t keep = candidateBound(limit, cell, compact, candidates.max_size());
    PeakCollector peaks{mask, quality, candidates, keep, limit, cell, compact};
    Mat scores;
    response(src, scores, block, 3, BORDER_REFLECT_101, harris, k, &peaks);
    scores.release();
#ifdef MYCV_MEMORY_STATS
    lastCorners = {candidates.capacity() * sizeof(Candidate), 0};
#endif
    // 最强响应可能在最后一行。入堆前按整图阈值再筛一次。
    const double threshold = quality * peaks.best;
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [&](Candidate p) { return p.score <= threshold; }),
                     candidates.end());
    if (candidates.empty()) return {};
    // 只按需弹出当前最强点，达到数量上限后无需对剩余候选排序。
    auto weaker = [](Candidate a, Candidate b) { return stronger(b, a); };
    std::make_heap(candidates.begin(), candidates.end(), weaker);
    // 每轴至多 ceil(sqrt(输出数上限)) 格。放大格子后仍只需检查相邻九格。
    size_t count = limit;
    if (!limit || candidates.size() < size_t(limit)) {
        count = 0;
        for (auto p : candidates)
            count += p.right(compact) - p.left(compact) + 1;
        if (limit) count = std::min(count, size_t(limit));
    }
    int axis = int(std::ceil(std::sqrt(double(count))));
    cell = std::max(cell, 1 + (extent - 1) / axis);
    int cols = 1 + (src.cols - 1) / cell, rows = 1 + (src.rows - 1) / cell;
    // 链接与输出一一对应，索引从 1 开始，0 表示链尾。扩容不改变索引。
    std::vector<size_t> heads, previous;
    // 超出 float 连续精确表示的整数范围时，另存整数坐标用于间距判断。
    const bool needExact = extent > (1 << 24);
    std::vector<Point> exact;
    std::vector<Point2f> result;
    // 大配额或不限点数时，间距筛选可能只留下很少的点，限制初次预留量。
    const size_t initial = std::min(count, size_t{256});
    result.reserve(initial);
    if (distance > 1) {
        heads.resize(size_t(rows) * cols);
        previous.reserve(initial);
        if (needExact) exact.reserve(initial);
    }
    auto accept = [&](Point p) {
        if (heads.empty()) return true;
        int cx = p.x / cell, cy = p.y / cell;
        for (int y = std::max(0, cy - 1); y <= std::min(rows - 1, cy + 1); ++y)
            for (int x = std::max(0, cx - 1); x <= std::min(cols - 1, cx + 1); ++x)
                for (size_t i = heads[size_t(y) * cols + x]; i; i = previous[i - 1]) {
                    Point q = needExact ? exact[i - 1]
                                        : Point{int(result[i - 1].x), int(result[i - 1].y)};
                    double dx = p.x - q.x, dy = p.y - q.y;
                    if (dx * dx + dy * dy < distance * distance) return false;
                }
        auto &head = heads[size_t(cy) * cols + cx];
        previous.push_back(head);
        if (needExact) exact.push_back(p);
        head = previous.size();
        return true;
    };
    while (!candidates.empty()) {
        std::pop_heap(candidates.begin(), candidates.end(), weaker);
        auto p = candidates.back();
        candidates.pop_back();
        // 同分、同行的连续区间按原来的列号降序逐点检查。
        for (int x = p.right(compact); x >= p.left(compact); --x) {
            if (!accept({x, p.y})) continue;
            result.push_back({float(x), float(p.y)});
            if (limit && result.size() == size_t(limit)) break;
        }
        if (limit && result.size() == size_t(limit)) break;
    }
#ifdef MYCV_MEMORY_STATS
    lastCorners.gridBytes = (heads.capacity() + previous.capacity()) * sizeof(size_t) +
                            exact.capacity() * sizeof(Point);
#endif
    return result;
}

void detail::visitFast(const Mat &src, int threshold, bool suppress,
                       const std::function<void(int, int)> &visit) {
    MYCV_ASSERT(!src.empty() && src.type == U8C1 && threshold >= 0 && threshold <= 255);
    constexpr Point ring[] = {{0, 3},  {1, 3},  {2, 2},  {3, 1},   {3, 0},   {3, -1},
                              {2, -2}, {1, -3}, {0, -3}, {-1, -3}, {-2, -2}, {-3, -1},
                              {-3, 0}, {-3, 1}, {-2, 2}, {-1, 3}};
    if (src.rows < 7 || src.cols < 7) return;
    // 第 y 行算完后，三个分数行足以判断第 y-1 行的严格极大值。
    Mat scores;
    if (suppress) scores = Mat::zeros(3, src.cols, U8C1);
    auto emit = [&](int y) {
        const uint8_t *rows[] = {scores.ptr((y - 1) % 3), scores.ptr(y % 3),
                                 scores.ptr((y + 1) % 3)};
        for (int x = 3; x < src.cols - 3; ++x)
            if (rows[1][x] && peak(rows, x, true)) visit(x, y);
    };
    for (int y = 3; y < src.rows - 3; ++y) {
        const uint8_t *samples[16];
        for (int i = 0; i < 16; ++i)
            samples[i] = src.ptr(y + ring[i].y) + 3 + ring[i].x;
        auto out = suppress ? scores.ptr(y % 3) : nullptr;
        if (out) std::fill_n(out, src.cols, 0);
        auto centers = src.ptr(y);
        for (int x = 3; x < src.cols - 3; ++x) {
            int center = centers[x];
            // 连续九点必覆盖每对对径点中的至少一个。
            int possible = 3, diff[16];
            for (int i = 0; i < 8 && possible; ++i) {
                int a = diff[i] = samples[i][x - 3] - center;
                int b = diff[i + 8] = samples[i + 8][x - 3] - center;
                possible &=
                    (std::max(a, b) > threshold ? 1 : 0) | (std::min(a, b) < -threshold ? 2 : 0);
            }
            if (!possible) continue;
            int best = threshold;
            for (int start = 0; start < 16; ++start) {
                int sign = diff[start] > 0 ? 1 : -1;
                int score = sign * diff[start];
                for (int j = 1; j < 9 && score > best; ++j)
                    score = std::min(score, sign * diff[(start + j) % 16]);
                best = std::max(best, score);
            }
            if (best <= threshold) continue;
            if (suppress)
                out[x] = best - 1;
            else
                visit(x, y);
        }
        if (suppress && y > 3) emit(y - 1);
    }
    if (suppress) {
        // 最后一个有效中心的下一行位于半径 3 的边界带，分数为零。
        std::fill_n(scores.ptr((src.rows - 3) % 3), src.cols, 0);
        emit(src.rows - 4);
    }
}

std::vector<Point2f> fast(const Mat &src, int threshold, bool suppress) {
    std::vector<Point2f> result;
    detail::visitFast(src, threshold, suppress,
                      [&](int x, int y) { result.push_back({float(x), float(y)}); });
    return result;
}
} // namespace mycv
