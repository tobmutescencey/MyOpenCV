#include "detail.hpp"
#include <cmath>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/corners.hpp>

namespace mycv {
namespace {
struct Tensor {
    int64_t xx = 0, xy = 0, yy = 0;

    void add(const Tensor &v, int sign) {
        xx += sign * v.xx;
        xy += sign * v.xy;
        yy += sign * v.yy;
    }
};

void response(const Mat &input, Mat &dst, int block, int ksize, BorderType border, bool harris,
              double k) {
    MYCV_ASSERT(!input.empty() && input.type == U8C1);
    MYCV_ASSERT(block > 0 && block <= 255 && ksize == 3 && std::isfinite(k));
    MYCV_ASSERT(border == BORDER_REFLECT_101 || border == BORDER_REPLICATE);
    Mat src = detail::readable(input, dst);
    const int w = src.cols, h = src.rows, radius = block / 2;
    dst.create(h, w, F32C1);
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
        auto out = dst.ptr<float>(y);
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
    }
}

template <class T> bool peak(const Mat &scores, int x, int y, bool strict) {
    T score = scores.ptr<T>(y)[x];
    for (int j = -1; j <= 1; ++j) {
        auto row = scores.ptr<T>(y + j);
        for (int i = -1; i <= 1; ++i) {
            if (!i && !j) continue;
            if (strict ? row[x + i] >= score : row[x + i] > score) return false;
        }
    }
    return true;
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
    Mat scores;
    response(src, scores, block, 3, BORDER_REFLECT_101, harris, k);
    float best = 0;
    for (int y = 0; y < src.rows; ++y) {
        auto row = scores.ptr<float>(y);
        auto valid = mask.empty() ? nullptr : mask.ptr(y);
        for (int x = 0; x < src.cols; ++x)
            if (!valid || valid[x]) best = std::max(best, row[x]);
    }
    if (best <= 0) return {};
    struct Candidate {
        int x, y;
        float score;
    };
    std::vector<Candidate> candidates;
    for (int y = 1; y < src.rows - 1; ++y) {
        auto row = scores.ptr<float>(y);
        for (int x = 1; x < src.cols - 1; ++x)
            if (row[x] > quality * best && (mask.empty() || mask.ptr(y)[x]) &&
                peak<float>(scores, x, y, false))
                candidates.push_back({x, y, row[x]});
    }
    std::sort(candidates.begin(), candidates.end(), [](Candidate a, Candidate b) {
        if (a.score != b.score) return a.score > b.score;
        return a.y != b.y ? a.y > b.y : a.x > b.x;
    });
    // 网格边长不小于最小间距，检查相邻九格即可。
    int cell = int(std::clamp(std::ceil(distance), 1.0, double(std::max(src.rows, src.cols))));
    int cols = 1 + (src.cols - 1) / cell, rows = 1 + (src.rows - 1) / cell;
    std::vector<std::vector<Point>> grid;
    if (distance > 1) grid.resize(size_t(rows) * cols);
    auto accept = [&](Candidate p) {
        if (grid.empty()) return true;
        int cx = p.x / cell, cy = p.y / cell;
        for (int y = std::max(0, cy - 1); y <= std::min(rows - 1, cy + 1); ++y)
            for (int x = std::max(0, cx - 1); x <= std::min(cols - 1, cx + 1); ++x)
                for (auto q : grid[size_t(y) * cols + x]) {
                    double dx = p.x - q.x, dy = p.y - q.y;
                    if (dx * dx + dy * dy < distance * distance) return false;
                }
        grid[size_t(cy) * cols + cx].push_back({p.x, p.y});
        return true;
    };
    std::vector<Point2f> result;
    for (auto p : candidates) {
        if (!accept(p)) continue;
        result.push_back({float(p.x), float(p.y)});
        if (limit && result.size() == size_t(limit)) break;
    }
    return result;
}

std::vector<Point2f> fast(const Mat &src, int threshold, bool suppress) {
    MYCV_ASSERT(!src.empty() && src.type == U8C1 && threshold >= 0 && threshold <= 255);
    constexpr Point ring[] = {{0, 3},  {1, 3},  {2, 2},  {3, 1},   {3, 0},   {3, -1},
                              {2, -2}, {1, -3}, {0, -3}, {-1, -3}, {-2, -2}, {-3, -1},
                              {-3, 0}, {-3, 1}, {-2, 2}, {-1, 3}};
    std::vector<Point2f> result;
    if (src.rows < 7 || src.cols < 7) return result;
    Mat scores = Mat::zeros(src.rows, src.cols, U8C1);
    for (int y = 3; y < src.rows - 3; ++y) {
        const uint8_t *samples[16];
        for (int i = 0; i < 16; ++i)
            samples[i] = src.ptr(y + ring[i].y) + 3 + ring[i].x;
        auto out = scores.ptr(y);
        for (int x = 3; x < src.cols - 3; ++x) {
            int center = src.ptr(y)[x];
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
                result.push_back({float(x), float(y)});
        }
    }
    if (suppress)
        for (int y = 3; y < src.rows - 3; ++y)
            for (int x = 3; x < src.cols - 3; ++x)
                if (scores.ptr(y)[x] && peak<uint8_t>(scores, x, y, true))
                    result.push_back({float(x), float(y)});
    return result;
}
} // namespace mycv
