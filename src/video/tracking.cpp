#include "../core/overlap.hpp"
#include "../core/workspace.hpp"
#include "../core/workspace_layout.hpp"
#include "../imgproc/gray.hpp"
#include "../imgproc/row_pipeline.hpp"
#include "flow_internal.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/video/tracking.hpp>

namespace mycv {
namespace {
int half(int n) { return n / 2 + n % 2; }

bool canReduce(int w, int h, Size window) {
    return half(w) > window.width && half(h) > window.height;
}

void checkPyramid(const Mat &gray, Size window, int maxLevel) {
    MYCV_ASSERT(!gray.empty() && gray.type == U8C1 && maxLevel >= 0);
    MYCV_ASSERT(window.width >= 3 && window.height >= 3 && window.width % 2 && window.height % 2);
    MYCV_ASSERT(int64_t(window.width) * window.height <= 1024 * 1024);
}

bool inside(const Mat &image, double x, double y) {
    return x >= 0 && y >= 0 && x < image.cols && y < image.rows;
}

// 同一窗口的采样点共享小数部分。仅在越界时镜像，逐行读取以支持非连续 ROI。
void patch(const Mat &image, double x, double y, int width, int height, float *dst) {
    int left = int(x) - width / 2, top = int(y) - height / 2;
    float fx = float(x - int(x)), fy = float(y - int(y));
    bool interior = left >= 0 && int64_t(left) + width < image.cols;
    for (int i = 0; i < height; ++i) {
        auto a = image.ptr(borderInterpolate(int64_t(top) + i, image.rows, BORDER_REFLECT_101));
        auto b = image.ptr(borderInterpolate(int64_t(top) + i + 1, image.rows, BORDER_REFLECT_101));
        for (int j = 0; j < width; ++j) {
            int64_t u = int64_t(left) + j;
            int x0 = interior ? int(u) : borderInterpolate(u, image.cols, BORDER_REFLECT_101);
            int x1 =
                interior ? int(u + 1) : borderInterpolate(u + 1, image.cols, BORDER_REFLECT_101);
            float p = a[x0] + fx * (a[x1] - a[x0]);
            float q = b[x0] + fx * (b[x1] - b[x0]);
            *dst++ = p + fy * (q - p);
        }
    }
}

struct Pixel {
    float value, dx, dy;
};

struct Tracker {
    int w, h;
    std::pmr::vector<float> buffer;
    std::pmr::vector<Pixel> pixels;

    Tracker(Size size, std::pmr::memory_resource *pool)
        : w(size.width), h(size.height), buffer((w + 2) * (h + 2), pool), pixels(w * h, pool) {}

    bool track(const Mat &prev, const Mat &next, double x, double y, double &u, double &v,
               int iterations, double epsilon, double minEigenvalue, float &error) {
        if (!inside(prev, x, y) || !inside(next, u, v)) return false;
        int stride = w + 2;
        patch(prev, x, y, stride, h + 2, buffer.data());
        double a = 0, b = 0, c = 0;
        // 仅在模板窗口内计算 Scharr 梯度。固定模板，迭代期间复用 2×2 法矩阵。
        for (int i = 0; i < h; ++i) {
            for (int j = 0; j < w; ++j) {
                auto p = buffer.data() + (i + 1) * stride + j + 1;
                auto top = p - stride, bottom = p + stride;
                float gx =
                    (3 * (top[1] - top[-1] + bottom[1] - bottom[-1]) + 10 * (p[1] - p[-1])) / 32;
                float gy =
                    (3 * (bottom[-1] - top[-1] + bottom[1] - top[1]) + 10 * (bottom[0] - top[0])) /
                    32;
                pixels[i * w + j] = {*p, gx, gy};
                a += gx * gx;
                b += gx * gy;
                c += gy * gy;
            }
        }
        double det = a * c - b * b;
        double eigen = (a + c - std::hypot(a - c, 2 * b)) / (2 * 1024.0 * w * h);
        if (det <= 0 || eigen < minEigenvalue) return false;
        double lastX = 0, lastY = 0;
        for (int iter = 0; iter < iterations; ++iter) {
            patch(next, u, v, w, h, buffer.data());
            double sx = 0, sy = 0;
            for (int i = 0; i < w * h; ++i) {
                double residual = pixels[i].value - buffer[i];
                sx += residual * pixels[i].dx;
                sy += residual * pixels[i].dy;
            }
            double dx = (c * sx - b * sy) / det, dy = (a * sy - b * sx) / det;
            u += dx;
            v += dy;
            if (!inside(next, u, v)) return false;
            if (std::hypot(dx, dy) <= epsilon) break;
            if (iter && std::abs(dx + lastX) < .01 && std::abs(dy + lastY) < .01) {
                u -= dx * .5;
                v -= dy * .5;
                break;
            }
            lastX = dx;
            lastY = dy;
        }
        patch(next, u, v, w, h, buffer.data());
        double total = 0;
        for (int i = 0; i < w * h; ++i)
            total += std::abs(pixels[i].value - buffer[i]);
        error = float(total / (w * h));
        return true;
    }
};
} // namespace

template <bool Gray = false>
static void reduceLevel(const Mat &input, Mat &dst, std::pmr::memory_resource *pool) {
    MYCV_ASSERT(!input.empty() && (input.type == U8C3 || (!Gray && input.type == U8C1)));
    Mat src = detail::readable(input, dst);
    const int type = Gray ? U8C1 : src.type;
    const int cn = channels(type);
    dst.create(half(src.rows), half(src.cols), type);
    std::pmr::vector<uint8_t> gray(Gray ? src.cols : 0, pool);
    // 横纵各用 [1,4,6,4,1]，总权重 256。环形缓存保留最近五行横向和。
    size_t width = size_t(dst.cols) * cn;
    std::pmr::vector<int> indices(size_t(dst.cols) * 5, pool);
    for (int x = 0; x < dst.cols; ++x)
        for (int j = 0; j < 5; ++j)
            indices[size_t(x) * 5 + j] =
                borderInterpolate(2LL * x + j - 2, src.cols, BORDER_REFLECT_101);
    auto horizontal = [&](const uint8_t *s, int *row, bool) {
        if constexpr (Gray) {
            // 保留逐像素灰度舍入，再做低通。横向和写入环形缓存后即可覆盖灰度行。
            detail::grayRow(s, gray.data(), src.cols);
            s = gray.data();
        }
        for (int x = 0; x < dst.cols; ++x) {
            auto at = indices.data() + size_t(x) * 5;
            for (int k = 0; k < cn; ++k) {
                auto get = [&](int i) { return s[size_t(at[i]) * cn + k]; };
                *row++ = get(0) + 4 * get(1) + 6 * get(2) + 4 * get(3) + get(4);
            }
        }
    };
    auto vertical = [&](int y, auto window) {
        const int *r[5];
        for (int j = 0; j < 5; ++j)
            r[j] = window(j);
        auto out = dst.ptr(y);
        for (size_t i = 0; i < width; ++i)
            out[i] = (r[0][i] + 4 * r[1][i] + 6 * r[2][i] + 4 * r[3][i] + r[4][i] + 128) >> 8;
    };
    detail::streamRows<int>(src, width, 5, 2, 2, BORDER_REFLECT_101, pool, horizontal, vertical);
}

MemoryRequirement pyrDownGrayMemory(Size size) {
    MYCV_ASSERT(size.width > 0 && size.height > 0);
    const size_t w = size.width, cols = half(size.width), rows = half(size.height);
    detail::WorkspaceLayout layout;
    layout.add<uint8_t>(w);
    layout.add<int>(cols, 5); // 横向采样索引
    layout.add<int>(cols, 5); // 横向和环形缓存
    return layout.finish(cols, rows, 1);
}

void pyrDownGray(const Mat &bgr, Mat &dst, Workspace &workspace) {
    reduceLevel<true>(bgr, dst, WorkspaceAccess::get(workspace));
}

void pyrDownGray(const Mat &bgr, Mat &dst) {
    Workspace workspace;
    pyrDownGray(bgr, dst, workspace);
}

Mat pyrDownGray(const Mat &bgr) {
    Mat dst;
    pyrDownGray(bgr, dst);
    return dst;
}

void pyrDown(const Mat &input, Mat &dst) {
    reduceLevel(input, dst, std::pmr::new_delete_resource());
}

Mat pyrDown(const Mat &src) {
    Mat dst;
    pyrDown(src, dst);
    return dst;
}

std::vector<Mat> buildOpticalFlowPyramid(const Mat &gray, Size window, int maxLevel) {
    checkPyramid(gray, window, maxLevel);
    std::vector<Mat> levels{gray};
    Workspace workspace;
    detail::downsample(levels, workspace, window, maxLevel);
    return levels;
}

detail::PyramidLayout detail::pyramidLayout(Size size, Size window, int maxLevel) {
    PyramidLayout layout;
    int w = size.width, h = size.height;
    while (layout.count <= maxLevel && canReduce(w, h, window)) {
        w = half(w);
        h = half(h);
        auto remaining = std::numeric_limits<size_t>::max() - layout.bytes;
        if (remaining / 2 / h < size_t(w)) MYCV_THROW(std::bad_alloc());
        layout.bytes += 2 * size_t(w) * h;
        ++layout.count;
    }
    return layout;
}

size_t detail::flowScratchBytes(Size size, Size window, int maxLevel) {
    MYCV_ASSERT(size.width > 0 && size.height > 0);
    const auto w = size_t(window.width), h = size_t(window.height);
    size_t patch = (w + 2) * (h + 2) * sizeof(float) + alignof(float) - 1;
    size_t flow = patch + w * h * sizeof(Pixel) + alignof(Pixel) - 1;
    if (!maxLevel || !canReduce(size.width, size.height, window)) return flow;
    // reduceLevel 的五列索引和 streamRows 的五行横向和。
    uint64_t rows = uint64_t(half(size.width)) * 10 * sizeof(int) + alignof(int) - 1;
    if (rows > std::numeric_limits<size_t>::max()) MYCV_THROW(std::bad_alloc());
    return std::max(flow, size_t(rows));
}

static Mat externalLevel(const Mat &src, uint8_t *&cursor) {
    int cols = half(src.cols), rows = half(src.rows);
    size_t bytes = size_t(cols) * rows;
    Mat level = Mat::wrap(rows, cols, U8C1, cursor, bytes);
    cursor += bytes;
    return level;
}

void detail::downsample(Pyramid &levels, Workspace &workspace, Size window, int maxLevel,
                        uint8_t *storage) {
    int n = 1;
    while (n <= maxLevel && canReduce(levels[n - 1].cols, levels[n - 1].rows, window)) {
        if (n == int(levels.size())) levels.emplace_back();
        // 防抖器按值复制后，两路视频不得互相覆盖。
        if (levels[n].owner.use_count() > 1) levels[n].release();
        if (storage) levels[n] = externalLevel(levels[n - 1], storage);
        reduceLevel(levels[n - 1], levels[n], WorkspaceAccess::get(workspace));
        ++n;
    }
    levels.resize(n);
}

void calcOpticalFlowPyrLK(const Mat &prev, const Mat &next, const std::vector<Point2f> &prevPoints,
                          std::vector<Point2f> &nextPoints, std::vector<uint8_t> &status,
                          std::vector<float> &error, Size window, int maxLevel, int maxIterations,
                          double epsilon, double minEigenvalue) {
    Workspace workspace;
    calcOpticalFlowPyrLK(prev, next, prevPoints, nextPoints, status, error, workspace, window,
                         maxLevel, maxIterations, epsilon, minEigenvalue);
}

void calcOpticalFlowPyrLK(const Mat &prev, const Mat &next, const std::vector<Point2f> &prevPoints,
                          std::vector<Point2f> &nextPoints, std::vector<uint8_t> &status,
                          std::vector<float> &error, Workspace &workspace, Size window,
                          int maxLevel, int maxIterations, double epsilon, double minEigenvalue) {
    LKCache cache;
    calcOpticalFlowPyrLK(prev, next, prevPoints, nextPoints, status, error, workspace, cache,
                         window, maxLevel, maxIterations, epsilon, minEigenvalue);
}

static void trackPair(Workspace &workspace, const Mat *a, const Mat *b, int count,
                      const std::vector<Point2f> &prevPoints, std::vector<Point2f> &nextPoints,
                      std::vector<uint8_t> &status, std::vector<float> &error, Size window,
                      int maxIterations, double epsilon, double minEigenvalue) {
    const Mat &prev = a[0];
    nextPoints = prevPoints;
    status.assign(prevPoints.size(), 0);
    error.assign(prevPoints.size(), std::numeric_limits<float>::infinity());
    Tracker tracker(window, WorkspaceAccess::get(workspace));
    for (size_t i = 0; i < prevPoints.size(); ++i) {
        auto p = prevPoints[i];
        if (!inside(prev, p.x, p.y)) continue;
        double dx = 0, dy = 0;
        for (int level = count - 1; level >= 0; --level) {
            double x = std::ldexp(p.x, -level), y = std::ldexp(p.y, -level);
            double u = x + 2 * dx, v = y + 2 * dy;
            float residual;
            bool ok = tracker.track(a[level], b[level], x, y, u, v, maxIterations, epsilon,
                                    minEigenvalue, residual);
            // 粗层纹理不足时保留已有位移，让更细一层重试。
            dx = ok ? u - x : 2 * dx;
            dy = ok ? v - y : 2 * dy;
            if (level == 0 && ok) {
                nextPoints[i] = {float(u), float(v)};
                status[i] = 1;
                error[i] = residual;
            }
        }
    }
}

// 外部像素每次都要重算，层表只需活到跟踪结束。常用四层单独实例化。
// 防止编译器合并栈帧，让浅层调用也承担最大层表的栈开销。
template <int Capacity, class Track>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
static void externalLevels(const Mat &prev, const Mat &next, uint8_t *cursor, int count,
                           Workspace &workspace, Track track) {
    Mat a[Capacity], b[Capacity];
    a[0] = prev;
    b[0] = next;
    for (Mat *levels : {a, b}) {
        for (int i = 1; i < count; ++i) {
            const auto &src = levels[i - 1];
            levels[i] = externalLevel(src, cursor);
            reduceLevel(src, levels[i], WorkspaceAccess::get(workspace));
        }
    }
    track(a, b);
}

LKCache::LKCache(void *buffer, std::size_t capacity)
    : limit_(capacity), buffer_(static_cast<uint8_t *>(buffer)) {
    MYCV_ASSERT(buffer || !capacity);
}

void LKCache::release() noexcept {
    externalBytes_ = 0;
    detail::Pyramid().swap(a_);
    detail::Pyramid().swap(b_);
}

std::size_t LKCache::pixelBytes() const noexcept {
    if (buffer_) return externalBytes_;
    size_t bytes = 0;
    for (auto levels : {&a_, &b_})
        for (size_t i = 1; i < levels->size(); ++i)
            bytes += size_t((*levels)[i].rows) * (*levels)[i].cols;
    return bytes;
}

void calcOpticalFlowPyrLK(const Mat &prev, const Mat &next, const std::vector<Point2f> &prevPoints,
                          std::vector<Point2f> &nextPoints, std::vector<uint8_t> &status,
                          std::vector<float> &error, Workspace &workspace, LKCache &cache,
                          Size window, int maxLevel, int maxIterations, double epsilon,
                          double minEigenvalue) {
    checkPyramid(prev, window, maxLevel);
    MYCV_ASSERT(next.type == U8C1 && next.rows == prev.rows && next.cols == prev.cols &&
                !next.empty());
    MYCV_ASSERT(maxIterations > 0 && std::isfinite(epsilon) && epsilon >= 0);
    MYCV_ASSERT(std::isfinite(minEigenvalue) && minEigenvalue >= 0);
    if (prevPoints.empty()) {
        nextPoints.clear();
        status.clear();
        error.clear();
        return;
    }
    const auto layout = detail::pyramidLayout({prev.cols, prev.rows}, window, maxLevel);
    const int count = layout.count;
    const size_t bytes = layout.bytes;
    if (bytes > cache.limit_) MYCV_THROW(std::bad_alloc());
    auto cursor = cache.buffer_;
    if (cursor && count > 1) {
        // 两帧的输入都要保留到跟踪结束。写入前排除与像素区相交的图像。
        const auto end = cursor + bytes;
        const std::less_equal<const uint8_t *> before;
        for (auto image : {&prev, &next})
            MYCV_ASSERT(before(end, image->data) ||
                        before(image->ptr(image->rows - 1) + image->cols, cursor));
    }
    if (cursor || count == 1) {
        auto track = [&](const Mat *a, const Mat *b) {
            trackPair(workspace, a, b, count, prevPoints, nextPoints, status, error, window,
                      maxIterations, epsilon, minEigenvalue);
        };
        if (count == 1) {
            cache.release();
            track(&prev, &next);
        } else if (count <= 4) {
            externalLevels<4>(prev, next, cursor, count, workspace, track);
        } else if (count <= 8) {
            externalLevels<8>(prev, next, cursor, count, workspace, track);
        } else {
            // 正 int 尺寸每次向上取半，窗口至少为 3，实际层数有界。
            constexpr int maxCount = std::numeric_limits<int>::digits;
            externalLevels<maxCount>(prev, next, cursor, count, workspace, track);
        }
        cache.externalBytes_ = bytes;
        return;
    }
    auto &a = cache.a_;
    auto &b = cache.b_;
    // 尺寸变化时先释放两侧旧像素，避免新旧分辨率短暂共存。
    for (auto levels : {&a, &b}) {
        if (levels->size() > 1 &&
            ((*levels)[1].cols != half(prev.cols) || (*levels)[1].rows != half(prev.rows)))
            levels->clear();
        levels->resize(count);
    }
    a[0] = prev;
    b[0] = next;
    struct ReleaseInputs {
        detail::Pyramid &first, &second;
        ~ReleaseInputs() {
            first[0].release();
            second[0].release();
        }
    } inputs{a, b};
    detail::downsample(a, workspace, window, maxLevel);
    detail::downsample(b, workspace, window, maxLevel);
    detail::trackLevels(workspace, a, b, prevPoints, nextPoints, status, error, window,
                        maxIterations, epsilon, minEigenvalue);
}

void detail::trackLevels(Workspace &workspace, const Pyramid &a, const Pyramid &b,
                         const std::vector<Point2f> &prevPoints, std::vector<Point2f> &nextPoints,
                         std::vector<uint8_t> &status, std::vector<float> &error, Size window,
                         int maxIterations, double epsilon, double minEigenvalue) {
    trackPair(workspace, a.data(), b.data(), int(a.size()), prevPoints, nextPoints, status, error,
              window, maxIterations, epsilon, minEigenvalue);
}
} // namespace mycv
